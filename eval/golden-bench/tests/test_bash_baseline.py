"""The harness bash's output cut and PATH folders, and the expected judge of an answer-only run."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path

import pytest

import backends
import eval_config as ec
import run
import sandbox
from test_nonokg_baselines import (BWRAP, QUESTION, SYSTEM, _base, _corpus, _eps, bwrap_ready,  # noqa: F401
                                   live_env, mcp_server, short_tmp)


linux_bwrap = pytest.mark.usefixtures("bwrap_ready")


# ---- eval.toml and the expected judge -------------------------------------------------------------------------


def test_the_expected_judge_and_its_effort_are_recorded_for_openai_direct_only(tmp_path, live_env, capsys):
    shell = ["--shell", "with-tools", "--sandbox-bind", "/x"]
    a = run._args(_base(tmp_path) + shell + ["--judge-after", "openai-direct:gpt-6-luna", "--judge-effort", "xhigh"])
    assert run.judge_after_of(a) == {"backend": "openai-direct", "model": "gpt-6-luna", "reasoning_effort": "xhigh"}
    assert run.features(a)["judge_after"]["reasoning_effort"] == "xhigh"
    plain = run._args(_base(tmp_path) + shell + ["--judge-after", "openrouter:openai/gpt-6-astra"])
    assert run.judge_after_of(plain) == {"backend": "openrouter", "model": "openai/gpt-6-astra"}  # others unchanged
    with pytest.raises(SystemExit):
        run._args(_base(tmp_path) + shell + ["--judge-after", "openrouter:openai/gpt-6-astra", "--judge-effort",
                                             "medium"])
    assert "only an openai-direct judge takes --judge-effort" in capsys.readouterr().err


def test_the_output_cut_set_by_the_config_is_refused_on_the_command_line():
    assert "--shell-output-bytes" in ec.MANAGED["run"]


# ---- run.py: flags, refusals, recorded setup ------------------------------------------------------------------

def _tools_dir(root: Path) -> Path:
    d = root / "tools" / "rg-bin"
    d.mkdir(parents=True)
    prog = d / "fakeprog"
    prog.write_text("#!/bin/sh\necho 'fakeprog 1.2.3'\n")
    prog.chmod(0o755)
    (d / "notes.txt").write_text("not a program\n")
    return d


def test_the_cut_and_path_are_recorded_in_the_setup_and_features(tmp_path, live_env):
    tools = _tools_dir(tmp_path)
    a = run._args(_base(tmp_path) + ["--shell", "with-tools", "--sandbox-bind", str(tools.parent),
                                     "--sandbox-path", str(tools), "--shell-output-bytes", "65536",
                                     "--shell-timeout", "120"])
    want_sha = hashlib.sha256((tools / "fakeprog").read_bytes()).hexdigest()
    assert a.sandbox_tools == {"fakeprog": {"bytes": len((tools / "fakeprog").read_bytes()),
                                            "sha256": want_sha, "version": "fakeprog 1.2.3"}}
    setup = run.setup_identity(a, SYSTEM)
    assert setup["shell_output_bytes"] == 65536 and setup["sandbox_tools"] == {"fakeprog": want_sha}
    f = run.features(a)
    assert f["limits"]["shell_output_bytes"] == 65536 and f["bash_output_cut_bytes"] == 65536
    assert f["sandbox_tools"]["fakeprog"]["sha256"] == want_sha
    plain = run._args(_base(tmp_path) + ["--shell", "with-tools", "--sandbox-bind", "/x"])
    ps = run.setup_identity(plain, SYSTEM)
    assert "shell_output_bytes" not in ps and "sandbox_tools" not in ps  # the default leaves earlier setups unchanged
    pf = run.features(plain)
    assert "shell_output_bytes" not in pf["limits"] and "sandbox_tools" not in pf
    assert "bash_output_cut_bytes" not in pf  # absent at the default 20 KiB: earlier records are unchanged


@pytest.mark.parametrize("extra, match", [
    (["--shell", "with-tools", "--sandbox-bind", "/x", "--shell-output-bytes", "512"], "at least 1024"),
    (["--shell", "with-tools", "--sandbox-bind", "/x", "--shell-output-bytes", str(1 << 20)],
     "at most --tool-reply-cap"),
    (["--shell", "with-tools", "--sandbox-bind", "/x", "--shell-output-bytes", "65536", "--backend", "pi"],
     "harness's own bash limit"),
    (["--shell", "with-tools", "--sandbox-bind", "/x", "--sandbox-path", "/x", "--backend", "pi"],
     "--sandbox-path is for the harness's own bash"),
])
def test_run_refuses_a_bad_cut_or_path(tmp_path, live_env, capsys, extra, match):
    with pytest.raises(SystemExit):
        run._args(_base(tmp_path) + extra)
    assert match in capsys.readouterr().err


# ---- sandbox.py -----------------------------------------------------------------------------------------------

def test_the_bash_description_and_cut_note_name_the_cut():
    assert sandbox.shell_description() == sandbox.SHELL_DESCRIPTION and "20 KB of output" in sandbox.SHELL_DESCRIPTION
    tool = sandbox.shell_tool(sandbox.SandboxConfig(shell_timeout_s=120, shell_output_bytes=65536))
    assert "120 s per command, 64 KB of output (the rest is cut)." in tool.description
    assert sandbox.cut_output(b"a" * 65536, 65536) == ("a" * 65536, False)
    assert sandbox.cut_output(b"a" * 65537, 65536) == ("a" * 65536, True)
    assert sandbox.cut_output(b"a" * 30000)[1] is True  # the default cut is unchanged


def test_path_folders_go_in_front_of_path_and_are_recorded(tmp_path):
    tools = _tools_dir(tmp_path)
    env = sandbox.sandbox_env({"PATH": "/usr/bin:/bin"}, {"PATH_PREFIX": "/okgq"}, home=tmp_path / "h",
                              tmp=tmp_path / "w", path_dirs=(str(tools),))
    assert env["PATH"] == f"/okgq:{tools}:/usr/bin:/bin"
    assert sandbox.sandbox_env({"PATH": "/usr/bin:/bin"}, {}, home=tmp_path, tmp=tmp_path)["PATH"] == "/usr/bin:/bin"
    rec = sandbox.SandboxConfig(shell_output_bytes=65536, path_dirs=(str(tools),)).record()
    assert rec["shell_output_bytes"] == 65536 and rec["path_programs"] == ["fakeprog"]
    plain = sandbox.SandboxConfig().record()
    assert "shell_output_bytes" not in plain and "path_programs" not in plain  # earlier records unchanged


def test_a_program_in_an_earlier_path_folder_shadows_a_later_one(tmp_path):
    first = _tools_dir(tmp_path / "a")
    second = _tools_dir(tmp_path / "b")
    (second / "fakeprog").write_text("#!/bin/sh\necho other\n")
    (second / "silent").write_text("#!/bin/sh\nexit 0\n")
    (second / "silent").chmod(0o755)
    out = sandbox.sandbox_tools(sandbox.SandboxConfig(path_dirs=(str(first), str(second))))
    assert sorted(out) == ["fakeprog", "silent"]
    assert out["fakeprog"]["sha256"] == hashlib.sha256((first / "fakeprog").read_bytes()).hexdigest()
    assert out["fakeprog"]["version"] == "fakeprog 1.2.3" and "path" not in out["fakeprog"]  # no host path recorded
    assert out["silent"]["version"] is None


def test_a_path_folder_the_sandbox_cannot_see_is_refused(tmp_path):
    shared = tmp_path / "var-tmp-user"
    lane = shared / "work-a"
    tools = _tools_dir(lane)
    outside = _tools_dir(tmp_path / "elsewhere")
    fake_bwrap = tmp_path / "bwrap"
    fake_bwrap.write_text("#!/bin/sh\n")
    fake_bwrap.chmod(0o700)

    def cfg(*path_dirs):
        return sandbox.SandboxConfig(binds=(str(tools.parent),), python=sys.executable, bwrap=str(fake_bwrap),
                                     lane_root=str(lane), path_dirs=path_dirs)
    sandbox.check_binds(cfg(str(tools)), [], [], user_tmp=shared)
    with pytest.raises(SystemExit, match="outside every --sandbox-bind folder"):
        sandbox.check_binds(cfg(str(outside)), [], [], user_tmp=shared)
    with pytest.raises(SystemExit, match="not an existing absolute folder"):
        sandbox.check_binds(cfg("rg-bin"), [], [], user_tmp=shared)
    with pytest.raises(SystemExit, match="not an existing absolute folder"):
        sandbox.check_binds(cfg(str(tools / "missing")), [], [], user_tmp=shared)


# ---- a real harness try in the sandbox (Linux with bubblewrap) ------------------------------------------------

@linux_bwrap
def test_a_harness_try_finds_the_path_program_and_keeps_64_kib(short_tmp, mcp_server):
    corpus = _corpus(short_tmp)
    tools = _tools_dir(short_tmp)
    ctx = backends.make_context("harness", model="openai/gpt-6-luna", effort="xhigh", ledger=None, run_id="t",
                                log_dir=short_tmp / "logs")
    ctx.shell = "with-tools"
    ctx.sandbox = sandbox.SandboxConfig(bwrap=BWRAP, corpus=str(corpus), okgq=False, shell_timeout_s=120,
                                        binds=(str(tools.parent),), shell_output_bytes=65536,
                                        path_dirs=(str(tools),))
    ctx.tmp_root = str(short_tmp / "agent-tmp")
    (short_tmp / "agent-tmp").mkdir(exist_ok=True)

    class Model:
        def __init__(self):
            self.n = 0

        async def chat(self, messages, **kw):
            self.n += 1
            cmds = ["fakeprog", "head -c 70000 /dev/zero | tr '\\0' a", "head -c 60000 /dev/zero | tr '\\0' b"]
            if self.n <= len(cmds):
                return {"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"c{self.n}", "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": cmds[self.n - 1]})}}]}, {}
            return {"role": "assistant", "content": "done", "finish_reason": "stop"}, {}

        async def aclose(self):
            return None
    ans = asyncio.run(backends.answer(ctx, Model(), _eps(mcp_server), {"id": "q1", "question": QUESTION},
                                      max_calls=5, base_prompt=SYSTEM, tool_timeout=60, answer_timeout=120,
                                      setup_retries=0))
    assert ans["stopped"] == "answered", ans["error"]
    found, cut, whole = (x["response"] for x in ans["calls"])
    assert "fakeprog 1.2.3" in found
    assert cut.startswith("a" * 65536) and "a" * 65537 not in cut and "[output cut at 64 KB of 70000 bytes]" in cut
    assert "b" * 60000 in whole and "output cut" not in whole
    assert ans["backend"]["native_shell"]["output_cut"] == "64 KB (first part kept)"
    assert ans["backend"]["sandbox"]["path_programs"] == ["fakeprog"]
