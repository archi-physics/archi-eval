"""The `okg-url` and `corpus` arms: `okg-live` and `corpus-live` with no live-tools file. A fixture MCP server stands
in for okg; all text is synthetic and no model is called. The sandbox test needs Linux with bubblewrap, as
test_nonokg_baselines.py's."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import pytest

import arms
import backends
import corpus_arm
import corpus_index
import eval_config as ec
import live_tools
import run
import scan_private
from test_live_setup import BASE, GEN, SIX, FakeLLM, _patch, _per_run, _q, _records, cfg, live  # noqa: F401
from test_nonokg_baselines import (QUESTION, SYSTEM, _corpus, _harness_ctx, bwrap_ready, linux_bwrap,  # noqa: F401
                                   short_tmp)

VARIANTS = '''
[variants.url]
description = "okg alone, already running"
arm = "okg-url"
system_prompt = "live-prompt.md"

[variants.files]
description = "a shell over the corpus, nothing else"
arm = "corpus"
shell = "with-tools"
'''


@pytest.fixture()
def cfg2(cfg):  # noqa: F811
    p = cfg["dir"] / "eval2.toml"
    p.write_text(BASE + VARIANTS)
    return {**cfg, "path": str(p)}


def _go2(cfg, variant, *argv):
    asyncio.run(run._main(run._args(["--config", cfg["path"], "--variant", variant, *argv])))


# ---- the registry: two new arms, the two older ones untouched ---------------------------------------------------

def test_the_new_arms_share_the_builders_and_take_no_live_tools():
    url, files = arms.resolve("okg-url"), arms.resolve("corpus")
    assert url.build is arms.resolve("okg-live").build and files.build is arms.resolve("corpus-live").build
    assert url.external_okg and url.corpus_kind == "okg-generation" and not url.takes_live_tools
    assert files.corpus_kind == "directory" and not files.uses_okg and files.okgq is False
    assert not files.takes_live_tools and files.has_tools
    assert arms.resolve("okg-live").takes_live_tools and arms.resolve("corpus-live").takes_live_tools
    assert run.CORPUS_ARMS == ("corpus-live", "corpus")
    assert run._arm_info("okg-url") == ("okg-url", False, True, True)
    assert run._arm_info("corpus") == ("corpus", False, True, False)


# ---- run.py's checks ----------------------------------------------------------------------------------------------

def _plain(tmp_path, *extra):
    return ["--bundle", str(tmp_path / "b"), "--run-id", "r", "--code-rev", "c", "--private-dir", str(tmp_path),
            "--out", str(tmp_path / "o.json"), "--ledger", str(tmp_path / "l.jsonl"), *extra]


@pytest.mark.parametrize("extra, match", [
    (["--arm", "okg-url", "--okg-token-file", "t", "--generation", "g"], "needs --okg-url"),
    (["--arm", "okg-url", "--okg-url", "u", "--okg-token-file", "t"], "needs --generation"),
    (["--arm", "okg-url", "--okg-url", "u", "--okg-token-file", "t", "--generation", "g", "--live-tools", "L"],
     "--arm okg-url takes no live tools"),
    (["--arm", "okg-url", "--okg-url", "u", "--okg-token-file", "t", "--generation", "g", "--mode", "off"],
     "drop --mode"),
    (["--arm", "okg-url", "--okg-url", "u", "--okg-token-file", "t", "--generation", "g", "--corpus", "/c"],
     "takes no --corpus"),
    (["--arm", "corpus"], "reads a directory: give --corpus"),
    (["--arm", "corpus", "--corpus", "/c"], "--arm corpus reads its corpus with a shell"),
    (["--arm", "corpus", "--corpus", "/c", "--shell", "only"], "give --sandbox-bind"),
    (["--arm", "corpus", "--corpus", "/c", "--shell", "only", "--sandbox-bind", "/x", "--live-tools", "L"],
     "--arm corpus takes no live tools"),
    (["--arm", "corpus", "--corpus", "/c", "--shell", "only", "--sandbox-bind", "/x", "--okg-url", "u"],
     "drop --okg-url"),
    (["--arm", "corpus", "--corpus", "/c", "--shell", "only", "--sandbox-bind", "/x", "--corpus-search"],
     "needs --corpus-index"),
    # the older arms still need their live-tools file
    (["--arm", "okg-live", "--okg-url", "u", "--okg-token-file", "t", "--generation", "g"], "needs --live-tools"),
    (["--arm", "corpus-live", "--corpus", "/c", "--shell", "only", "--sandbox-bind", "/x"], "needs --live-tools"),
    (["--arm", "none", "--corpus-search"], "--corpus-search is for --arm corpus-live"),
])
def test_run_refuses_wrong_flags_for_the_new_arms(cfg, tmp_path, capsys, extra, match):  # noqa: F811
    live_file = str(cfg["dir"] / "live-tools.toml")
    with pytest.raises(SystemExit):
        run._args(_plain(tmp_path, *[live_file if x == "L" else x for x in extra]))
    assert match in capsys.readouterr().err


def test_complete_setups_parse_and_name_their_setup(cfg, tmp_path):  # noqa: F811
    a = run._args(_plain(tmp_path, "--arm", "okg-url", "--okg-url", cfg["okg"]["url"], "--okg-token-file",
                         cfg["okg"]["token_file"], "--generation", GEN))
    assert a.live is None and a.live_tools is None
    setup = run.setup_identity(a, SYSTEM)
    assert setup["okg_url"] == cfg["okg"]["url"] and setup["generation"] == GEN and "live_tools_sha256" not in setup
    assert setup["arm"] == "okg-url"
    f = run.features(a)
    assert f["arm"] == "okg-url" and f["live_tools"] is None and f["mcp_sessions_per_question"] == 1
    assert f["okg_tools_allow_list"] == SIX
    b = run._args(_plain(tmp_path, "--arm", "corpus", "--corpus", str(tmp_path), "--shell", "with-tools",
                         "--sandbox-bind", "/x"))
    setup = run.setup_identity(b, SYSTEM)
    assert "okg_url" not in setup and "generation" not in setup and "live_tools_sha256" not in setup
    assert setup["arm"] == "corpus"
    f = run.features(b)
    assert f["arm"] == "corpus" and f["live_tools"] is None and f["mcp_sessions_per_question"] == 0
    assert f["okg_tools_allow_list"] is None


HARNESS_KEYS = {"variant", "system_prompt_sha256", "backend", "tool_reply_cap_bytes", "max_output_tokens",
                "final_answer_at_limit"}


def test_the_older_arms_setup_identity_is_unchanged(cfg, tmp_path):  # noqa: F811
    live_file = str(cfg["dir"] / "live-tools.toml")
    none = run._args(_plain(tmp_path, "--arm", "none"))
    okg = run._args(_plain(tmp_path, "--arm", "okg", "--okg-bin", "okg", "--port", "1", "--mode", "off",
                           "--generation", GEN))
    files = run._args(_plain(tmp_path, "--arm", "corpus-live", "--corpus", str(tmp_path), "--shell", "with-tools",
                             "--sandbox-bind", "/x", "--live-tools", live_file))
    assert set(run.setup_identity(none, SYSTEM)) == HARNESS_KEYS  # no arm, okg_url or generation key
    assert set(run.setup_identity(okg, SYSTEM)) == HARNESS_KEYS
    assert set(run.setup_identity(files, SYSTEM)) == HARNESS_KEYS | {"shell", "agent_prompt", "live_tools_sha256",
                                                                     "okg_url", "generation"}
    a = run._args(["--config", cfg["path"], "--variant", "live", *_per_run(cfg)])
    setup = run.setup_identity(a, SYSTEM)
    assert set(setup) == HARNESS_KEYS | {"live_tools_sha256", "okg_url", "generation"}
    spec = live_tools.load(cfg["dir"] / "live-tools.toml")
    assert {k: setup[k] for k in ("live_tools_sha256", "okg_url", "generation")} == {
        "live_tools_sha256": spec.sha256, "okg_url": cfg["okg"]["url"], "generation": GEN}
    ts = arms.resolve("okg-live").build(arms.ArmContext(args=a, corpus=GEN))
    assert [e.name for e in ts.endpoints] == ["okg", "rucio", "events"]
    assert set(ts.record) == {"okg_tools", "okg_tool_prefix", "okg_server", "okg_url", "okg_instructions_appended",
                              "live_tools_file", "live_method", "live_endpoints"}


# ---- eval.toml: a variant names the new arms ----------------------------------------------------------------------

def test_variants_run_the_new_arms_with_no_live_flag(cfg2):
    a = run._args(["--config", cfg2["path"], "--variant", "url", *_per_run(cfg2)])
    assert a.arm == "okg-url" and a.live_tools is None and a.okg_tools == ",".join(SIX) and a.mode is None
    t = cfg2["tmp"]
    b = run._args(["--config", cfg2["path"], "--variant", "files", "--corpus", str(t), "--sandbox-bind", "/x",
                   "--code-rev", "c", "--run-id", "f1", "--private-dir", str(t / "priv"), "--out", str(t / "f.json")])
    assert b.arm == "corpus" and b.live_tools is None and b.shell == "with-tools" and b.okg_tools is None
    p = cfg2["dir"] / "both.toml"  # a live-tools file on a variant whose arm takes none is refused by run.py
    p.write_text(BASE + VARIANTS.replace('arm = "okg-url"\n', 'arm = "okg-url"\nlive_tools = "live-tools.toml"\n'))
    with pytest.raises(SystemExit):
        run._args(["--config", str(p), "--variant", "url", *_per_run(cfg2)])
    q = cfg2["dir"] / "guard.toml"
    q.write_text((BASE + VARIANTS).replace("leakage_guard = false", "leakage_guard = true"))
    with pytest.raises(SystemExit, match="cannot run the leak check"):
        ec.expand(["--config", str(q), "--variant", "url"], "run", arm_info=run._arm_info)


# ---- the builders with no live-tools file -------------------------------------------------------------------------

def test_okg_url_builds_the_okg_endpoint_alone(cfg2):
    a = run._args(["--config", cfg2["path"], "--variant", "url", *_per_run(cfg2)])
    ts = arms.resolve("okg-url").build(arms.ArmContext(args=a, corpus=GEN))
    assert [(e.name, e.allow, e.instructions) for e in ts.endpoints] == [("okg", SIX, False)]
    assert ts.endpoints[0].url == cfg2["okg"]["url"] and ts.endpoints[0].token == cfg2["okg"]["token"]
    assert ts.record == {"okg_tools": SIX, "okg_tool_prefix": None, "okg_server": "running",
                         "okg_url": cfg2["okg"]["url"], "okg_instructions_appended": False}
    assert ts.local_tools == [] and cfg2["okg"]["token"] not in json.dumps(ts.record)


def test_the_corpus_toolset_has_no_endpoint_and_names_the_corpus(tmp_path):
    c = _corpus(tmp_path)
    a = argparse.Namespace(live_tools=None, corpus=str(c), corpus_search=False, run_id="t")
    ts = corpus_arm.build(arms.ArmContext(args=a, corpus=str(c)))
    assert ts.endpoints == [] and ts.local_tools == []
    assert ts.record == {"okg_server": None, "okgq": False, "corpus_mount": "/corpus"}
    out = asyncio.run(ts.prepare())
    digest = corpus_index.corpus_digest(c)
    assert out == {"corpus": digest, "setup": {"corpus_sha256": digest["sha256"]}}
    assert str(tmp_path) not in json.dumps(out)


# ---- whole runs: fake model, a stand-in okg server ----------------------------------------------------------------

def test_an_okg_url_run_offers_only_the_okg_tools_and_checks_the_generation(cfg2, monkeypatch):
    fake = FakeLLM(lambda qid, m, t: {"role": "assistant", "content": "rule r pins it"})
    _patch(monkeypatch, fake, [_q("q1"), _q("q2")])
    _go2(cfg2, "url", *_per_run(cfg2, "u1"), "--attempts", "1")
    res = json.loads((cfg2["tmp"] / "u1.json").read_text())
    assert fake.answers()[0]["tools"] == SIX  # no query, no live tool
    assert fake.answers()[0]["system"] == "You answer with okg and live services.\n"  # no served text appended
    assert res["arm"]["name"] == "okg-url" and res["arm"]["corpus"]["generation"] == GEN
    ts = res["run_record"]["arm"]["toolset"]
    assert ts["generation_checked"] is True and "query" in ts["server_tools"]
    assert not any(k.startswith("live") for k in ts)
    assert res["features"]["live_tools"] is None and res["features"]["mcp_sessions_per_question"] == 1
    path = cfg2["tmp"] / "priv" / "u1" / "records.jsonl"
    rec = _records(path)[0]
    assert rec["setup"]["okg_url"] == cfg2["okg"]["url"] and rec["setup"]["generation"] == GEN
    assert "live_tools_sha256" not in rec["setup"] and "live_tool_list_sha256" not in rec["setup"]
    assert rec["answer"]["instructions_by_endpoint"]["okg"]["appended"] is False
    blob = path.read_text() + (cfg2["tmp"] / "u1.json").read_text()
    assert not any(s in blob for s in cfg2["secrets"])
    new = [b for b in scan_private.check_result(res) if "okg-url" in b or "okg_url" in b or "live" in b]
    assert new == []
    # resume: the same setup answers nothing more; another generation is refused before any call
    fake.calls.clear()
    _go2(cfg2, "url", *_per_run(cfg2, "u1"), "--attempts", "1")
    assert fake.answers() == []
    other = GEN[:-12] + "0" * 12
    argv = [x if x != GEN else other for x in _per_run(cfg2, "u1")]
    with pytest.raises(SystemExit, match="resume refused"):
        _go2(cfg2, "url", *argv, "--attempts", "2")
    assert fake.answers() == []


def test_an_okg_url_run_refuses_a_server_serving_another_generation(cfg2, monkeypatch):
    fake = FakeLLM(lambda qid, m, t: {"role": "assistant", "content": "x"})
    _patch(monkeypatch, fake, [_q("q1")], gen_seen=False)  # the real check: the stand-in names no generation
    with pytest.raises(SystemExit, match="does not serve generation"):
        _go2(cfg2, "url", *_per_run(cfg2, "u2"), "--attempts", "1")
    assert fake.calls == [] and not (cfg2["tmp"] / "priv" / "u2" / "records.jsonl").exists()


def test_an_okg_url_dry_run_makes_no_model_client(cfg2, monkeypatch, capsys):
    def no_client(*a, **k):
        raise AssertionError("a dry run made a model client")
    _patch(monkeypatch, FakeLLM(lambda *a: None), [_q("q1")])
    monkeypatch.setattr(run.llm, "Client", no_client)
    _go2(cfg2, "url", *_per_run(cfg2, "d1"), "--dry-run")
    out = json.loads(capsys.readouterr().out)
    assert out["cases_checked"] == 1 and out["by_endpoint"] == {"okg": 6}
    assert out["toolset"]["generation_checked"] is True and out["features"]["dry_run"] is True
    assert not (cfg2["tmp"] / "priv" / "d1" / "records.jsonl").exists()


@linux_bwrap
def test_a_harness_try_on_the_corpus_arm_has_bash_and_no_other_tool(short_tmp):  # noqa: F811
    corpus = _corpus(short_tmp)
    ctx = _harness_ctx(short_tmp, corpus)
    seen = []

    class Model:
        def __init__(self):
            self.n = 0

        async def chat(self, messages, *, tools=None, **kw):
            self.n += 1
            seen.append([t["function"]["name"] for t in tools or []])
            cmds = ["cat /corpus/jira/P/P-1.json", "touch /corpus/new 2>&1; echo rc=$?; command -v okgq || echo none"]
            if self.n <= len(cmds):
                return {"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"c{self.n}", "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": cmds[self.n - 1]})}}]}, {}
            return {"role": "assistant", "content": "done", "finish_reason": "stop"}, {}

        async def aclose(self):
            return None
    out = asyncio.run(backends.shell_check(ctx, [], base_prompt=SYSTEM, tool_timeout=30, setup_retries=0,
                                           secret_values=[], secret_paths=[]))
    assert out["passed"] and out["corpus_read_only"] and out["okgq_absent"] and out["mcp_servers"] == []
    ans = asyncio.run(backends.answer(ctx, Model(), [], {"id": "q1", "question": QUESTION}, max_calls=5,
                                      base_prompt=SYSTEM, tool_timeout=60, answer_timeout=120, setup_retries=0))
    assert ans["stopped"] == "answered", ans["error"]
    assert seen[0] == ["bash"]
    a, b = (x["response"] for x in ans["calls"])
    assert "synthetic frob" in a and "rc=1" in b and "none" in b and not (corpus / "new").exists()
    assert Path(corpus).is_dir()


# ---- no other arm resumes into the new arms' records; run.py mounts the corpus for `corpus` -------------------------

def test_no_other_arm_resumes_into_corpus_or_okg_url_records(cfg, tmp_path):  # noqa: F811
    later = ("live_tool_list_sha256", "corpus_sha256", "corpus_index_sha256")
    shell = ["--shell", "with-tools", "--sandbox-bind", "/x"]
    files = run._args(_plain(tmp_path, "--arm", "corpus", "--corpus", str(tmp_path), *shell))
    url = run._args(_plain(tmp_path, "--arm", "okg-url", "--okg-url", cfg["okg"]["url"], "--okg-token-file",
                           cfg["okg"]["token_file"], "--generation", GEN))
    okg = run._args(_plain(tmp_path, "--arm", "okg", "--okg-bin", "okg", "--port", "1", "--mode", "off",
                           "--generation", GEN, *shell))
    live_file = str(cfg["dir"] / "live-tools.toml")
    files_live = run._args(_plain(tmp_path, "--arm", "corpus-live", "--corpus", str(tmp_path), *shell,
                                  "--live-tools", live_file))
    # a corpus record as written: its setup with the corpus digest the arm's prepare added
    done = {("q1", 1): {"setup": {**run.setup_identity(files, SYSTEM), "corpus_sha256": "c" * 64}}}
    run.check_resume_setup(done, run.setup_identity(files, SYSTEM), later=later)  # the same arm resumes
    for other in (okg, files_live, url):
        with pytest.raises(SystemExit, match="resume refused"):
            run.check_resume_setup(done, run.setup_identity(other, SYSTEM), later=later)
    done = {("q1", 1): {"setup": run.setup_identity(url, SYSTEM)}}
    run.check_resume_setup(done, run.setup_identity(url, SYSTEM), later=later)
    for other in (okg, files, run._args(["--config", cfg["path"], "--variant", "live", *_per_run(cfg)])):
        with pytest.raises(SystemExit, match="resume refused"):
            run.check_resume_setup(done, run.setup_identity(other, SYSTEM), later=later)
    # and the new arms do not resume into the older arms' records
    done = {("q1", 1): {"setup": run.setup_identity(okg, SYSTEM)}}
    with pytest.raises(SystemExit, match="resume refused"):
        run.check_resume_setup(done, run.setup_identity(files, SYSTEM), later=later)


class _Captured(Exception):
    pass


@pytest.mark.parametrize("arm, extra, mounted", [("corpus", [], True), ("corpus-live", ["--live-tools", "L"], True)])
def test_run_mounts_the_corpus_for_both_corpus_arms(cfg, tmp_path, monkeypatch, arm, extra, mounted):  # noqa: F811
    """run.py itself builds the sandbox with the corpus for `corpus` as for `corpus-live` (and no okgq)."""
    seen = {}

    def capture(sandbox_cfg, **_kw):
        seen["cfg"] = sandbox_cfg
        raise _Captured()

    _patch(monkeypatch, FakeLLM(lambda *a: None), [_q("q1")])
    monkeypatch.setattr(run.sandbox_mod, "check_binds", capture)
    corpus = _corpus(tmp_path)
    live_file = str(cfg["dir"] / "live-tools.toml")
    argv = _plain(tmp_path / "p", "--arm", arm, "--corpus", str(corpus), "--shell", "with-tools", "--sandbox-bind",
                  str(tmp_path), "--dry-run", *[live_file if x == "L" else x for x in extra])
    (tmp_path / "p").mkdir()
    with pytest.raises(_Captured):
        asyncio.run(run._main(run._args(argv)))
    assert (seen["cfg"].corpus == str(corpus)) is mounted and seen["cfg"].okgq is False
