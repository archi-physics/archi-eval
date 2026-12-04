"""A bash command still running when its try ends is killed, and only that try fails. Without this, when the 900 s
answer limit fired while a bash command ran, the limit stopped the wait but not the command's thread, and the
leftover check after the try found the command's bubblewrap process and stopped the whole run ("SandboxError:
processes of try <qid> outlived its sandbox").

The two shell-try tests run a real sandbox (Linux with bubblewrap); the others need no sandbox. No model
call: the stand-in model asks for one bash command and then never answers."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import threading
import time

import pytest

import answer
import backends
import run
import sandbox
import scan_private
from test_sandbox import BWRAP, _ctx, bwrap_ready, linux_bwrap, short_tmp  # noqa: F401 - fixtures used below

Q = {"id": "q1", "question": "How many?"}


class OneCommand:
    """A stand-in model: its first reply asks for `command` in bash; every later call never answers."""

    def __init__(self, command: str):
        self.command, self.calls = command, 0

    async def chat(self, messages, **kw):
        self.calls += 1
        if self.calls > 1:
            await asyncio.Event().wait()
        return {"role": "assistant", "content": None, "tool_calls": [{
            "id": "b1", "type": "function", "function": {"name": "bash", "arguments": json.dumps(
                {"command": self.command})}}]}, {}


def _processes_naming(root) -> list[int]:
    """This user's processes whose command line or working folder names `root` (all try folders live under it)."""
    return sandbox.leftover_processes(root)


@linux_bwrap
@pytest.mark.parametrize("command", ["sleep 60", "sleep 60 & sleep 60"])
def test_a_command_running_at_the_answer_limit_is_killed_and_only_the_try_fails(short_tmp, command):
    """A shell try (no MCP endpoint, real sandbox) whose bash command is still running when the 1 s answer limit
    fires comes back failed as answer_timeout, naming the killed command; nothing of it is left and no SandboxError
    is raised. "sleep 60 & sleep 60" also leaves a background job in the command's sandbox. Old code: SandboxError
    "processes of try q1 outlived its sandbox", which stops the run."""
    ctx = _ctx(short_tmp, shell="with-tools")
    root = short_tmp / "agent-tmp"
    t0 = time.monotonic()
    ans = asyncio.run(backends.answer(ctx, OneCommand(command), [], Q, max_calls=50, base_prompt="p",
                                      tool_timeout=60.0, answer_timeout=1.0, setup_retries=0))
    took = time.monotonic() - t0
    assert (ans["stopped"], ans["failure"], "watchdog" in ans) == ("failed", "answer_timeout", False)
    killed = ans["sandbox_killed"]
    assert [k["command"] for k in killed] == [command]
    assert isinstance(killed[0]["pid"], int) and killed[0]["signal"] == "SIGTERM" and killed[0]["exited"] is True
    assert f"pid {killed[0]['pid']}" in ans["error"] and command in ans["error"]
    assert _processes_naming(root) == [] and list(root.iterdir()) == []
    assert took < 1.0 + sandbox.STOP_GRACE_S + 5.0, took  # well before the command's own 60 s
    with pytest.raises(ProcessLookupError):
        os.kill(killed[0]["pid"], 0)


@linux_bwrap
def test_a_background_job_ends_with_its_command(short_tmp):
    """Control (passes on main too): "sleep 60 &" returns at once, and its background job dies with the command's
    sandbox (its own PID namespace), so at the answer limit nothing is running, nothing is killed and nothing is left.
    This is why only a command still in the foreground at the limit could stop a run."""
    root = short_tmp / "agent-tmp"
    t0 = time.monotonic()
    ans = asyncio.run(backends.answer(_ctx(short_tmp, shell="with-tools"), OneCommand("sleep 60 &"), [], Q,
                                      max_calls=50, base_prompt="p", tool_timeout=60.0, answer_timeout=1.0,
                                      setup_retries=0))
    assert (ans["failure"], "sandbox_killed" in ans) == ("answer_timeout", False)
    assert "[exit code: 0]" in ans["calls"][0]["response"]
    assert _processes_naming(root) == [] and time.monotonic() - t0 < 10.0


@linux_bwrap
def test_a_try_whose_commands_all_ended_is_unchanged(short_tmp):
    """Control: a command that ends before the limit leaves nothing to kill; the record has no sandbox_killed key."""
    class Quick(OneCommand):
        async def chat(self, messages, **kw):
            if self.calls:
                return {"role": "assistant", "content": "done", "finish_reason": "stop"}, {}
            return await super().chat(messages, **kw)

    ans = asyncio.run(backends.answer(_ctx(short_tmp, shell="with-tools"), Quick("echo hi"), [], Q, max_calls=50,
                                      base_prompt="p", tool_timeout=60.0, answer_timeout=60.0, setup_retries=0))
    assert (ans["stopped"], ans["answer"], "sandbox_killed" in ans) == ("answered", "done", False)


# --- sandbox.stop_commands without a sandbox: the signal steps -----------------------------------------------------

def _session_with(tmp_path, argv: list[str], command: str) -> tuple[sandbox.ShellSession, subprocess.Popen]:
    sess = sandbox.ShellSession(cfg=sandbox.SandboxConfig(bwrap=BWRAP), try_dir=tmp_path, routes={}, env={})
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True)
    sess.running[proc.pid] = (proc, command, time.monotonic())
    reader = threading.Thread(target=proc.communicate, daemon=True)  # as run_shell's thread waits on it
    reader.start()
    return sess, proc


def test_a_command_that_ends_on_sigterm_gets_no_sigkill(tmp_path):
    sess, proc = _session_with(tmp_path, ["sleep", "60"], "sleep 60")
    t0 = time.monotonic()
    stopped = sandbox.stop_commands(sess, grace_s=5.0)
    assert time.monotonic() - t0 < 2.0
    assert [(s["pid"], s["command"], s["signal"], s["exited"]) for s in stopped] == [
        (proc.pid, "sleep 60", "SIGTERM", True)]
    assert proc.returncode == -signal.SIGTERM


def test_a_command_that_ignores_sigterm_is_killed_after_the_grace(tmp_path):
    script = "trap '' TERM; echo ready; while :; do sleep 0.1; done"
    sess, proc = _session_with(tmp_path, ["bash", "-c", script], script)
    time.sleep(0.5)  # let bash install its trap
    t0 = time.monotonic()
    stopped = sandbox.stop_commands(sess, grace_s=1.0)
    took = time.monotonic() - t0
    assert 1.0 <= took < 4.0, took
    assert [(s["signal"], s["exited"]) for s in stopped] == [("SIGKILL", True)]
    assert proc.returncode == -signal.SIGKILL


def test_a_command_cannot_start_after_the_session_stopped(tmp_path):
    """A bash call whose thread starts only after the try ended (its wait was already cancelled) runs nothing."""
    sess = sandbox.ShellSession(cfg=sandbox.SandboxConfig(bwrap=BWRAP), try_dir=tmp_path, routes={}, env={})
    assert sandbox.stop_commands(sess) == []
    with pytest.raises(sandbox.SandboxError, match="after its try ended"):
        sandbox.run_shell(sess, "echo late")
    assert sess.running == {}


def test_the_defaults():
    assert (sandbox.STOP_GRACE_S, sandbox.KILL_WAIT_S) == (5.0, 5.0)
    assert backends.WATCHDOG_GRACE_S > sandbox.STOP_GRACE_S + 2 * sandbox.KILL_WAIT_S  # the kill ends inside the bound


# --- what is left after the kill: killed again, or (surviving SIGKILL) a run stop ----------------------------------

def test_an_untracked_leftover_is_killed_and_recorded(tmp_path, monkeypatch):
    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        seen = iter([[proc.pid], []])
        monkeypatch.setattr(sandbox, "leftover_processes", lambda _d: next(seen))
        got = sandbox.kill_leftovers(tmp_path, wait_s=5.0)
        proc.wait(timeout=5)
        assert [(g["pid"], g["command"], g["signal"], g["exited"]) for g in got] == [
            (proc.pid, "sleep 60", "SIGKILL", True)]
    finally:
        proc.kill()


def test_a_process_that_survives_sigkill_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "leftover_processes", lambda _d: [4242])
    monkeypatch.setattr(sandbox, "_cmdline", lambda pid: "bwrap --bind /t /t")
    monkeypatch.setattr(sandbox.os, "kill", lambda pid, sig: None)
    with pytest.raises(sandbox.SandboxError, match=r"survived SIGKILL.*4242.*bwrap"):
        sandbox.kill_leftovers(tmp_path, wait_s=0.2)


# --- the attempt row, the run summary and the scan ------------------------------------------------------------------

def test_rows_the_summary_and_the_scan_report_the_killed_commands():
    q = {"id": "q1", "category": "c", "atoms": []}
    killed = {"calls": [], "llm_turns": [], "stopped": "failed", "failure": "answer_timeout", "wall_ms": 5,
              "sandbox_killed": [{"pid": 7, "command": "sleep 60", "signal": "SIGTERM", "exited": True,
                                  "running_s": 1.0}]}
    plain = {"calls": [], "llm_turns": [], "stopped": "answered", "failure": None, "wall_ms": 5}
    row = {**run._summarize_question(q, {"answer": killed, "attempt": 1, "score": None}), "correct": None}
    other = {**run._summarize_question(q, {"answer": plain, "attempt": 2, "score": None}), "correct": None}
    assert (row["sandbox_killed"], "sandbox_killed" in other) == (1, False)
    assert run._aggregate([row, other])["sandbox_killed_tries"] == 1
    assert "sandbox_killed_tries" not in run._aggregate([other])
    assert scan_private.check_result(row) == []
    assert scan_private.check_result({"aggregate": {"sandbox_killed_tries": 1}}) == []
    assert answer.FAILURE_LABELS[1] == "answer_timeout"
