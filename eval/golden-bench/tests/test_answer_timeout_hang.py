"""The answer time limit bounds the whole try. A shell try connects its MCP tools and sets up its sandbox outside
answer_multi's own 900 s timer, and the MCP client waits forever for a reply by default, so a tool start-up that never
answers could hold the try (and the run) forever. backends.answer runs every try under a watchdog and each MCP
start-up request waits at most SETUP_REQUEST_TIMEOUT_S.

The stand-in for a stuck live server: a loopback HTTP server that accepts each request, answers 200 with an event
stream and then sends only keep-alive pings, never the reply, so no HTTP read timeout fires. No model call, no network
beyond loopback, no sandbox command."""
from __future__ import annotations

import asyncio
import contextlib
import socketserver
import threading
import time

import pytest

import answer
import backends
import llm
import run
import scan_private
from test_sandbox import _ctx, short_tmp  # noqa: F401 - short_tmp is a fixture used below

Q = {"id": "q1", "question": "How many?"}
#: How long a test waits for a try before it calls the try hung (the old code is still running then).
HUNG_AFTER_S = 15.0


class _PingForever(socketserver.BaseRequestHandler):
    """Read one HTTP request, answer 200 text/event-stream, then send an SSE comment every 0.2 s until closed."""

    def handle(self):
        self.request.settimeout(5)
        data = b""
        try:
            while b"\r\n\r\n" not in data:
                chunk = self.request.recv(65536)
                if not chunk:
                    return
                data += chunk
            self.server.requests.append(data.split(b"\r\n", 1)[0].decode())
            self.request.sendall(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-cache\r\n"
                                 b"connection: close\r\n\r\n")
            while not self.server.closing.is_set():
                self.request.sendall(b": ping\r\n\r\n")
                time.sleep(0.2)
        except OSError:
            return


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


@pytest.fixture
def stuck_mcp():
    """A loopback 'MCP server' that accepts every request and never replies (it keeps the stream alive with pings)."""
    srv = _Server(("127.0.0.1", 0), _PingForever)
    srv.requests, srv.closing = [], threading.Event()
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield {"url": f"http://127.0.0.1:{srv.server_address[1]}/mcp", "server": srv}
    finally:
        srv.closing.set()
        srv.shutdown()
        srv.server_close()


async def _within(coro, seconds: float = HUNG_AFTER_S):
    """The coroutine's result, or a test failure if it is still running after `seconds` (it is then cancelled)."""
    task = asyncio.ensure_future(coro)
    done, _ = await asyncio.wait({task}, timeout=seconds)
    if not done:
        task.cancel()
        pytest.fail(f"the try was still running after {seconds:g} s: the answer time limit did not bound it")
    return task.result()


@pytest.fixture(autouse=True)
def _no_left_behind():
    """Each test starts and ends with no left-behind try (the set is module-global)."""
    left = getattr(backends, "_LEFT_BEHIND", set())
    left.clear()
    yield
    left.clear()


@pytest.fixture
def short_watchdog(monkeypatch):
    monkeypatch.setattr(backends, "WATCHDOG_GRACE_S", 1.0, raising=False)
    monkeypatch.setattr(backends, "WATCHDOG_CANCEL_WAIT_S", 1.0, raising=False)


def _shell_ctx(tmp_path):
    return _ctx(tmp_path, shell="with-tools")  # the okg-cli and bash arms' harness shell try


def _mark(step: str) -> None:
    """Name the try's step (backends._step; absent on main, where the stubs then just hang as the try did)."""
    getattr(backends, "_step", lambda _s: None)(step)


def test_a_shell_try_whose_tool_start_up_never_replies_ends_as_answer_timeout(tmp_path, stuck_mcp, short_watchdog):
    """The incident's path: the shell try's tool start-up (prepare: MCP initialize) gets no reply. Old code: still
    running past the bound (it waited forever). New: answer_timeout within answer_timeout + grace, in step
    tools_setup, with the watchdog field, and a WATCHDOG line."""
    ep = answer.Endpoint("rucio", stuck_mcp["url"], "t", instructions=False)
    t0 = time.monotonic()
    ans = asyncio.run(_within(backends.answer(_shell_ctx(tmp_path), None, [ep], Q, max_calls=50, base_prompt="p",
                                              tool_timeout=1.0, answer_timeout=1.0, setup_retries=0)))
    took = time.monotonic() - t0
    assert stuck_mcp["server"].requests, "the try never reached the stuck server"
    assert (ans["stopped"], ans["failure"], ans["answer"]) == ("failed", "answer_timeout", "")
    assert ans["watchdog"] == {"fired": True, "step": "tools_setup", "bound_s": 2.0, "cancel_ended": True}
    assert "TryWatchdog" in ans["error"] and "tools_setup" in ans["error"]
    assert ans["limits"]["answer_timeout_s"] == 1.0 and ans["calls"] == [] and ans["llm_turns"] == []
    assert 2.0 <= took < 2.0 + 1.0 + 3.0  # the bound, the cancel wait, and slack for a loaded host


def test_each_mcp_start_up_request_has_a_reply_limit(stuck_mcp, monkeypatch):
    """prepare (every agent backend and the shell try): an MCP request with no reply fails after
    SETUP_REQUEST_TIMEOUT_S, is retried, and ends as a SetupError. Old code: still waiting."""
    monkeypatch.setattr(backends, "SETUP_REQUEST_TIMEOUT_S", 0.5, raising=False)
    st = {"setup_tries": 0, "instr_by_ep": {}, "server_tools": {}, "model_input": {}}
    ep = answer.Endpoint("dbs", stuck_mcp["url"], "t", instructions=False)

    async def go():
        with pytest.raises(answer.SetupError, match="tools not connected"):
            await backends.prepare([ep], "p", st, 1)

    asyncio.run(_within(go()))
    assert st["setup_tries"] == 2  # the first try and one retry, each ended by the reply limit
    assert backends.SETUP_REQUEST_TIMEOUT_S == 0.5


def test_a_try_stuck_in_a_step_outside_the_loop_is_cancelled_by_the_watchdog(tmp_path, monkeypatch, short_watchdog):
    """A step outside the loop's timer (here: the sandbox set-up) that never ends. Old code: still running. New:
    cancelled at the bound, ends, and the record says which step."""
    async def stuck(ctx, client, endpoints, q, **kw):
        _mark("sandbox_setup")
        await asyncio.Event().wait()

    monkeypatch.setattr(backends, "_harness_shell_try", stuck)
    ans = asyncio.run(_within(backends.answer(_shell_ctx(tmp_path), None, [], Q, max_calls=50, base_prompt="p",
                                              tool_timeout=1.0, answer_timeout=0.5, setup_retries=0)))
    assert ans["failure"] == "answer_timeout"
    assert ans["watchdog"] == {"fired": True, "step": "sandbox_setup", "bound_s": 1.5, "cancel_ended": True}


def test_a_try_that_ignores_the_cancel_is_left_behind_and_recorded(tmp_path, monkeypatch, short_watchdog):
    """A try that swallows the cancel: the watchdog waits WATCHDOG_CANCEL_WAIT_S, leaves it behind and records
    cancel_ended false; the run goes on."""
    stop = threading.Event()

    async def stubborn(ctx, client, endpoints, q, **kw):
        _mark("teardown")
        while not stop.is_set():
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                pass  # noqa: S110 - the point of the test

    monkeypatch.setattr(backends, "_harness_shell_try", stubborn)

    async def go():
        t0 = time.monotonic()
        try:
            ans = await _within(backends.answer(_shell_ctx(tmp_path), None, [], Q, max_calls=50, base_prompt="p",
                                                tool_timeout=1.0, answer_timeout=0.5, setup_retries=0))
            took = time.monotonic() - t0
            assert len(backends._LEFT_BEHIND) == 1
        finally:
            stop.set()  # let the stubborn try end (on the old code too, so the test itself ends)
        await asyncio.sleep(0.3)
        assert not backends._LEFT_BEHIND  # it ended later and was released
        return ans, took

    ans, took = asyncio.run(go())
    assert ans["watchdog"] == {"fired": True, "step": "teardown", "bound_s": 1.5, "cancel_ended": False}
    assert "left behind" in ans["error"] and 2.5 <= took < 6.0


def test_a_run_stop_raised_by_the_cancelled_try_still_stops_the_run(tmp_path, monkeypatch, short_watchdog):
    async def stops(ctx, client, endpoints, q, **kw):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise llm.BudgetExceeded("the cap was reached while it closed") from None

    monkeypatch.setattr(backends, "_harness_shell_try", stops)
    with pytest.raises(llm.BudgetExceeded):
        asyncio.run(_within(backends.answer(_shell_ctx(tmp_path), None, [], Q, max_calls=50, base_prompt="p",
                                            tool_timeout=1.0, answer_timeout=0.5, setup_retries=0)))


def test_a_model_call_that_never_answers_was_and_is_bounded_by_the_loop(tmp_path, short_watchdog):
    """Control: a model call with no reply inside answer_multi ends at answer_timeout by the loop's own timer (as on
    main); the watchdog does not fire and the record has no watchdog field."""
    class Silent:
        async def chat(self, messages, **kw):
            await asyncio.Event().wait()

    ctx = _ctx(tmp_path, shell="off")
    ans = asyncio.run(_within(backends.answer(ctx, Silent(), [], Q, max_calls=50, base_prompt="p", tool_timeout=1.0,
                                              answer_timeout=0.5, setup_retries=0)))
    assert (ans["failure"], "watchdog" in ans) == ("answer_timeout", False)


def test_a_shell_try_whose_model_call_never_answers_ends_at_the_loop_timer(short_tmp, short_watchdog):
    """Control on the incident's path: the shell try (no MCP endpoint, its sandbox session set up) whose first model
    call never answers ends at answer_timeout by answer_multi's own timer, on main too; no watchdog field."""
    class Silent:
        async def chat(self, messages, **kw):
            await asyncio.Event().wait()

    t0 = time.monotonic()
    ans = asyncio.run(_within(backends.answer(_shell_ctx(short_tmp), Silent(), [], Q, max_calls=50, base_prompt="p",
                                              tool_timeout=1.0, answer_timeout=0.5, setup_retries=0)))
    assert (ans["stopped"], ans["failure"], "watchdog" in ans) == ("failed", "answer_timeout", False)
    assert ans["limits"]["answer_timeout_s"] == 0.5 and time.monotonic() - t0 < 10.0


def test_a_tool_proxy_whose_initialize_never_replies_fails_as_a_start_up_error(stuck_mcp, monkeypatch):
    """The shell try's second start-up step (start_proxies: each ToolProxy opens its own MCP session) also has the
    reply limit. Old code: still waiting."""
    monkeypatch.setattr(backends, "SETUP_REQUEST_TIMEOUT_S", 0.5, raising=False)
    ep = answer.Endpoint("events", stuck_mcp["url"], "t", instructions=False)
    st = {"server_tools": {"events": {}}, "model_input": {"system": None, "tools": None}, "info": {}}

    async def go():
        async with contextlib.AsyncExitStack() as stack:
            with pytest.raises(answer.SetupError, match="no reply to initialize within 0.5 s"):
                await backends.start_proxies(stack, [ep], {}, st, 1.0)

    asyncio.run(_within(go()))
    assert stuck_mcp["server"].requests


def test_with_the_real_ordering_a_stuck_start_up_ends_by_the_reply_limit(tmp_path, stuck_mcp, monkeypatch):
    """With the reply limit shorter than the answer time limit (120 s x 3 tries < 900 s, the production setting), a
    shell try whose tool start-up never replies ends by the reply limit: prepare raises SetupError after its retries,
    and the shell try raises it (the run stops; a resume answers the try again)."""
    monkeypatch.setattr(backends, "SETUP_REQUEST_TIMEOUT_S", 0.3, raising=False)
    ep = answer.Endpoint("rucio", stuck_mcp["url"], "t", instructions=False)
    t0 = time.monotonic()

    async def go():
        with pytest.raises(answer.SetupError, match="tools not connected"):
            await backends.answer(_shell_ctx(tmp_path), None, [ep], Q, max_calls=50, base_prompt="p",
                                  tool_timeout=1.0, answer_timeout=30.0, setup_retries=1)

    asyncio.run(_within(go()))
    assert time.monotonic() - t0 < 5.0 and len(stuck_mcp["server"].requests) >= 2


def test_a_try_that_ends_in_time_is_unchanged(tmp_path):
    class Answers:
        async def chat(self, messages, **kw):
            return {"role": "assistant", "content": "42", "finish_reason": "stop"}, {}

    ans = asyncio.run(backends.answer(_ctx(tmp_path, shell="off"), Answers(), [], Q, max_calls=50, base_prompt="p",
                                      tool_timeout=1.0, answer_timeout=30.0, setup_retries=0))
    assert (ans["stopped"], ans["answer"], "watchdog" in ans) == ("answered", "42", False)
    assert not getattr(backends, "_LEFT_BEHIND", set())  # nothing left behind (the name is new: absent on main)


def test_rows_the_summary_and_the_scan_report_the_watchdog():
    q = {"id": "q1", "category": "c", "atoms": []}
    fired = backends._watchdog_answer(Q, step="tools_setup", bound_s=960.0, cancel_ended=True, max_calls=50,
                                      tool_timeout=120.0, answer_timeout=900.0, setup_retries=2, wall_ms=960000)
    row = {**run._summarize_question(q, {"answer": fired, "attempt": 3, "score": None}), "correct": None}
    plain = {**run._summarize_question(q, {"answer": {"calls": [], "llm_turns": [], "stopped": "answered",
                                                      "failure": None, "wall_ms": 5}, "attempt": 1, "score": None}),
             "correct": None}
    assert (row["failure"], row["watchdog_step"], "watchdog_step" in plain) == ("answer_timeout", "tools_setup", False)
    assert run._aggregate([row, plain])["watchdog_fired"] == 1
    assert "watchdog_fired" not in run._aggregate([plain])
    assert scan_private.check_result(row) == [] and scan_private.check_result({"aggregate": {"watchdog_fired": 1}}) == []


def test_the_defaults():
    assert (backends.WATCHDOG_GRACE_S, backends.WATCHDOG_CANCEL_WAIT_S, backends.SETUP_REQUEST_TIMEOUT_S) == (
        60.0, 30.0, 120.0)
    assert answer.DEFAULT_ANSWER_TIMEOUT_S == 900.0


def test_the_shell_loop_gets_what_is_left_of_the_answer_time_limit(short_tmp, monkeypatch, short_watchdog):
    """A slow start-up (here 0.6 s of a 1.0 s limit) counts against the answer time limit: the loop's own timer ends
    the try at about 1.0 s, as answer_timeout with its own record, before the watchdog's bound (2.0 s); the record
    still names the configured limit. Old code: the loop got the full 1.0 s after the start-up (about 1.6 s)."""
    real_prepare = backends.prepare

    async def slow_prepare(endpoints, base_prompt, st, setup_retries):
        await asyncio.sleep(0.6)
        return await real_prepare(endpoints, base_prompt, st, setup_retries)

    class Silent:
        async def chat(self, messages, **kw):
            await asyncio.Event().wait()

    monkeypatch.setattr(backends, "prepare", slow_prepare)
    t0 = time.monotonic()
    ans = asyncio.run(_within(backends.answer(_shell_ctx(short_tmp), Silent(), [], Q, max_calls=50, base_prompt="p",
                                              tool_timeout=1.0, answer_timeout=1.0, setup_retries=0)))
    took = time.monotonic() - t0
    assert (ans["failure"], "watchdog" in ans, ans["limits"]["answer_timeout_s"]) == ("answer_timeout", False, 1.0)
    assert took < 1.45, took


def test_a_try_that_ends_with_its_own_record_after_the_cancel_keeps_its_calls(tmp_path, monkeypatch, short_watchdog):
    """A try that turns the watchdog's cancel into its own record (as a clean-up that swallows the cancel would):
    its calls are kept, the label is the bound's (answer_timeout) and the watchdog field says how it ended."""
    async def own_record(ctx, client, endpoints, q, **kw):
        _mark("teardown")
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return {"qid": q["id"], "answer": "late", "stopped": "answered", "failure": None, "error": None,
                    "forced_final": False, "forced_final_reason": None, "reached_call_limit": False, "wall_ms": 1,
                    "calls": [{"tool": "bash"}], "llm_turns": [{"n": 1}], "tools_offered": ["bash"],
                    "limits": {"answer_timeout_s": 0.5}, "setup_tries": 1, "backend": {"name": "harness"}}

    monkeypatch.setattr(backends, "_harness_shell_try", own_record)
    ans = asyncio.run(_within(backends.answer(_shell_ctx(tmp_path), None, [], Q, max_calls=50, base_prompt="p",
                                              tool_timeout=1.0, answer_timeout=0.5, setup_retries=0)))
    assert (ans["stopped"], ans["failure"], ans["answer"]) == ("failed", "answer_timeout", "")
    assert ans["calls"] == [{"tool": "bash"}] and ans["llm_turns"] == [{"n": 1}] and ans["backend"]["name"] == "harness"
    assert ans["watchdog"] == {"fired": True, "step": "teardown", "bound_s": 1.5, "cancel_ended": True}
    assert "ended on its own (answered)" in ans["error"]


def test_a_try_that_raises_after_the_cancel_names_the_error(tmp_path, monkeypatch, short_watchdog):
    async def raises(ctx, client, endpoints, q, **kw):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise RuntimeError("processes of try q1 outlived its sandbox") from None

    monkeypatch.setattr(backends, "_harness_shell_try", raises)
    ans = asyncio.run(_within(backends.answer(_shell_ctx(tmp_path), None, [], Q, max_calls=50, base_prompt="p",
                                              tool_timeout=1.0, answer_timeout=0.5, setup_retries=0)))
    assert ans["failure"] == "answer_timeout" and "RuntimeError: processes of try q1 outlived" in ans["error"]


def test_a_cancel_of_the_run_waits_for_the_try_clean_up(tmp_path, monkeypatch, short_watchdog):
    """SIGTERM cancels `answer`: the try's own clean-up has run when `answer` ends, before the run closes its
    servers and clients."""
    cleaned = []

    async def slow_cleanup(ctx, client, endpoints, q, **kw):
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.3)
            cleaned.append(True)

    monkeypatch.setattr(backends, "_harness_shell_try", slow_cleanup)

    async def go():
        t = asyncio.ensure_future(backends.answer(_shell_ctx(tmp_path), None, [], Q, max_calls=50, base_prompt="p",
                                                  tool_timeout=1.0, answer_timeout=30.0, setup_retries=0))
        await asyncio.sleep(0.2)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        return list(cleaned)

    assert asyncio.run(_within(go())) == [True]


def test_left_behind_tries_are_released_at_the_end_of_the_run(tmp_path, monkeypatch, short_watchdog):
    """release_left_behind (run.py calls it before asyncio.run's shutdown, which would wait forever): a left-behind
    try that ends on the second cancel is gone; one that ignores it too is returned so run.py exits without it."""
    stop = threading.Event()

    async def stubborn(ctx, client, endpoints, q, **kw):
        while not stop.is_set():
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                pass  # noqa: S110 - the point of the test

    monkeypatch.setattr(backends, "_harness_shell_try", stubborn)

    async def go():
        try:
            ans = await _within(backends.answer(_shell_ctx(tmp_path), None, [], Q, max_calls=50, base_prompt="p",
                                                tool_timeout=1.0, answer_timeout=0.5, setup_retries=0))
            assert ans["watchdog"]["cancel_ended"] is False
            still = await backends.release_left_behind()
            assert len(still) == 1
        finally:
            stop.set()
        await asyncio.sleep(0.3)
        return await backends.release_left_behind()

    assert asyncio.run(go()) == []
    assert run.LEFT_BEHIND_EXIT == 3
