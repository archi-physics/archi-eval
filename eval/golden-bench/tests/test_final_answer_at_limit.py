"""The forced final answer at the call limit: when the model asks for tool calls past `max_calls`, our agent loop runs
none of them and makes ONE more model call with no tool use; its answer is the try's, marked `forced_final`. A
failed, empty or cut-off final call keeps its failure label. The rule is a recorded STANDARD setting that the resume check
holds and a deviation may turn off. Loopback fixture MCP server, fake model or mock transport; no model call."""
from __future__ import annotations

import asyncio
import json
import socket
import types
from pathlib import Path

import httpx
import pytest

import answer
import backends
import eval_config as ec
import fixtures
import llm
import run
import scan_private
import score
import serve
from test_eval_config import ARMS, BASE, env, write  # noqa: F401 - env is a fixture
from test_score import world  # noqa: F401 - a fixture
from test_tool_reply_cap import _args

TOOLS = [{"name": "search", "description": "find", "inputSchema": {"type": "object", "properties": {}}}]
Q = {"id": "q1", "question": "How many?"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    """A loopback MCP server whose `search` answers "found 42" for case q1."""
    d = tmp_path_factory.mktemp("final")
    (d / "tools.json").write_text(json.dumps(TOOLS))
    (d / "fx.json").write_text(json.dumps({"q1": [{"tool": "search", "match": {}, "returns": "found 42"}]}))
    port = _free_port()
    proc, token = fixtures.start(tools=d / "tools.json", fixtures=d / "fx.json", port=port, log=d / "serve.log",
                                 call_log=d / "calls.jsonl")
    try:
        yield {"url": f"http://127.0.0.1:{port}/mcp", "token": token, "calls": d / "calls.jsonl"}
    finally:
        serve.stop(proc)


def _eps(s):
    return [answer.Endpoint("fixtures", s["url"], s["token"], headers={fixtures.CASE_HEADER: "q1"},
                            instructions=False)]


def _calls_msg(n=1):
    return {"role": "assistant", "content": None, "finish_reason": "tool_calls", "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": "search", "arguments": "{}"}} for i in range(n)]}


class _Fake:
    """Asks for a `search` call on every turn with tool_choice "auto"; on a turn with tool_choice "none" returns
    `final` (a message, or an exception to raise). Keeps every request."""

    def __init__(self, final=None, cost=0.25):
        self.final = final if final is not None else {"role": "assistant", "content": "42, from the search",
                                                      "finish_reason": "stop"}
        self.cost = cost
        self.requests: list[dict] = []

    async def chat(self, messages, *, purpose, qid, tools=None, tool_choice=None, max_tokens=None, **_):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools, "tool_choice": tool_choice})
        usage = {"cost": self.cost, "prompt_tokens": 100 * len(self.requests), "completion_tokens": 7}
        if tool_choice == "none":
            if isinstance(self.final, BaseException):
                raise self.final
            return dict(self.final), usage
        return _calls_msg(), usage


def _try(fake, s, **kw):
    return asyncio.run(answer.answer_multi(fake, _eps(s), Q, max_calls=3, **kw))


# --- the agent loop ------------------------------------------------------------------------------------------------

def test_at_the_limit_one_tool_free_call_answers_the_try(srv):
    fake = _Fake()
    out = _try(fake, srv)
    assert (out["stopped"], out["failure"], out["error"]) == ("answered", None, None)
    assert out["answer"] == "42, from the search"
    assert (out["forced_final"], out["forced_final_reason"]) == (True, "call_limit")
    # three calls ran; the fourth was asked for and not run; exactly one tool-free call followed
    assert len(out["calls"]) == 3 and len(fake.requests) == 5
    assert [r["tool_choice"] for r in fake.requests] == ["auto"] * 4 + ["none"]
    last = fake.requests[-1]["messages"]
    assert last[-1] == {"role": "user", "content": answer.FINAL_NOTE}
    assert last[-2] == {"role": "tool", "tool_call_id": "c0", "content": "not run: the tool-call limit of 3 calls "
                                                                         "is reached"}
    assert sum(m["role"] == "tool" and "found 42" in m["content"] for m in last) == 3  # the results so far
    assert fake.requests[-1]["tools"]  # still defined (a provider may refuse tool history without them)
    # the final call is recorded and costed like any other turn
    assert len(out["llm_turns"]) == 5 and out["llm_turns"][-1]["forced_final"] is True
    assert out["llm_turns"][-1]["cost"] == 0.25 and out["llm_turns"][-1]["prompt_tokens"] == 500
    assert out["limits"]["final_answer_at_limit"] is True
    logged = srv["calls"].read_text().splitlines()
    assert len(logged) >= 3  # the server saw the three calls (the fourth never reached it)


def test_a_parallel_batch_past_the_limit_is_not_run_at_all(srv):
    class _Batch(_Fake):
        async def chat(self, messages, **k):
            msg, usage = await super().chat(messages, **k)
            if k.get("tool_choice") == "auto" and len(self.requests) == 2:
                msg = _calls_msg(3)  # 1 + 3 > 3: none of the three runs
            return msg, usage

    fake = _Batch()
    out = _try(fake, srv)
    assert out["forced_final"] is True and len(out["calls"]) == 1
    last = fake.requests[-1]["messages"]
    assert [m["tool_call_id"] for m in last if m["role"] == "tool" and m["content"].startswith("not run")] == [
        "c0", "c1", "c2"]


def test_off_keeps_the_old_rule(srv):
    fake = _Fake()
    out = _try(fake, srv, final_answer_at_limit=False)
    assert (out["stopped"], out["failure"], out["answer"]) == ("failed", "step_limit", "")
    assert (out["forced_final"], out["forced_final_reason"]) == (False, None)
    assert len(fake.requests) == 4 and "none" not in [r["tool_choice"] for r in fake.requests]
    assert out["limits"]["final_answer_at_limit"] is False


@pytest.mark.parametrize("final, failure, says", [
    (llm.APIError("http 502 upstream"), "step_limit", "forced final call failed: APIError"),
    (_calls_msg(), "step_limit", "asked for 1 tool calls again"),
    ({"role": "assistant", "content": "", "finish_reason": "stop"}, "empty_answer", "forced final answer"),
    ({"role": "assistant", "content": "half", "finish_reason": "length"}, "output_limit", "forced final answer"),
    ({"role": "assistant", "content": "x", "finish_reason": "model_context_window_exceeded"}, "step_limit",
     "context window"),
])
def test_a_failed_final_call_keeps_the_old_label(srv, final, failure, says):
    out = _try(_Fake(final=final), srv)
    assert (out["stopped"], out["failure"], out["answer"]) == ("failed", failure, "")
    assert (out["forced_final"], out["forced_final_reason"]) == (False, None)
    assert says in out["error"]


@pytest.mark.parametrize("stop", [llm.BudgetExceeded("cap"), llm.ProviderStop("quota")])
def test_a_spend_stop_in_the_final_call_still_stops_the_run(srv, stop):
    with pytest.raises(type(stop)):
        _try(_Fake(final=stop), srv)


def test_the_final_call_is_charged_to_the_ledger_and_refused_past_the_cap(srv, tmp_path):
    """Through the real OpenRouter client (mock transport): every call, the forced one too, is a ledger row, and the
    final call is refused (the run stops) when the ledger is at the cap."""
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        msg = ({"role": "assistant", "content": "done at the limit"} if body.get("tool_choice") == "none"
               else _calls_msg())
        msg.pop("finish_reason", None)
        return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "stop"}],
                                         "usage": {"cost": 0.01, "prompt_tokens": 10, "completion_tokens": 2}})

    (tmp_path / "key").write_text("k")

    def client(cap):
        c = llm.Client(str(tmp_path / "key"), llm.Ledger(tmp_path / f"l{cap}.jsonl", cap, 0.0, "r"), model="m")
        c._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return c

    out = asyncio.run(answer.answer_multi(client(1.0), _eps(srv), Q, max_calls=2))
    assert out["forced_final"] is True and out["answer"] == "done at the limit"
    assert bodies[-1]["tool_choice"] == "none"
    rows = (tmp_path / "l1.0.jsonl").read_text().splitlines()
    assert len(rows) == len(out["llm_turns"]) == 4  # 3 tool turns + the forced call
    bodies.clear()
    with pytest.raises(llm.BudgetExceeded):  # the cap is reached after the 3rd call: the 4th (forced) is refused
        asyncio.run(answer.answer_multi(client(0.025), _eps(srv), Q, max_calls=2))
    assert len(bodies) == 3


def test_the_default_and_the_labels():
    assert answer.DEFAULT_FINAL_ANSWER_AT_LIMIT is True
    assert answer.failure_label(answer.ForcedFinalFailed("x")) == "step_limit"


def test_the_harness_backend_passes_the_rule_on(monkeypatch):
    seen = {}

    async def fake_multi(*a, **k):
        seen.update(k)
        return {}

    monkeypatch.setattr(answer, "answer_multi", fake_multi)
    ctx = types.SimpleNamespace(backend=types.SimpleNamespace(run=None), shell="off", final_answer_at_limit=False)
    asyncio.run(backends.answer(ctx, None, [], Q, max_calls=3, base_prompt="p", tool_timeout=1.0, answer_timeout=5.0,
                                setup_retries=0))
    assert seen["final_answer_at_limit"] is False


# --- run.py: the flag, the recorded limits, the resume check, the summary ---------------------------------------------

def test_run_flag_default_and_off(tmp_path):
    assert _args(tmp_path).final_answer_at_limit == "on"
    assert run.features(_args(tmp_path))["limits"]["forced_answer_at_limit"] is True
    assert run.features(_args(tmp_path, "--final-answer-at-limit", "off"))["limits"]["forced_answer_at_limit"] is False
    with pytest.raises(SystemExit):
        _args(tmp_path, "--final-answer-at-limit", "maybe")
    for name, want in (("pi", None), ("archi", None)):
        a = _args(tmp_path)
        a.backend = name
        assert run.features(a)["limits"]["forced_answer_at_limit"] is want


def test_a_run_does_not_resume_over_records_of_the_other_rule(tmp_path):
    setup = run.setup_identity(_args(tmp_path), "base")
    assert setup["final_answer_at_limit"] is True
    done = {("q1", 1): {"setup": dict(setup)}}
    run.check_resume_setup(done, setup)  # same rule: resumes
    off = run.setup_identity(_args(tmp_path, "--final-answer-at-limit", "off"), "base")
    with pytest.raises(SystemExit, match="resume refused.*final_answer_at_limit"):
        run.check_resume_setup(done, off)
    old = {("q1", 1): {"setup": {k: v for k, v in setup.items() if k != "final_answer_at_limit"}}}
    with pytest.raises(SystemExit, match="resume refused"):  # answered before the rule (no forced answer)
        run.check_resume_setup(old, setup)
    a = _args(tmp_path)
    a.backend = "pi"
    assert "final_answer_at_limit" not in run.setup_identity(a, "base")  # unchanged: its resume is not affected


def _row(forced):
    ans = {"calls": [], "llm_turns": [], "stopped": "answered", "failure": None, "wall_ms": 5,
           "forced_final": forced, "forced_final_reason": "call_limit" if forced else None}
    return run._summarize_question({"id": "q1", "category": "c", "atoms": []},
                                   {"answer": ans, "attempt": 1, "score": None})


def test_the_attempt_row_and_the_summary_count_rescued_tries():
    rows = [_row(True), _row(False), _row(True)]
    assert [(r["forced_final"], r["forced_final_reason"]) for r in rows] == [
        (True, "call_limit"), (False, None), (True, "call_limit")]
    rows = [{**r, "correct": None} for r in rows]
    agg = run._aggregate(rows)
    assert agg["forced_final_answers"] == 2
    for r in rows:
        assert scan_private.check_result(r) == []
    assert scan_private.check_result({"aggregate": {"forced_final_answers": 2},
                                      "features": {"limits": {"forced_answer_at_limit": True}},
                                      "backend": {"forced_final_supported": False},
                                      "eval_config": {"settings": {"limits": {"final_answer_at_limit": True}}}}) == []


# --- eval.toml / the standard ---------------------------------------------------------------------------------------

def test_the_standard_turns_it_on_and_run_argv_emits_it(env):  # noqa: F811 - the fixture
    assert ec.STANDARD["limits"]["final_answer_at_limit"] is True and ec.STANDARD_VERSION == "2026-10-09.3"
    cfg = ec.load(write(env, BASE + ARMS))
    argv = ec.run_argv(cfg, "none", False, False)
    assert argv[argv.index("--final-answer-at-limit") + 1] == "on"
    with pytest.raises(SystemExit, match="set by the config"):
        ec.expand(["--config", write(env, BASE + ARMS), "--arm", "none", "--final-answer-at-limit", "off"], "run",
                  arm_info=run._arm_info)


def test_a_deviation_turns_it_off(env):  # noqa: F811 - the fixture
    text = BASE + ARMS + '\n[standard.limits]\nfinal_answer_at_limit = false\n' \
        '\n[[deviations]]\nid = "Q2"\nsetting = "limits.final_answer_at_limit"\nreason = "compare with runs before the rule"\n'
    cfg = ec.load(write(env, text))
    assert cfg.settings["limits"]["final_answer_at_limit"] is False and cfg.settings["limits"]["max_calls"] == 50
    argv = ec.run_argv(cfg, "none", False, False)
    assert argv[argv.index("--final-answer-at-limit") + 1] == "off"
    with pytest.raises(SystemExit, match="deviation"):  # no deviation entry: refused
        ec.load(write(env, BASE + ARMS + '\n[standard.limits]\nfinal_answer_at_limit = false\n'))
    with pytest.raises(SystemExit):  # not a bool
        ec.load(write(env, text.replace("final_answer_at_limit = false", "final_answer_at_limit = 0")))


@pytest.mark.parametrize("backend, flag", [("harness", True), ("pi", False), ("archi", False)])
def test_only_a_backend_that_can_be_asked_gets_the_flag(env, backend, flag):  # noqa: F811 - the fixture
    import dataclasses
    cfg = ec.load(write(env, BASE + ARMS))
    agent = dataclasses.replace(cfg, settings={**cfg.settings, "backend": backend})
    assert ("--final-answer-at-limit" in ec.run_argv(agent, "none", False, False)) is flag
    assert agent.record()["settings"]["limits"]["final_answer_at_limit"] == (True if flag else None)
    assert agent.settings["limits"]["final_answer_at_limit"] is True  # the config itself is not changed


def test_the_config_and_the_registry_agree():
    assert ec.FORCED_FINAL_BACKENDS == {n for n in backends.names() if backends.resolve(n).forced_final}


# --- reached_call_limit on every try that reaches the limit; score.py reports forced answers apart -----------------

def test_reached_call_limit_is_set_whatever_the_label(srv):
    answered = _try(_Fake(), srv)
    failed = _try(_Fake(final=llm.APIError("x")), srv)
    empty = _try(_Fake(final={"role": "assistant", "content": "", "finish_reason": "stop"}), srv)
    off = _try(_Fake(), srv, final_answer_at_limit=False)
    for out, label in ((answered, None), (failed, "step_limit"), (empty, "empty_answer"), (off, "step_limit")):
        assert (out["failure"], out["reached_call_limit"]) == (label, True)

    class _Done(_Fake):
        async def chat(self, messages, **k):
            msg, usage = await super().chat(messages, **k)
            return ({"role": "assistant", "content": "early", "finish_reason": "stop"}, usage) \
                if len(self.requests) == 2 else (msg, usage)

    assert _try(_Done(), srv)["reached_call_limit"] is False  # answered before the limit


def test_a_timeout_during_the_forced_call_is_answer_timeout_and_reached_the_limit(srv):
    class _Slow(_Fake):
        async def chat(self, messages, **k):
            if k.get("tool_choice") == "none":
                await asyncio.sleep(30)
            return await super().chat(messages, **k)

    out = _try(_Slow(), srv, answer_timeout=3.0)
    assert (out["stopped"], out["failure"], out["forced_final"], out["reached_call_limit"]) == (
        "failed", "answer_timeout", False, True)


def test_run_rows_and_summary_count_tries_that_reached_the_limit():
    rows = []
    for forced, reached, failure in ((True, True, None), (False, True, "step_limit"), (False, False, None)):
        ans = {"calls": [], "llm_turns": [], "stopped": "failed" if failure else "answered", "failure": failure,
               "wall_ms": 5, "forced_final": forced, "reached_call_limit": reached}
        rows.append({**run._summarize_question({"id": "q1", "category": "c", "atoms": []},
                                               {"answer": ans, "attempt": 1, "score": None}), "correct": None})
    assert [r["reached_call_limit"] for r in rows] == [True, True, False]
    agg = run._aggregate(rows)
    assert (agg["reached_call_limit"], agg["forced_final_answers"], agg["stopped_at_call_limit"]) == (2, 1, 1)
    assert all(scan_private.check_result(r) == [] for r in rows)


def test_score_reports_forced_answers_apart_and_the_arm_without_them(world):
    """score.py: each attempt row carries forced_final and reached_call_limit; each arm counts them and gives its
    facts score with every forced answer scored as the step_limit it would have been (comparable with agents that
    are never rescued)."""
    from test_score import _arm, _factory, _paid, _rows
    path = Path(world["gb"]) / "records.jsonl"
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    recs[1]["answer"].update(forced_final=True, forced_final_reason="call_limit", reached_call_limit=True)
    recs[2]["answer"].update(reached_call_limit=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert score.main(_paid(world, scores="facts"), client_factory=_factory()) == 0
    rows = {(r["arm"], r["item_id"], r["attempt"]): r for r in _rows(world)}
    assert (rows[("gb", "q1", 2)]["forced_final"], rows[("gb", "q1", 2)]["reached_call_limit"]) == (True, True)
    assert (rows[("gb", "q1", 1)]["forced_final"], rows[("gb", "q1", 1)]["reached_call_limit"]) == (False, None)
    assert rows[("ar", "q1", 1)]["reached_call_limit"] is None  # Archi records no such field
    s = json.loads(world["out"].read_text())
    gb, ar = _arm(s, "gb"), _arm(s, "ar")
    assert (gb["forced_final_answers"], gb["reached_call_limit"]) == (1, 2)
    assert (ar["forced_final_answers"], ar["reached_call_limit"]) == (0, None)
    f = gb["facts"]
    # with: q1 (0.5 + 1) / 2, q2 0 -> 0.375; without: q1#2 scored 0 -> q1 0.25, q2 0 -> 0.125
    assert (f["headline"]["correctness"], f["without_forced_final"]["headline"]["correctness"]) == (0.375, 0.125)
    assert (f["required_recall_mean"], f["without_forced_final"]["required_recall_mean"]) == (0.5, 0.1667)
    assert f["forced_final_answers"] == 1
    assert scan_private.check_result(s) == []
