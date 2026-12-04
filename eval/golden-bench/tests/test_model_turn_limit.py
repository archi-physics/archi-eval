"""The model-call limit: with `max_model_turns` N (at least 2) a try makes at most N model calls, whatever its tool
calls. The tool calls of model calls 1 to N - 1 run; call N is the same forced final call as at the tool-call limit
(reason "model_turn_limit"). Tool calls are then limited only by a runaway safety cap (200 by default); a batch that
would pass it is not run, the final answer is forced the same way, and the try records `tool_call_safety_cap_hit`.
With N = 0 (the default) the tool-call limit applies. Loopback fixture MCP server and a fake model; no model call."""
from __future__ import annotations

import asyncio
import json
import types
from pathlib import Path

import pytest

import answer
import attempts
import backends
import eval_config as ec
import run
import scan_private
import score
from test_eval_config import ARMS, BASE, env, write  # noqa: F401 - env is a fixture
from test_final_answer_at_limit import Q, _calls_msg, _eps, _Fake, srv  # noqa: F401 - srv is a fixture
from test_sandbox import QUESTION, SYSTEM, _ctx, bwrap_ready, linux_bwrap, mcp_server, short_tmp  # noqa: F401
from test_score import world  # noqa: F401 - a fixture
from test_tool_reply_cap import _args


class _Many(_Fake):
    """_Fake asking for `per_turn` search calls on every call with tools allowed; answers with no tools at model call
    `answer_at` (0: never)."""

    def __init__(self, per_turn=1, answer_at=0, **k):
        super().__init__(**k)
        self.per_turn, self.answer_at = per_turn, answer_at

    async def chat(self, messages, **k):
        msg, usage = await super().chat(messages, **k)
        if k.get("tool_choice") == "auto":
            if self.answer_at and len(self.requests) == self.answer_at:
                return {"role": "assistant", "content": "answered early", "finish_reason": "stop"}, usage
            msg = _calls_msg(self.per_turn)
        return msg, usage


def _turns(fake, s, **kw):
    kw.setdefault("max_model_turns", 30)
    return asyncio.run(answer.answer_multi(fake, _eps(s), Q, **kw))


# --- the agent loop ------------------------------------------------------------------------------------------------

def test_the_forced_final_is_model_call_30_and_tool_calls_past_50_run(srv):
    fake = _Many(per_turn=2)
    out = _turns(fake, srv, max_calls=50)  # max_calls limits nothing under the model-call limit
    assert (out["stopped"], out["failure"], out["answer"]) == ("answered", None, "42, from the search")
    assert (out["forced_final"], out["forced_final_reason"]) == (True, "model_turn_limit")
    # at most 30 model calls: calls 1-29 ran their 2 tool calls each (58 > 50); call 30 is the tool-free forced call
    assert len(fake.requests) == 30 and out["model_turns"] == len(out["llm_turns"]) == 30
    assert [r["tool_choice"] for r in fake.requests] == ["auto"] * 29 + ["none"]
    assert len(out["calls"]) == 58 and out["llm_turns"][-1]["forced_final"] is True
    assert (out["reached_model_turn_limit"], out["tool_call_safety_cap_hit"], out["reached_call_limit"]) == (
        True, False, True)
    last = fake.requests[-1]["messages"]
    assert last[-1] == {"role": "user", "content": answer.TURN_FINAL_NOTE}
    assert not [m for m in last if m["role"] == "tool" and m["content"].startswith("not run")]  # every call ran
    assert sum(m["role"] == "tool" and "found 42" in m["content"] for m in last) == 58
    assert out["limits"]["max_calls"] is None
    assert (out["limits"]["max_model_turns"], out["limits"]["tool_call_safety_cap"]) == (30, 200)


def test_the_safety_cap_forces_the_answer_and_is_recorded(srv):
    fake = _Many(per_turn=10)
    out = _turns(fake, srv)
    # calls 1-20 ran 200 tool calls; call 21 asked for 10 more (210 > 200): none runs, call 22 is the forced one
    assert len(out["calls"]) == 200 and len(fake.requests) == 22 and out["model_turns"] == 22
    assert (out["forced_final"], out["forced_final_reason"]) == (True, "tool_call_safety_cap")
    assert (out["tool_call_safety_cap_hit"], out["reached_model_turn_limit"], out["reached_call_limit"]) == (
        True, False, True)
    last = fake.requests[-1]["messages"]
    assert last[-1] == {"role": "user", "content": answer.FINAL_NOTE}
    assert sum(m["role"] == "tool" and m["content"] == "not run: the tool-call limit of 200 calls is reached"
               for m in last) == 10


def test_a_smaller_limit_and_cap_are_honoured_and_one_is_refused(srv):
    fake = _Many(per_turn=1)
    out = _turns(fake, srv, max_model_turns=3)
    assert (len(out["calls"]), out["model_turns"], len(fake.requests)) == (2, 3, 3)
    assert out["forced_final_reason"] == "model_turn_limit"
    out = _turns(_Many(per_turn=3), srv, max_model_turns=30, tool_call_safety_cap=7)
    assert len(out["calls"]) == 6 and out["tool_call_safety_cap_hit"] is True and out["model_turns"] == 4
    out = _turns(_Many(per_turn=1), srv, max_model_turns=2)  # the smallest: one call with tools, then the forced one
    assert (len(out["calls"]), out["model_turns"]) == (1, 2)
    with pytest.raises(ValueError, match="at least 2"):
        _turns(_Many(), srv, max_model_turns=1)


def test_an_answer_before_the_limit_is_not_forced(srv):
    out = _turns(_Many(per_turn=2, answer_at=5), srv)
    assert (out["answer"], out["forced_final"], out["forced_final_reason"]) == ("answered early", False, None)
    assert (out["model_turns"], len(out["calls"])) == (5, 8)
    assert (out["reached_model_turn_limit"], out["tool_call_safety_cap_hit"], out["reached_call_limit"]) == (
        False, False, False)
    out = _turns(_Many(per_turn=2, answer_at=30), srv)  # call 30 is forced: it cannot ask for tools any more
    assert out["forced_final_reason"] == "model_turn_limit" and out["model_turns"] == 30


def test_off_at_the_limit_fails_as_step_limit(srv):
    fake = _Many()
    out = _turns(fake, srv, max_model_turns=4, final_answer_at_limit=False)
    assert (out["stopped"], out["failure"], out["forced_final"]) == ("failed", "step_limit", False)
    assert "the limit is 4 model calls per try" in out["error"] and out["reached_model_turn_limit"] is True
    assert len(fake.requests) == 3 and len(out["calls"]) == 3


def test_the_default_keeps_the_tool_call_limit_and_the_old_record(srv):
    assert (answer.DEFAULT_MAX_MODEL_TURNS, answer.DEFAULT_TOOL_CALL_SAFETY_CAP) == (0, 200)
    fake = _Fake()
    out = asyncio.run(answer.answer_multi(fake, _eps(srv), Q, max_calls=3))
    assert (out["forced_final_reason"], len(out["calls"])) == ("call_limit", 3)
    for k in ("model_turns", "reached_model_turn_limit", "tool_call_safety_cap_hit"):
        assert k not in out
    assert set(out["limits"]) == {"max_calls", "tool_timeout_s", "answer_timeout_s", "setup_retries",
                                  "tool_reply_cap_bytes", "max_output_tokens", "final_answer_at_limit"}
    assert out["limits"]["max_calls"] == 3


def test_the_harness_backend_passes_the_limits_on(monkeypatch):
    seen = {}

    async def fake_multi(*a, **k):
        seen.update(k)
        return {}

    monkeypatch.setattr(answer, "answer_multi", fake_multi)
    ctx = types.SimpleNamespace(backend=types.SimpleNamespace(run=None), shell="off", final_answer_at_limit=True,
                                max_model_turns=30, tool_call_safety_cap=200)
    asyncio.run(backends.answer(ctx, None, [], Q, max_calls=50, base_prompt="p", tool_timeout=1.0,
                                answer_timeout=5.0, setup_retries=0))
    assert (seen["max_model_turns"], seen["tool_call_safety_cap"]) == (30, 200)
    assert backends.BackendContext.__dataclass_fields__["max_model_turns"].default == 0
    assert backends.turn_limit(types.SimpleNamespace()) == (0, 200)  # a context built without the fields: off


@linux_bwrap
def test_a_shell_try_is_forced_at_its_last_model_call(short_tmp, mcp_server):  # noqa: F811 - fixtures
    """The bash and okg-shell arms (_harness_shell_try, real sandbox): with a limit of 3 model calls, the model's
    bash calls on calls 1 and 2 run in the sandbox and call 3 is the forced final answer."""
    class Client:
        def __init__(self):
            self.choices = []

        async def chat(self, messages, **kw):
            self.choices.append(kw.get("tool_choice"))
            if kw.get("tool_choice") == "none":
                return {"role": "assistant", "content": "done", "finish_reason": "stop"}, {}
            n = len(self.choices)
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"b{n}", "type": "function", "function": {"name": "bash", "arguments": json.dumps(
                    {"command": f"echo turn{n}"})}}]}, {}

    ctx = _ctx(short_tmp, shell="with-tools")
    ctx.max_model_turns, ctx.tool_call_safety_cap = 3, 200
    client = Client()
    ans = asyncio.run(backends.answer(ctx, client, [answer.Endpoint("okg", mcp_server["url"], mcp_server["token"])],
                                      {"id": "q1", "question": QUESTION}, max_calls=1, base_prompt=SYSTEM,
                                      tool_timeout=60, answer_timeout=120, setup_retries=0))
    assert (ans["stopped"], ans["answer"], ans["forced_final_reason"]) == ("answered", "done", "model_turn_limit")
    assert client.choices == ["auto", "auto", "none"] and ans["model_turns"] == 3
    assert [c["tool"] for c in ans["calls"]] == ["bash", "bash"]  # 2 calls ran although max_calls is 1
    assert "turn2" in ans["calls"][1]["response"]
    assert ans["limits"]["max_model_turns"] == 3 and ans["limits"]["max_calls"] is None


# --- run.py: the flags, the recorded limits, the config record, the resume check, the rows and the summary ----------

def test_run_flags_features_and_refusals(tmp_path):
    a = _args(tmp_path)
    assert (a.max_model_turns, a.tool_call_safety_cap) == (0, 200)
    lim = run.features(a)["limits"]
    assert lim["max_calls"] == 50 and "max_model_turns" not in lim and "tool_call_safety_cap" not in lim
    assert run.top_level_limits(a) == {"max_calls": 50}
    b = _args(tmp_path, "--max-model-turns", "30")
    lim = run.features(b)["limits"]
    assert (lim["max_calls"], lim["max_model_turns"], lim["tool_call_safety_cap"]) == (None, 30, 200)
    assert run.top_level_limits(b) == {"max_calls": None, "max_model_turns": 30, "tool_call_safety_cap": 200}
    for bad in (["--max-model-turns", "-1"], ["--max-model-turns", "1"],
                ["--max-model-turns", "30", "--tool-call-safety-cap", "0"],
                ["--max-model-turns", "30", "--backend", "pi"]):
        with pytest.raises(SystemExit):
            _args(tmp_path, *bad)


def test_a_config_run_records_the_model_call_limit_not_the_configs_max_calls(env):  # noqa: F811 - the fixture
    cfg = write(env, BASE + ARMS)
    base = ["--config", cfg, "--arm", "none", "--run-id", "r1", "--code-rev", "c",
            "--private-dir", str(env["tmp"] / "p"), "--out", str(env["tmp"] / "o.json")]
    old = run._args(base)
    assert old.eval_config["settings"]["limits"]["max_calls"] == 50 and "limits_from_command_line" not in old.eval_config
    a = run._args(base + ["--max-model-turns", "30"])
    rec = a.eval_config
    lim = rec["settings"]["limits"]
    assert (lim["max_calls"], lim["max_model_turns"], lim["tool_call_safety_cap"]) == (None, 30, 200)
    assert rec["limits_from_command_line"] == {"max_model_turns": 30, "tool_call_safety_cap": 200,
                                               "replaces": {"max_calls": 50}}
    assert rec["sha256"] == old.eval_config["sha256"]  # the config file itself is the same
    # every limit field the run writes says the same rule
    assert run.features(a)["limits"]["max_calls"] is None and run.top_level_limits(a)["max_calls"] is None
    assert run.setup_identity(a, "base")["max_model_turns"] == 30
    assert ec.load(cfg).record()["settings"]["limits"]["max_calls"] == 50  # the loader is not changed


def test_a_run_does_not_resume_across_the_two_rules(tmp_path):
    old = run.setup_identity(_args(tmp_path), "base")
    assert "max_model_turns" not in old and "tool_call_safety_cap" not in old  # the tool-call limit: no such keys
    new = run.setup_identity(_args(tmp_path, "--max-model-turns", "30"), "base")
    assert (new["max_model_turns"], new["tool_call_safety_cap"]) == (30, 200)
    run.check_resume_setup({("q1", 1): {"setup": dict(new)}}, new)
    with pytest.raises(SystemExit, match="resume refused"):
        run.check_resume_setup({("q1", 1): {"setup": dict(old)}}, new)
    other = run.setup_identity(_args(tmp_path, "--max-model-turns", "20"), "base")
    with pytest.raises(SystemExit, match="resume refused"):
        run.check_resume_setup({("q1", 1): {"setup": dict(new)}}, other)


def _ans(turns, at_turns, at_cap):
    forced = at_turns or at_cap
    return {"calls": [], "llm_turns": [], "stopped": "answered", "failure": None, "wall_ms": 5, "answer": "a",
            "forced_final": forced, "reached_call_limit": forced,
            "forced_final_reason": "model_turn_limit" if at_turns else "tool_call_safety_cap" if at_cap else None,
            "model_turns": turns, "reached_model_turn_limit": at_turns, "tool_call_safety_cap_hit": at_cap}


def _row(turns, at_turns, at_cap):
    return {**run._summarize_question({"id": "q1", "category": "c", "atoms": []},
                                      {"answer": _ans(turns, at_turns, at_cap), "attempt": 1, "score": None}),
            "correct": None}


def test_rows_and_the_summary_report_the_turn_limit_and_the_safety_cap():
    rows = [_row(30, True, False), _row(22, False, True), _row(5, False, False)]
    assert [(r["model_turns"], r["reached_model_turn_limit"], r["tool_call_safety_cap_hit"]) for r in rows] == [
        (30, True, False), (22, False, True), (5, False, False)]
    agg = run._aggregate(rows)
    assert (agg["reached_model_turn_limit"], agg["tool_call_safety_cap_hit"], agg["reached_call_limit"]) == (1, 1, 2)
    old = run._summarize_question({"id": "q1", "category": "c", "atoms": []},
                                  {"answer": {"calls": [], "llm_turns": [], "stopped": "answered", "failure": None,
                                              "wall_ms": 5}, "attempt": 1, "score": None})
    assert "model_turns" not in old and "tool_call_safety_cap_hit" not in run._aggregate([{**old, "correct": None}])
    for r in rows:
        assert scan_private.check_result(r) == []
    assert scan_private.check_result({"aggregate": {"reached_model_turn_limit": 1, "tool_call_safety_cap_hit": 1,
                                                    "forced_at_model_turn_limit": 1},
                                      "features": {"limits": {"max_model_turns": 30, "tool_call_safety_cap": 200}},
                                      "limits_from_command_line": {"max_model_turns": 30,
                                                                   "replaces": {"max_calls": 50}}}) == []


def test_attempts_carry_the_reason_and_both_flags():
    def rec(ans):
        return {"qid": "q1", "attempt": 1, "answer": ans}
    x = attempts.golden_attempt(rec(_ans(30, True, False)), eval="e", arm="a", run_id="r")
    assert (x.forced_final, x.forced_final_reason, x.reached_model_turn_limit, x.tool_call_safety_cap_hit) == (
        True, "model_turn_limit", True, False)
    y = attempts.golden_attempt(rec({"calls": [], "stopped": "answered", "answer": "a"}), eval="e", arm="a",
                                run_id="r")
    assert (y.forced_final_reason, y.reached_model_turn_limit, y.tool_call_safety_cap_hit) == (None, None, None)


def test_score_counts_the_turn_limit_and_the_safety_cap_per_arm(world):  # noqa: F811 - the fixture
    """score.py: under the model-call limit each row carries the reason and both flags, and the arm counts tries
    forced at the limit, tries that reached it and tries that hit the tool-call safety cap."""
    from test_score import _arm, _factory, _paid, _rows
    path = Path(world["gb"]) / "records.jsonl"
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    for r in recs:
        r["answer"].update(model_turns=3, reached_model_turn_limit=False, tool_call_safety_cap_hit=False)
    recs[1]["answer"].update(forced_final=True, forced_final_reason="model_turn_limit", reached_call_limit=True,
                             reached_model_turn_limit=True, model_turns=30)
    recs[2]["answer"].update(forced_final=True, forced_final_reason="tool_call_safety_cap", reached_call_limit=True,
                             tool_call_safety_cap_hit=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert score.main(_paid(world, scores="facts"), client_factory=_factory()) == 0
    rows = {(r["arm"], r["item_id"], r["attempt"]): r for r in _rows(world)}
    assert rows[("gb", "q1", 2)]["forced_final_reason"] == "model_turn_limit"
    assert rows[("gb", "q1", 2)]["reached_model_turn_limit"] is True
    assert "reached_model_turn_limit" not in rows[("ar", "q1", 1)]  # Archi records no such field
    s = json.loads(world["out"].read_text())
    gb, ar = _arm(s, "gb"), _arm(s, "ar")
    assert (gb["forced_at_model_turn_limit"], gb["reached_model_turn_limit"], gb["tool_call_safety_cap_hit"]) == (
        1, 1, 1)
    # the third record is a failed try: its safety-cap hit is counted, but it is no forced answer
    assert gb["forced_final_answers"] == 1 and "tool_call_safety_cap_hit" not in ar
    assert scan_private.check_result(s) == []
