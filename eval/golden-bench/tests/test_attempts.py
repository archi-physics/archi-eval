"""The shared attempt record: full tool responses in answer.py, golden-bench and Archi loaders (synthetic data)."""
from __future__ import annotations

import asyncio
import json

import pytest

import answer
import archi_import
import attempts

USAGE = {"cost": 0.0, "prompt_tokens": 1, "completion_tokens": 1}
LONG = "".join(f"line {i}: synthetic tool text for the record test.\n" for i in range(40))  # well over 300 chars


class ScriptedLLM:
    """Asks for the given tool calls on the first turn, then answers; keeps every message list it was sent."""

    def __init__(self, *names):
        self.names = names
        self.sent: list[list[dict]] = []

    async def chat(self, messages, *, purpose, qid, tools=None, tool_choice=None, **_):
        self.sent.append([dict(m) for m in messages])
        if len(self.sent) == 1:
            return {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps({"q": "x"})}}
                for i, n in enumerate(self.names)]}, USAGE
        return {"role": "assistant", "content": "final answer"}, USAGE


def _local(name, fn):
    return answer.LocalTool(name=name, description="d", input_schema={"type": "object"}, call=fn)


def _boom(args):
    raise OSError("synthetic failure")


def test_full_response_is_recorded_and_the_model_message_is_unchanged():
    fake = ScriptedLLM("read", "broken")
    tools = [_local("read", lambda args: LONG), _local("broken", _boom)]
    out = asyncio.run(answer.answer_multi(fake, [], {"id": "q1", "question": "Q?"}, local_tools=tools))
    ok, bad = out["calls"]
    assert ok["response"] == LONG and ok["result_head"] == LONG[:300] and len(LONG) > 300
    assert ok["bytes"] == len(LONG.encode("utf-8"))
    assert bad["error"] is True and bad["response"].startswith("tool call failed: OSError")
    # what the model received is exactly the tool text, as before the change
    tool_msgs = [m for m in fake.sent[1] if m["role"] == "tool"]
    assert tool_msgs == [{"role": "tool", "tool_call_id": "c0", "content": LONG},
                         {"role": "tool", "tool_call_id": "c1", "content": bad["response"]}]
    assert "response" not in json.dumps([m for m in fake.sent[1] if m["role"] != "tool"])


def _record(qid, calls, *, attempt=1, stopped="answered", failure=None, text="final"):
    return {"qid": qid, "attempt": attempt, "answer": {"qid": qid, "answer": text, "stopped": stopped,
                                                       "failure": failure, "calls": calls}}


def _write(tmp_path, run_id, recs):
    d = tmp_path / run_id
    d.mkdir()
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def test_golden_bench_records_load_with_full_and_legacy_responses(tmp_path):
    new = {"tool": "search", "endpoint": "okg", "target": "search", "ms": 12, "bytes": len(LONG), "error": False,
           "timed_out": False, "args": {"b": 1, "a": "x"}, "result_head": LONG[:300], "response": LONG}
    err = {**new, "error": True, "result_head": "unknown tool: nope", "response": "unknown tool: nope", "ms": 0}
    legacy = {k: v for k, v in new.items() if k != "response"}
    _write(tmp_path, "r1", [_record("q1", [new, err]), _record("q2", [legacy], attempt=2),
                            _record("q3", [], stopped="failed", failure="step_limit", text="")])
    a1, a2, a3 = attempts.load_golden_bench(tmp_path, eval="cms", arm="okg", run_id="r1")
    c1, c2 = a1.tool_calls
    assert (c1.ordinal, c1.name, c1.status, c1.response, c1.error, c1.truncated) == (1, "search", "success", LONG,
                                                                                      None, False)
    assert c1.query == json.dumps({"a": "x", "b": 1}, sort_keys=True) and c1.duration_ms == 12
    assert (c2.status, c2.response, c2.error) == ("error", None, "unknown tool: nope")
    assert not a1.truncated and (a1.source, a1.run_id, a1.arm, a1.eval) == ("golden-bench", "r1", "okg", "cms")
    # a record from before the change: the 300-character head, marked truncated
    (lc,) = a2.tool_calls
    assert (lc.response, lc.truncated, a2.attempt) == (LONG[:300], True, 2) and a2.truncated
    assert (a3.status, a3.failure, a3.tool_calls) == ("failed", "step_limit", ())


def test_golden_bench_unknown_status_and_missing_run_stop(tmp_path):
    _write(tmp_path, "r2", [_record("q1", [], stopped="maybe")])
    with pytest.raises(SystemExit, match="unknown status"):
        attempts.load_golden_bench(tmp_path, eval="cms", arm="okg", run_id="r2")
    with pytest.raises(SystemExit, match="no golden-bench records"):
        attempts.load_golden_bench(tmp_path, eval="cms", arm="okg", run_id="absent")


def _archi_row(item, status="answer_ready", calls=(), **extra):
    row = {"agent_config_sha256": "c" * 64, "agent_spec_sha256": "s" * 64, "attempt_id": f"{item}-a1",
           "duration_ms": 1000, "item_id": item, "ordinal": 1, "status": status, "tool_calls": list(calls)}
    if status == "answer_ready":
        row["answer"] = "synthetic answer"
    else:
        row["error"] = {"type": "SyntheticTimeout", "message": "synthetic"}
    row.update(extra)
    return row


ARCHI_CALLS = [
    {"duration_ms": 5, "name": "fetch_doc", "ordinal": 1, "query": '{"id": "d1"}', "response": LONG,
     "status": "success"},
    {"duration_ms": 7, "name": "fetch_doc", "ordinal": 2, "query": '{"id": "d2"}', "error": "HTTP 500",
     "status": "error"},
    {"name": "search", "ordinal": 3, "query": '{"q": "x"}', "status": "incomplete"},
]


def _archi_run(tmp_path, rows, name="run_A"):
    d = tmp_path / name
    d.mkdir()
    (d / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def test_archi_run_folder_loads_every_call(tmp_path):
    d = _archi_run(tmp_path, [_archi_row("i1", calls=ARCHI_CALLS),
                              _archi_row("i2", status="execution_failed", calls=ARCHI_CALLS[:1])])
    a1, a2 = archi_import.load_archi_run(d, eval="cms", arm="A")
    assert (a1.item_id, a1.attempt, a1.status, a1.answer, a1.source, a1.run_id) == (
        "i1", 1, "answered", "synthetic answer", "archi", "run_A")
    s, e, inc = a1.tool_calls
    assert (s.status, s.response, s.error, s.duration_ms, s.truncated) == ("success", LONG, None, 5, False)
    assert (e.status, e.response, e.error) == ("error", None, "HTTP 500")
    assert (inc.status, inc.response, inc.duration_ms) == ("incomplete", None, None)
    assert (a2.status, a2.answer, a2.failure, len(a2.tool_calls)) == ("failed", None, "SyntheticTimeout", 1)


@pytest.mark.parametrize("row, why", [
    (_archi_row("i1", status="answer_pending"), "unknown attempt status"),
    (_archi_row("i1", calls=[{**ARCHI_CALLS[0], "status": "skipped"}]), "unknown tool-call status"),
    (_archi_row("i1", calls=[{**ARCHI_CALLS[0], "surprise": 1}]), "unknown tool-call fields"),
    (_archi_row("i1", surprise=1), "unknown attempt fields"),
    (_archi_row("i1", calls=[ARCHI_CALLS[1], ARCHI_CALLS[0]]), "ordinals"),
])
def test_archi_unknown_values_stop_the_load(tmp_path, row, why):
    d = _archi_run(tmp_path, [_archi_row("ok"), row])
    with pytest.raises(SystemExit, match=why):
        archi_import.load_archi_run(d, eval="cms", arm="A")


def test_jsonl_round_trip(tmp_path):
    d = _archi_run(tmp_path, [_archi_row("i1", calls=ARCHI_CALLS)])
    loaded = archi_import.load_archi_run(d, eval="cms", arm="A")
    assert attempts.dump_jsonl(loaded, tmp_path / "out.jsonl") == 1
    assert attempts.read_jsonl(tmp_path / "out.jsonl") == loaded


def test_missing_tool_call_list_is_marked_and_an_empty_list_is_recorded(tmp_path):
    no_calls = _record("q1", [])
    del no_calls["answer"]["calls"]
    _write(tmp_path, "r3", [no_calls, _record("q2", [], attempt=1), _record("q3", None)])
    missing, empty, null = attempts.load_golden_bench(tmp_path, eval="cms", arm="okg", run_id="r3")
    assert (missing.tool_calls_recorded, empty.tool_calls_recorded, null.tool_calls_recorded) == (False, True, False)
    rows = [_archi_row("i1"), _archi_row("i2"), _archi_row("i3")]
    del rows[0]["tool_calls"]
    rows[2]["tool_calls"] = None
    a_missing, a_empty, a_null = archi_import.load_archi_run(_archi_run(tmp_path, rows), eval="cms", arm="A")
    assert (a_missing.tool_calls_recorded, a_empty.tool_calls_recorded, a_null.tool_calls_recorded) == (
        False, True, False)
    # the flag survives the private attempts file, and an attempts file written before the flag loads as recorded
    assert attempts.dump_jsonl([a_missing], tmp_path / "out.jsonl") == 1
    assert attempts.read_jsonl(tmp_path / "out.jsonl") == [a_missing]
    old = json.loads((tmp_path / "out.jsonl").read_text())
    del old["tool_calls_recorded"]
    assert attempts.attempt_from_dict(old).tool_calls_recorded is True
