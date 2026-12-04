"""cross_judge.py and llm.Client's optional reasoning field.

No network and no model: the judge is a fake client, and llm.Client is exercised through an httpx mock transport.
"""
from __future__ import annotations

import asyncio
import json
import types

import httpx
import pytest

import judge
import llm
import cross_judge

Q = {"id": "q1", "question": "Who owns X?", "reference_answer": "Alice owns X.",
     "atoms": [{"id": "G1", "text": "Alice owns X", "required": True, "answer_source": "ticket"},
               {"id": "G2", "text": "X is a service", "required": False, "answer_source": "doc"}]}
Q2 = {"id": "q2", "question": "When?", "reference_answer": "",
      "atoms": [{"id": "G1", "text": "In 2024", "required": True, "answer_source": "ticket"}]}


def _js(qid_atoms, outcome="entailed"):
    return {"judgments": [{"atom_id": a, "outcome": outcome, "rationale": "r"} for a in qid_atoms]}


class FakeClient:
    """Stands in for llm.Client: records every call and charges the ledger like the real one."""
    calls: list = []
    replies: list = []

    def __init__(self, key_file, ledger, model, reasoning_effort):
        self.ledger = ledger

    delay = 0.0
    fail = False

    async def chat(self, messages, **kw):
        self.ledger.check()
        FakeClient.calls.append({"messages": messages, **kw})
        if FakeClient.delay:
            await asyncio.sleep(FakeClient.delay)  # keep the call in flight while other tasks run
        if FakeClient.fail:
            raise llm.APIError("http 500")
        reply = FakeClient.replies.pop(0) if FakeClient.replies else None
        content = reply if isinstance(reply, str) else json.dumps(reply)
        self.ledger.add(0.01, kw["purpose"], kw["qid"], {})
        return {"content": content}, {"cost": 0.01}

    async def aclose(self):
        pass


@pytest.fixture(autouse=True)
def _reset():
    FakeClient.calls = []
    FakeClient.replies = []
    FakeClient.delay = 0.0
    FakeClient.fail = False
    cross_judge.QS.clear()
    cross_judge.QS.update({"q1": Q, "q2": Q2})


def _ledger_args(tmp_path, cap=10.0):
    return (str(tmp_path / "ledger.jsonl"), cap, 0.0, "rj-astra-t")


def _judge(rec, tmp_path, q=Q):
    return asyncio.run(cross_judge.judge_one(q, rec, key_file="k", ledger_args=_ledger_args(tmp_path), model="m",
                                         reasoning_effort=None, make_client=FakeClient))


def test_payload_is_judge_py_payload(tmp_path):
    FakeClient.replies = [_js(["G1", "G2"])]
    _judge({"qid": "q1", "answer": {"answer": "Alice owns X, a service. ü", "failure": None}}, tmp_path)
    (call,) = FakeClient.calls
    want = json.dumps({"question": Q["question"], "answer": "Alice owns X, a service. ü",
                       "reference_answer": Q["reference_answer"],
                       "gold_atoms": [{"id": "G1", "text": "Alice owns X", "required": True},
                                      {"id": "G2", "text": "X is a service", "required": False}]},
                      ensure_ascii=False, sort_keys=True)
    assert call["messages"] == [{"role": "system", "content": judge.COMPARATOR_SYSTEM_PROMPT},
                                {"role": "user", "content": want}]
    assert call["response_format"] is judge._SCHEMA and call["purpose"] == "judge"


def test_empty_reference_answer_is_left_out(tmp_path):
    FakeClient.replies = [_js(["G1"])]
    _judge({"qid": "q2", "answer": {"answer": "2024", "failure": None}}, tmp_path, q=Q2)
    assert "reference_answer" not in json.loads(FakeClient.calls[0]["messages"][1]["content"])


def test_valid_judgment_is_scored_and_costed(tmp_path):
    FakeClient.replies = [_js(["G1", "G2"])]
    rec = _judge({"qid": "q1", "answer": {"answer": "a", "failure": None}}, tmp_path)
    assert rec["score"]["required_recall"] == 1.0 and rec.get("evaluation_failed") is None
    assert rec["judge_cost"] == pytest.approx(0.01) and "answer" not in rec


def test_wrong_atom_ids_retry_then_evaluation_failed(tmp_path):
    # judge.judge tries 3 times and run.attempt_record twice: 6 bad replies -> judge_error, not scored
    FakeClient.replies = [_js(["G1"]), _js(["G1", "G9"]), "not json", _js(["G1", "G1"]), _js([]), _js(["G2"])]
    rec = _judge({"qid": "q1", "answer": {"answer": "a", "failure": None}}, tmp_path)
    assert len(FakeClient.calls) == 6
    assert rec["evaluation_failed"] == "judge_error" and rec["score"] is None


def test_bad_then_good_reply_succeeds(tmp_path):
    FakeClient.replies = [_js(["G1"]), _js(["G1", "G2"], "not_mentioned")]
    rec = _judge({"qid": "q1", "answer": {"answer": "a", "failure": None}}, tmp_path)
    assert len(FakeClient.calls) == 2 and rec["score"]["required_recall"] == 0.0


def test_unjudgeable_is_evaluation_failed(tmp_path):
    FakeClient.replies = [_js(["G1", "G2"], "unjudgeable")]
    rec = _judge({"qid": "q1", "answer": {"answer": "a", "failure": None}}, tmp_path)
    assert rec["evaluation_failed"] == "unjudgeable" and rec["score"] is None


def test_failed_attempt_is_not_judged(tmp_path):
    rec = _judge({"qid": "q1", "answer": {"answer": None, "failure": "step_limit"}}, tmp_path)
    assert FakeClient.calls == [] and rec["score"] == judge.failed_score(Q) and rec["judge_cost"] == 0


def _args(tmp_path, budget=1.0, parallel=2, max_call=0.01):
    return types.SimpleNamespace(run="t", run_prefix="rj-astra-", ledger=str(tmp_path / "ledger.jsonl"),
                                 budget=budget, reserve=0.0, parallel=parallel, key_file="k", model="m",
                                 reasoning_effort=None, max_call_usd=max_call)


def _inputs():
    return [("a1", "src", {"qid": "q1", "attempt": 1, "answer": {"answer": "x", "failure": None},
                           "judgments": _js(["G1", "G2"], "not_mentioned")["judgments"], "score": None}),
            ("a1", "src", {"qid": "q2", "attempt": 1, "answer": {"answer": "y", "failure": None},
                           "judgments": _js(["G1"])["judgments"], "score": None}),
            ("a2", "src", {"qid": "q1", "attempt": 1, "answer": {"answer": None, "failure": "api_error"},
                           "judgments": None, "score": None})]


def test_resume_skips_done_rows(tmp_path):
    FakeClient.replies = [_js(["G1", "G2"]), _js(["G1"])]
    res = asyncio.run(cross_judge.rejudge(_args(tmp_path), cross_judge.QS, _inputs(), tmp_path, make_client=FakeClient))
    assert res["counts"] == {"skipped_done": 0, "judged": 2, "failed_not_judged": 1, "evaluation_failed": 0,
                             "not_started": 0}
    assert len((tmp_path / "judged.jsonl").read_text().splitlines()) == 3
    res = asyncio.run(cross_judge.rejudge(_args(tmp_path), cross_judge.QS, _inputs(), tmp_path, make_client=FakeClient))
    assert res["counts"]["skipped_done"] == 3 and len(FakeClient.calls) == 2
    assert len((tmp_path / "judged.jsonl").read_text().splitlines()) == 3


def test_budget_counts_only_prefix_rows(tmp_path):
    led = tmp_path / "ledger.jsonl"
    led.write_text(json.dumps({"run": "other", "cost": 5.0}) + "\n" + json.dumps({"run": "rj-astra-x", "cost": 0.985}) + "\n")
    FakeClient.replies = [_js(["G1", "G2"]), _js(["G1"])]
    res = asyncio.run(cross_judge.rejudge(_args(tmp_path, budget=1.0, parallel=1), cross_judge.QS, _inputs(), tmp_path,
                                      make_client=FakeClient))
    # prefix spend 0.985: one call (0.01 reserved) fits under 1.0, the next would not; "other" never counts
    assert res["prior_prefix_spend_usd"] == 0.985 and res["stopped"].startswith("BudgetExceeded")
    assert len(FakeClient.calls) == 1 and res["prefix_spend_after_usd"] == pytest.approx(0.995)


def _many(n):
    return [("a1", "src", {"qid": "q2", "attempt": 1, "answer": {"answer": str(i), "failure": None},
                           "judgments": None, "score": None}) for i in range(n)]


def test_parallel_calls_cannot_overshoot(tmp_path):
    # budget for 3 calls; 4 tasks run at once and each call stays in flight: without the in-flight
    # reservation all 4 would pass the check before any cost is written
    FakeClient.delay = 0.05
    FakeClient.replies = [_js(["G1"]) for _ in range(8)]
    a = _args(tmp_path, budget=0.03, parallel=4, max_call=0.01)
    res = asyncio.run(cross_judge.rejudge(a, cross_judge.QS, [(f"a{i}", s, r) for i, (_, s, r) in enumerate(_many(8))],
                                      tmp_path, make_client=FakeClient))
    assert len(FakeClient.calls) == 3 and res["prefix_spend_after_usd"] <= 0.03 + 1e-9
    assert res["stopped"].startswith("BudgetExceeded") and res["counts"]["judged"] == 3


def test_failed_call_releases_its_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(cross_judge.run_mod, "JUDGE_TRIES", 1)
    FakeClient.fail = True
    guard = cross_judge.SpendGuard(tmp_path / "ledger.jsonl", "rj-astra-", 1.0, 0.01, 0.0)
    rec = asyncio.run(cross_judge.judge_one(Q2, {"qid": "q2", "answer": {"answer": "x", "failure": None}}, key_file="k",
                                        ledger_args=_ledger_args(tmp_path), model="m", reasoning_effort=None,
                                        make_client=FakeClient, guard=guard))
    assert rec["evaluation_failed"] == "judge_error" and guard.inflight == 0 and rec["judge_cost"] == 0


def test_summaries_and_agreement(tmp_path):
    FakeClient.replies = [_js(["G1", "G2"]), _js(["G1"])]
    asyncio.run(cross_judge.rejudge(_args(tmp_path), cross_judge.QS, _inputs(), tmp_path, make_client=FakeClient))
    judged = list(cross_judge.load_done(tmp_path / "judged.jsonl").values())
    s = cross_judge.summarize(judged)
    # original: q1 a1 recall 0, q2 1, q1 a2 failed (0); rejudge: q1 a1 1, q2 1
    assert s["original"]["harness_correctness"] == 0.5 and s["rejudge"]["harness_correctness"] == 0.75
    assert s["original"]["archi_style_scored_attempt_mean"] == 0.5
    assert s["rejudge"]["archi_style_per_question"] == 1.0
    assert s["original"]["failed"] == 1 and s["rejudge"]["answered_scored"] == 2
    assert s["agreement"] == {"atoms": 3, "outcome_agreement_pct": 33.33, "entailed_agreement_pct": 33.33,
                              "required_atoms": 2, "required_outcome_agreement_pct": 50.0,
                              "required_entailed_agreement_pct": 50.0}
    assert s["rejudge_cost_usd"] == pytest.approx(0.02)


def test_contradiction_rate_counts_required_atoms_only(tmp_path):
    judged = [{"run": "t", "attempt": "a1", "qid": "q1", "failure": None,
               "original": {"judgments": [{"atom_id": "G1", "outcome": "entailed", "rationale": "r"},
                                          {"atom_id": "G2", "outcome": "contradicted", "rationale": "r"}]},
               "rejudge": {"judgments": None, "score": None, "evaluation_failed": "judge_error"}}]
    s = cross_judge.summarize(judged)
    assert s["original"]["contradiction_rate_required"] == 0.0
    assert s["original"]["hallucination_rate_any_atom"] == 1.0
    assert s["rejudge"]["evaluation_failed"] == 1 and s["rejudge"]["answered_scored"] == 0


def test_archi_rows_convert(tmp_path):
    p = tmp_path / "h.jsonl"
    p.write_text(json.dumps({"item_id": "q1", "status": "scored", "answer": "x", "judgments": []}) + "\n"
                 + json.dumps({"item_id": "q2", "status": "execution_failed", "error": "e"}) + "\n")
    rows = cross_judge.load_inputs([f"a1={p}"], "archi")
    assert [r["answer"]["failure"] for _, _, r in rows] == [None, "archi:execution_failed"]
    with pytest.raises(SystemExit, match="duplicate"):
        cross_judge.load_inputs([f"a1={p}", f"a1={p}"], "archi")


def _archi_file(tmp_path, *rows):
    p = tmp_path / "h.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_archi_evaluation_failed_is_unjudged_not_a_failed_answer(tmp_path):
    p = _archi_file(tmp_path, {"item_id": "q1", "status": "evaluation_failed", "answer": "Alice owns X."},
                    {"item_id": "q2", "status": "scored", "answer": "In 2024", "judgments": _js(["G1"])["judgments"]})
    rows = cross_judge.load_inputs([f"a1={p}"], "archi")
    ev = rows[0][2]
    assert ev["answer"] == {"answer": "Alice owns X.", "failure": None}
    assert ev["evaluation_failed"] == "archi:evaluation_failed" and ev["judgments"] is None
    FakeClient.replies = [_js(["G1", "G2"]), _js(["G1"])]
    res = asyncio.run(cross_judge.rejudge(_args(tmp_path), cross_judge.QS, rows, tmp_path, make_client=FakeClient))
    assert res["counts"]["judged"] == 2 and len(FakeClient.calls) == 2  # the answer is re-judged
    s = cross_judge.summarize(list(cross_judge.load_done(tmp_path / "judged.jsonl").values()))
    # original: q1 left out of every metric (not scored 0); only q2 counts
    assert s["original"]["evaluation_failed"] == 1 and s["original"]["failed"] == 0
    assert s["original"]["answered_scored"] == 1 and s["original"]["harness_correctness"] == 1.0
    assert s["rejudge"]["answered_scored"] == 2


@pytest.mark.parametrize("row, match", [
    ({"item_id": "q1", "status": "weird"}, "unknown status"),
    ({"item_id": "q1", "status": "evaluation_failed"}, "no answer"),
    ({"item_id": "q1", "status": "scored", "judgments": []}, "no answer"),
])
def test_archi_bad_rows_stop_the_load(tmp_path, row, match):
    with pytest.raises(SystemExit, match=match):
        cross_judge.load_inputs([f"a1={_archi_file(tmp_path, row)}"], "archi")


def test_resume_refuses_another_judge_model_or_effort(tmp_path):
    FakeClient.replies = [_js(["G1", "G2"]), _js(["G1"])]
    asyncio.run(cross_judge.rejudge(_args(tmp_path), cross_judge.QS, _inputs(), tmp_path, make_client=FakeClient))
    rows = list(cross_judge.load_done(tmp_path / "judged.jsonl").values())
    assert {(r["judge_model"], r["judge_reasoning_effort"]) for r in rows} == {("m", None)}
    for change in ({"model": "other"}, {"reasoning_effort": "high"}):
        a = _args(tmp_path)
        vars(a).update(change)
        with pytest.raises(SystemExit, match="already holds run"):
            asyncio.run(cross_judge.rejudge(a, cross_judge.QS, _inputs(), tmp_path, make_client=FakeClient))
    assert len(FakeClient.calls) == 2  # nothing sent after the refusal
    # another --run in the same out dir is allowed
    a = _args(tmp_path)
    a.run, a.model = "t2", "other"
    FakeClient.replies = [_js(["G1", "G2"]), _js(["G1"])]
    asyncio.run(cross_judge.rejudge(a, cross_judge.QS, _inputs(), tmp_path, make_client=FakeClient))


def test_resume_refuses_a_session_with_another_model(tmp_path):
    # rows written before judge_model was recorded: meta.json's sessions decide
    with pytest.raises(SystemExit, match="already holds run"):
        cross_judge.check_same_judge([], [{"model": "openai/gpt-6-astra", "reasoning_effort": None}], "t", "m", None)
    cross_judge.check_same_judge([], [{"model": "m", "reasoning_effort": None}], "t", "m", None)
    cross_judge.check_same_judge([], [{"run": "x", "model": "other", "reasoning_effort": None}], "t", "m", None)


def _client_body(tmp_path, effort):
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}], "usage": {"cost": 0.0}})

    (tmp_path / "key").write_text("k")
    kw = {} if effort == "default" else {"reasoning_effort": effort}
    c = llm.Client(str(tmp_path / "key"), llm.Ledger(tmp_path / "l.jsonl", 1.0, 0.0, "r"), model="m", **kw)
    c._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(c.chat([{"role": "user", "content": "x"}], purpose="judge", qid="q"))
    return seen["body"]


def test_client_reasoning_none_omits_field(tmp_path):
    assert "reasoning" not in _client_body(tmp_path, None)


def test_client_reasoning_default_unchanged(tmp_path):
    assert _client_body(tmp_path, "default")["reasoning"] == {"effort": "medium"}
    assert _client_body(tmp_path, "high")["reasoning"] == {"effort": "high"}


def test_units_agree_compares_two_score_runs_without_a_call(tmp_path):
    def unit(judge, item, outcomes):
        return {"arm": "a", "item_id": item, "attempt": 1, "score": "facts", "judge": judge,
                "result": {"judgments": [{"atom_id": k, "outcome": v, "rationale": "r"} for k, v in outcomes.items()]}}
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("\n".join(json.dumps(u) for u in [
        unit("api", "q1", {"x": "entailed", "y": "omitted"}), unit("api", "q2", {"x": "entailed"}),
        {"arm": "a", "item_id": "q1", "attempt": 1, "score": "citations", "judge": None, "result": {}}]) + "\n")
    b.write_text("\n".join(json.dumps(u) for u in [
        unit("j2", "q1", {"x": "entailed", "y": "contradicted"}), unit("j2", "q2", {"x": "entailed"})]) + "\n")
    ag = cross_judge.units_agreement(a, b)
    assert (ag["tries_both_judged"], ag["atoms"], ag["exact_label_agreement_pct"],
            ag["entailed_agreement_pct"]) == (2, 3, 66.67, 100.0)
    assert cross_judge.main(["units-agree", str(a), str(b)]) == 0
