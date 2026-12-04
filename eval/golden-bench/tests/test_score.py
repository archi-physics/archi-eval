"""score.py on synthetic runs from both runners. No network and no model: every judge is a fake client."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import cases
import judge as judge_mod
import llm
import run as run_mod
import scan_private
import score

# ---- a tiny golden set (json_cases config) and one run from each runner -----------------------------------------

CASES = {
    "q1": {"id": "q1", "question": "Which guide covers the outage?", "answer": "The guide does.",
           "atoms": [{"id": "G1", "text": "the guide covers it", "required": True},
                     {"id": "G2", "text": "the outage was in May", "required": True},
                     {"id": "G3", "text": "an optional fact", "required": False}],
           # a source name inside the gold: never read (expected sources come only from --expected-sources)
           "sources": ["Guide.md"]},
    "q2": {"id": "q2", "question": "Who owns the queue?", "answer": "Team B.",
           "atoms": [{"id": "G1", "text": "team b owns it", "required": True}]},
}
CONFIG = {"glob": "*.json", "fields": {"id": "id", "question": "question", "reference_answer": "answer",
                                       "atoms": "atoms"}}

GB_A1 = "See https://ex.org/a and OPS-12 for the outage."   # cites a URL (fetched) and a ticket (not fetched)
GB_A2 = "OPS-12 says so."                                  # cites a ticket (fetched)
AR_A1 = "The answer from archi."
#: Atom outcomes per answer text (default: every atom entailed).
OUTCOMES = {GB_A1: {"G1": "entailed", "G2": "not_mentioned", "G3": "contradicted"}}
#: Rubric scores per answer text.
RUBRIC = {GB_A1: (4, 4, 4, 4), GB_A2: (4, 4, 4, 4), AR_A1: (2, 3, 4, 5)}


def _gb_call(response, tool="fetch"):
    return {"tool": tool, "args": {"q": "x"}, "response": response, "error": False, "ms": 1}


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def world(tmp_path):
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    for qid, c in CASES.items():
        (cases_dir / f"{qid}.json").write_text(json.dumps(c))
    cfg = tmp_path / "cases.json"
    cfg.write_text(json.dumps(CONFIG))
    gb = tmp_path / "gbpriv" / "run-g"
    _write_jsonl(gb / "records.jsonl", [
        {"qid": "q1", "attempt": 1, "answer": {"stopped": "answered", "answer": GB_A1, "failure": None,
                                               "calls": [_gb_call("page https://ex.org/a from guide.md")]}},
        {"qid": "q1", "attempt": 2, "answer": {"stopped": "answered", "answer": GB_A2, "failure": None,
                                               "calls": [_gb_call("ticket OPS-12: done")]}},
        {"qid": "q2", "attempt": 1, "answer": {"stopped": "failed", "answer": None, "failure": "step_limit",
                                               "calls": [_gb_call("nothing")]}},
    ])
    ar = tmp_path / "archi" / "run-a"

    def arow(item, answer, calls):
        return {"item_id": item, "attempt_id": f"{item}-1", "ordinal": 1, "agent_config_sha256": "c",
                "agent_spec_sha256": "s", "status": "answer_ready", "duration_ms": 5, "answer": answer,
                "tool_calls": calls}
    _write_jsonl(ar / "answers.jsonl", [
        arow("q1", AR_A1, [{"ordinal": 1, "name": "search", "status": "success", "query": "x",
                            "response": "Guide.md text", "error": None, "duration_ms": 1}]),
        arow("q2", "", []),
    ])
    return {"tmp": tmp_path, "cfg": str(cfg), "bundle": str(cases_dir), "gb": str(gb), "ar": str(ar),
            "priv": tmp_path / "priv", "out": tmp_path / "summary.json", "ledger": tmp_path / "ledger.jsonl"}


def _argv(w, *extra, scores="citations"):
    return ["--run", f"gb=golden-bench:{w['gb']}", "--run", f"ar=archi:{w['ar']}", "--eval", "t",
            "--run-id", "score-t", "--bundle", w["bundle"], "--loader", w["cfg"], "--scores", scores,
            "--private-dir", str(w["priv"]), "--out", str(w["out"]), *extra]


def _golden_sha(w) -> str:
    return cases.digest(cases.load_adapter(w["cfg"]), w["bundle"])


def _sources(w, items=None, *, name="expected_sources.json", **over) -> str:
    """Write an expected-sources file pinned to the world's golden set; `over` replaces top-level keys."""
    d = {"version": "v1", "owner": "synthetic owner", "golden_set_sha256": _golden_sha(w),
         "items": {"q1": ["Guide.md"]} if items is None else items, **over}
    path = w["tmp"] / name
    path.write_text(json.dumps(d))
    return str(path)


def _paid(w, *extra, scores, budget="10"):
    return _argv(w, "--judge", "j1=openrouter:fake/model", "--ledger", str(w["ledger"]), "--budget", budget,
                 "--max-call-usd", "0.10", "--reserve", "0", *extra, scores=scores)


class FakeJudge:
    """Stands in for llm.Client: checks and charges the ledger like the real one; answers by purpose."""
    made: list = []

    def __init__(self, spec, ledger, *, cost=0.10, stop_on=None, stop=llm.ProviderStop, fail_always=False):
        self.spec, self.ledger, self.cost, self.stop_on, self.stop = spec, ledger, cost, stop_on, stop
        self.fail_always = fail_always
        self.calls: list = []      # calls that returned a reply
        self.attempted: list = []  # every call made, including ones that raised
        FakeJudge.made.append(self)

    async def chat(self, messages, *, purpose, qid, response_format=None, max_tokens=None, **kw):
        self.attempted.append((purpose, qid))
        if self.stop_on is not None and len(self.calls) + 1 == self.stop_on:
            raise self.stop(f"judge stopped on {qid}")
        if self.fail_always:
            raise llm.APIError(f"turn timeout on {qid}")
        if self.spec.backend == "openrouter":
            self.ledger.check()
        self.calls.append((purpose, qid))
        user = messages[-1]["content"]
        if purpose == "judge":
            p = json.loads(user)
            out = OUTCOMES.get(p["answer"], {})
            content = {"judgments": [{"atom_id": a["id"], "outcome": out.get(a["id"], "entailed"), "rationale": "r"}
                                     for a in p["gold_atoms"]]}
        elif purpose == "citation_support":
            content = {"verdict": "supports", "reason": "it says so"}
        elif purpose == "rubric":
            ans = next(a for a in RUBRIC if a in user)
            content = dict(zip(("relevance", "completeness", "specificity", "helpfulness"), RUBRIC[ans]),
                           reasoning="ok")
        else:
            raise AssertionError(purpose)
        usage = {"prompt_tokens": 10, "completion_tokens": 2}
        if self.spec.backend == "openrouter":
            self.ledger.add(self.cost, purpose, qid, usage)
        return {"content": json.dumps(content)}, usage


def _factory(**kw):
    return lambda spec, ledger: FakeJudge(spec, ledger, **kw)


def _no_client(spec, ledger):
    raise AssertionError("a free run built a judge client")


@pytest.fixture(autouse=True)
def _reset():
    FakeJudge.made = []


def _rows(w):
    return [json.loads(x) for x in (w["priv"] / "rows.jsonl").read_text().splitlines()]


def _units(w):
    return [json.loads(x) for x in (w["priv"] / "units.jsonl").read_text().splitlines()]


def _arm(summary, arm):
    return next(a for a in summary["arms"] if a["arm"] == arm)


# ---- tests -------------------------------------------------------------------------------------------------------

def test_mixed_inputs_one_row_per_attempt_and_free_scores_make_no_call(world):
    assert score.main(_argv(world), client_factory=_no_client) == 0
    rows = _rows(world)
    assert sorted((r["arm"], r["item_id"], r["attempt"], r["source"]) for r in rows) == [
        ("ar", "q1", 1, "archi"), ("ar", "q2", 1, "archi"), ("gb", "q1", 1, "golden-bench"),
        ("gb", "q1", 2, "golden-bench"), ("gb", "q2", 1, "golden-bench")]
    assert all(r["citations"] is not None and r["facts"] is None and r["quality"] == {} for r in rows)
    assert {u["score"] for u in _units(world)} == {"citations"}
    assert len((world["priv"] / "attempts.jsonl").read_text().splitlines()) == 5
    assert not world["ledger"].exists()
    assert oct(world["priv"].stat().st_mode & 0o777) == "0o700"


def test_summary_metrics_on_a_hand_computed_fixture(world):
    assert score.main(_paid(world, "--expected-sources", _sources(world), scores="facts,citations,support,quality"),
                      client_factory=_factory()) == 0
    s = json.loads(world["out"].read_text())
    gb = _arm(s, "gb")
    assert (gb["attempts"], gb["answered_attempts"], gb["failures"]) == (3, 2, {"step_limit": 1})
    hl = gb["facts"]["headline"]
    # q1: attempt 1 recall 1/2, attempt 2 recall 1 -> 0.75; q2: failed attempt -> 0; mean 0.375
    assert hl["correctness"] == 0.375
    # two answered attempts, one with a contradicted (optional) atom
    assert hl["hallucination_rate"] == 0.5
    assert gb["facts"]["unjudged_attempts"] == 0
    cit = gb["citations"]
    # expected source Guide.md: found in q1#1 (1), not in q1#2 (0); q2 has none (not applicable)
    assert cit["expected_sources"] == {"recall_mean": 0.5, "applicable": 2, "unavailable": 0, "not_applicable": 1}
    cf = cit["cited_fetched"]
    # q1#1 cites 2 (URL fetched, ticket not), q1#2 cites 1 (fetched); the failed attempt cites nothing
    assert (cf["cited"], cf["fetched"], cf["rate_pooled"], cf["rate_mean_per_answer"]) == (3, 2, 0.6667, 0.75)
    assert cf["unfetched_by_kind"]["kind_ticket"] == 1 and cf["no_citations"] == 1
    assert cf["cited_by_kind"] == {"kind_url": 1, "kind_node_id": 0, "kind_path": 0, "kind_ticket": 2,
                                   "kind_doc_name": 0}
    assert gb["support"]["judged"] == 2 and gb["support"]["share_supports"] == 1.0
    q = s["quality"]
    # q2: gb failed and ar empty -> only q1 is in the common-success subset
    assert (q["subset_size"], q["subset_items"]) == (1, ["q1"])
    per = {r["arm"]: r["mean"] for r in q["per_arm"]}
    assert per == {"gb": 4.0, "ar": 3.5}
    counts = {c["arm"]: c for c in q["counts"]}
    assert (counts["gb"]["failed"], counts["ar"]["empty"]) == (1, 1)
    # the failed attempt and the empty answer cost no rubric call
    rubric_calls = [c for c in FakeJudge.made[0].calls if c[0] == "rubric"]
    assert len(rubric_calls) == 3


def test_resume_skips_finished_units(world):
    assert score.main(_paid(world, scores="facts,quality"), client_factory=_factory()) == 0
    first = sum(len(j.calls) for j in FakeJudge.made)
    n_units = len(_units(world))
    assert first == 4 + 3  # facts: 4 answered attempts; quality: 3 non-empty answers
    FakeJudge.made = []
    assert score.main(_paid(world, scores="facts,quality"), client_factory=_factory()) == 0
    assert sum(len(j.calls) for j in FakeJudge.made) == 0
    assert len(_units(world)) == n_units


def test_resume_refuses_another_judge_model(world):
    assert score.main(_paid(world, scores="facts"), client_factory=_factory()) == 0
    argv = _argv(world, "--judge", "j1=openrouter:other/model", "--ledger", str(world["ledger"]), "--budget", "10",
                 scores="facts")
    with pytest.raises(SystemExit, match="model"):
        score.main(argv, client_factory=_factory())


def test_budget_refusal_before_overspend(world):
    # $0.10 a call, $0.10 reserved per call in flight, no reserve: the third call would pass $0.25
    assert score.main(_paid(world, scores="facts", budget="0.25"), client_factory=_factory()) == 1
    spent = sum(json.loads(x)["cost"] for x in world["ledger"].read_text().splitlines())
    assert spent == pytest.approx(0.20) and spent <= 0.25
    s = json.loads(world["out"].read_text())
    assert s["stopped_early"].startswith("budget: BudgetExceeded")
    facts = [u for u in _units(world) if u["score"] == "facts"]
    assert len(facts) == 3  # two judged (gb q1#1, q1#2) and the failed attempt (no call); none past the cap
    assert len(_rows(world)) == 5


def test_ids_and_attempt_filters_limit_what_is_scored(world):
    assert score.main(_argv(world, "--ids", "q1", "--only-attempt", "1", scores="citations"),
                      client_factory=_no_client) == 0
    assert {(r["item_id"], r["attempt"]) for r in _rows(world)} == {("q1", 1)}


def test_dry_run_makes_no_call_and_writes_nothing(world, capsys):
    argv = _paid(world, "--dry-run", scores="facts,citations,support,quality")
    assert score.main(argv, client_factory=_no_client) == 0
    out = json.loads(capsys.readouterr().out)
    calls = {a["arm"]: a["calls"] for a in out["arms"]}
    assert calls["gb"]["facts"]["min"] == 2 and calls["ar"]["facts"]["min"] == 2
    assert calls["gb"]["support"]["min"] == 2 and calls["ar"]["support"]["min"] == 0
    assert calls["gb"]["quality"]["j1"]["min"] == 2 and calls["ar"]["quality"]["j1"]["min"] == 1
    assert calls["gb"]["citations"] == {"pending_units": 3, "min": 0, "max": 0}
    assert not world["priv"].exists() and not world["out"].exists() and not world["ledger"].exists()


def test_reused_archi_verdicts_map_like_cross_judge(world):
    ar = Path(world["ar"])
    _write_jsonl(ar / "evaluation_results.jsonl", [
        {"item_id": "q1", "status": "scored", "answer": AR_A1,
         "judgments": [{"atom_id": a, "outcome": "entailed", "rationale": "r"} for a in ("G1", "G2", "G3")]},
        {"item_id": "q2", "status": "evaluation_failed", "answer": "x", "judgments": None},
    ])
    _archi_profile(world)
    # archi arm only: no call is made, but the facts judge is named so the run's evaluator can be checked
    argv = ["--run", f"ar=archi:{world['ar']}", "--eval", "t", "--run-id", "score-t", "--bundle", world["bundle"],
            "--loader", world["cfg"], "--scores", "facts", "--reuse-verdicts", "--judge", "j1=openrouter:fake/model",
            "--private-dir", str(world["priv"]), "--out", str(world["out"])]
    with pytest.raises(SystemExit, match="not the attempt's answer"):
        score.main(argv, client_factory=_no_client)  # q2's verdict answer differs from the attempt's
    _write_jsonl(ar / "evaluation_results.jsonl", [
        {"item_id": "q1", "status": "scored", "answer": AR_A1,
         "judgments": [{"atom_id": a, "outcome": "entailed", "rationale": "r"} for a in ("G1", "G2", "G3")]},
        {"item_id": "q2", "status": "evaluation_failed", "answer": "", "judgments": None},
    ])
    with pytest.raises(SystemExit, match="no answer"):
        score.main(argv, client_factory=_no_client)  # cross_judge refuses an answered status without an answer
    # a consistent run: q1 scored with a contradicted required atom, q2 evaluation_failed (left out, never 0)
    rows = [json.loads(x) for x in (ar / "answers.jsonl").read_text().splitlines()]
    rows[1]["answer"] = "x"
    _write_jsonl(ar / "answers.jsonl", rows)
    _write_jsonl(ar / "evaluation_results.jsonl", [
        {"item_id": "q1", "status": "scored", "answer": AR_A1,
         "judgments": [{"atom_id": a, "outcome": o, "rationale": "r"}
                       for a, o in (("G1", "entailed"), ("G2", "contradicted"), ("G3", "entailed"))]},
        {"item_id": "q2", "status": "evaluation_failed", "answer": "x", "judgments": None},
    ])
    argv[argv.index("--private-dir") + 1] = str(world["tmp"] / "priv2")
    assert score.main(argv, client_factory=_no_client) == 0
    facts = _arm(json.loads(world["out"].read_text()), "ar")["facts"]
    assert facts["judge"] == score.REUSED
    assert (facts["headline"]["correctness"], facts["headline"]["hallucination_rate"]) == (0.5, 1.0)
    assert facts["evaluation_failed"] == {"archi:evaluation_failed": 1} and facts["unjudged_attempts"] == 1


def test_committed_summary_has_ids_and_metrics_only(world):
    assert score.main(_paid(world, "--domain-assistant", "SubMIT cluster", "--domain-operator", "SubMIT user",
                            "--expected-sources", _sources(world),
                            scores="facts,citations,support,quality"), client_factory=_factory()) == 0
    text = world["out"].read_text()
    for private in (GB_A1, GB_A2, AR_A1, "ticket OPS-12: done", "Which guide covers", "the outage was in May",
                    "it says so"):
        assert private not in text
    problems = scan_private.check_result(json.loads(text))
    assert not [p for p in problems if "private-data key" in p or "string of" in p or "map key" in p], problems
    missing = {p.split(":")[0].rsplit(".", 1)[-1] for p in problems}
    assert missing <= score.NEW_RESULT_KEYS, missing - score.NEW_RESULT_KEYS
    s = json.loads(text)
    rr = s["run_record"]
    assert rr["prompts"]["rubric"]["domain_substitution"] == {"assistant": "SubMIT cluster",
                                                              "operator": "SubMIT user"}
    assert [i["path_name"] for i in rr["inputs"]] == ["records.jsonl", "answers.jsonl"]
    assert all(len(i["sha256"]) == 64 for i in rr["inputs"])


def test_paid_scores_need_a_judge_and_a_ledger(world):
    with pytest.raises(SystemExit, match="judge"):
        score.main(_argv(world, scores="quality"), client_factory=_no_client)
    with pytest.raises(SystemExit, match="ledger"):
        score.main(_argv(world, "--judge", "j1=openrouter:m", scores="quality"), client_factory=_factory())


def test_llm_stop_exceptions_are_the_run_stops():
    assert {llm.BudgetExceeded, llm.SpendUnknown, llm.ProviderStop} <= set(score.STOPS)


def test_every_summary_key_is_on_the_privacy_allow_list():
    import scan_private
    assert score.NEW_RESULT_KEYS <= scan_private.RESULT_KEYS
    assert not (score.NEW_RESULT_KEYS & scan_private.PRIVATE_KEYS)


# ---- stops, resume fingerprint, filters ---------------------------------------------------------------------------


@pytest.mark.parametrize("scores, stop", [("facts", llm.ProviderStop),
                                          ("facts", llm.SpendUnknown),
                                          ("support", llm.ProviderStop),
                                          ("facts", llm.BudgetExceeded)])
def test_a_stopped_judge_is_never_called_again(world, scores, stop):
    # run.attempt_record and citations.judge_support catch the stop and retry; the judge must not be called again
    assert score.main(_paid(world, scores=scores), client_factory=_factory(stop_on=1, stop=stop)) == 1
    s = json.loads(world["out"].read_text())
    assert stop.__name__ in s["stopped_early"]
    (j,) = FakeJudge.made
    assert len(j.attempted) == 1
    saved = _units(world) if (world["priv"] / "units.jsonl").exists() else []
    assert not [u for u in saved if u["score"] == scores and u["judge"] == "j1"
                and (u["result"].get("items") or u["result"].get("judgments"))]


def test_resume_refuses_other_inputs(world):
    assert score.main(_argv(world), client_factory=_no_client) == 0
    fp = json.loads((world["priv"] / score.FINGERPRINT).read_text())
    assert fp["filter"] == {"ids": None, "only_attempt": None} and len(fp["golden_set_sha256"]) == 64
    names = world["tmp"] / "docs.json"
    names.write_text(json.dumps(["Synthetic Handbook"]))
    for extra in (["--doc-names", str(names)], ["--ids", "q1"], ["--only-attempt", "1"],
                  ["--node-kinds", "jira"], ["--domain-assistant", "A", "--domain-operator", "B"],
                  ["--reasoning-effort", "high"]):
        with pytest.raises(SystemExit, match="other inputs"):
            score.main(_argv(world, *extra), client_factory=_no_client)
    # an expected-sources file the saved units were not scored on is refused too
    with pytest.raises(SystemExit, match="expected_sources"):
        score.main(_argv(world, "--expected-sources", _sources(world)), client_factory=_no_client)
    # so is a changed golden set
    case = Path(world["bundle"]) / "q1.json"
    case.write_text(json.dumps({**CASES["q1"], "answer": "Another answer."}))
    with pytest.raises(SystemExit, match="bundle_sha256"):
        score.main(_argv(world), client_factory=_no_client)
    case.write_text(json.dumps(CASES["q1"]))
    assert score.main(_argv(world), client_factory=_no_client) == 0  # the same inputs resume


def test_resume_judges_may_be_added_but_not_changed(world):
    assert score.main(_paid(world, scores="facts"), client_factory=_factory()) == 0
    two = _paid(world, "--judge", "j2=openrouter:fake/other", "--facts-judge", "j1", scores="facts")
    assert score.main(two, client_factory=_factory()) == 0
    fp = json.loads((world["priv"] / score.FINGERPRINT).read_text())
    assert set(fp["judges"]) == {"j1", "j2"}
    swapped = _argv(world, "--judge", "j1=openai-direct:fake/model", "--ledger", str(world["ledger"]), "--budget", "10",
                    scores="facts")
    with pytest.raises(SystemExit, match="judges.j1"):
        score.main(swapped, client_factory=_factory())


def test_units_without_a_fingerprint_are_refused(world):
    assert score.main(_argv(world), client_factory=_no_client) == 0
    (world["priv"] / score.FINGERPRINT).unlink()
    with pytest.raises(SystemExit, match="no inputs_fingerprint.json"):
        score.main(_argv(world), client_factory=_no_client)


def test_unknown_ids_are_refused_and_the_filter_is_recorded(world):
    with pytest.raises(SystemExit, match="not in the golden set"):
        score.main(_argv(world, "--ids", "q1,q9"), client_factory=_no_client)
    with pytest.raises(SystemExit, match="--ids"):
        score.main(_argv(world, "--ids", ","), client_factory=_no_client)
    assert score.main(_argv(world, "--ids", "q2,q1", "--only-attempt", "1"), client_factory=_no_client) == 0
    rr = json.loads(world["out"].read_text())["run_record"]
    assert rr["filter"] == {"ids": ["q1", "q2"], "only_attempt": 1}
    assert rr["node_kinds"] == sorted(score.citations.DEFAULT_NODE_KINDS)
    assert not scan_private.check_result(rr)


def test_quality_subset_drops_an_item_with_an_unjudged_attempt(world):
    # arms in the order ar, gb; stop on the third rubric call: ar q1#1 and gb q1#1 are judged, gb q1#2 is not.
    # The old rule ("at least one scored attempt per arm") kept q1; every attempt must be scored, so it leaves.
    argv = _paid(world, scores="quality")
    i, j = argv.index(f"gb=golden-bench:{world['gb']}"), argv.index(f"ar=archi:{world['ar']}")
    argv[i], argv[j] = argv[j], argv[i]
    assert score.main(argv, client_factory=_factory(stop_on=3)) == 1
    q = json.loads(world["out"].read_text())["quality"]
    assert (q["subset_size"], q["items_total"]) == (0, 2)
    counts = {c["arm"]: c for c in q["counts"]}
    # gb q1#2 (the stopped call) and gb q2 (a failed attempt whose unit comes after it) are unjudged
    assert counts["gb"]["unjudged"] == 2 and counts["ar"]["unjudged"] == 0


# ---- reuse of stored golden-bench verdicts -----------------------------------------------------------------------

#: Atom outcomes the synthetic run's judge returned, per (item, attempt); the failed attempt has none.
STORED = {("q1", 1): OUTCOMES[GB_A1], ("q1", 2): {}}


def _store_verdicts(w, *, without=()):
    """Rewrite the world's golden-bench records as run.attempt_record writes them (judgments, score, outcomes).
    Records in `without` keep no verdict fields."""
    qs = {q["id"]: q for q in cases.load_adapter(w["cfg"]).load(w["bundle"])}
    path = Path(w["gb"]) / "records.jsonl"
    out = []
    for rec in [json.loads(x) for x in path.read_text().splitlines()]:
        key, q = (rec["qid"], rec["attempt"]), qs[rec["qid"]]
        if key not in without:
            rec.update(judgments=None, score=None, required_outcomes=None, judge_cost=0.01)
            if rec["answer"]["failure"]:
                rec["score"] = judge_mod.failed_score(q)
            else:
                js = [{"atom_id": a["id"], "outcome": STORED[key].get(a["id"], "entailed"), "rationale": "r"}
                      for a in q["atoms"]]
                rec.update(judgments=js, score=judge_mod.score(q, js),
                           required_outcomes=run_mod.required_outcomes(q, js))
        out.append(rec)
    _write_jsonl(path, out)
    return out


def _result_rows(w) -> list[dict]:
    """run.py's per-attempt `questions` rows for the world's current records (the fields run._summarize_question
    takes from a record's verdict), in record order."""
    rows = []
    for rec in [json.loads(x) for x in (Path(w["gb"]) / "records.jsonl").read_text().splitlines()]:
        rows.append({"qid": rec["qid"], "attempt": rec["attempt"], "failure": rec["answer"]["failure"],
                     "scored": rec.get("score") is not None, "evaluation_failed": rec.get("evaluation_failed"),
                     "required_outcomes": rec.get("required_outcomes") or {}, "tool_calls": 1,
                     **(rec.get("score") or run_mod._UNSCORED)})
    return rows


def _run_result(w, *, model="fake/model", prompt=judge_mod.PROMPT_SOURCE_SHA256, run_id="run-g", judge=True,
                bundle=None, rows=None, name="run-g.json", resume_legacy=False):
    """run.py's --out result for the synthetic run: ids, the run record and the per-attempt rows (by default the
    rows the current records give)."""
    rr = {"run_id": run_id, "bundle_sha256": bundle or _golden_sha(w)}
    if judge:
        rr["judge"] = {"model": model, "reasoning_effort": "medium", "prompt_version": judge_mod.PROMPT_VERSION,
                       "prompt_source_sha256": prompt, "tries": run_mod.JUDGE_TRIES}
    if resume_legacy:
        rr["resume_legacy"] = True
    d = {"run_id": run_id, "run_record": rr}
    if rows is not False:
        d["questions"] = _result_rows(w) if rows is None else rows
    path = w["tmp"] / "results" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(d))
    return str(path)


def _archi_profile(w, *, provider="fake", model="model", body=None):
    """The evaluator_profile.resolved.yaml `archi eval qa` writes (the shape of an Archi run folder)."""
    text = body if body is not None else (
        "version: 1\nqa:\n  atoms_extractor:\n    provider: other\n    model: extractor\n    timeout: 300\n"
        f"  evaluator:\n    provider: {provider}\n    model: {model}  # the judge\n    timeout: 300\n")
    (Path(w["ar"]) / score.ARCHI_EVALUATOR).write_text(text)


def _reuse(w, *extra, judge="j1=openrouter:fake/model", result=True, arms=("gb",), scores="facts"):
    argv = []
    if "gb" in arms:
        argv += ["--run", f"gb=golden-bench:{w['gb']}"]
    if "ar" in arms:
        argv += ["--run", f"ar=archi:{w['ar']}"]
    argv += ["--eval", "t", "--run-id", "score-t", "--bundle", w["bundle"], "--loader", w["cfg"], "--scores", scores,
             "--reuse-verdicts", "--reasoning-effort", "medium", "--private-dir", str(w["priv"]), "--out", str(w["out"])]
    if judge:
        argv += ["--judge", judge]
    if result:
        argv += ["--run-result", f"gb={_run_result(w) if result is True else result}"]
    return argv + list(extra)


def _headline_of_records(records) -> dict:
    """run.headline over the records, with the fields run._summarize_question gives it."""
    rows = [{"qid": r["qid"], "attempt": r["attempt"], "failure": r["answer"]["failure"],
             "scored": r.get("score") is not None, **(r.get("score") or run_mod._UNSCORED)} for r in records]
    return run_mod.headline(rows)


def test_reuse_golden_bench_verdicts_makes_no_call_and_equals_run_headline(world):
    records = _store_verdicts(world)
    assert score.main(_reuse(world), client_factory=_no_client) == 0
    assert not world["ledger"].exists()
    s = json.loads(world["out"].read_text())
    facts = _arm(s, "gb")["facts"]
    assert facts["judge"] == score.REUSED_GB
    want = _headline_of_records(records)
    assert facts["headline"] == want
    assert (want["correctness"], want["hallucination_rate"]) == (0.375, 0.5)
    assert facts["unjudged_attempts"] == 0 and facts["unjudged"] == 0
    units = [u for u in _units(world) if u["score"] == "facts"]
    assert len(units) == 3 and {(u["judge"], u["judge_model"]) for u in units} == {(score.REUSED_GB, "fake/model")}
    rr = s["run_record"]
    src = rr["inputs"][0]["judge"]
    assert (src["model"], src["prompt_source_sha256"], src["run_id"]) == ("fake/model",
                                                                         judge_mod.PROMPT_SOURCE_SHA256, "run-g")
    assert len(src["sha256"]) == 64 and rr["reuse_verdicts"] is True
    fp = json.loads((world["priv"] / score.FINGERPRINT).read_text())
    assert fp["reuse_verdicts"]["gb"]["sha256"] == src["sha256"]
    assert not scan_private.check_result(rr)


@pytest.mark.parametrize("judge, match", [("j1=openrouter:other/model", "another judge"),
                                          ("j1=openai-direct:fake/model", "another judge")])
def test_reuse_refuses_another_judge_model(world, judge, match):
    _store_verdicts(world)
    with pytest.raises(SystemExit, match=match):
        score.main(_reuse(world, judge=judge), client_factory=_no_client)
    assert not world["priv"].exists() and not world["out"].exists()


def test_reuse_refuses_another_judge_prompt(world):
    _store_verdicts(world)
    with pytest.raises(SystemExit, match="prompt digest"):
        score.main(_reuse(world, result=_run_result(world, prompt="000000000000")), client_factory=_no_client)
    assert not world["priv"].exists()


def test_reuse_refuses_a_missing_or_foreign_run_record(world):
    _store_verdicts(world)
    with pytest.raises(SystemExit, match="needs --run-result"):
        score.main(_reuse(world, result=False), client_factory=_no_client)
    with pytest.raises(SystemExit, match="no run result"):
        score.main(_reuse(world, result=str(world["tmp"] / "absent.json")), client_factory=_no_client)
    with pytest.raises(SystemExit, match="no run_record.judge"):
        score.main(_reuse(world, result=_run_result(world, judge=False)), client_factory=_no_client)
    with pytest.raises(SystemExit, match="is run 'run-x'"):
        score.main(_reuse(world, result=_run_result(world, run_id="run-x")), client_factory=_no_client)
    with pytest.raises(SystemExit, match="another golden set"):
        score.main(_reuse(world, result=_run_result(world, bundle="0" * 64)), client_factory=_no_client)
    with pytest.raises(SystemExit, match="needs the facts judge"):
        score.main(_reuse(world, judge=None), client_factory=_no_client)
    assert not world["priv"].exists()


def test_reuse_attempt_without_a_stored_verdict_is_unjudged_not_rejudged(world):
    records = _store_verdicts(world, without={("q1", 2)})
    assert score.main(_reuse(world), client_factory=_no_client) == 0
    facts = _arm(json.loads(world["out"].read_text()), "gb")["facts"]
    assert facts["unjudged"] == 1 and facts["unjudged_attempts"] == 1
    want = _headline_of_records(records)
    assert facts["headline"] == want
    # q1: only attempt 1 (recall 0.5) is scored; q2's failed attempt 0 -> 0.25
    assert (want["correctness"], want["hallucination_rate"], want["answered_attempts"]) == (0.25, 1.0, 1)
    row = next(r for r in _rows(world) if (r["item_id"], r["attempt"]) == ("q1", 2))
    assert row["facts"] == {"score": None, "required_outcomes": None, "evaluation_failed": None,
                            "unjudged": score.NO_STORED_VERDICT}


def _archi_verdicts(w):
    rows = [json.loads(x) for x in (Path(w["ar"]) / "answers.jsonl").read_text().splitlines()]
    rows[1]["answer"] = "x"
    _write_jsonl(Path(w["ar"]) / "answers.jsonl", rows)
    _write_jsonl(Path(w["ar"]) / "evaluation_results.jsonl", [
        {"item_id": "q1", "status": "scored", "answer": AR_A1,
         "judgments": [{"atom_id": a, "outcome": "entailed", "rationale": "r"} for a in ("G1", "G2", "G3")]},
        {"item_id": "q2", "status": "evaluation_failed", "answer": "x", "judgments": None}])


def test_reuse_never_mixes_reused_and_new_judgments(world):
    _store_verdicts(world)
    # the archi arm has no stored verdicts: the run is refused, the arm is never judged instead
    with pytest.raises(SystemExit, match="evaluation_results"):
        score.main(_reuse(world, arms=("gb", "ar")), client_factory=_no_client)
    _archi_verdicts(world)
    # the archi verdicts' judge is unknown (no evaluator profile): refused, never mixed with the golden-bench judge
    with pytest.raises(SystemExit, match=f"no {score.ARCHI_EVALUATOR}"):
        score.main(_reuse(world, arms=("gb", "ar")), client_factory=_no_client)
    # the archi run's evaluator is another model than the golden-bench run's judge: refused
    _archi_profile(world, provider="openai", model="gpt-other")
    with pytest.raises(SystemExit, match="evaluator is openai/gpt-other"):
        score.main(_reuse(world, arms=("gb", "ar")), client_factory=_no_client)
    assert not world["priv"].exists()
    # both arms' stored judge is the facts judge: reused, one judge across arms
    _archi_profile(world)
    assert score.main(_reuse(world, arms=("gb", "ar")), client_factory=_no_client) == 0
    s = json.loads(world["out"].read_text())
    assert {a["arm"]: a["facts"]["judge"] for a in s["arms"]} == {"gb": score.REUSED_GB, "ar": score.REUSED}
    assert [i["judge"]["path_name"] for i in s["run_record"]["inputs"]] == ["run-g.json", "evaluation_results.jsonl"]
    assert {i["judge"]["model"] for i in s["run_record"]["inputs"]} == {"fake/model"}
    assert {(u["arm"], u["judge_model"]) for u in _units(world) if u["score"] == "facts"} == {
        ("gb", "fake/model"), ("ar", "fake/model")}
    # a private dir holding newly judged facts cannot be resumed with reused verdicts (or the other way round)
    fresh = _paid(world, scores="facts")
    fresh[fresh.index("--private-dir") + 1] = str(world["tmp"] / "priv-fresh")
    assert score.main(fresh, client_factory=_factory()) == 0
    reused = _reuse(world)
    reused[reused.index("--private-dir") + 1] = str(world["tmp"] / "priv-fresh")
    with pytest.raises(SystemExit, match="reuse_verdicts"):
        score.main(reused, client_factory=_no_client)


def test_run_result_needs_reuse_and_a_golden_bench_arm(world):
    _store_verdicts(world)
    with pytest.raises(SystemExit, match="only with --reuse-verdicts"):
        score.main(_argv(world, "--run-result", f"gb={_run_result(world)}"), client_factory=_no_client)
    with pytest.raises(SystemExit, match="not a golden-bench arm"):
        score.main(_reuse(world, "--run-result", f"ar={_run_result(world)}", arms=("gb", "ar")),
                   client_factory=_no_client)


def test_run_result_needs_the_facts_score(world):
    _store_verdicts(world)
    with pytest.raises(SystemExit, match="only for the facts score"):
        score.main(_reuse(world, scores="citations"), client_factory=_no_client)
    assert not world["priv"].exists()


def test_reuse_refuses_a_result_that_does_not_match_the_records(world):
    records = _store_verdicts(world)
    rows = _result_rows(world)

    def refused(result, match):
        with pytest.raises(SystemExit, match=match):
            score.main(_reuse(world, result=result), client_factory=_no_client)
        assert not world["priv"].exists() and not world["out"].exists()

    # a result with no per-attempt rows cannot be bound to the records
    refused(_run_result(world, rows=False), "no per-attempt rows")
    # another run's result under the same folder name: one attempt's recall differs
    other = [dict(r) for r in rows]
    other[0]["required_entailed"] += 1
    refused(_run_result(world, rows=other), r"gb: q1#1 differs .*required_entailed")
    # an attempt the result has and the records do not, and the other way round
    refused(_run_result(world, rows=[*rows, {**rows[0], "attempt": 3}]), r"has q1#3, the records do not")
    refused(_run_result(world, rows=rows[:2]), r"the records have q2#1, run-g.json does not")
    refused(_run_result(world, rows=[*rows, rows[0]]), r"q1#1 twice")
    # a resume rewrote q1#2 with another judge's verdict after the result was written (the last record wins)
    result = _run_result(world)
    q = {c["id"]: c for c in cases.load_adapter(world["cfg"]).load(world["bundle"])}["q1"]
    js = [{"atom_id": a["id"], "outcome": "contradicted", "rationale": "r"} for a in q["atoms"]]
    resumed = {**records[1], "judgments": js, "score": judge_mod.score(q, js),
               "required_outcomes": run_mod.required_outcomes(q, js)}
    with (Path(world["gb"]) / "records.jsonl").open("a") as f:
        f.write(json.dumps(resumed) + "\n")
    refused(result, r"gb: q1#2 differs between run-g.json and the records \(required_outcomes")


#: The judge run.py writes on each record it judges, for the facts judge `j1=openrouter:fake/model` at medium effort.
RECORD_JUDGE = {"model": "fake/model", "reasoning_effort": "medium",
                "prompt_source_sha256": judge_mod.PROMPT_SOURCE_SHA256}


def _name_judges(w, judges: dict | None = None) -> list[dict]:
    """Write `judge` on the world's records as run.py does (null on the failed attempt); `judges` overrides it
    per (item, attempt). The per-attempt result rows do not depend on it."""
    path = Path(w["gb"]) / "records.jsonl"
    out = []
    for rec in [json.loads(x) for x in path.read_text().splitlines()]:
        key = (rec["qid"], rec["attempt"])
        rec["judge"] = None if rec["answer"]["failure"] else dict(RECORD_JUDGE)
        if judges and key in judges:
            rec["judge"] = judges[key]
        out.append(rec)
    _write_jsonl(path, out)
    return out


def test_reuse_accepts_records_that_name_the_facts_judge(world):
    _store_verdicts(world)
    records = _name_judges(world)
    assert score.main(_reuse(world), client_factory=_no_client) == 0
    assert _arm(json.loads(world["out"].read_text()), "gb")["facts"]["headline"] == _headline_of_records(records)


@pytest.mark.parametrize("field, value", [("model", "other/model"), ("reasoning_effort", "high"),
                                          ("prompt_source_sha256", "f" * 64)])
def test_reuse_refuses_a_mixed_judge_records_file_that_matches_its_result(world, field, value):
    _store_verdicts(world)
    _name_judges(world, {("q1", 2): {**RECORD_JUDGE, field: value}})
    result = _run_result(world)  # the result's rows are the records' rows: the cross-check alone would pass
    with pytest.raises(SystemExit, match=rf"gb: q1#2 was judged by .*{value}.*not reused, even when it gives"):
        score.main(_reuse(world, result=result), client_factory=_no_client)
    assert not world["priv"].exists() and not world["out"].exists()


def test_reuse_refuses_an_answered_record_whose_judge_is_null(world):
    _store_verdicts(world)
    _name_judges(world, {("q1", 1): None})
    with pytest.raises(SystemExit, match="gb: q1#1 was answered but its record names no judge"):
        score.main(_reuse(world), client_factory=_no_client)
    assert not world["priv"].exists()


def test_reuse_refuses_a_run_that_resumed_into_legacy_records(world):
    """A run resumed with --resume-legacy mixes records that name the judge with records that do not; the legacy
    ones' judge cannot be verified, so the arm is refused and must be re-judged."""
    _store_verdicts(world)
    records = _name_judges(world)
    for rec in records[:2]:  # q1#1 and q1#2 predate the judge field; q2#1 was judged after the resume
        rec.pop("judge")
    _write_jsonl(Path(world["gb"]) / "records.jsonl", records)
    assert ["judge" in r for r in records] == [False, False, True]
    with pytest.raises(SystemExit, match=r"gb: run-g.json says the run resumed into legacy records .*Re-judge"):
        score.main(_reuse(world, result=_run_result(world, resume_legacy=True)), client_factory=_no_client)
    assert not world["priv"].exists() and not world["out"].exists()
    # control: the same records under a result without the flag are reused (the result cross-check vouches)
    assert score.main(_reuse(world), client_factory=_no_client) == 0


def test_archi_reuse_needs_a_matching_evaluator(world):
    _archi_verdicts(world)
    argv = ["--run", f"ar=archi:{world['ar']}", "--eval", "t", "--run-id", "score-t", "--bundle", world["bundle"],
            "--loader", world["cfg"], "--scores", "facts", "--reuse-verdicts", "--private-dir", str(world["priv"]),
            "--out", str(world["out"])]
    judge = ["--judge", "j1=openrouter:fake/model"]
    with pytest.raises(SystemExit, match=f"no {score.ARCHI_EVALUATOR}"):
        score.main(argv + judge, client_factory=_no_client)
    _archi_profile(world)
    # no facts judge named: the evaluator cannot be checked, so the verdicts are not reused
    with pytest.raises(SystemExit, match="needs the facts judge"):
        score.main(argv, client_factory=_no_client)
    for spec in ("j1=openrouter:fake/other", "j1=openai-direct:fake/model"):
        with pytest.raises(SystemExit, match="another judge"):
            score.main(argv + ["--judge", spec], client_factory=_no_client)
    _archi_profile(world, body="version: 1\nqa:\n  atoms_extractor:\n    provider: fake\n    model: model\n")
    with pytest.raises(SystemExit, match="no qa.evaluator provider and model"):
        score.main(argv + judge, client_factory=_no_client)
    assert not world["priv"].exists()
    _archi_profile(world)
    assert score.main(argv + judge, client_factory=_no_client) == 0
    rr = json.loads(world["out"].read_text())["run_record"]
    src = rr["inputs"][0]["judge"]
    assert src == {"path_name": "evaluation_results.jsonl", "sha256": src["sha256"], "model": "fake/model"}
    assert not scan_private.check_result(rr)


# ---- expected sources from a separate file -----------------------------------------------------------------------

def _gold_bytes(w) -> dict:
    return {f.name: f.read_bytes() for f in sorted(Path(w["bundle"]).iterdir())}


def test_expected_sources_file_is_the_only_source_and_is_recorded(world):
    gold = _gold_bytes(world)
    path = _sources(world, {"q1": ["Guide.md"], "q2": []})
    assert score.main(_argv(world, "--expected-sources", path), client_factory=_no_client) == 0
    s = json.loads(world["out"].read_text())
    # the golden-bench arm: found in q1#1, not in q1#2; q2 lists none (not applicable)
    assert _arm(s, "gb")["citations"]["expected_sources"] == {"recall_mean": 0.5, "applicable": 2,
                                                              "unavailable": 0, "not_applicable": 1}
    rr = s["run_record"]
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert rr["expected_sources"] == {"path_name": "expected_sources.json", "sha256": sha, "version": "v1",
                                      "owner": "synthetic owner"}
    assert rr["expected_sources_items"] == 1
    fp = json.loads((world["priv"] / score.FINGERPRINT).read_text())
    assert fp["expected_sources_file"] == {"sha256": sha, "version": "v1", "owner": "synthetic owner"}
    assert not scan_private.check_result(rr)
    assert _gold_bytes(world) == gold  # the golden set is never written


def test_without_the_file_every_item_is_not_applicable(world):
    # q1's case file carries a `sources` list: the gold is never read for expected sources
    assert score.main(_argv(world), client_factory=_no_client) == 0
    s = json.loads(world["out"].read_text())
    for arm in ("gb", "ar"):
        e = _arm(s, arm)["citations"]["expected_sources"]
        assert (e["applicable"], e["recall_mean"]) == (0, None) and e["not_applicable"] == _arm(s, arm)["attempts"]
    assert s["run_record"]["expected_sources"] is None and s["run_record"]["expected_sources_items"] == 0


def test_expected_sources_file_for_another_golden_set_is_refused(world):
    with pytest.raises(SystemExit, match="another golden set"):
        score.main(_argv(world, "--expected-sources", _sources(world, golden_set_sha256="0" * 64)),
                   client_factory=_no_client)
    assert not world["priv"].exists()


def test_expected_sources_with_unknown_ids_is_refused(world):
    with pytest.raises(SystemExit, match=r"not in the golden set: \['q9'\]"):
        score.main(_argv(world, "--expected-sources", _sources(world, {"q1": ["Guide.md"], "q9": ["X"]})),
                   client_factory=_no_client)


@pytest.mark.parametrize("names, match", [([""], "non-empty single-line"), (["  "], "non-empty single-line"),
                                          (["a\nb"], "non-empty single-line"), ([3], "non-empty single-line"),
                                          ("Guide.md", "non-empty single-line"),
                                          (["Guide.md", "GUIDE.md"], "twice"),
                                          ([" Guide.md"], "leading or trailing whitespace"),
                                          (["Guide.md\t"], "leading or trailing whitespace")])
def test_expected_source_names_are_checked(world, names, match):
    with pytest.raises(SystemExit, match=match):
        score.main(_argv(world, "--expected-sources", _sources(world, {"q1": names})), client_factory=_no_client)


@pytest.mark.parametrize("over, match", [({"version": ""}, "version"), ({"owner": "a\nb"}, "owner"),
                                         ({"version": "v 1"}, "version must match"),
                                         ({"version": "../v1"}, "version must match"),
                                         ({"version": "v" * 33}, "version must match"),
                                         ({"version": 1}, "version must match"),
                                         ({"owner": "one two three four five"}, "at most 4 words"),
                                         ({"owner": "x" * 61}, "60 characters"),
                                         ({"owner": "docs/guide"}, "team or a person"),
                                         ({"owner": "ops@example"}, "team or a person"),
                                         ({"owner": "Guide.md"}, "team or a person"),
                                         ({"owner": "see: ticket"}, "team or a person"),
                                         ({"owner": " ops team"}, "team or a person"),
                                         ({"extra": 1}, "exactly the keys"), ({"items": []}, "items must be")])
def test_expected_sources_file_shape_is_checked(world, over, match):
    with pytest.raises(SystemExit, match=match):
        score.main(_argv(world, "--expected-sources", _sources(world, **over)), client_factory=_no_client)


def test_a_config_naming_in_gold_expected_sources_is_refused(world):
    cfg = Path(world["cfg"])
    cfg.write_text(json.dumps({**CONFIG, "fields": {**CONFIG["fields"], "expected_sources": "sources"}}))
    with pytest.raises(SystemExit, match="never from the golden set"):
        score.main(_argv(world), client_factory=_no_client)


def test_reuse_refuses_other_reasoning_effort(world):
    argv = _reuse(world)
    argv[argv.index("--reasoning-effort") + 1] = "high"
    with pytest.raises(SystemExit, match="reasoning effort"):
        score.main(argv, client_factory=_no_client)


def test_judge_agreement_on_hand_built_rows():
    def row(arm, item, judge, scores, status="scored"):
        return {"arm": arm, "item": item, "attempt": 1, "judge": judge, "status": status,
                **dict(zip(("relevance", "completeness", "specificity", "helpfulness"), scores))}
    rows = [row("a", "q1", "x", (5, 5, 5, 5)), row("a", "q1", "y", (4, 3, 5, 5)),   # y lower by 0.75
            row("a", "q2", "x", (2, 2, 2, 2)), row("a", "q2", "y", (3, 2, 2, 2)),   # y higher by 0.25
            row("a", "q3", "x", (4, 4, 4, 4)), row("a", "q3", "y", (None,) * 4, status="judge_failed")]
    (ag,) = score.judge_agreement(rows, ["x", "y"])
    assert (ag["pairs"], ag["mean_diff"], ag["within_1"], ag["exact"]) == (2, -0.25, 0.875, 0.625)
    assert score.judge_agreement(rows, ["x"]) == []


def test_every_arm_is_compared_with_the_first_with_both_views(world):
    assert score.main(_paid(world, scores="facts,citations"), client_factory=_factory()) == 0
    s = json.loads(world["out"].read_text())
    (c,) = s["comparisons"]
    assert (c["a"], c["b"]) == ("gb", "ar")
    # gb: q1 0.75, q2 0 (failed); ar: q1 1.0, q2 1.0 (empty answer judged; every atom entailed by the fake)
    allq = c["all_questions"]
    assert allq["questions"] == 2 and allq["difference"] == round(((1 - 0.75) + (1 - 0)) / 2, 4)
    assert allq["ci95"][0] <= allq["difference"] <= allq["ci95"][1]
    assert c["no_overflow"]["questions"] == 2  # no arm overflowed
    assert not scan_private.check_result(s)
