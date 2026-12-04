"""Answer-only runs (run.py --judge-after) and the agent worker limits.

No network beyond loopback and no model: the answering model and the judges are fake clients, and the golden set is
a synthetic json_cases set. All text is synthetic.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

import eval_config as ec
import llm
import run
import scan_private
import score

JUDGE_AFTER = {"backend": "openrouter", "model": "openai/gpt-6-astra"}
ANSWER = "It frobs, per the synthetic guide."

CASES = {
    "q1": {"id": "q1", "question": "What does the synthetic flag frob do?", "answer": "It frobs.",
           "atoms": [{"id": "A1", "text": "it frobs", "required": True},
                     {"id": "A2", "text": "an optional synthetic fact", "required": False}]},
    "q2": {"id": "q2", "question": "Who owns the synthetic queue?", "answer": "Team B.",
           "atoms": [{"id": "B1", "text": "team b owns it", "required": True}]},
    "q3": {"id": "q3", "question": "Where is the synthetic log kept?", "answer": "In the vault.",
           "atoms": [{"id": "C1", "text": "the vault keeps it", "required": True}]},
}
CONFIG = {"glob": "*.json", "fields": {"id": "id", "question": "question", "reference_answer": "answer",
                                       "atoms": "atoms"}}

@pytest.fixture
def world(tmp_path):
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    for qid, c in CASES.items():
        (cases_dir / f"{qid}.json").write_text(json.dumps(c))
    cfg = tmp_path / "cases.json"
    cfg.write_text(json.dumps(CONFIG))
    return {"tmp": tmp_path, "cfg": str(cfg), "bundle": str(cases_dir), "priv": tmp_path / "priv",
            "out": tmp_path / "a1.json", "ledger": tmp_path / "ledger.jsonl"}


class Answerer:
    """Stands in for the harness's OpenRouter client: answers every question with ANSWER at no cost and refuses to
    judge (an answer-only run calls no judge)."""
    answers: list = []

    async def chat(self, messages, *, purpose, qid, **_):
        if purpose != "answer":
            raise AssertionError(f"an answer-only run called the model for {purpose!r}")
        Answerer.answers.append(qid)
        return {"role": "assistant", "content": ANSWER}, {"cost": 0.0}

    async def aclose(self):
        pass


@pytest.fixture
def answerer(monkeypatch):
    Answerer.answers = []
    monkeypatch.setattr(run.llm, "key_file_from_env", lambda: "unused")
    monkeypatch.setattr(run.llm, "Client", lambda *a, **k: Answerer())
    return Answerer


def _argv(w, *extra, run_id="a1"):
    return ["--bundle", w["bundle"], "--loader", w["cfg"], "--run-id", run_id, "--code-rev", "c",
            "--private-dir", str(w["priv"]), "--out", str(w["out"]), "--ledger", str(w["ledger"]), "--arm", "none",
            *extra]


def _run(w, *extra):
    asyncio.run(run._main(run._args(_argv(w, *extra))))
    return json.loads(w["out"].read_text())


def _records(w, run_id="a1"):
    return [json.loads(x) for x in (w["priv"] / run_id / "records.jsonl").read_text().splitlines()]


# ---- answer only: no judge call, $0, records marked unjudged -------------------------------------------------------

def test_answer_only_run_calls_no_judge(world, answerer):
    res = _run(world, "--judge-after", "openrouter:openai/gpt-6-astra", "--attempts", "2", "--ids", "q1,q2")
    recs = _records(world)
    assert sorted((r["qid"], r["attempt"]) for r in recs) == [("q1", 1), ("q1", 2), ("q2", 1), ("q2", 2)]
    for r in recs:  # answered, recorded in full, and not judged
        assert r["answer"]["answer"] == ANSWER and r["answer"]["failure"] is None
        assert (r["judge"], r["judge_after"], r["score"], r["judgments"]) == (None, JUDGE_AFTER, None, None)
        assert r["judge_cost"] == 0.0 and r["setup"]["backend"] == "harness"
    assert sorted(answerer.answers) == ["q1", "q1", "q2", "q2"]
    # the result says the answers wait for the judge; no score is made up from the rest
    hl = res["aggregate"]["headline"]
    assert (hl["correctness"], hl["hallucination_rate"], hl["static_recall"]) == (None, None, None)
    assert (hl["judge_pending_attempts"], hl["answered_attempts"], hl["attempts"]) == (4, 4, 4)
    agg = res["aggregate"]
    assert agg["judge_pending_attempts"] == agg["unjudged_attempts"] == 4
    assert agg["required_recall_mean"] is None and agg["all_correct"] is None and agg["correct"] is None
    assert agg["judge_cost_usd"] == 0.0
    assert all(q["correctness"] is None and q["judge_pending_attempts"] == 2 for q in res["per_question"])
    assert all(r["judge_pending"] is True and r["scored"] is False for r in res["questions"])
    rr = res["run_record"]
    assert rr["judge"] is None and rr["judge_after"] == JUDGE_AFTER and res["features"]["judge_after"] == JUDGE_AFTER
    # the new result keys are on scan_private's allow-list
    assert not [p for p in scan_private.check_result(res) if "judge_after" in p or "judge_pending" in p]


def test_answer_only_scores_a_failed_try_zero_and_leaves_an_answer_unscored():
    q = {"id": "q1", "atoms": [{**a, "answer_source": "doc"} for a in CASES["q1"]["atoms"]]}
    ledger = llm.Ledger(Path("/nonexistent/ledger.jsonl"), 1.0, 0.0, "x")
    base = {"calls": [], "llm_turns": [], "wall_ms": 5}
    failed = asyncio.run(run.attempt_record(None, q, {**base, "failure": "step_limit", "answer": "",
                                                      "stopped": "failed"}, 1, ledger,
                                            judge_after=JUDGE_AFTER, answerer={"model": "m"}))
    answered = asyncio.run(run.attempt_record(None, q, {**base, "failure": None, "answer": ANSWER,
                                                        "stopped": "answered"}, 2, ledger,
                                              judge_after=JUDGE_AFTER, answerer={"model": "m"}))
    assert failed["score"]["required_recall"] == 0.0 and failed["judge"] is None
    assert answered["score"] is None and answered["judge"] is None and answered["judge_after"] == JUDGE_AFTER
    rows = run.summary_rows([{**q, "category": "c"}], {("q1", 1): failed, ("q1", 2): answered}, 2)
    assert [r.get("judge_pending") for r in rows] == [None, True]
    assert run.headline(rows)["correctness"] is None and run.headline(rows)["judge_pending_attempts"] == 1
    assert run.question_table(rows)[0]["correctness"] is None  # not the failed try's 0 alone
    # a run with no pending answer (every try failed) still scores as before
    assert run.headline(rows[:1])["correctness"] == 0.0


def test_answer_only_resume_never_mixes_judged_and_unjudged_records(world, answerer):
    _run(world, "--judge-after", "openrouter:openai/gpt-6-astra", "--ids", "q1")
    # the same answer-only run again: every try is recorded, so nothing is answered again
    answerer.answers.clear()
    _run(world, "--judge-after", "openrouter:openai/gpt-6-astra", "--ids", "q1")
    assert answerer.answers == []
    with pytest.raises(SystemExit, match="comes from an answer-only run"):  # an in-line judging run
        _run(world, "--ids", "q1")
    with pytest.raises(SystemExit, match="expects judge"):  # another expected judge
        _run(world, "--judge-after", "openrouter:openai/gpt-6-sol", "--ids", "q1")
    rec = _records(world)[0]
    rec.pop("judge_after")
    rec["judge"] = {"model": "openai/gpt-6-astra", "reasoning_effort": None, "prompt_source_sha256": "x"}
    (world["priv"] / "a1" / "records.jsonl").write_text(json.dumps(rec) + "\n")
    with pytest.raises(SystemExit, match="was judged in-line"):
        _run(world, "--judge-after", "openrouter:openai/gpt-6-astra", "--ids", "q1")


@pytest.mark.parametrize("extra, match", [
    (["--judge-after", "openrouter"], "BACKEND:MODEL"),
    (["--judge-after", "api:gpt-6-astra"], "BACKEND:MODEL"),
    (["--judge-after", "openrouter:openai/gpt-6-astra", "--judge-model", "openai/gpt-6-astra"], "drop --judge-model"),
])
def test_bad_judge_after_flags_are_refused(world, extra, match, capsys):
    with pytest.raises(SystemExit):
        run._args(_argv(world, *extra))
    assert match in capsys.readouterr().err


class EntailingJudge:
    """A facts judge client that entails every atom and writes no cost."""

    def __init__(self, spec, ledger):
        self.spec, self.calls = spec, []

    async def chat(self, messages, *, purpose, qid, **_):
        assert purpose == "judge"
        self.calls.append(qid)
        atoms = json.loads(messages[-1]["content"])["gold_atoms"]
        return {"content": json.dumps({"judgments": [{"atom_id": a["id"], "outcome": "entailed", "rationale": "r"}
                                                     for a in atoms]})}, {"prompt_tokens": 10, "completion_tokens": 2}


def _score_argv(w, *extra):
    return ["--run", f"agent=golden-bench:{w['priv'] / 'a1'}", "--eval", "t", "--run-id", "s1",
            "--bundle", w["bundle"], "--loader", w["cfg"], "--scores", "facts",
            "--judge", "astra=openrouter:openai/gpt-6-astra", "--ledger", str(w["tmp"] / "score-ledger.jsonl"),
            "--budget", "1", "--private-dir", str(w["tmp"] / "spriv"), "--out", str(w["tmp"] / "s1.json"), *extra]


def test_score_judges_answer_only_records(world, answerer):
    _run(world, "--judge-after", "openrouter:openai/gpt-6-astra", "--ids", "q1,q2")
    made = []

    def factory(spec, ledger):
        made.append(EntailingJudge(spec, ledger))
        return made[-1]

    assert score.main(_score_argv(world), client_factory=factory) == 0
    s = json.loads((world["tmp"] / "s1.json").read_text())
    facts = next(a for a in s["arms"] if a["arm"] == "agent")["facts"]
    assert facts["judge"] == "astra" and facts["unjudged_attempts"] == 0
    assert facts["headline"]["correctness"] == 1.0 and facts["headline"]["questions"] == 2
    assert sorted(made[0].calls) == ["q1", "q2"]  # each answer judged once
    assert s["spend_usd_this_invocation"] == 0.0 and s["stopped_early"] is None


def test_reuse_verdicts_refuses_an_answer_only_run_by_name(world, answerer):
    _run(world, "--judge-after", "openrouter:openai/gpt-6-astra", "--ids", "q1")

    def no_client(spec, ledger):
        raise AssertionError("a refused run built a judge client")

    with pytest.raises(SystemExit, match="is an answer-only run .*holds no verdicts"):
        score.main(_score_argv(world, "--reuse-verdicts", "--run-result", f"agent={world['out']}"),
                   client_factory=no_client)
    records = score.load_gb_verdicts(score.parse_run(f"agent=golden-bench:{world['priv'] / 'a1'}"))
    spec = score.parse_judge("astra=openrouter:openai/gpt-6-astra")
    with pytest.raises(SystemExit, match="comes from an answer-only run"):
        score.check_records_judge(score.parse_run(f"agent=golden-bench:{world['priv'] / 'a1'}"), records, spec, None)


# ---- eval.toml: answer.judge -----------------------------------------------------------------------------------

TOML = '''schema = "okg-eval/1"
eval = "t-eval"
deployment = "cms"
owner = "test team"
changes_log = "CHANGES.md"

[golden_set]
loader = "golden"
path = "gold.zip"

[answer]
system_prompt = "prompt.md"
okg_mode = "off"
leakage_guard = false
'''
SPEND = '''
[spend]
ledger = "ledger.jsonl"
run_cap_usd = 5.0
run_reserve_usd = 0.5
score_budget_usd = 3.0
'''
DIRECT_VARIANT = '''
[variants.direct]
description = "the harness answers; judged afterwards by luna through OpenAI's API"
judge = "after"
facts_judge = {name = "luna", backend = "openai-direct", model = "gpt-6-luna", reasoning_effort = "xhigh"}
'''


@pytest.fixture
def cfgdir(tmp_path):
    (tmp_path / "CHANGES.md").write_text("| X1 | none |\n")
    (tmp_path / "prompt.md").write_text("You answer.\n")
    return tmp_path


def _toml(d, answer_extra="", rest=""):
    p = d / "eval.toml"
    p.write_text(TOML + answer_extra + SPEND + rest)
    return p


def test_answer_judge_after_emits_judge_after_and_no_judge_flags(cfgdir):
    argv = ec.run_argv(ec.load(_toml(cfgdir, 'judge = "after"\n')), "none", False, False)
    assert argv[argv.index("--judge-after") + 1] == "openrouter:openai/gpt-6-astra"  # the standard facts judge
    assert "--judge-model" not in argv and "--judge-effort" not in argv
    inline = ec.run_argv(ec.load(_toml(cfgdir)), "none", False, False)
    assert "--judge-after" not in inline and inline[inline.index("--judge-model") + 1] == "openai/gpt-6-astra"
    v = ec.load(_toml(cfgdir, rest=DIRECT_VARIANT)).with_variant("direct")
    argv = ec.run_argv(v, "none", False, False)
    assert argv[argv.index("--judge-after") + 1] == "openai-direct:gpt-6-luna"
    assert argv[argv.index("--judge-effort") + 1] == "xhigh"
    assert v.record()["variant"]["overrides"]["answer.judge"] == "after"
    sargv = ec.score_argv(v)
    assert "luna=openai-direct:gpt-6-luna" in sargv and sargv[sargv.index("--facts-judge") + 1] == "luna"


def test_bad_answer_judge_settings_are_refused(cfgdir):
    with pytest.raises(SystemExit, match='answer.judge must be "inline"'):
        ec.load(_toml(cfgdir, 'judge = "later"\n'))
    with pytest.raises(SystemExit, match='judge must be "inline" or "after"'):
        ec.load(_toml(cfgdir, rest='\n[variants.x]\ndescription = "a b c"\njudge = "never"\n'))
    # an openai-direct facts judge with in-line judging: run.py cannot call it
    v = ec.load(_toml(cfgdir, rest=DIRECT_VARIANT.replace('judge = "after"\n', ""))).with_variant("direct")
    with pytest.raises(SystemExit, match="OpenRouter only"):
        ec.run_argv(v, "none", False, False)
    # the config sets --judge-after: the command line may not
    with pytest.raises(SystemExit, match="--judge-after is set by the config"):
        ec.expand(["--config", str(_toml(cfgdir, 'judge = "after"\n')), "--judge-after", "openrouter:x"], "run",
                  arm_info=run._arm_info)


def test_run_takes_answer_only_from_the_config(cfgdir):
    a = run._args(["--config", str(_toml(cfgdir, rest=DIRECT_VARIANT)), "--variant", "direct", "--arm", "none",
                   "--run-id", "r", "--code-rev", "c", "--private-dir", str(cfgdir), "--out", str(cfgdir / "o.json")])
    assert run.judge_after_of(a) == {"backend": "openai-direct", "model": "gpt-6-luna", "reasoning_effort": "xhigh"}
    assert a.judge_model is None and a.backend == "harness"


# ---- agent backends answer one try at a time ---------------------------------------------------------------------

@pytest.mark.parametrize("extra, match", [
    (["--backend", "pi", "--workers", "2"], "one try at a time per key"),
    (["--backend", "archi", "--workers", "2"], "one try at a time per key"),
])
def test_agent_worker_limits(world, extra, match, capsys):
    with pytest.raises(SystemExit):
        run._args(_argv(world, *extra))
    assert match in capsys.readouterr().err
