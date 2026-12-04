"""Shell setup failures and corpus reads in run.py: a try whose shell never started a command fails as shell_setup
and the run stops after SHELL_SETUP_STOP of them; a resume answers such tries again; corpus tries count their corpus
reads. No model is called and no sandbox is started. All text is synthetic."""
from __future__ import annotations

import asyncio
import json

import pytest

import answer
import attempts
import backends
import judge
import run
import scan_private


# ---- run.py: setup failures stop the run; corpus reads ----------------------------------------------------------

def test_the_run_stops_at_the_third_shell_setup_failure():
    run.shell_setup_stop(["q1", "q2"])
    with pytest.raises(backends.ProtocolError, match=r"3 tries failed as shell_setup .*\['q1', 'q2', 'q3'\]"):
        run.shell_setup_stop(["q1", "q2", "q3"])
    assert run.SHELL_SETUP_STOP == 3 and isinstance(backends.ProtocolError("x"), backends.RUN_STOPS)


def test_a_resume_answers_shell_setup_tries_again():
    qs = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    done = {("a", 1): {"answer": {"failure": None}}, ("b", 1): {"answer": {"failure": "shell_setup"}},
            ("c", 1): {"answer": {"failure": "step_limit"}}}
    assert [(q["id"], n) for q, n in run.pending_jobs(qs, 2, done)] == [("a", 2), ("b", 1), ("b", 2), ("c", 2)]


def _ans(calls, *, mount="/corpus", offered=("exec_command",)):
    return {"calls": calls, "llm_turns": [], "stopped": "answered", "failure": None, "wall_ms": 1,
            "tools_offered": list(offered), "backend": {"sandbox": {"corpus_mount": mount}}}


def _call(tool, endpoint, command=None, error=False, **kw):
    return {"tool": tool, "endpoint": endpoint, "error": error, "ms": 1, "bytes": 1,
            "args": {"command": command} if command else {}, **kw}


def test_corpus_reads_count_started_commands_on_the_corpus_and_searches():
    calls = [_call("exec_command", backends.SHELL, "/usr/bin/bash -lc 'rg -l x /corpus'"),
             _call("exec_command", backends.SHELL, "/usr/bin/bash -lc 'cat /corpus/missing'", error=True),
             _call("exec_command", backends.SHELL, "cat /corpus/README.md", error=True, not_started=True),
             _call("exec_command", backends.SHELL, "ls /tmp"),
             _call("bash", answer.LOCAL, "grep -r x /corpus/tickets"),
             _call("bash", answer.LOCAL, "ls /corpus", error=True),
             _call("search", answer.LOCAL), _call("search", answer.LOCAL, error=True)]
    assert run.corpus_reads(_ans(calls)) == 4  # rg, cat (ran, exit 1), our bash grep, one search
    assert run.corpus_reads(_ans(calls[2:4])) == 0
    assert run.corpus_reads(_ans(calls, mount=None, offered=("bash",))) is None  # no corpus in the try
    assert run.corpus_reads(_ans(calls[6:], mount=None, offered=("search",))) == 1
    in_cwd = [{**_call("exec_command", backends.SHELL, "ls"), "args": {"command": "ls", "cwd": d}}
              for d in ("/corpus", "/corpus/tickets", "/corpusx", "/tmp")]
    assert run.corpus_reads(_ans(in_cwd)) == 2
    stopped = _call("exec_command", backends.SHELL, "cat /corpus/a", error=True, turn_stopped=True)
    assert run.corpus_reads(_ans([stopped])) == 0


def test_rows_and_the_aggregate_flag_corpus_tries_without_a_read_and_unstarted_commands():
    q = {"id": "q", "category": "c", "atoms": [{"id": "a1", "required": True, "text": "x", "answer_source": "docs",
                                                 "reach": "direct"}]}
    failed = _ans([_call("exec_command", backends.SHELL, "cat /corpus/README.md", error=True, not_started=True)])
    good = _ans([_call("exec_command", backends.SHELL, "cat /corpus/README.md")])
    rows = [run._summarize_question(q, {"answer": a, "score": judge.failed_score(q)}) for a in (failed, good)]
    assert [(r["corpus_reads"], r["shell_calls_not_started"]) for r in rows] == [(0, 1), (1, 0)]
    plain = run._summarize_question(q, {"answer": {**_ans([]), "backend": {}, "tools_offered": ["okg_search"]},
                                        "score": judge.failed_score(q)})
    assert "corpus_reads" not in plain and "shell_calls_not_started" not in plain  # other setups' rows unchanged
    agg = run._aggregate(rows)
    assert (agg["tries_without_corpus_read"], agg["shell_calls_not_started"]) == (1, 1)
    for r in rows:
        assert scan_private.check_result(r) == []
    assert scan_private.check_result({"aggregate": {k: agg[k] for k in (
        "tries_without_corpus_read", "shell_calls_not_started")}}) == []


def test_a_shell_setup_try_is_unscored_excluded_and_dropped_by_score_py(tmp_path):
    """A shell_setup try is the setup's failure: no score (never 0), out of every metric, counted under failures;
    score.py's loader drops it, and a resume answers it again (test_a_resume_answers_shell_setup_tries_again)."""
    q = {"id": "q", "category": "c", "atoms": [{"id": "a1", "required": True, "text": "x", "answer_source": "docs",
                                                 "reach": "direct"}]}
    setup_fail = {**_ans([_call("exec_command", backends.SHELL, "ls /corpus", error=True, not_started=True)]),
                  "stopped": "failed", "failure": "shell_setup", "answer": ""}
    other_fail = {**_ans([]), "stopped": "failed", "failure": "step_limit", "answer": ""}
    recs = [asyncio.run(run.attempt_record(None, q, a, n, None, judge={"model": "j"}))
            for n, a in ((1, setup_fail), (2, other_fail))]
    assert recs[0]["score"] is None and recs[0]["judge"] is None and recs[1]["score"]["required_recall"] == 0
    rows = [run._summarize_question(q, r) for r in recs]
    assert [r["scored"] for r in rows] == [False, True]
    agg = run._aggregate(rows)
    assert agg["failures"]["shell_setup"] == 1 and agg["failures"]["step_limit"] == 1
    assert agg["headline"]["correctness"] == 0.0 and agg["unjudged_attempts"] == 1  # only the step_limit try counts
    assert run._aggregate(rows[:1])["headline"]["correctness"] is None
    d = tmp_path / "run1"
    d.mkdir()
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    atts = attempts.load_golden_bench(tmp_path, eval="e", arm="a", run_id="run1")
    assert [(x.attempt, x.failure) for x in atts] == [(2, "step_limit")]
    assert attempts.SHELL_SETUP == backends.SHELL_SETUP and "shell_setup" in run.UNSCORED_FAILURES
