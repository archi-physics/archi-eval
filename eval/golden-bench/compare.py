"""Paired bootstrap 95% interval for the difference between two runs' correctness.

Per question, each run's correctness is the mean over its attempts of
required-atom recall (a failed attempt counts 0), as run.py computes it. The
two runs are paired on the questions both scored. By default a question is
left out when either run had a context_overflow attempt on it;
--keep-overflow keeps those questions.

The interval resamples questions with replacement: for each resample, the
difference of the two runs' means over the same resampled questions. It
reports the 2.5th and 97.5th percentiles, the number of resamples and the
seed. The output holds question ids and numbers only.

Usage: python compare.py A.json B.json [--resamples 10000] [--seed 20261005] [--out OUT.json]
The difference is B minus A. A and B are run.py results. score.py does the same
for every arm against its first arm in each summary (`comparisons`, through
`compare_tables`), so arms from any runner get an interval.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import run as run_mod

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 20261005


def question_scores(result: dict) -> tuple[dict[str, float], set[str]]:
    """(per-question correctness, questions with a context_overflow attempt) from a result file.

    Reads the attempt rows (`questions`). A result written before attempts
    existed has one row per question, read as one attempt.
    """
    rows = result.get("questions") or []
    scores = run_mod.per_question(rows)
    overflow = {r["qid"] for r in rows if r.get("failure") == "context_overflow"}
    return scores, overflow


def percentile(sorted_vals: list[float], p: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    if not sorted_vals:
        raise ValueError("no values")
    k = (len(sorted_vals) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], *, resamples: int = DEFAULT_RESAMPLES,
                     seed: int = DEFAULT_SEED) -> dict:
    qids = sorted(set(a) & set(b))
    if not qids:
        raise SystemExit("the two runs share no scored question")
    diffs = [b[q] - a[q] for q in qids]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return {
        "questions": n,
        "mean_a": round(sum(a[q] for q in qids) / n, 4),
        "mean_b": round(sum(b[q] for q in qids) / n, 4),
        "difference": round(sum(diffs) / n, 4),
        "ci95": [round(percentile(means, 0.025), 4), round(percentile(means, 0.975), 4)],
        "resamples": resamples,
        "seed": seed,
    }


def _from_table(table: list[dict]) -> tuple[dict[str, float], set[str]]:
    scores = {r["qid"]: r["correctness"] for r in table if r.get("correctness") is not None}
    overflow = {r["qid"] for r in table if "context_overflow" in (r.get("failures") or [])}
    return scores, overflow


def compare_tables(a: str, table_a: list[dict], b: str, table_b: list[dict], *, keep_overflow: bool = False,
                   resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED) -> dict:
    """compare() over two per-question tables (run.question_table rows: qid, correctness, failures)."""
    sa, oa = _from_table(table_a)
    sb, ob = _from_table(table_b)
    dropped = set() if keep_overflow else (oa | ob)
    only = sorted(set(sa) ^ set(sb))
    pa = {q: v for q, v in sa.items() if q not in dropped}
    pb = {q: v for q, v in sb.items() if q not in dropped}
    if not set(pa) & set(pb):
        return {"a": a, "b": b, "difference_is": "b - a",
                "overflow_questions_dropped": sorted(dropped & (set(sa) | set(sb))),
                "questions_in_one_run_only": only, "questions": 0, "difference": None, "ci95": None}
    return {"a": a, "b": b, "difference_is": "b - a", "overflow_questions_dropped": sorted(dropped & (set(sa) | set(sb))),
            "questions_in_one_run_only": only, **paired_bootstrap(pa, pb, resamples=resamples, seed=seed)}


def compare(result_a: dict, result_b: dict, *, keep_overflow: bool = False, resamples: int = DEFAULT_RESAMPLES,
            seed: int = DEFAULT_SEED) -> dict:
    sa, oa = question_scores(result_a)
    sb, ob = question_scores(result_b)
    dropped = set() if keep_overflow else (oa | ob)
    a = {q: v for q, v in sa.items() if q not in dropped}
    b = {q: v for q, v in sb.items() if q not in dropped}
    only = sorted(set(sa) ^ set(sb))
    return {
        "a": result_a.get("run_id"),
        "b": result_b.get("run_id"),
        "metric": "correctness (per-question mean over attempts of required-atom recall; failed = 0)",
        "difference_is": "b - a",
        "overflow_questions_dropped": sorted(dropped & (set(sa) | set(sb))),
        "questions_in_one_run_only": only,
        **paired_bootstrap(a, b, resamples=resamples, seed=seed),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--keep-overflow", action="store_true",
                   help="keep questions where either run had a context_overflow attempt")
    p.add_argument("--out")
    a = p.parse_args(argv)
    if a.resamples < 1:
        p.error("--resamples must be positive")
    res = compare(json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text()),
                  keep_overflow=a.keep_overflow, resamples=a.resamples, seed=a.seed)
    text = json.dumps(res, indent=1) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
