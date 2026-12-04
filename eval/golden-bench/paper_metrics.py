#!/usr/bin/env python3
"""Scores from a results CSV (the format paper_csv.py writes: one row per try and judge pass), with the paper's
rules.

    python3 -I paper_metrics.py results.csv [--tries 5] [--resamples 10000] [--seed 1] > metrics.md

Columns: run_id, model, setup, question_id, try, judge_pass, recall, wrong, failed, empty, relay. Used: model, setup,
question_id, try, judge_pass, recall, wrong, failed, empty (relay is only counted).
Standard library only. Reads the CSV, writes Markdown to stdout, warnings to stderr.

Rules (as in the paper's analysis):
  fact recall   per try: mean over judge passes of the required-fact recall; a failed try counts 0;
                per question: mean over its tries; per setup: mean over questions.
  wrong-fact    answered (not failed) tries whose answer contradicts >= 1 fact / answered tries
                (with 2 judge passes a try counts as the mean of its passes).
  empty, failed share of all tries.
  95% CI        percentile bootstrap over questions (default 10,000 draws), each with its own seeded generator.
  paired        per-question difference B - A on the questions both setups have; "alike" when the CI includes 0.
"""
import argparse
import csv
import random
import sys
from collections import defaultdict

SETUP_ORDER = ["none", "live-only", "vector", "grep", "hybrid", "graph", "shell", "shell-nolive", "vector-only", "grep-only"]


def load(path, expected_tries):
    # key (model, setup) -> question -> try -> list of pass rows
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    relay = defaultdict(set)
    seen = set()
    with open(path, newline="") as fh:
        for n, r in enumerate(csv.DictReader(fh), start=2):
            key = (r["model"].strip(), r["setup"].strip())
            q, t, p = r["question_id"].strip(), r["try"].strip(), r.get("judge_pass", "1").strip() or "1"
            ident = key + (q, t, p)
            if ident in seen:
                print(f"warning: line {n}: duplicate row {ident}", file=sys.stderr)
                continue
            seen.add(ident)
            rec = float(r["recall"] or 0)
            failed = int(r.get("failed", "0") or 0)
            if not 0 <= rec <= 1:
                print(f"warning: line {n}: recall {rec} outside 0..1", file=sys.stderr)
            if failed and rec > 0:
                print(f"warning: line {n}: failed try with recall {rec}; counted as 0", file=sys.stderr)
            data[key][q][t].append({
                "recall": 0.0 if failed else rec,
                "wrong": int(r.get("wrong", "0") or 0),
                "failed": failed,
                "empty": int(r.get("empty", "0") or 0),
            })
            relay[key].add(r.get("relay", "").strip())
    for key, qs in data.items():
        bad = {q: len(ts) for q, ts in qs.items() if len(ts) != expected_tries}
        if bad:
            print(f"warning: {key}: {len(bad)} questions without {expected_tries} tries, e.g. "
                  f"{dict(list(bad.items())[:3])}", file=sys.stderr)
    return data, relay


def per_question(qs):
    """question -> dict(recall, wrong_sum, answered, empty, failed, tries) for one setup."""
    out = {}
    for q, ts in qs.items():
        rec, wrong, answered, empty, failed = [], 0.0, 0, 0, 0
        for passes in ts.values():
            rec.append(sum(p["recall"] for p in passes) / len(passes))
            f = max(p["failed"] for p in passes)
            failed += f
            empty += max(p["empty"] for p in passes)
            if not f:
                answered += 1
                wrong += sum(p["wrong"] for p in passes) / len(passes)
        out[q] = {"recall": sum(rec) / len(rec), "wrong_sum": wrong, "answered": answered,
                  "empty": empty, "failed": failed, "tries": len(ts)}
    return out


def ci(values_by_q, stat, n, seed):
    qs = sorted(values_by_q)
    rnd = random.Random(seed)
    draws = sorted(stat([values_by_q[rnd.choice(qs)] for _ in qs]) for _ in range(n))
    return draws[int(0.025 * n)], draws[min(n - 1, int(0.975 * n))]


def mean_recall(rows):
    return sum(r["recall"] for r in rows) / len(rows)


def wrong_share(rows):
    a = sum(r["answered"] for r in rows)
    return sum(r["wrong_sum"] for r in rows) / a if a else float("nan")


def pct(x):
    return "n/a" if x != x else f"{100 * x:.1f}%"


def setup_rank(s):
    return SETUP_ORDER.index(s) if s in SETUP_ORDER else len(SETUP_ORDER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--tries", type=int, default=5)
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    data, relay = load(a.csv, a.tries)
    pq = {k: per_question(v) for k, v in data.items()}
    keys = sorted(pq, key=lambda k: (k[0], setup_rank(k[1]), k[1]))

    print("## Scores per setup\n")
    print("| model | setup | questions | tries | fact recall | 95% CI | answers with a wrong fact | 95% CI "
          "| empty | failed | relay |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        rows = pq[k]
        rl, rh = ci(rows, mean_recall, a.resamples, a.seed)
        wl, wh = ci(rows, wrong_share, a.resamples, a.seed)
        tries = sum(r["tries"] for r in rows.values())
        print(f"| {k[0]} | {k[1]} | {len(rows)} | {tries} | {pct(mean_recall(list(rows.values())))} "
              f"| {pct(rl)}–{pct(rh)} | {pct(wrong_share(list(rows.values())))} | {pct(wl)}–{pct(wh)} "
              f"| {pct(sum(r['empty'] for r in rows.values()) / tries)} "
              f"| {pct(sum(r['failed'] for r in rows.values()) / tries)} | {','.join(sorted(relay[k]))} |")

    def paired(ka, kb):
        A, B = pq[ka], pq[kb]
        qs = sorted(set(A) & set(B))
        if not qs:
            return None
        d = {q: B[q]["recall"] - A[q]["recall"] for q in qs}
        lo, hi = ci(d, lambda v: sum(v) / len(v), a.resamples, a.seed)
        m = sum(d.values()) / len(d)
        verdict = "alike" if lo <= 0 <= hi else ("B better" if m > 0 else "A better")
        better = sum(1 for v in d.values() if v > 1e-9)
        worse = sum(1 for v in d.values() if v < -1e-9)
        return (f"| {ka[0]} · {ka[1]} | {kb[0]} · {kb[1]} | {len(qs)} | {100 * m:+.1f} "
                f"| {100 * lo:+.1f} to {100 * hi:+.1f} | {verdict} | {better} / {worse} / {len(qs) - better - worse} |")

    print("\n## Paired comparisons of fact recall (B − A, points)\n")
    print("| A | B | questions | B − A | 95% CI | verdict | B better / worse / equal |")
    print("|---|---|---|---|---|---|---|")
    models = sorted({k[0] for k in keys})
    setups = sorted({k[1] for k in keys}, key=lambda s: (setup_rank(s), s))
    for m in models:  # stores within a model
        have = [s for s in setups if (m, s) in pq]
        for i, sa in enumerate(have):
            for sb in have[i + 1:]:
                line = paired((m, sa), (m, sb))
                if line:
                    print(line)
    for s in setups:  # models within a store
        have = [m for m in models if (m, s) in pq]
        for i, ma in enumerate(have):
            for mb in have[i + 1:]:
                line = paired((ma, s), (mb, s))
                if line:
                    print(line)


if __name__ == "__main__":
    main()
