"""Export answers and their facts grades to the paper's results CSV, then score it with paper_metrics.py.

    python paper_csv.py --runs-root <run.py --private-dir> \\
        --pass 1=<score.py --private-dir>,<score.py --out> [--pass 2=...] \\
        --relay-url http://127.0.0.1:8795 --out results.csv
    python -I paper_metrics.py results.csv > metrics.md

Columns (the format paper_metrics.py reads): run_id, model, setup, question_id, try, judge_pass, recall, wrong,
failed, empty, relay.

- One row per graded try and judge pass, from score.py's `rows.jsonl` (its private folder) for that pass. A try the
  judge could not grade (`evaluation_failed`, or not judged) has no row: it is left out of every metric, as score.py
  does, and counted on stderr.
- run_id: run.py's run id; model: the answering model without its route prefix (`openai-direct/gpt-6-luna` ->
  `gpt-6-luna`, `compat/glm-5.3-flash-int4` -> `glm-5.3-flash-int4`), from the run's records (the answerer, after any
  --answerer override); setup: the variant's paper setup (SETUPS: paper-none -> none, ...; --setup VARIANT=NAME adds
  one), from the records' `setup.variant`.
- recall: the required-fact recall of the try (0 for a failed try); wrong: 1 if the answer contradicts at least one
  fact of the key (any atom; judge.py `contradicted`), never for a failed try; failed: 1 if the try ended in an error,
  hit a limit or gave no answer (any run.py failure label); empty: 1 if the try gave no answer text (`empty_answer`,
  including a reasoning-only reply that stayed empty after the one re-ask), so an empty try is both failed and empty.
- relay: 1 when every model call of the row went through the relay at --relay-url: the answers (the records' route
  `request_url` or `base_url`) and that pass's judge (`run_record.judged_by.request_url`); else 0. A no-tools try has model
  calls too, so the rule is the same for every setup.

Reads private files and writes ids and numbers only (no answer text). Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

COLUMNS = ["run_id", "model", "setup", "question_id", "try", "judge_pass", "recall", "wrong", "failed", "empty",
           "relay"]
SETUPS = {"paper-none": "none", "paper-vector": "vector", "paper-grep": "grep", "paper-hybrid": "hybrid",
          "paper-graph": "graph", "paper-shell": "shell", "paper-shell-nolive": "shell-nolive",
          "paper-live-only": "live-only",
          "paper-vector-only": "vector-only",
          "paper-grep-only": "grep-only"}
ROUTE_PREFIXES = ("openai-direct/", "compat/", "openai/")


def bare_model(model: str) -> str:
    for p in ROUTE_PREFIXES:
        if model.startswith(p):
            return model[len(p):]
    return model


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run_info(runs_root: Path, run_id: str, setups: dict[str, str], relay_url: str | None) -> dict:
    """model, setup and whether the answers went through the relay, from one run's records (all must agree)."""
    recs = read_jsonl(runs_root / run_id / "records.jsonl")
    if not recs:
        raise SystemExit(f"{run_id}: no records")
    models = {(r.get("answerer") or {}).get("model") for r in recs}
    variants = {(r.get("setup") or {}).get("variant") for r in recs}
    urls = {(r.get("answerer") or {}).get("request_url") or (r.get("answerer") or {}).get("base_url") for r in recs}
    if len(models) != 1 or len(variants) != 1 or len(urls) != 1:
        raise SystemExit(f"{run_id}: records disagree on the answerer, variant or route ({models}, {variants})")
    variant = variants.pop()
    if variant not in setups:
        raise SystemExit(f"{run_id}: variant {variant!r} has no paper setup (give --setup {variant}=NAME)")
    url = urls.pop()
    return {"model": bare_model(models.pop() or ""), "setup": setups[variant],
            "relay": bool(relay_url and url and url.startswith(relay_url))}


def export(runs_root: Path, passes: list[tuple[int, Path, Path]], setups: dict[str, str],
           relay_url: str | None) -> tuple[list[dict], dict]:
    rows, skipped, info = [], {}, {}
    for n, score_dir, summary in passes:
        judged = (json.loads(summary.read_text()).get("run_record") or {}).get("judged_by") or {}
        judge_relay = bool(relay_url and str(judged.get("request_url") or "").startswith(relay_url))
        for r in read_jsonl(score_dir / "rows.jsonl"):
            f = r.get("facts") or {}
            score = f.get("score")
            if score is None or f.get("evaluation_failed") or f.get("unjudged"):
                skipped[n] = skipped.get(n, 0) + 1
                continue
            rid = r["run_id"]
            if rid not in info:
                info[rid] = run_info(runs_root, rid, setups, relay_url)
            ri = info[rid]
            failure = r.get("failure") or (r.get("status") if r.get("status") == "failed" else None)
            failed = failure is not None
            recall = 0.0 if failed else float(score.get("required_recall") or 0.0)
            wrong = 0 if failed else int((score.get("contradicted") or 0) > 0)
            rows.append({"run_id": rid, "model": ri["model"], "setup": ri["setup"], "question_id": r["item_id"],
                         "try": int(r["attempt"]), "judge_pass": n, "recall": f"{recall:.4f}", "wrong": wrong,
                         "failed": int(failed), "empty": int(failure == "empty_answer"),
                         "relay": int(ri["relay"] and judge_relay)})
    rows.sort(key=lambda x: (x["model"], x["setup"], x["run_id"], x["question_id"], x["try"], x["judge_pass"]))
    return rows, skipped


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n\n")[0])
    p.add_argument("--runs-root", required=True, help="run.py's --private-dir (holds <run id>/records.jsonl)")
    p.add_argument("--pass", dest="passes", action="append", required=True, metavar="N=SCORE_DIR,SUMMARY",
                   help="judge pass N: score.py's --private-dir (rows.jsonl) and its --out summary")
    p.add_argument("--setup", action="append", default=[], metavar="VARIANT=NAME")
    p.add_argument("--relay-url", help="the relay's base URL, e.g. http://127.0.0.1:8795")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    setups = dict(SETUPS)
    for s in a.setup:
        k, _, v = s.partition("=")
        if not k or v not in set(SETUPS.values()):
            p.error(f"--setup {s}: VARIANT=" + "|".join(dict.fromkeys(SETUPS.values())))
        setups[k] = v
    passes = []
    for s in a.passes:
        n, _, rest = s.partition("=")
        d, _, summ = rest.partition(",")
        if not n.isdigit() or int(n) < 1 or not d or not summ:
            p.error(f"--pass {s}: N=SCORE_DIR,SUMMARY")
        passes.append((int(n), Path(d), Path(summ)))
    rows, skipped = export(Path(a.runs_root), passes, setups, a.relay_url.rstrip("/") if a.relay_url else None)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows to {a.out}" + (f"; ungraded tries left out per pass: {skipped}" if skipped else ""),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
