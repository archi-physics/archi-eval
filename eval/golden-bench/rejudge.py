"""Re-judge a finished run's stored answers with the current judge prompt.

Reads <private-dir>/<run-id>/records.jsonl (the answers the run already got),
judges each answered attempt again with judge.py, and writes:
  <private-dir>/<run-id>/records-<tag>.jsonl   (new judgments; PRIVATE)
  <out>                                         (the run's result JSON with
                                                 per-attempt scores, the
                                                 per-question table and the
                                                 aggregate recomputed)
Nothing is re-answered and no MCP server is started; only judge calls are
spent, charged to --ledger under the run id "<run-id>-rejudge-<tag>". The
original result's server_trace, code_rev and answer-side fields are kept;
its run_record.judge is replaced by the judge this rejudge used.

Every rewritten record names that judge (`judge`, as run.py writes it). A
rerun of the same --tag resumes records-<tag>.jsonl only when every stored
record names this rejudge's judge (model, reasoning effort, judge prompt
digest); otherwise it is refused before any call, so one records file never
mixes judges.

Usage:
  OPENROUTER_KEY_FILE=... python rejudge.py --bundle BUNDLE.zip [--loader ADAPTER] --private-dir DIR \\
      --run-id RUN --orig ORIG.json --out OUT.json --ledger LEDGER.jsonl [--tag v3judge]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import cases
import judge as judge_mod
import llm
import run as run_mod


def _args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", required=True)
    p.add_argument("--loader", default="golden", help="case loader: `golden`, `export_dir` or a json_cases config (.json)")
    p.add_argument("--private-dir", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--orig", required=True, help="the run's original result JSON")
    p.add_argument("--out", required=True)
    p.add_argument("--ledger", required=True)
    p.add_argument("--cap", type=float, default=50.0)
    p.add_argument("--reserve", type=float, default=1.0)
    p.add_argument("--tag", default="v3judge")
    p.add_argument("--effort", default="medium")
    p.add_argument("--model", default=llm.MODEL)
    p.add_argument("--group-key", default="group", help="case field to report by (falls back to category)")
    return p.parse_args(argv)


def check_same_judge(done: dict[tuple[str, int], dict], judge: dict, tag: str) -> None:
    """Refuse to resume records-<tag>.jsonl unless every stored record names this rejudge's judge.

    As cross_judge.check_same_judge: a record naming another judge (model,
    reasoning effort or prompt digest), or naming none, is refused before
    any client or model call; use another --tag.
    """
    fix = f"use another --tag than {tag!r}"
    missing = run_mod.check_record_judges(done, judge, what="rejudge resume", fix=fix)
    if missing:
        raise SystemExit(f"rejudge resume refused: {len(missing)} records in records-{tag}.jsonl name no judge "
                         f"(first {missing[0][0]}#{missing[0][1]}); their judge cannot be checked; {fix}")


async def main(argv: list[str] | None = None) -> None:
    a = _args(argv)
    qs = {q["id"]: q for q in cases.load_adapter(a.loader).load(a.bundle)}
    priv = Path(a.private_dir) / a.run_id
    src = [json.loads(line) for line in (priv / "records.jsonl").read_text().split("\n") if line.strip()]
    out_path = priv / f"records-{a.tag}.jsonl"
    done = run_mod.load_records(out_path)
    judge = run_mod.judge_identity(a)
    check_same_judge(done, judge, a.tag)
    orig = json.loads(Path(a.orig).read_text())
    ledger = llm.Ledger(a.ledger, a.cap, a.reserve, f"{a.run_id}-rejudge-{a.tag}")
    # the effort the records name (run.judge_identity: "none" = no reasoning field) is the effort sent
    client = llm.Client(llm.key_file_from_env(), ledger, model=a.model, reasoning_effort=run_mod._effort(a.effort))
    spent_before = ledger.total()
    stopped = None
    try:
        for rec in src:
            key = (rec["qid"], rec.get("attempt", 1))
            if key in done:
                continue
            q = qs[rec["qid"]]
            fresh = await run_mod.attempt_record(client, q, rec["answer"], key[1], ledger, judge=judge)
            new = dict(rec, **{k: fresh[k] for k in ("attempt", "judgments", "score", "required_outcomes",
                                                     "judge_cost")})
            # the record names the judge that made these verdicts, not the source run's
            for k in ("judge_error", "evaluation_failed", "judge"):
                new.pop(k, None)
                if k in fresh:
                    new[k] = fresh[k]
            with out_path.open("a") as f:
                f.write(json.dumps(new, ensure_ascii=False) + "\n")
            done[key] = new
            s = new["score"]
            print(f"{time.strftime('%H:%M:%S')} {key[0]} #{key[1]} "
                  + (f"evaluation failed: {new.get('evaluation_failed')}" if s is None
                     else f"recall={s['required_entailed']}/{s['required_atoms']} contra={s['contradicted']}")
                  + f" spent=${ledger.total():.3f}", flush=True)
    except llm.BudgetExceeded as e:
        stopped = f"budget: {e}"
    finally:
        await client.aclose()
    order = list(dict.fromkeys(r["qid"] for r in src))
    rows = run_mod.summary_rows([qs[qid] for qid in order], done, None, a.group_key)
    result = dict(orig)
    if isinstance(orig.get("run_record"), dict):
        # the result's verdicts are this rejudge's, so its run record names this rejudge's judge
        result["run_record"] = {**orig["run_record"], "judge": {
            **judge, "prompt_version": judge_mod.PROMPT_VERSION, "tries": run_mod.JUDGE_TRIES}}
    result.update({
        "run_id": f"{orig['run_id']}-{a.tag}",
        "rejudged_from": orig["run_id"],
        "judge_prompt": judge_mod.PROMPT_VERSION,
        "judge_prompt_source_sha256": judge_mod.PROMPT_SOURCE_SHA256,
        "rejudge_finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rejudge_stopped_early": stopped,
        "rejudge_spend_usd": round(ledger.total() - spent_before, 4),
        "spend_usd_ledger_total": round(ledger.total(), 4),
        "aggregate": run_mod._aggregate(rows),
        "per_question": run_mod.question_table(rows),
        "questions": rows,
    })
    Path(a.out).write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(json.dumps(result["aggregate"]["headline"], indent=1))
    if stopped:
        raise SystemExit(f"stopped early: {stopped}")


if __name__ == "__main__":
    asyncio.run(main())
