"""Re-judge stored benchmark answers and compare with their original judgments.

Each stored attempt goes through the harness's own `run.attempt_record`, so the
prompt, payload, schema, retries, `evaluation_failed` handling and scoring are
exactly the harness's (judge.py, llm.py). A failed attempt (answer.failure set)
is not judged and scores 0 (`judge.failed_score`), as in the harness.

Inputs are records files from run.py (`--format harness`) or an Archi
`evaluation_results.jsonl` (`--format archi`). Each `--records` argument is
`ATTEMPT=PATH`; several files may share one attempt label (slices).

Output (`--out-dir`, private): `judged.jsonl`, one line per (run, attempt, qid),
appended as each judgment finishes; a rerun skips lines already present
(resume). `meta.json` and `summary.json` describe the run.

Spend: every call is charged to the shared `--ledger` under run id
`<--run-prefix><--run>`. `--budget` caps the spend of ALL ledger rows whose run
starts with `--run-prefix` (every rejudge run shares it); other runs' rows in
the same ledger neither count against it nor are stopped by it. A call is sent
only when `prefix spend + (calls in flight + 1) x --max-call-usd + --reserve`
stays within the budget, so parallel calls cannot overshoot unless one call
costs more than `--max-call-usd` (the observed maximum is recorded per run).
The guarantee holds within one process: two processes sharing a prefix each
see only their own calls in flight, so together they can pass the budget by
up to their in-flight reservations.

Resume is per judge: every row records `judge_model` and `judge_reasoning_effort`,
and a rerun into an out dir judged under the same `--run` with a different model
or reasoning effort is refused (rows and `meta.json` sessions are both checked).

PRIVATE data: the out dir holds judge rationales about private answers. Keep it
off any git worktree.

`cross_judge.py units-agree A/units.jsonl B/units.jsonl [--bundle ZIP]`
makes no call: it compares the facts verdicts of two score.py runs over the
same answers, atom by atom (exact-label agreement), for a judge's calibration.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import judge as judge_mod
import llm
import run as run_mod

DEFAULT_MODEL = "openai/gpt-6-astra"


class SpendGuard:
    """Budget over the prefix's ledger rows, with a reservation for every call in flight (shared by all records)."""

    def __init__(self, ledger_path: str | Path, prefix: str, budget: float, max_call: float, reserve: float):
        self.path, self.prefix, self.budget = Path(ledger_path), prefix, budget
        self.max_call, self.reserve = max_call, reserve
        self.inflight = 0
        self.max_seen = 0.0

    def prefix_spend(self) -> float:
        if not self.path.exists():
            return 0.0
        total = 0.0
        for line in self.path.read_text().split("\n"):
            if line.strip():
                row = json.loads(line)
                if str(row.get("run", "")).startswith(self.prefix):
                    total += row["cost"]
        return total

    def admit(self) -> None:
        """Reserve one call or raise BudgetExceeded. Runs with no await, so concurrent tasks cannot interleave."""
        spent = self.prefix_spend()
        need = spent + (self.inflight + 1) * self.max_call + self.reserve
        if need > self.budget:
            raise llm.BudgetExceeded(f"{self.prefix}* spent ${spent:.4f}; {self.inflight} in flight x "
                                     f"${self.max_call} + reserve ${self.reserve} would pass budget ${self.budget}")
        self.inflight += 1


class CountingLedger(llm.Ledger):
    """One record's ledger: checks go through the shared guard; sums the cost it adds (exact under parallel calls)."""

    def __init__(self, *a, guard: SpendGuard | None = None, **k):
        super().__init__(*a, **k)
        self.added = 0.0
        self.guard = guard
        self.outstanding = 0

    def check(self) -> None:
        if self.guard is None:
            return super().check()
        self.guard.admit()
        self.outstanding += 1

    def add(self, cost: float, purpose: str, qid: str, usage: dict, extra: dict | None = None) -> None:
        super().add(cost, purpose, qid, usage, extra=extra)  # the openai-direct route passes extra (route, served model)
        self.added += cost
        if self.guard is not None and self.outstanding:
            self.outstanding -= 1
            self.guard.inflight -= 1
            self.guard.max_seen = max(self.guard.max_seen, cost)

    def release(self) -> None:
        """Free reservations of calls that ended without a cost row (provider error, cancel)."""
        if self.guard is not None:
            self.guard.inflight -= self.outstanding
        self.outstanding = 0


def _from_archi(row: dict) -> dict:
    """An Archi evaluation_results row as a harness record (answer + original judgments).

    `scored`: answered and judged. `evaluation_failed`: answered, but Archi's judge could not score it; the
    original is left out of every metric (never scored 0) and the answer is re-judged. `execution_failed`: no
    answer; a failed attempt (scores 0, not judged). Any other status, or an answered status without an
    answer, stops the load.
    """
    status = row.get("status")
    if status in ("scored", "evaluation_failed"):
        if not row.get("answer"):
            raise SystemExit(f"archi row {row.get('item_id')} has status {status} but no answer")
        return {"qid": row["item_id"], "attempt": 1,
                "answer": {"answer": row["answer"], "failure": None},
                "judgments": row["judgments"] if status == "scored" else None,
                "evaluation_failed": None if status == "scored" else "archi:evaluation_failed"}
    if status == "execution_failed":
        return {"qid": row["item_id"], "attempt": 1,
                "answer": {"answer": None, "failure": "archi:execution_failed"},
                "judgments": None, "evaluation_failed": None}
    raise SystemExit(f"archi row {row.get('item_id')}: unknown status {status!r}")


def load_inputs(specs: list[str], fmt: str) -> list[tuple[str, str, dict]]:
    """Return (attempt label, source path, record); refuse a duplicate (attempt, qid)."""
    out, seen = [], set()
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"--records wants ATTEMPT=PATH, got {spec!r}")
        label, path = spec.split("=", 1)
        for line in Path(path).read_text().split("\n"):
            if not line.strip():
                continue
            rec = json.loads(line)
            if fmt == "archi":
                rec = _from_archi(rec)
            key = (label, rec["qid"])
            if key in seen:
                raise SystemExit(f"duplicate attempt {label} qid {rec['qid']} (from {path})")
            seen.add(key)
            out.append((label, path, rec))
    return out


def check_same_judge(rows, sessions, run: str, model: str, effort: str | None) -> None:
    """Refuse to resume `run` in an out dir judged with another model or reasoning effort."""
    seen = {(r.get("judge_model"), r.get("judge_reasoning_effort")) for r in rows
            if r["run"] == run and "judge_model" in r}
    seen |= {(s.get("model"), s.get("reasoning_effort")) for s in sessions
             if s.get("run", run) == run and "model" in s}
    other = seen - {(model, effort)}
    if other:
        raise SystemExit(f"out dir already holds run {run!r} judged by {sorted(other, key=str)}; "
                         f"this run uses ({model!r}, {effort!r}). Use another --run or --out-dir.")


def load_done(path: Path) -> dict[tuple[str, str, str], dict]:
    done = {}
    if path.exists():
        for line in path.read_text().split("\n"):
            if line.strip():
                row = json.loads(line)
                done[(row["run"], row["attempt"], row["qid"])] = row
    return done


async def judge_one(q: dict, rec: dict, *, key_file: str, ledger_args: tuple, model: str,
                    reasoning_effort: str | None, make_client=None, guard: SpendGuard | None = None) -> dict:
    """Judge one stored attempt through `run.attempt_record`; returns the new record and its exact cost."""
    ledger = CountingLedger(*ledger_args, guard=guard)
    client = (make_client or llm.Client)(key_file, ledger, model=model, reasoning_effort=reasoning_effort)
    t0 = time.monotonic()
    try:
        new = await run_mod.attempt_record(client, q, rec["answer"], rec.get("attempt", 1), ledger)
    finally:
        ledger.release()
        if hasattr(client, "aclose"):
            await client.aclose()
    new["judge_cost"] = ledger.added
    new["judge_wall_ms"] = int((time.monotonic() - t0) * 1000)
    new.pop("answer", None)  # the stored answer stays in its source file
    return new


async def rejudge(a, qs: dict[str, dict], inputs, out: Path, make_client=None) -> dict:
    judged = out / "judged.jsonl"
    done = load_done(judged)
    check_same_judge(done.values(), getattr(a, "sessions", []), a.run, a.model, a.reasoning_effort)
    run_id = a.run_prefix + a.run
    todo = [(lab, src, rec) for lab, src, rec in inputs if (a.run, lab, rec["qid"]) not in done]
    guard = SpendGuard(a.ledger, a.run_prefix, a.budget, a.max_call_usd, a.reserve)
    prior = guard.prefix_spend()
    ledger_args = (a.ledger, a.budget, a.reserve, run_id)  # cap/reserve unused: the guard decides
    sem = asyncio.Semaphore(a.parallel)
    stop: list[str] = []
    counts = {"skipped_done": len(inputs) - len(todo), "judged": 0, "failed_not_judged": 0,
              "evaluation_failed": 0, "not_started": 0}

    async def one(lab, src, rec):
        async with sem:
            if stop:
                counts["not_started"] += 1
                return
            q = qs[rec["qid"]]
            try:
                new = await judge_one(q, rec, key_file=a.key_file, ledger_args=ledger_args, model=a.model,
                                      reasoning_effort=a.reasoning_effort, make_client=make_client, guard=guard)
            except (llm.BudgetExceeded, llm.SpendUnknown) as e:
                stop.append(f"{type(e).__name__}: {e}")
                counts["not_started"] += 1
                return
            row = {"run": a.run, "attempt": lab, "qid": rec["qid"], "source": src,
                   "judge_model": a.model, "judge_reasoning_effort": a.reasoning_effort,
                   "original": {"judgments": rec.get("judgments"), "score": rec.get("score"),
                                "evaluation_failed": rec.get("evaluation_failed"),
                                "judge_cost": rec.get("judge_cost")},
                   "failure": rec["answer"].get("failure"), "rejudge": new}
            if row["failure"]:
                counts["failed_not_judged"] += 1
            elif new.get("evaluation_failed"):
                counts["evaluation_failed"] += 1
            else:
                counts["judged"] += 1
            with judged.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    await asyncio.gather(*(one(*t) for t in todo))
    return {"run_id": run_id, "budget_usd": a.budget, "max_call_usd": a.max_call_usd,
            "prior_prefix_spend_usd": round(prior, 4), "prefix_spend_after_usd": round(guard.prefix_spend(), 4),
            "max_call_seen_usd": round(guard.max_seen, 4), "counts": counts, "stopped": stop[0] if stop else None}


# ---- summaries ---------------------------------------------------------------------------------

def _rows(judged: list[dict], which: str) -> list[dict]:
    """Harness-shaped rows (qid, failure, scored, score fields) for the original or the re-judged outcome."""
    rows = []
    for r in judged:
        if which == "rejudge":
            sc = r["rejudge"].get("score")
        else:
            o = r["original"]
            sc = o.get("score")
            js = o.get("judgments")
            if sc is None and not r["failure"] and js and not o.get("evaluation_failed") \
                    and not any(j["outcome"] == "unjudgeable" for j in js):
                sc = judge_mod.score(QS[r["qid"]], js)  # Archi's rows carry judgments, not harness scores
            if r["failure"] and sc is None:
                sc = judge_mod.failed_score(QS[r["qid"]])
        rows.append({"qid": r["qid"], "failure": r["failure"], "scored": sc is not None,
                     **(sc or run_mod._UNSCORED), "_judgments": (r["rejudge"] if which == "rejudge"
                                                                  else r["original"]).get("judgments")})
    return rows


QS: dict[str, dict] = {}


def measures(rows: list[dict]) -> dict:
    hl = run_mod.headline(rows)
    ok = [r for r in rows if r["failure"] is None and r["scored"] and r["required_recall"] is not None]
    byq: dict[str, list[float]] = {}
    for r in ok:
        byq.setdefault(r["qid"], []).append(r["required_recall"])
    contra_req = sum(any(j["outcome"] == "contradicted" for j in (r["_judgments"] or [])
                         if _required(r["qid"], j["atom_id"])) for r in ok)
    return {
        "harness_correctness": hl["correctness"],
        "archi_style_scored_attempt_mean": round(statistics.mean(r["required_recall"] for r in ok), 4) if ok else None,
        "archi_style_per_question": round(statistics.mean(statistics.mean(v) for v in byq.values()), 4) if byq else None,
        "contradiction_rate_required": round(contra_req / len(ok), 4) if ok else None,
        "hallucination_rate_any_atom": hl["hallucination_rate"],
        "attempts": len(rows), "answered_scored": len(ok),
        "failed": sum(r["failure"] is not None for r in rows),
        "evaluation_failed": sum(r["failure"] is None and not r["scored"] for r in rows),
    }


def _required(qid: str, atom_id: str) -> bool:
    return any(a["id"] == atom_id and a["required"] for a in QS[qid]["atoms"])


def agreement(judged: list[dict]) -> dict:
    """Per-atom outcome agreement and entailed-vs-not agreement where both judges judged the attempt."""
    n = same = same_ent = 0
    nr = same_r = same_ent_r = 0
    for r in judged:
        a, b = r["original"].get("judgments"), r["rejudge"].get("judgments")
        if r["failure"] or not a or not b:
            continue
        ob = {j["atom_id"]: j["outcome"] for j in b}
        for j in a:
            x, y = j["outcome"], ob[j["atom_id"]]
            n += 1
            same += x == y
            same_ent += (x == "entailed") == (y == "entailed")
            if _required(r["qid"], j["atom_id"]):
                nr += 1
                same_r += x == y
                same_ent_r += (x == "entailed") == (y == "entailed")
    pct = lambda k, d: round(100 * k / d, 2) if d else None  # noqa: E731
    return {"atoms": n, "outcome_agreement_pct": pct(same, n), "entailed_agreement_pct": pct(same_ent, n),
            "required_atoms": nr, "required_outcome_agreement_pct": pct(same_r, nr),
            "required_entailed_agreement_pct": pct(same_ent_r, nr)}


def summarize(judged: list[dict]) -> dict:
    return {"original": measures(_rows(judged, "original")), "rejudge": measures(_rows(judged, "rejudge")),
            "agreement": agreement(judged),
            "rejudge_cost_usd": round(sum(r["rejudge"].get("judge_cost") or 0 for r in judged), 4),
            "rejudge_wall_ms_total": sum(r["rejudge"].get("judge_wall_ms") or 0 for r in judged)}


def units_agreement(path_a: Path, path_b: Path, judge_a: str | None = None, judge_b: str | None = None) -> dict:
    """Facts verdict agreement between two score.py runs over the same answers (their private units.jsonl): per
    atom, the share of identical outcome labels (`exact_label_agreement_pct`; required atoms apart when QS is
    loaded) and of entailed-vs-not, over the tries both judged. `judge_a`/`judge_b` pick one judge's units when a
    file holds several. Used for a judge's calibration: facts need at least 90% exact."""
    def load(path: Path, judge: str | None) -> dict[tuple, dict]:
        out: dict[tuple, dict] = {}
        for line in path.read_text().split("\n"):
            if line.strip():
                u = json.loads(line)
                if u.get("score") == "facts" and (judge is None or u.get("judge") == judge):
                    out[(u["arm"], u["item_id"], u["attempt"])] = u
        return out
    a, b = load(path_a, judge_a), load(path_b, judge_b)
    n = same = same_ent = nr = same_r = tries = 0
    for k in sorted(set(a) & set(b)):
        ja, jb = (a[k]["result"].get("judgments") or []), (b[k]["result"].get("judgments") or [])
        if not ja or not jb:
            continue
        tries += 1
        ob = {j["atom_id"]: j["outcome"] for j in jb}
        for j in ja:
            if j["atom_id"] not in ob:
                continue
            x, y = j["outcome"], ob[j["atom_id"]]
            n += 1
            same += x == y
            same_ent += (x == "entailed") == (y == "entailed")
            if k[1] in QS and _required(k[1], j["atom_id"]):
                nr += 1
                same_r += x == y
    pct = lambda k_, d: round(100 * k_ / d, 2) if d else None  # noqa: E731
    return {"judge_a": {"file": path_a.name, "judge": judge_a, "units": len(a)},
            "judge_b": {"file": path_b.name, "judge": judge_b, "units": len(b)},
            "tries_both_judged": tries, "atoms": n, "exact_label_agreement_pct": pct(same, n),
            "entailed_agreement_pct": pct(same_ent, n), "required_atoms": nr if QS else None,
            "required_exact_label_agreement_pct": pct(same_r, nr) if QS else None}


def units_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="cross_judge.py units-agree", description=units_agreement.__doc__.split("\n")[0])
    p.add_argument("units_a", type=Path, help="first score.py run's <private-dir>/units.jsonl")
    p.add_argument("units_b", type=Path, help="second score.py run's <private-dir>/units.jsonl")
    p.add_argument("--judge-a", default=None)
    p.add_argument("--judge-b", default=None)
    p.add_argument("--bundle", default=None, help="the CMS zip, to report required atoms apart")
    a = p.parse_args(argv)
    if a.bundle:
        import golden
        QS.update({q["id"]: q for q in golden.load(a.bundle)})
    print(json.dumps(units_agreement(a.units_a, a.units_b, a.judge_a, a.judge_b), indent=1))
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["units-agree"]:
        return units_main(argv[1:])
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--bundle", required=True)
    p.add_argument("--run", required=True, help="run name, e.g. c4b")
    p.add_argument("--records", nargs="+", required=True, help="ATTEMPT=PATH, repeatable")
    p.add_argument("--format", choices=("harness", "archi"), default="harness")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--reasoning-effort", default=None, help="omit for no reasoning field")
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--ledger", required=True)
    p.add_argument("--run-prefix", default="rj-astra-")
    p.add_argument("--budget", type=float, required=True, help="USD cap on all ledger rows with --run-prefix")
    p.add_argument("--max-call-usd", type=float, default=0.10, help="reserved per call in flight")
    p.add_argument("--reserve", type=float, default=0.05)
    p.add_argument("--summary-only", action="store_true", help="no calls; summarize judged.jsonl")
    a = p.parse_args(argv)
    import golden
    QS.update({q["id"]: q for q in golden.load(a.bundle)})
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    inputs = load_inputs(a.records, a.format)
    unknown = sorted({r["qid"] for _, _, r in inputs} - set(QS))
    if unknown:
        raise SystemExit(f"qids not in bundle: {unknown}")
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"sessions": []}
    session = {}
    if not a.summary_only:
        a.key_file = llm.key_file_from_env()
        a.sessions = meta["sessions"]
        session = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": a.run, "model": a.model,
                   "reasoning_effort": a.reasoning_effort, "parallel": a.parallel}
        res = asyncio.run(rejudge(a, QS, inputs, out))
        session.update(res, finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        meta["sessions"].append(session)
    meta.update(run=a.run, model=a.model, prompt_version=judge_mod.PROMPT_VERSION,
                prompt_source_sha256=judge_mod.PROMPT_SOURCE_SHA256, harness_rev=run_mod.harness_rev(),
                inputs=[s for s in a.records], format=a.format, input_records=len(inputs))
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    meta_path.chmod(0o600)
    judged = [r for r in load_done(out / "judged.jsonl").values() if r["run"] == a.run]
    summ = summarize(judged)
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    (out / "summary.json").chmod(0o600)
    (out / "judged.jsonl").touch(mode=0o600)
    print(json.dumps({"session": {k: v for k, v in session.items() if k != "started"}, "summary": summ}, indent=2))
    return 1 if session.get("stopped") else 0


if __name__ == "__main__":
    sys.exit(main())
