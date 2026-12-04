"""Score attempts from any runner: facts found, citation quality, answer quality.

Inputs
  --run ARM=SOURCE:PATH   repeatable, one per arm, in report order. SOURCE is
                          `golden-bench` (PATH is `<private-dir>/<run-id>`, the
                          folder holding run.py's records.jsonl) or `archi`
                          (PATH is an `archi eval qa` run folder holding
                          answers.jsonl) or `external` (PATH is a JSON-lines
                          file of attempts from any other system, attempts.py).
  --bundle/--loader       the golden set, through the harness's own adapters
                          (cases.py): `golden` (the CMS bundle) or a
                          json_cases.py config. Its digest is cases.digest: the
                          sha256 of the bundle file for `golden`, and
                          JsonCases.digest(root) for a json config (the run
                          record's `bundle_sha256`).
  --expected-sources FILE the ONLY source of expected sources:
                          a separate, versioned file written by the golden set's
                          owner, {"version", "owner", "golden_set_sha256",
                          "items": {id: [names]}}. It is refused when
                          golden_set_sha256 is not the loaded golden set's digest,
                          when it names an id not in the golden set, when a name
                          is not a non-empty single-line string, has leading or
                          trailing whitespace, or repeats another of the item's
                          names (case-insensitively), when `version` does not
                          match ^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$, or when `owner`
                          is not a team or person name (at most 4 words and 60
                          characters, none of / \\ . : @). The
                          golden set itself is never read for, or written with,
                          expected sources; a json config that names
                          `fields.expected_sources` is refused. Without the option
                          every item is not applicable to expected-source recall.
  --doc-names PATH        optional JSON list (or one name per line) of document
                          names the deployment lists, cited as `doc_name`.
  --node-kinds LIST       comma-separated okg node kinds whose ids count as cited
                          graph node ids (default citations.DEFAULT_NODE_KINDS).
  --ids, --only-attempt   score only these items / this attempt number; an id not
                          in the golden set is refused. Both are recorded.

Scores (--scores, default facts,citations)
  facts      required-atom recall with judge.py, through run.attempt_record (the
             harness's payload, retries and evaluation_failed handling; a failed
             attempt scores 0 without a call). With --reuse-verdicts no facts
             judge is called for any arm (reused and new facts results are never
             mixed in one run, and every arm's stored judge must be the facts
             judge, so judges are never mixed across arms either):
             - an Archi run folder's evaluation_results.jsonl is read, with
               Archi's statuses mapped exactly as cross_judge.py maps the
               rows of a stored grading (cross_judge._from_archi). The folder must hold
               evaluator_profile.resolved.yaml, and its qa.evaluator
               `provider/model` must be the facts judge's model (an
               `openrouter` --judge); otherwise the run is refused. That file
               records no reasoning effort, so effort is not checked here;
             - a golden-bench run's own records give each attempt's stored
               score, required_outcomes, evaluation_failed and judgments, as
               run.py wrote them. Records name their judge (model, reasoning effort,
               prompt digest); any record naming another judge than the facts
               judge is refused, even when the result's rows match. Older
               records may not, so each golden-bench arm also needs
               --run-result ARM=PATH (run.py's --out result for that run).
               The run is refused before any call when that result is missing,
               names another run id or golden set, lacks run_record.judge, or
               its judge model or prompt digest (judge.PROMPT_SOURCE_SHA256)
               is not the facts judge's (an `openrouter` --judge: run.py judges
               through OpenRouter). The result is bound to the records: its
               per-attempt rows (`questions`: failure, scored,
               evaluation_failed, required_outcomes and the score fields) must
               equal those recomputed from the records, for the same attempts,
               or the run is refused, naming the first differing attempt.
               run.py refuses to resume with another judge; records without a
               judge (written before the field) rely on the result cross-check
               alone, and a run whose result says run_record.resume_legacy
               (it resumed into such records, so its judge is not known for
               them) is refused: re-judge it instead. An attempt whose record
               holds no verdict is reported unjudged: never scored and never
               re-judged. --run-result is refused without facts in --scores.
               A run answered with run.py --judge-after (answer only) holds no
               verdicts, so --reuse-verdicts refuses it; score it without that
               flag and the facts judge judges every answer.
  citations  citations.expected_source_recall and citations.cited_fetched. Free.
  support    citations.judge_support for every fetched citation. Paid.
  quality    rubric.score_answer per attempt per judge; the summary is
             rubric.common_success over every arm and judge, plus each judge
             pair's agreement (judge_agreement). Paid.

Judges: --judge NAME=BACKEND:MODEL, repeatable. BACKEND `openrouter` is
llm.Client (key from OPENROUTER_KEY_FILE; --reasoning-effort, default none: no
reasoning field is sent); `openai-direct` is openai_direct.Client (OpenAI's API,
key from OPENAI_API_KEY_FILE). Facts and support use the first judge
unless --facts-judge / --support-judge name another; quality uses every judge.
--judge-reasoning-effort NAME=EFFORT gives one judge its own effort (an openai-direct judge from eval.toml).

With --config the facts judge is the config's (eval.toml's [judge] block, or a variant's own facts_judge). A
--judge, --facts-judge or --reasoning-effort on the command line that makes the facts judge differ from it
(backend, model or effort) is refused unless --deviation ID names an id logged in the eval's changes log; the
run record keeps it as eval_config.judge_deviation. --reasoning-effort then sets the facts judge's effort only.

Spend: every OpenRouter call goes through --ledger with cross_judge.py's
reservation guard: a call is sent only when the spend of ledger rows whose run
starts with --spend-prefix plus (calls in flight + 1) x --max-call-usd plus
--reserve stays within --budget. Calls here are sequential, so at most one is in
flight. An openai-direct call is priced from its token usage and written to the
same ledger. The run stops, writing what it has, on llm.BudgetExceeded,
llm.SpendUnknown or llm.ProviderStop.

Resume: every finished (arm, item, attempt, score, judge) is one line of
<private-dir>/units.jsonl; a rerun skips those lines. A rerun whose arm points at
another run, or whose judge has another model, is refused. So is a rerun whose
inputs differ from the ones the saved units were scored on: the first run writes
<private-dir>/inputs_fingerprint.json (the golden set's sha256 and a sha256 of its
loaded items, a digest of the expected sources and the expected-sources file's
sha256, version and owner, the reused verdicts' files and judges, a digest of the
document names, the node-id kinds, the domain phrases, the reasoning effort, every
judge's backend and model, the --ids / --only-attempt filter, and the bytes of
each external input file) and every later run must match it. A judge name the fingerprint does not hold yet may be added; a known name must
keep its backend and model. Units without a fingerprint file are refused too.
Support is one unit per attempt (all its fetched citations): a stop inside an
attempt re-judges that attempt's citations on resume.

After a run-stopping exception a judge makes no further call, even inside a
harness function that retries on errors.

Outputs
  --private-dir  (mode 700) units.jsonl, rows.jsonl (one row per attempt with
                 every score) and attempts.jsonl (the attempt records). PRIVATE:
                 answers, rationales and tool responses. Keep it off any worktree.
  --out          the committed summary: ids and metrics only (scan_private.py
                 --results), with the run record (inputs' sha256, judges, prompt
                 file sha256s, domain disclosure, harness revision). Each input's
                 `judge` names where reused facts verdicts came from (the file,
                 its sha256 and, for golden-bench, the run's judge model and
                 prompt digest). `expected_sources` holds the file's name,
                 sha256, `version` and `owner`.
                 `judged_by` names the facts judge that graded (null when none
                 did): name, backend, model, reasoning_effort, max_tokens
                 (judge.MAX_TOKENS, and `max_tokens_sent`), the golden set's sha256, the harness identity
                 (run.harness_rev), the eval config's sha256, the deviation id
                 and `answer_key`, the version of the golden set's answer
                 key (`v0`, `v1`; null when the set has no versions).

--dry-run loads everything and prints, per arm, the attempt counts and the
judge calls each requested score would make (least and most, with retries);
no client is built and nothing is written.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import archi_import
import attempts as attempts_mod
import cases
import citations
import compare as compare_mod
import cross_judge
import eval_config
import judge as judge_mod
import llm
import rubric
import run as run_mod

HERE = Path(__file__).resolve().parent
SCORES = ("facts", "citations", "support", "quality")
FREE_SCORES = ("citations",)
BACKENDS = ("openrouter", "openai-direct")  # openai-direct: OpenAI's API with an OpenAI key (openai_direct.py)
#: Backends whose calls cost money on the ledger (spend guard, reasoning effort recorded).
PAID_BACKENDS = ("openrouter", "openai-direct")
#: --run SOURCE values.
RUN_SOURCES = ("golden-bench", "archi", "external")
#: Exceptions that end the run (spend, a provider refusal that would repeat). Some harness functions catch every
#: other exception per try (run.attempt_record, citations.judge_support), so the client wrapper remembers these.
STOPS = (llm.BudgetExceeded, llm.SpendUnknown, llm.ProviderStop)
#: The judge name a reused Archi verdict is filed under.
REUSED = "archi-verdicts"
#: The judge name a reused golden-bench verdict (run.py's own stored judgment) is filed under.
REUSED_GB = "golden-bench-verdicts"
REUSED_NAMES = {"archi": REUSED, "golden-bench": REUSED_GB}
#: Judge calls per unit, least and most: facts = run.JUDGE_TRIES x judge.judge's 3 tries; support and quality
#: retry a bad reply once.
CALLS_PER_UNIT = {"facts": (1, run_mod.JUDGE_TRIES * 3), "support": (1, citations.SUPPORT_TRIES),
                  "quality": (1, 2)}

#: Keys this summary uses that scan_private.py's RESULT_KEYS did not hold when score.py was written. The
#: committed summary passes `scan_private.py --results` only once these are on its allow-list.
NEW_RESULT_KEYS = frozenset("""
agreement variant exploratory overrides
comparisons all_questions no_overflow a b difference_is overflow_questions_dropped questions_in_one_run_only questions mean_a mean_b
difference ci95 resamples seed answers_scored applicable arms exact failed assistant judge_a judge_b mean_diff pairs
within_1
attempts_lowered_to deviations eval_config golden_set_sha256 id quality_judges schema setting standard_version settings attempts_unavailable backend budget_usd cited
cited_by_kind cited_fetched citations completeness counts
doc_names_sha256 domain_substitution empty eval expected_sources expected_sources_items facts facts_judge fetched
helpfulness inputs items_total judge_failed judged judges kind_doc_name kind_node_id kind_path kind_ticket kind_url
max_call_usd mean no_citations node_kinds not_applicable only_attempt operator owner partial
payload_refused per_arm per_judge prompt_commit prompt_source prompts quality rate_mean_per_answer rate_pooled
recall_mean relevance reserve_usd reuse_verdicts rubric runner scores share_partial share_supports
share_unsupported spend_prefix specificity subset_items subset_size support support_judge support_prompt_sha256
supports system_prompt_sha256 template_sha256 unavailable unfetched_by_kind unjudged unsupported verbatim_sha256 version
judged_by max_tokens max_tokens_sent deviation judge_deviation config_facts_judge eval_config_sha256 judge_block
facts_judge_from passes answer_key selected_by
""".split())


# ---- inputs ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RunInput:
    arm: str
    source: str
    path: Path

    @property
    def records_file(self) -> Path:
        if self.source == "external":
            return self.path
        return self.path / ("records.jsonl" if self.source == "golden-bench" else "answers.jsonl")


def parse_run(spec: str) -> RunInput:
    if "=" not in spec or ":" not in spec.split("=", 1)[1]:
        raise SystemExit(f"--run wants ARM=SOURCE:PATH, got {spec!r}")
    arm, rest = spec.split("=", 1)
    source, path = rest.split(":", 1)
    if source not in RUN_SOURCES:
        raise SystemExit(f"--run {arm}: unknown source {source!r} (one of {list(RUN_SOURCES)})")
    if not arm or not path:
        raise SystemExit(f"--run wants ARM=SOURCE:PATH, got {spec!r}")
    return RunInput(arm=arm, source=source, path=Path(path))


def load_attempts(r: RunInput, eval_name: str) -> list[attempts_mod.Attempt]:
    """One input's attempts."""
    if r.source == "golden-bench":
        return attempts_mod.load_golden_bench(r.path.parent, eval=eval_name, arm=r.arm, run_id=r.path.name)
    if r.source == "external":
        return attempts_mod.load_external(r.path, eval=eval_name, arm=r.arm)
    return archi_import.load_archi_run(r.path, eval=eval_name, arm=r.arm)


@dataclass(frozen=True)
class JudgeSpec:
    name: str
    backend: str
    model: str


def parse_judge(spec: str) -> JudgeSpec:
    if "=" not in spec or ":" not in spec.split("=", 1)[1]:
        raise SystemExit(f"--judge wants NAME=BACKEND:MODEL, got {spec!r}")
    name, rest = spec.split("=", 1)
    backend, model = rest.split(":", 1)
    if backend not in BACKENDS:
        raise SystemExit(f"--judge {name}: unknown backend {backend!r} (one of {list(BACKENDS)})")
    if not name or not model or name in REUSED_NAMES.values():
        raise SystemExit(f"--judge wants NAME=BACKEND:MODEL with a name other than "
                         f"{sorted(REUSED_NAMES.values())}, got {spec!r}")
    return JudgeSpec(name=name, backend=backend, model=model)


@dataclass(frozen=True)
class ExpectedSources:
    """The expected-sources file: per item id its names, plus the file's identity for the run record."""
    items: dict[str, list[str]]
    sha256: str
    version: str
    owner: str
    path_name: str


def _one_line(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip()) and "\n" not in v and "\r" not in v


#: The expected-sources file's `version`: a short label, never a sentence or a path.
VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")
#: Characters an expected-sources `owner` may not hold: it names a team or a person, never a document, a path,
#: a URL or an e-mail address.
OWNER_FORBIDDEN = frozenset("/\\.:@")
OWNER_MAX_WORDS, OWNER_MAX_CHARS = 4, 60


def _check_owner(v: Any) -> None:
    if (not _one_line(v) or v != v.strip() or len(v) > OWNER_MAX_CHARS or len(v.split()) > OWNER_MAX_WORDS
            or OWNER_FORBIDDEN & set(v)):
        raise SystemExit(f"--expected-sources: owner must name a team or a person: a single line of at most "
                         f"{OWNER_MAX_WORDS} words and {OWNER_MAX_CHARS} characters, with no leading or trailing "
                         "space and none of / \\ . : @")


def load_expected_sources(path: str, golden_set_sha256: str | None, qs_by_id: dict[str, dict]) -> ExpectedSources:
    """Read and check --expected-sources (see the module docstring). Every refusal names the problem."""
    p = Path(path)
    raw = p.read_bytes()
    try:
        d = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(f"--expected-sources: not JSON ({e})") from None
    want = {"version", "owner", "golden_set_sha256", "items"}
    if not isinstance(d, dict) or set(d) != want:
        got = sorted(d) if isinstance(d, dict) else type(d).__name__
        raise SystemExit(f"--expected-sources: wants exactly the keys {sorted(want)}, got {got}")
    if not isinstance(d["version"], str) or not VERSION_RE.fullmatch(d["version"]):
        raise SystemExit("--expected-sources: version must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$ (a short "
                         "label such as v1 or 2026-10-06)")
    _check_owner(d["owner"])
    if golden_set_sha256 is None:
        raise SystemExit("--expected-sources: the loaded golden set has no digest to pin the file to")
    if d["golden_set_sha256"] != golden_set_sha256:
        raise SystemExit(f"--expected-sources: golden_set_sha256 {str(d['golden_set_sha256'])[:16]}... is not the "
                         f"loaded golden set's digest {golden_set_sha256[:16]}...: the file was written for "
                         "another golden set")
    items = d["items"]
    if not isinstance(items, dict):
        raise SystemExit("--expected-sources: items must be an object {item id: [names]}")
    unknown = sorted(i for i in items if i not in qs_by_id)
    if unknown:
        raise SystemExit(f"--expected-sources: items not in the golden set: {unknown[:5]} ({len(unknown)})")
    out: dict[str, list[str]] = {}
    for qid, names in items.items():
        if not isinstance(names, list) or not all(_one_line(n) for n in names):
            raise SystemExit(f"--expected-sources: {qid}: a list of non-empty single-line strings")
        if any(n != n.strip() for n in names):
            raise SystemExit(f"--expected-sources: {qid}: a name has leading or trailing whitespace; names are "
                             "matched as written, so write each without surrounding spaces")
        folded = [n.casefold() for n in names]
        if len(set(folded)) != len(folded):
            raise SystemExit(f"--expected-sources: {qid}: a name occurs twice (case-insensitively)")
        out[qid] = list(names)
    return ExpectedSources(items=out, sha256=hashlib.sha256(raw).hexdigest(), version=d["version"],
                           owner=d["owner"], path_name=p.name)


def expected_sources(adapter, qs: list[dict], es: ExpectedSources | None) -> dict[str, list[str]]:
    """Per item id, its expected source names: from the --expected-sources file only ([] without it).

    The golden set is never read for expected sources. A
    json config that still names `fields.expected_sources` is refused rather
    than silently ignored.
    """
    cfg = getattr(adapter, "cfg", None)
    if ((cfg or {}).get("fields") or {}).get("expected_sources"):
        raise SystemExit("the json config names fields.expected_sources: expected sources are read only from "
                         "--expected-sources FILE, never from the golden set; drop the field")
    items = es.items if es is not None else {}
    return {q["id"]: list(items.get(q["id"], [])) for q in qs}


def load_doc_names(path: str | None) -> list[str]:
    if not path:
        return []
    text = Path(path).read_text()
    if text.lstrip().startswith("["):
        names = json.loads(text)
        if not all(isinstance(n, str) for n in names):
            raise SystemExit("--doc-names: a JSON list of strings")
        return [n for n in names if n.strip()]
    return [line.strip() for line in text.split("\n") if line.strip()]


def load_verdicts(r: RunInput) -> dict[tuple[str, int], dict]:
    """An Archi run's evaluation_results.jsonl as harness records, keyed by (item id, attempt).

    Each row goes through cross_judge._from_archi, so the status mapping is the
    one cross_judge.py applies to a stored grading. The attempt is the row's `ordinal` (Archi's attempt
    number) when present, else 1.
    """
    path = r.path / "evaluation_results.jsonl"
    if not path.exists():
        raise SystemExit(f"--reuse-verdicts: {r.arm} has no evaluation_results.jsonl in {r.path}")
    out: dict[tuple[str, int], dict] = {}
    for line in path.read_text().split("\n"):
        if not line.strip():
            continue
        raw = json.loads(line)
        rec = cross_judge._from_archi(raw)
        key = (rec["qid"], int(raw.get("ordinal") or 1))
        if key in out:
            raise SystemExit(f"--reuse-verdicts: {r.arm} has two verdicts for {key[0]}#{key[1]}")
        out[key] = rec
    return out


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_run_result(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise SystemExit(f"--run-result wants ARM=PATH, got {spec!r}")
    arm, path = spec.split("=", 1)
    if not arm or not path:
        raise SystemExit(f"--run-result wants ARM=PATH, got {spec!r}")
    return arm, Path(path)


def load_run_judge(r: RunInput, result: Path | None, facts: JudgeSpec | None,
                   golden_set_sha256: str | None, reasoning_effort: str | None = None) -> dict:
    """The judge a golden-bench run used, from its --out result (run.py's run_record.judge), checked against
    the facts judge. Refuses (before any call) on a missing or mismatched record."""
    if result is None:
        raise SystemExit(f"--reuse-verdicts: golden-bench arm {r.arm} needs --run-result {r.arm}=PATH (run.py's "
                         "--out result for that run, which records the judge model and prompt digest)")
    if facts is None:
        raise SystemExit(f"--reuse-verdicts: golden-bench arm {r.arm}: give the facts judge (--judge, "
                         "--facts-judge) so its model can be checked against the run's")
    if not result.is_file():
        raise SystemExit(f"--reuse-verdicts: {r.arm}: no run result at {result}")
    d = json.loads(result.read_text())
    rr = d.get("run_record") if isinstance(d, dict) else None
    if isinstance(rr, dict) and rr.get("judge_after"):
        raise SystemExit(f"--reuse-verdicts: {r.arm}: {result.name} is an answer-only run (run.py --judge-after "
                         f"{rr['judge_after'].get('backend')}:{rr['judge_after'].get('model')}): it holds no verdicts "
                         "to reuse. Drop --reuse-verdicts and the facts judge judges its answers")
    j = rr.get("judge") if isinstance(rr, dict) else None
    if not isinstance(j, dict) or not j.get("model") or not j.get("prompt_source_sha256"):
        raise SystemExit(f"--reuse-verdicts: {r.arm}: {result.name} has no run_record.judge with model and "
                         "prompt_source_sha256; its verdicts cannot be checked, so they are not reused")
    if rr.get("run_id") != r.path.name:
        raise SystemExit(f"--reuse-verdicts: {r.arm}: {result.name} is run {rr.get('run_id')!r}, the records are "
                         f"run {r.path.name!r}")
    if rr.get("resume_legacy"):
        raise SystemExit(f"--reuse-verdicts: {r.arm}: {result.name} says the run resumed into legacy records "
                         "(run_record.resume_legacy), whose judge the records do not name and the result cannot "
                         "vouch for; its verdicts are not reused. Re-judge this arm instead (score.py without "
                         "--reuse-verdicts, or rejudge.py)")
    if rr.get("bundle_sha256") != golden_set_sha256:
        raise SystemExit(f"--reuse-verdicts: {r.arm}: the run was judged on another golden set "
                         f"({str(rr.get('bundle_sha256'))[:16]}... != {str(golden_set_sha256)[:16]}...)")
    if facts.backend != "openrouter" or j["model"] != facts.model:
        raise SystemExit(f"--reuse-verdicts: {r.arm}: the run's judge is openrouter:{j['model']}, the facts judge "
                         f"is {facts.backend}:{facts.model}; verdicts from another judge are not reused")
    if j.get("reasoning_effort") != reasoning_effort:
        raise SystemExit(f"--reuse-verdicts: {r.arm}: the run's judge reasoning effort is "
                         f"{j.get('reasoning_effort')!r}, the facts judge's is {reasoning_effort!r} "
                         "(--reasoning-effort); verdicts from other judge settings are not reused")
    if j["prompt_source_sha256"] != judge_mod.PROMPT_SOURCE_SHA256:
        raise SystemExit(f"--reuse-verdicts: {r.arm}: the run's judge prompt digest {j['prompt_source_sha256']!r} "
                         f"is not judge.py's {judge_mod.PROMPT_SOURCE_SHA256!r}")
    return {"path_name": result.name, "sha256": _sha256_file(result), "run_id": rr["run_id"],
            "model": j["model"], "reasoning_effort": j.get("reasoning_effort"),
            "prompt_version": j.get("prompt_version"), "prompt_source_sha256": j["prompt_source_sha256"]}


#: The fields of run.py's per-attempt result row (its --out `questions`) that the stored record decides: the
#: failure, whether it was scored, why not, the required-atom outcomes and every score field.
RESULT_ROW_FIELDS = ("failure", "scored", "evaluation_failed", "required_outcomes", *run_mod._UNSCORED)


def _result_row_of_record(rec: dict) -> dict:
    """What run._summarize_question writes for these fields, recomputed from a stored record."""
    return {"failure": (rec.get("answer") or {}).get("failure"), "scored": rec.get("score") is not None,
            "evaluation_failed": rec.get("evaluation_failed"),
            "required_outcomes": rec.get("required_outcomes") or {}, **(rec.get("score") or run_mod._UNSCORED)}


def check_result_matches_records(r: RunInput, result: Path, records: dict[tuple[str, int], dict]) -> None:
    """Bind the --run-result to the records: its per-attempt rows must be the rows the records give.

    run.py's --out holds one row per (question, attempt) with the attempt's
    failure, scored state, evaluation_failed, required outcomes and score
    fields. They are recomputed from the stored records and must be equal, for
    the same set of attempts. A result from another run that happens to share
    the folder name, or records rewritten after the result (a resume, perhaps
    with another judge, that changed any row), is refused before any work.
    """
    d = json.loads(result.read_text())
    rows = d.get("questions") if isinstance(d, dict) else None
    if not isinstance(rows, list):
        raise SystemExit(f"--reuse-verdicts: {r.arm}: {result.name} has no per-attempt rows (`questions`), so it "
                         "cannot be bound to the records; its verdicts are not reused")
    by_key: dict[tuple[str, int], dict] = {}
    for row in rows:
        key = (row.get("qid"), row.get("attempt", 1))
        if key in by_key:
            raise SystemExit(f"--reuse-verdicts: {r.arm}: {result.name} has {key[0]}#{key[1]} twice")
        by_key[key] = row
    for key, row in by_key.items():
        rec = records.get(key)
        if rec is None:
            raise SystemExit(f"--reuse-verdicts: {r.arm}: {result.name} has {key[0]}#{key[1]}, the records do not; "
                             "the result is not this run's")
        want = _result_row_of_record(rec)
        diff = [k for k in RESULT_ROW_FIELDS if row.get(k) != want[k]]
        if diff:
            raise SystemExit(f"--reuse-verdicts: {r.arm}: {key[0]}#{key[1]} differs between {result.name} and the "
                             f"records ({', '.join(diff)}); the result is not this run's, or the records were "
                             "rewritten after it, so its judge does not vouch for them")
    extra = sorted(set(records) - set(by_key))
    if extra:
        raise SystemExit(f"--reuse-verdicts: {r.arm}: the records have {extra[0][0]}#{extra[0][1]}, {result.name} "
                         f"does not ({len(extra)} attempts); the result is not this run's")


def check_records_judge(r: RunInput, records: dict[tuple[str, int], dict], facts: JudgeSpec,
                        reasoning_effort: str | None) -> int:
    """Refuse any stored record whose own judge is not the facts judge; returns the records that name one.

    run.py writes `judge` (model, reasoning effort, judge prompt digest) on
    every record it judges and `judge: null` on a failed attempt. A record
    that names another judge is refused even when the result's rows match,
    so a records file that mixes judges is never reused. A record without
    the key predates the field; it is vouched for only by the result
    cross-check (check_result_matches_records) and the result's run_record.
    """
    want = {"model": facts.model, "reasoning_effort": reasoning_effort,
            "prompt_source_sha256": judge_mod.PROMPT_SOURCE_SHA256}
    named = 0
    for key, rec in sorted(records.items()):
        if "judge" not in rec:
            continue
        j = rec["judge"]
        if j is None:
            if rec.get("judge_after"):
                raise SystemExit(f"--reuse-verdicts: {r.arm}: {key[0]}#{key[1]} comes from an answer-only run "
                                 "(run.py --judge-after): it holds no verdict to reuse. Drop --reuse-verdicts and "
                                 "the facts judge judges its answers")
            if not (rec.get("answer") or {}).get("failure"):
                raise SystemExit(f"--reuse-verdicts: {r.arm}: {key[0]}#{key[1]} was answered but its record names "
                                 "no judge; its verdict cannot be checked, so the run is not reused")
            continue
        named += 1
        if facts.backend != "openrouter" or not isinstance(j, dict) or j != want:
            raise SystemExit(f"--reuse-verdicts: {r.arm}: {key[0]}#{key[1]} was judged by {j!r}, the facts judge is "
                             f"{facts.backend}:{want!r}; a records file with another judge's verdicts is not "
                             "reused, even when it gives the result's rows")
    return named


#: The Archi run folder file that records the evaluator `archi eval qa` used.
ARCHI_EVALUATOR = "evaluator_profile.resolved.yaml"


def _yaml_scalar(text: str, path: tuple[str, ...]) -> str | None:
    """The scalar at `path` in a block-style YAML mapping (Archi's resolved profile), or None.

    Reads only `key: value` lines by their indentation; list items and flow
    syntax are skipped, and a missing key gives None (the caller refuses).
    """
    stack: list[tuple[int, str]] = []
    for raw in text.split("\n"):
        line = raw.split(" #", 1)[0].rstrip()
        body = line.lstrip(" ")
        if not body or body.startswith("#") or body.startswith("-") or ":" not in body:
            continue
        indent = len(line) - len(body)
        key, _, value = body.partition(":")
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, key.strip()))
        if tuple(k for _, k in stack) == path and value.strip():
            return value.strip().strip("'\"")
    return None


def load_archi_judge(r: RunInput, facts: JudgeSpec | None, evaluation_results: Path) -> dict:
    """The evaluator an Archi run used, from its evaluator_profile.resolved.yaml, checked against the facts judge.

    Archi's verdicts are reused only when the folder records its evaluator and
    `provider/model` is the facts judge's model (an `openrouter` --judge), so
    one run never mixes judges across arms. Refuses before any call.
    """
    prof = r.path / ARCHI_EVALUATOR
    if not prof.is_file():
        raise SystemExit(f"--reuse-verdicts: archi arm {r.arm}: {r.path} has no {ARCHI_EVALUATOR}, so the judge of "
                         "its evaluation_results.jsonl is unknown; its verdicts are not reused")
    if facts is None:
        raise SystemExit(f"--reuse-verdicts: archi arm {r.arm}: give the facts judge (--judge, --facts-judge) so "
                         "its model can be checked against the run's evaluator")
    text = prof.read_text()
    provider, model = (_yaml_scalar(text, ("qa", "evaluator", k)) for k in ("provider", "model"))
    if not provider or not model:
        raise SystemExit(f"--reuse-verdicts: archi arm {r.arm}: {ARCHI_EVALUATOR} has no qa.evaluator provider and "
                         "model; its verdicts are not reused")
    if facts.backend != "openrouter" or f"{provider}/{model}" != facts.model:
        raise SystemExit(f"--reuse-verdicts: archi arm {r.arm}: the run's evaluator is {provider}/{model}, the facts "
                         f"judge is {facts.backend}:{facts.model}; verdicts from another judge are not reused")
    return {"path_name": evaluation_results.name, "sha256": _sha256_file(evaluation_results),
            "model": f"{provider}/{model}"}


def load_gb_verdicts(r: RunInput) -> dict[tuple[str, int], dict]:
    """A golden-bench run's stored records, keyed by (item id, attempt), the last record of an attempt winning
    (as run.load_records and attempts.load_golden_bench)."""
    done: dict[tuple[str, int], dict] = {}
    for line in r.records_file.read_text().split("\n"):
        if line.strip():
            rec = json.loads(line)
            done[(rec["qid"], rec.get("attempt", 1))] = rec
    return done


# ---- clients and spend -------------------------------------------------------------------------------------------

class Judge:
    """One judge's client, wrapped so a run-stopping exception is remembered even where a caller swallows it."""

    def __init__(self, spec: JudgeSpec, client, ledger, *, max_calls: int | None = None):
        self.spec, self.client, self.ledger, self.max_calls = spec, client, ledger, max_calls
        self.stopped: BaseException | None = None
        self.calls = 0

    async def chat(self, messages, **kw):
        """One judge call. `calls` counts calls ATTEMPTED: it is raised before the client is called, so a call
        that fails, times out or stops the run still counts toward `max_calls`.

        Once a run-stopping exception has been seen it is raised again at once, without calling the client:
        run.attempt_record and citations.judge_support catch every other exception per try and try again,
        so without this a stopped judge would be called again by those retries.
        """
        if self.stopped is not None:
            raise self.stopped
        if self.max_calls is not None and self.calls >= self.max_calls:
            e = llm.BudgetExceeded(f"judge {self.spec.name}: call limit {self.max_calls} reached")
            self.stopped = e
            raise e
        self.calls += 1
        try:
            msg, usage = await self.client.chat(messages, **kw)
        except STOPS as e:
            self.stopped = e
            raise
        return msg, usage

    def check(self) -> None:
        """Raise the remembered stop, if any (after a unit, before it is written)."""
        if self.stopped is not None:
            raise self.stopped

    def unit_done(self) -> None:
        if hasattr(self.ledger, "release"):
            self.ledger.release()


def effort_of(a: argparse.Namespace, name: str | None) -> str | None:
    """The reasoning effort judge `name` is called with: its own --judge-reasoning-effort, else --reasoning-effort."""
    return (getattr(a, "judge_efforts", None) or {}).get(name, a.reasoning_effort)


def judged_by(a: argparse.Namespace, judges: list[JudgeSpec], facts_j: str | None, reuse: dict,
              att_by_arm: dict, golden_sha: str | None, adapter=None) -> dict | None:
    """The facts judge this run grades with: None when no facts judge is called (facts not
    scored, or every arm's facts come from stored verdicts)."""
    if "facts" not in a.scores or facts_j is None or all(arm in reuse for arm in att_by_arm):
        return None
    spec = next(j for j in judges if j.name == facts_j)
    dev = (a.eval_config or {}).get("judge_deviation")
    return {"name": spec.name, "backend": spec.backend, "model": spec.model,
            "reasoning_effort": effort_of(a, spec.name) if spec.backend in PAID_BACKENDS else None,
            # the judge call's output limit
            "max_tokens": judge_mod.MAX_TOKENS, "max_tokens_sent": True,
            "prompt_source_sha256": judge_mod.PROMPT_SOURCE_SHA256, "bundle_sha256": golden_sha,
            "harness": run_mod.harness_rev(), "eval_config_sha256": (a.eval_config or {}).get("sha256"),
            "deviation": dev["id"] if dev else None,
            # the answer key graded against, by the loaded file's sha256 (with --config, check_pin has already
            # refused a file other than the chosen key)
            "answer_key": cases.answer_key(adapter, golden_sha),
            # where an openai-direct judge's calls go when $OKG_EVAL_OPENAI_URL moves them
            # (the pseudonymizing relay); absent otherwise, so other summaries are unchanged
            **({"request_url": _url_only(os.environ["OKG_EVAL_OPENAI_URL"])}
               if spec.backend == "openai-direct" and os.environ.get("OKG_EVAL_OPENAI_URL") else {})}


def _url_only(url: str) -> str:
    """scheme://host:port/path of a URL (no credentials, query or fragment)."""
    from urllib.parse import urlsplit

    u = urlsplit(url)
    return f"{u.scheme}://{u.hostname or ''}{f':{u.port}' if u.port else ''}{u.path}"


async def open_judge(spec: JudgeSpec, ledger, a: argparse.Namespace, stack: contextlib.AsyncExitStack):
    """The real client for a judge spec (tests pass their own factory instead)."""
    if spec.backend == "openai-direct":
        import openai_direct
        client = openai_direct.Client(ledger, model=spec.model, reasoning_effort=effort_of(a, spec.name))
        stack.push_async_callback(client.aclose)
        return client
    client = llm.Client(llm.key_file_from_env(), ledger, model=spec.model, reasoning_effort=effort_of(a, spec.name))
    stack.push_async_callback(client.aclose)
    return client


# ---- units -------------------------------------------------------------------------------------------------------

def unit_key(u: dict) -> tuple:
    return (u["arm"], u["item_id"], u["attempt"], u["score"], u["judge"])


def load_units(path: Path) -> dict[tuple, dict]:
    done: dict[tuple, dict] = {}
    if path.exists():
        for line in path.read_text().split("\n"):
            if line.strip():
                u = json.loads(line)
                done[unit_key(u)] = u
    return done


class Units:
    def __init__(self, path: Path):
        self.path = path
        self.done = load_units(path)

    def has(self, key: tuple) -> bool:
        return key in self.done

    def write(self, u: dict) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
        os.chmod(self.path, 0o600)
        self.done[unit_key(u)] = u


def check_resume(units: dict[tuple, dict], att_by_arm: dict[str, list], judges: dict[str, JudgeSpec]) -> None:
    """Refuse to resume into rows from another run under the same arm, or from a judge with another model."""
    runs = {arm: {(x.source, x.run_id) for x in atts} for arm, atts in att_by_arm.items()}
    for u in units.values():
        if u["arm"] in runs and (u["source"], u["run_id"]) not in runs[u["arm"]]:
            raise SystemExit(f"private dir already holds arm {u['arm']!r} from run {u['run_id']!r}; this run reads "
                             f"{sorted(r for _, r in runs[u['arm']])}. Use another --private-dir.")
        j = judges.get(u["judge"])
        if j is not None and u.get("judge_model") != j.model:
            raise SystemExit(f"private dir already holds judge {u['judge']!r} with model {u.get('judge_model')!r}; "
                             f"this run uses {j.model!r}. Use another judge name or --private-dir.")


def _unit(x: attempts_mod.Attempt, score: str, judge: str | None, model: str | None, result: dict) -> dict:
    """One scored unit."""
    return {"eval": x.eval, "arm": x.arm, "item_id": x.item_id, "attempt": x.attempt, "score": score,
            "judge": judge, "judge_model": model,
            "source": x.source, "run_id": x.run_id,
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "result": result}


def _ans(x: attempts_mod.Attempt) -> dict:
    """The attempt as run.attempt_record's `ans` (answered or failed)."""
    return {"answer": x.answer, "failure": (x.failure or x.status) if x.status == "failed" else None}


def citations_result(x: attempts_mod.Attempt, expected: list[str], doc_names: list[str],
                     node_kinds: frozenset[str]) -> dict:
    return {"expected": citations.expected_source_recall(x, expected),
            "cited_fetched": citations.cited_fetched(x, doc_names, node_kinds=node_kinds)}


#: A golden-bench record without a stored verdict: unjudged, never scored and never re-judged.
NO_STORED_VERDICT = "no_stored_verdict"


def facts_from_record(q: dict, x: attempts_mod.Attempt, rec: dict | None) -> dict:
    """A golden-bench attempt's stored verdict (run.attempt_record's fields) as a facts result, unchanged.

    The stored score is taken as written, so correctness and hallucination
    equal run.headline over the same records. A record that holds no verdict
    (the fields missing, or neither a score nor an evaluation_failed label) is
    unjudged.
    """
    keys = ("score", "judgments", "required_outcomes")
    if rec is None or any(k not in rec for k in keys) or (rec["score"] is None and not rec.get("evaluation_failed")):
        return {"score": None, "required_outcomes": None, "evaluation_failed": None, "judgments": None,
                "unjudged": NO_STORED_VERDICT, "verdict_source": REUSED_GB}
    js = rec["judgments"]
    if js is not None and sorted(j["atom_id"] for j in js) != sorted(a["id"] for a in q["atoms"]):
        raise SystemExit(f"--reuse-verdicts: {x.arm} {x.item_id}#{x.attempt}: the stored judgments do not cover "
                         "the golden set's atoms")
    return {"score": rec["score"], "required_outcomes": rec["required_outcomes"],
            "evaluation_failed": rec.get("evaluation_failed"), "judgments": js,
            "judge_error": rec.get("judge_error"), "unjudged": None, "verdict_source": REUSED_GB}


def facts_from_verdict(q: dict, x: attempts_mod.Attempt, rec: dict) -> dict:
    """A reused Archi verdict (already mapped by cross_judge._from_archi) as a facts result."""
    if rec["answer"]["failure"]:
        if x.status != "failed":
            raise SystemExit(f"--reuse-verdicts: {x.arm} {x.item_id}#{x.attempt} is answered in answers.jsonl "
                             "but execution_failed in evaluation_results.jsonl")
        return {"score": judge_mod.failed_score(q), "required_outcomes": None, "evaluation_failed": None,
                "judgments": None, "verdict_source": REUSED}
    if x.status == "failed" or rec["answer"]["answer"] != x.answer:
        raise SystemExit(f"--reuse-verdicts: {x.arm} {x.item_id}#{x.attempt}: the verdict's answer is not the "
                         "attempt's answer")
    js = rec["judgments"]
    if rec["evaluation_failed"]:
        return {"score": None, "required_outcomes": None, "evaluation_failed": rec["evaluation_failed"],
                "judgments": None, "verdict_source": REUSED}
    if any(j["outcome"] == "unjudgeable" for j in js):
        return {"score": None, "required_outcomes": None, "evaluation_failed": "unjudgeable", "judgments": js,
                "verdict_source": REUSED}
    return {"score": judge_mod.score(q, js), "required_outcomes": run_mod.required_outcomes(q, js),
            "evaluation_failed": None, "judgments": js, "verdict_source": REUSED}


# ---- the scoring loop --------------------------------------------------------------------------------------------

@dataclass
class Plan:
    """What a run would do: per arm and score, pending units and the judge calls they would make."""
    rows: list[dict]

    def as_dict(self) -> dict:
        return {"arms": self.rows}


def plan(att_by_arm, units: Units, scores, judges, facts_judge, support_judge, reuse, exp, doc_names,
         node_kinds) -> Plan:
    rows = []
    for arm, atts in att_by_arm.items():
        row = {"arm": arm, "attempts": len(atts), "answered": sum(x.status == "answered" for x in atts),
               "failed": sum(x.status == "failed" for x in atts), "truncated": sum(x.truncated for x in atts),
               "items": len({x.item_id for x in atts}),
               "items_with_expected_sources": len({x.item_id for x in atts if exp.get(x.item_id)}),
               "calls": {}}
        for s in scores:
            if s == "citations":
                pend = [x for x in atts if not units.has((arm, x.item_id, x.attempt, s, None))]
                row["calls"][s] = {"pending_units": len(pend), "min": 0, "max": 0}
            elif s == "facts":
                j = REUSED_NAMES[atts[0].source] if arm in reuse and atts else facts_judge
                pend = [x for x in atts if not units.has((arm, x.item_id, x.attempt, s, j))]
                n = 0 if arm in reuse else sum(x.status == "answered" for x in pend)
                row["calls"][s] = {"judge": j, "pending_units": len(pend), "min": n * CALLS_PER_UNIT[s][0],
                                   "max": n * CALLS_PER_UNIT[s][1]}
            elif s == "support":
                pend = [x for x in atts if not units.has((arm, x.item_id, x.attempt, s, support_judge))]
                n = 0
                for x in pend:
                    cf = citations.cited_fetched(x, doc_names, node_kinds=node_kinds)
                    n += len(cf["fetched_list"]) if cf["status"] == "scored" else 0
                row["calls"][s] = {"judge": support_judge, "pending_units": len(pend),
                                   "min": n * CALLS_PER_UNIT[s][0], "max": n * CALLS_PER_UNIT[s][1]}
            elif s == "quality":
                per = {}
                for j in judges:
                    pend = [x for x in atts if not units.has((arm, x.item_id, x.attempt, s, j))]
                    n = sum(x.status == "answered" and bool((x.answer or "").strip()) for x in pend)
                    per[j] = {"pending_units": len(pend), "min": n * CALLS_PER_UNIT[s][0],
                              "max": n * CALLS_PER_UNIT[s][1]}
                row["calls"][s] = per
        rows.append(row)
    return Plan(rows)


async def score_all(att_by_arm, qs_by_id, units: Units, scores, clients: dict[str, Judge], *, facts_judge,
                    support_judge, quality_names: list[str], reuse: dict[str, dict], exp, doc_names,
                    domain, node_kinds, reuse_models: dict[str, str] | None = None) -> None:
    """Every pending unit, free scores first; raises a STOPS exception to end the run (units so far are kept)."""
    flat = [x for atts in att_by_arm.values() for x in atts]
    reuse_models = reuse_models or {}
    if "citations" in scores:
        for x in flat:
            key = (x.arm, x.item_id, x.attempt, "citations", None)
            if not units.has(key):
                units.write(_unit(x, "citations", None, None, citations_result(x, exp.get(x.item_id, []), doc_names,
                                                                         node_kinds)))
    if "facts" in scores:
        for x in flat:
            q = qs_by_id[x.item_id]
            if x.arm in reuse:
                name = REUSED_NAMES[x.source]
                key = (x.arm, x.item_id, x.attempt, "facts", name)
                if units.has(key):
                    continue
                rec = reuse[x.arm].get((x.item_id, x.attempt))
                if x.source == "golden-bench":
                    units.write(_unit(x, "facts", name, reuse_models.get(x.arm), facts_from_record(q, x, rec)))
                    continue
                if rec is None:
                    raise SystemExit(f"--reuse-verdicts: {x.arm} has no verdict for {x.item_id}#{x.attempt}")
                units.write(_unit(x, "facts", name, reuse_models.get(x.arm), facts_from_verdict(q, x, rec)))
                continue
            key = (x.arm, x.item_id, x.attempt, "facts", facts_judge)
            if units.has(key):
                continue
            j = clients[facts_judge]
            rec = await run_mod.attempt_record(j, q, _ans(x), x.attempt, j.ledger)
            j.unit_done()
            j.check()
            units.write(_unit(x, "facts", facts_judge, j.spec.model, result={
                "score": rec["score"], "required_outcomes": rec["required_outcomes"],
                "evaluation_failed": rec.get("evaluation_failed"), "judgments": rec["judgments"],
                "judge_error": rec.get("judge_error"), "judge_cost": rec["judge_cost"]}))
    if "support" in scores:
        for x in flat:
            key = (x.arm, x.item_id, x.attempt, "support", support_judge)
            if units.has(key):
                continue
            j = clients[support_judge]
            cf = citations.cited_fetched(x, doc_names, node_kinds=node_kinds)
            if cf["status"] == "unavailable":
                units.write(_unit(x, "support", support_judge, j.spec.model, {"status": "unavailable", "items": []}))
                continue
            items = []
            for c in cf["fetched_list"]:
                try:
                    payload = citations.support_payload(x, c)
                except ValueError as e:
                    items.append({"citation": c["citation"], "kind": c["kind"], "status": "payload_refused",
                                  "error": str(e)[:300]})
                    continue
                res = await citations.judge_support(j, payload, qid=f"{x.arm}:{x.item_id}#{x.attempt}")
                j.unit_done()
                j.check()
                items.append({"citation": c["citation"], "kind": c["kind"], "tool": payload["tool"],
                              "ordinal": payload["ordinal"], **res})
            units.write(_unit(x, "support", support_judge, j.spec.model, {"status": "judged", "items": items}))
    if "quality" in scores:
        for name in quality_names:
            j = clients[name]
            for x in flat:
                key = (x.arm, x.item_id, x.attempt, "quality", name)
                if units.has(key):
                    continue
                if x.status == "failed":
                    res = {"status": "failed"}
                else:
                    res = await rubric.score_answer(j, qs_by_id[x.item_id]["question"], x.answer, domain=domain,
                                                    qid=f"{x.arm}:{x.item_id}#{x.attempt}")
                    j.unit_done()
                    j.check()
                units.write(_unit(x, "quality", name, j.spec.model, res))


# ---- rows and summary --------------------------------------------------------------------------------------------

def attempt_rows(flat: list[attempts_mod.Attempt], units: dict[tuple, dict], *, facts_judge_for: Callable,
                 support_judge: str | None, judges: list[str]) -> list[dict]:
    """One private row per attempt with every score it has."""
    out = []
    for x in flat:
        k = (x.arm, x.item_id, x.attempt)
        f = units.get((*k, "facts", facts_judge_for(x.arm)))
        c = units.get((*k, "citations", None))
        s = units.get((*k, "support", support_judge))
        out.append({
            "eval": x.eval, "arm": x.arm, "item_id": x.item_id, "attempt": x.attempt, "source": x.source,
            "run_id": x.run_id, "status": x.status, "failure": x.failure,
            # answered by the forced final call at the call limit; reached the call limit at all
            "forced_final": x.forced_final, "reached_call_limit": x.reached_call_limit,
            # only on tries answered under the model-call limit
            **({"forced_final_reason": x.forced_final_reason, "reached_model_turn_limit": x.reached_model_turn_limit,
                "tool_call_safety_cap_hit": x.tool_call_safety_cap_hit}
               if x.reached_model_turn_limit is not None else {}),
            "facts": None if f is None else {k2: f["result"].get(k2) for k2 in
                                             ("score", "required_outcomes", "evaluation_failed", "unjudged")},
            "citations": None if c is None else c["result"],
            "support": None if s is None else s["result"]["items"],
            "quality": {j: units[(*k, "quality", j)]["result"] for j in judges if (*k, "quality", j) in units},
        })
    return out


def _r(v: float | None) -> float | None:
    return None if v is None else round(v, 4)


def _mean(vals) -> float | None:
    vals = list(vals)
    return _r(sum(vals) / len(vals)) if vals else None


def facts_summary(rows: list[dict], qs_by_id: dict[str, dict], judge_name: str) -> dict:
    """The harness's own metrics (run.headline, run.question_table) over this arm's attempts."""
    hrows = []
    for r in rows:
        f = r["facts"]
        if f is None:
            continue
        q = qs_by_id[r["item_id"]]
        hrows.append({"qid": r["item_id"], "attempt": r["attempt"], "failure": r["failure"] or
                      (r["status"] if r["status"] == "failed" else None),
                      "scored": f["score"] is not None, "evaluation_failed": f["evaluation_failed"],
                      "required_outcomes": f["required_outcomes"] or {}, "group": q.get("group", q.get("category")),
                      "tier": q.get("tier"), "time_sensitive": bool(q.get("time_sensitive")),
                      "forced_final": bool(r.get("forced_final")),
                      **(f["score"] or run_mod._UNSCORED)})
    # the same attempts with every forced final answer scored as a step_limit failure: the arm's score without the
    # rescue, comparable with agents never rescued
    unforced = [{**r, "failure": "step_limit", "scored": True, "evaluation_failed": None, "required_outcomes": {},
                 **judge_mod.failed_score(qs_by_id[r["qid"]])} if r["forced_final"] else r for r in hrows]
    outcomes: Counter = Counter()
    for r in hrows:
        if r["scored"]:
            outcomes.update(r["required_outcomes"])
    return {"judge": judge_name, "headline": run_mod.headline(hrows),
            "evaluation_failed": dict(Counter(r["evaluation_failed"] for r in hrows if r["evaluation_failed"])),
            "unjudged_attempts": sum(not r["scored"] for r in hrows),
            "unjudged": sum(bool(r["facts"].get("unjudged")) for r in rows if r["facts"] is not None),
            "required_outcomes": {o: outcomes.get(o, 0) for o in judge_mod.OUTCOMES},
            "forced_final_answers": sum(r["forced_final"] for r in hrows),
            "required_recall_mean": _mean(r["required_recall"] for r in hrows
                                          if r["scored"] and r.get("required_recall") is not None),
            "without_forced_final": {"headline": run_mod.headline(unforced),
                                     "required_recall_mean": _mean(r["required_recall"] for r in unforced if r["scored"]
                                                                   and r.get("required_recall") is not None)},
            "per_question": run_mod.question_table(hrows)}


def citations_summary(rows: list[dict]) -> dict:
    cs = [r["citations"] for r in rows if r["citations"] is not None]
    exp = [c["expected"] for c in cs]
    cf = [c["cited_fetched"] for c in cs]
    scored = [c for c in cf if c["status"] == "scored"]
    # Keys are `kind_<kind>` (kind_url, kind_path, ...), not the bare kind names: the privacy allow-list then
    # holds no generic `url` or `path` key that another result could use for private text.
    cited_by_kind = {f"kind_{k}": sum(c["by_kind"][k]["cited"] for c in scored) for k in citations.KINDS}
    unfetched_by_kind = {f"kind_{k}": sum(u["kind"] == k for c in scored for u in c["unfetched"])
                         for k in citations.KINDS}
    cited, fetched = sum(c["cited"] for c in scored), sum(c["fetched"] for c in scored)
    return {
        "expected_sources": {"recall_mean": _mean(e["recall"] for e in exp if e["recall"] is not None),
                             "applicable": sum(e["recall"] is not None for e in exp),
                             "unavailable": sum(e["status"] == "unavailable" for e in exp),
                             "not_applicable": sum(e["status"] == "not_applicable" for e in exp)},
        "cited_fetched": {"answers_scored": len(scored),
                          "no_citations": sum(c["status"] == "no_citations" for c in cf),
                          "unavailable": sum(c["status"] == "unavailable" for c in cf),
                          "cited": cited, "fetched": fetched,
                          "rate_pooled": _r(fetched / cited) if cited else None,
                          "rate_mean_per_answer": _mean(c["rate"] for c in scored),
                          "cited_by_kind": cited_by_kind, "unfetched_by_kind": unfetched_by_kind},
    }


def support_summary(rows: list[dict], judge_name: str) -> dict:
    items = [i for r in rows for i in (r["support"] or [])]
    judged = [i for i in items if i.get("status") == "judged"]
    n = len(judged)
    counts = {v: sum(i["verdict"] == v for i in judged) for v in citations.SUPPORT_VERDICTS}
    return {"judge": judge_name, "judged": n, **counts,
            **{f"share_{v}": (_r(counts[v] / n) if n else None) for v in citations.SUPPORT_VERDICTS},
            "judge_failed": sum(i.get("status") == "judge_failed" for i in items),
            "payload_refused": sum(i.get("status") == "payload_refused" for i in items),
            "attempts_unavailable": sum(r["support"] is not None and r["citations"] is not None and
                                        r["citations"]["cited_fetched"]["status"] == "unavailable" for r in rows)}


def quality_summary(rows: list[dict], arms: list[str], judges: list[str]) -> dict:
    """rubric.common_success over every arm and judge, with its per-arm and per-judge maps written as lists."""
    qrows = []
    for r in rows:
        for j in judges:
            res = r["quality"].get(j)
            if res is None:  # not judged yet (a stopped run): the item cannot be in the common-success subset
                qrows.append({"arm": r["arm"], "item": r["item_id"], "attempt": r["attempt"], "judge": j,
                              "status": "unjudged"})
                continue
            qrows.append({"arm": r["arm"], "item": r["item_id"], "attempt": r["attempt"], "judge": j,
                          "status": res["status"], **{d: res.get(d) for d in rubric.DIMENSIONS}})
    cs = rubric.common_success(qrows, arms, judges)
    rnd = lambda d: {k: _r(v) for k, v in d.items()}  # noqa: E731
    return {"subset_size": cs["subset_size"], "items_total": cs["items_total"], "subset_items": cs["subset_items"],
            "arms": cs["arms"], "judges": cs["judges"],
            "per_arm": [{"arm": a, **rnd(cs["per_arm"][a])} for a in arms],
            "per_judge": [{"judge": j, "arm": a, **rnd(cs["per_judge"][j][a])} for j in judges for a in arms],
            "counts": [{"arm": a, **cs["counts"][a]} for a in arms],
            "agreement": judge_agreement(qrows, judges)}


def judge_agreement(qrows: list[dict], judges: list[str]) -> list[dict]:
    """For each pair of judges, how closely they score the same answers (a panel reports this every run).

    Over every attempt both judges scored (status `scored` from each, any arm, in the subset or not): `pairs`
    attempts, `mean_diff` the mean of (second judge's four-dimension mean minus the first's), and `within_1` and
    `exact` the shares of the 4 x pairs dimension scores that differ by at most 1 point and by 0.
    """
    by = {}
    for r in qrows:
        if r["status"] == "scored":
            by.setdefault((r["arm"], r["item"], r["attempt"]), {})[r["judge"]] = r
    out = []
    for i, ja in enumerate(judges):
        for jb in judges[i + 1:]:
            both = [(d[ja], d[jb]) for d in by.values() if ja in d and jb in d]
            dims = [(x[k], y[k]) for x, y in both for k in rubric.DIMENSIONS]
            out.append({"judge_a": ja, "judge_b": jb, "pairs": len(both),
                        "mean_diff": _mean(sum(y[k] - x[k] for k in rubric.DIMENSIONS) / len(rubric.DIMENSIONS)
                                           for x, y in both),
                        "within_1": _r(sum(abs(x - y) <= 1 for x, y in dims) / len(dims)) if dims else None,
                        "exact": _r(sum(x == y for x, y in dims) / len(dims)) if dims else None})
    return out


def summarize(att_by_arm, rows: list[dict], qs_by_id, scores, *, facts_judge_for, support_judge, judges) -> dict:
    per_arm = []
    for arm, atts in att_by_arm.items():
        rs = [r for r in rows if r["arm"] == arm]
        entry: dict[str, Any] = {
            "arm": arm, "runner": atts[0].source if atts else None,
            # the eval.toml experiment the answers came from (run.py records it); None = the standard setup
            "variant": atts[0].variant if atts else None,
            "run_id": atts[0].run_id if atts else None, "attempts": len(atts),
            "answered_attempts": sum(x.status == "answered" for x in atts),
            "failures": dict(Counter(x.failure or "unlabelled" for x in atts if x.status == "failed")),
            # tries answered by the forced final call at the call limit, and tries that reached the
            # call limit at all (None when this runner does not record it)
            "forced_final_answers": sum(x.forced_final for x in atts),
            "reached_call_limit": (sum(bool(x.reached_call_limit) for x in atts)
                                   if any(x.reached_call_limit is not None for x in atts) else None),
            # arms with tries under the model-call limit only: tries answered by the
            # forced call at the model-call limit, tries that reached it, and tries that hit the tool-call safety cap
            **({"forced_at_model_turn_limit": sum(x.forced_final and x.forced_final_reason == "model_turn_limit"
                                                  for x in atts),
                "reached_model_turn_limit": sum(bool(x.reached_model_turn_limit) for x in atts),
                "tool_call_safety_cap_hit": sum(bool(x.tool_call_safety_cap_hit) for x in atts)}
               if any(x.reached_model_turn_limit is not None for x in atts) else {})}
        if "facts" in scores:
            entry["facts"] = facts_summary(rs, qs_by_id, facts_judge_for(arm))
        if "citations" in scores:
            entry["citations"] = citations_summary(rs)
        if "support" in scores:
            entry["support"] = support_summary(rs, support_judge)
        per_arm.append(entry)
    out: dict[str, Any] = {"arms": per_arm}
    if "facts" in scores and len(per_arm) > 1:
        # every arm against the first, paired bootstrap 95% interval on facts correctness (B minus A)
        first = per_arm[0]
        # (Report template: all questions first, then the view without questions where either arm overflowed)
        out["comparisons"] = [{
            "a": first["arm"], "b": e["arm"],
            "all_questions": compare_mod.compare_tables(first["arm"], first["facts"]["per_question"], e["arm"],
                                                        e["facts"]["per_question"], keep_overflow=True),
            "no_overflow": compare_mod.compare_tables(first["arm"], first["facts"]["per_question"], e["arm"],
                                                      e["facts"]["per_question"])} for e in per_arm[1:]]
    if "quality" in scores:
        out["quality"] = quality_summary(rows, list(att_by_arm), judges)
    return out


def run_record(a, inputs: list[RunInput], att_by_arm, adapter, judges: list[JudgeSpec], *, exp, facts_judge,
               support_judge, domain, ids: list[str] | None, node_kinds: frozenset[str],
               es: ExpectedSources | None = None, reuse_src: dict[str, dict] | None = None) -> dict:
    disc = rubric.domain_disclosure(domain)
    return {
        "run_id": a.run_id,
        "harness": run_mod.harness_rev(),
        "eval_config": a.eval_config,
        "quality_judges": quality_judge_names(a, judges) if "quality" in a.scores else [],
        "inputs": [{"arm": r.arm, "runner": r.source, "run_id": att_by_arm[r.arm][0].run_id if att_by_arm[r.arm]
                    else r.path.name, "path_name": r.records_file.name, "sha256": _sha256_file(r.records_file),
                    "attempts": len(att_by_arm[r.arm]),
                    # where reused facts verdicts came from: the file, its sha256 and (golden-bench) the run's judge
                    "judge": (reuse_src or {}).get(r.arm)} for r in inputs],
        "case_loader": a.loader if a.loader == "golden" else Path(a.loader).name,
        "bundle_sha256": cases.digest(adapter, a.bundle),
        "expected_sources_items": sum(bool(v) for v in exp.values()),
        # the --expected-sources file: its name, sha256, version and owner
        "expected_sources": None if es is None else {"path_name": es.path_name, "sha256": es.sha256,
                                                     "version": es.version, "owner": es.owner},
        "doc_names_sha256": _sha256_file(Path(a.doc_names)) if a.doc_names else None,
        "node_kinds": sorted(node_kinds),
        "filter": {"ids": ids, "only_attempt": a.only_attempt},
        "judges": [{"name": j.name, "backend": j.backend, "model": j.model,
                    "reasoning_effort": effort_of(a, j.name) if j.backend in PAID_BACKENDS else None}
                   for j in judges],
        "facts_judge": facts_judge, "support_judge": support_judge, "reuse_verdicts": bool(a.reuse_verdicts),
        "prompts": {
            "judge": {"prompt_version": judge_mod.PROMPT_VERSION,
                      "prompt_source_sha256": judge_mod.PROMPT_SOURCE_SHA256,
                      "sha256": _sha256_file(HERE / "judge.py")},
            "rubric": {"sha256": _sha256_file(HERE / "rubric.py"), "prompt_source": disc["prompt_source"],
                       "prompt_commit": disc["prompt_commit"], "verbatim_sha256": disc["verbatim_sha256"],
                       "template_sha256": disc["template_sha256"],
                       "system_prompt_sha256": hashlib.sha256(disc["system_prompt"].encode()).hexdigest(),
                       "domain_substitution": None if domain is None else
                       {"assistant": domain.assistant, "operator": domain.operator}},
            "citations": {"sha256": _sha256_file(HERE / "citations.py"),
                          "support_prompt_sha256": hashlib.sha256(
                              citations.SUPPORT_SYSTEM_PROMPT.encode()).hexdigest()},
        },
        "budget_usd": a.budget, "max_call_usd": a.max_call_usd, "reserve_usd": a.reserve,
        "spend_prefix": a.spend_prefix or a.run_id,
    }


# ---- resume fingerprint ------------------------------------------------------------------------------------------

FINGERPRINT = "inputs_fingerprint.json"


def _sha256_json(v: Any) -> str:
    return hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def inputs_fingerprint(a, adapter, qs: list[dict], exp, doc_names: list[str], domain, judges: list[JudgeSpec],
                       ids: list[str] | None, node_kinds: frozenset[str], es: ExpectedSources | None = None,
                       reuse_src: dict[str, dict] | None = None, external: list | None = None) -> dict:
    """What the saved units depend on, besides the arms' runs (check_resume) and the code (run_record)."""
    return {
        # an external file's answers live under its file name: pin the bytes, so an edited file never reuses grades
        "external_inputs": {r.arm: _sha256_file(r.path) for r in external} if external else None,
        "case_loader": a.loader if a.loader == "golden" else Path(a.loader).name,
        "bundle_sha256": cases.digest(adapter, a.bundle),
        "golden_set_sha256": _sha256_json(qs),
        "expected_sources_sha256": _sha256_json(exp),
        "expected_sources_file": None if es is None else {"sha256": es.sha256, "version": es.version,
                                                          "owner": es.owner},
        "reuse_verdicts": dict(sorted((reuse_src or {}).items())),
        "doc_names_sha256": _sha256_json(doc_names),
        "node_kinds": sorted(node_kinds),
        "domain": None if domain is None else {"assistant": domain.assistant, "operator": domain.operator},
        "reasoning_effort": a.reasoning_effort,
        # None (not {}) without --judge-reasoning-effort, so private dirs saved before this key existed still resume
        "judge_reasoning_efforts": dict(sorted(a.judge_efforts.items())) if getattr(a, "judge_efforts", None) else None,
        "judges": {j.name: {"backend": j.backend, "model": j.model} for j in judges},
        # the judge output limit (judge.MAX_TOKENS): units graded under another limit never resume
        "judge_max_tokens": judge_mod.MAX_TOKENS,
        "filter": {"ids": ids, "only_attempt": a.only_attempt},
    }


def check_fingerprint(priv: Path, units: dict, fp: dict) -> dict:
    """Refuse to resume into units scored on other inputs. Returns the fingerprint to keep (judges merged)."""
    path = priv / FINGERPRINT
    if not units:  # nothing saved yet: nothing to protect
        return fp
    if not path.exists():
        raise SystemExit(f"{priv} holds {len(units)} saved units but no {FINGERPRINT}: their inputs are "
                         "unknown, so they cannot be resumed. Use another --private-dir.")
    saved = json.loads(path.read_text())
    diff = sorted(k for k in (set(saved) | set(fp)) - {"judges"} if saved.get(k) != fp.get(k))
    for name, spec in fp["judges"].items():
        old = saved.get("judges", {}).get(name)
        if old is not None and old != spec:
            diff.append(f"judges.{name}")
    if diff:
        raise SystemExit(f"{priv} holds units scored on other inputs (differs: {', '.join(diff)}). Resume only "
                         "with the same inputs, or use another --private-dir.")
    return {**fp, "judges": {**saved.get("judges", {}), **fp["judges"]}}


def parse_node_kinds(spec: str | None) -> frozenset[str]:
    if spec is None:
        return citations.DEFAULT_NODE_KINDS
    kinds = frozenset(k.strip() for k in spec.split(",") if k.strip())
    bad = sorted(k for k in kinds if not citations.NODE_KIND.fullmatch(k))
    if not kinds or bad:
        raise SystemExit(f"--node-kinds: a comma-separated list of lower-case node kinds, got {bad or spec!r}")
    return kinds


# ---- CLI ---------------------------------------------------------------------------------------------------------

def _args(argv: list[str] | None) -> argparse.Namespace:
    # no abbreviations: `--bud 999` must not slip past eval.toml's lock (eval_config.expand)
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    p.add_argument("--run", action="append", required=True,
                   help="ARM=SOURCE:PATH (golden-bench, archi or external)")
    p.add_argument("--eval", required=True, help="eval name recorded on every attempt")
    p.add_argument("--run-id", required=True, help="this scoring run's id (ledger rows are filed under it)")
    p.add_argument("--bundle", required=True, help="the golden set: the CMS zip, or the root a json config reads")
    p.add_argument("--loader", default="golden", help="case loader: `golden` (the CMS bundle), `export_dir` or a json_cases config (.json)")
    p.add_argument("--doc-names", help="document names the deployment lists (JSON list or one per line)")
    p.add_argument("--node-kinds", help="comma-separated okg node kinds counted as cited node ids "
                                        "(default: citations.DEFAULT_NODE_KINDS)")
    p.add_argument("--scores", default="facts,citations", help=f"comma-separated subset of {','.join(SCORES)}")
    p.add_argument("--judge", action="append", default=[], help="NAME=BACKEND:MODEL (openrouter or openai-direct)")
    p.add_argument("--config", help="the eval's eval.toml (eval_config.py): sets the eval's and the standard's "
                                    "flags; those flags may then not be given here")
    p.add_argument("--variant", help="with --config: a [variants.<name>] of eval.toml (e.g. another judge panel)")
    p.add_argument("--quality-judges", help="comma-separated judge names for answer quality (default: every --judge)")
    p.add_argument("--facts-judge", help="judge name for facts (default: the first --judge)")
    p.add_argument("--support-judge", help="judge name for citation support (default: the first --judge)")
    p.add_argument("--reuse-verdicts", action="store_true",
                   help="facts from stored verdicts, no judge call: archi arms from evaluation_results.jsonl, "
                        "golden-bench arms from their records (judge checked against --run-result)")
    p.add_argument("--run-result", action="append", default=[],
                   help="ARM=PATH: run.py's --out result for a golden-bench arm (its judge model and prompt "
                        "digest); required for each golden-bench arm with --reuse-verdicts")
    p.add_argument("--expected-sources",
                   help="the expected-sources file (version, owner, golden_set_sha256, items); the only source "
                        "of expected sources. Without it every item is not applicable")
    p.add_argument("--reasoning-effort", default=None, help="OpenRouter reasoning effort; default none (astra)")
    p.add_argument("--judge-reasoning-effort", action="append", default=[],
                   help="NAME=EFFORT: judge NAME's own reasoning effort (with --config, set by eval.toml for an openai-direct "
                        "judge and refused on the command line)")
    p.add_argument("--deviation", help="with --config: the changes-log id that allows a facts judge other than the "
                                       "config's (recorded as eval_config.judge_deviation)")
    p.add_argument("--domain-assistant", help="replaces 'CMS Computing Operations' in the quality prompt")
    p.add_argument("--domain-operator", help="replaces 'CMS computing operator' in the quality prompt")
    p.add_argument("--ledger", help="spend ledger (required for paid scores)")
    p.add_argument("--budget", type=float, help="USD cap on ledger rows whose run starts with --spend-prefix")
    p.add_argument("--spend-prefix", help="ledger run prefix the budget covers (default: --run-id)")
    p.add_argument("--max-call-usd", type=float, default=0.10, help="reserved per OpenRouter call in flight")
    p.add_argument("--reserve", type=float, default=0.05)
    p.add_argument("--ids", help="score only these item ids (comma-separated)")
    p.add_argument("--only-attempt", type=int, help="score only this attempt number")
    p.add_argument("--private-dir", required=True, help="private output (mode 700): rows, units, attempts")
    p.add_argument("--out", required=True, help="committed summary: ids and metrics only")
    p.add_argument("--dry-run", action="store_true", help="load and count; no judge call; nothing written")
    argv, cfg_rec = eval_config.expand(sys.argv[1:] if argv is None else argv, "score")
    a = p.parse_args(argv)
    a.eval_config = cfg_rec
    if a.variant is not None:
        p.error("--variant needs --config (variants live in eval.toml)")
    if a.deviation is not None:  # with --config, eval_config.expand takes it (score_judge_argv)
        p.error("--deviation needs --config (it allows a facts judge other than the config's)")
    a.judge_efforts = {}
    for spec in a.judge_reasoning_effort:
        name, sep, effort = spec.partition("=")
        if not sep or not name or not effort or name in a.judge_efforts:
            p.error(f"--judge-reasoning-effort wants NAME=EFFORT, once per judge; got {spec!r}")
        a.judge_efforts[name] = effort
    a.scores = [s for s in a.scores.split(",") if s]
    bad = sorted(set(a.scores) - set(SCORES))
    if bad or not a.scores:
        p.error(f"--scores: unknown {bad}; choose from {list(SCORES)}")
    if bool(a.domain_assistant) != bool(a.domain_operator):
        p.error("give both --domain-assistant and --domain-operator, or neither (the paper's text)")
    return a


def _judge_names(a, judges: list[JudgeSpec], runs: list[RunInput]) -> tuple[str | None, str | None]:
    names = [j.name for j in judges]
    if len(set(names)) != len(names):
        raise SystemExit("--judge names must be unique")
    first = names[0] if names else None
    facts_j = a.facts_judge or first
    support_j = a.support_judge or first
    for label, n in (("--facts-judge", a.facts_judge), ("--support-judge", a.support_judge)):
        if n and n not in names:
            raise SystemExit(f"{label} {n!r} is not a --judge")
    unknown_e = sorted(set(getattr(a, "judge_efforts", None) or {}) - set(names))
    if unknown_e:
        raise SystemExit(f"--judge-reasoning-effort {unknown_e} not a --judge")
    unknown_q = [n for n in quality_judge_names(a, judges) if n not in names]
    if unknown_q:
        raise SystemExit(f"--quality-judges {unknown_q} not a --judge")
    needs_facts_judge = "facts" in a.scores
    if needs_facts_judge and a.reuse_verdicts and not judges:
        raise SystemExit("--reuse-verdicts needs the facts judge (--judge NAME=openrouter:MODEL): its model is "
                         "checked against every arm's stored judge; no call is made")
    if (needs_facts_judge or {"support", "quality"} & set(a.scores)) and not judges:
        raise SystemExit("paid scores need at least one --judge")
    return facts_j, support_j


def quality_judge_names(a, judges: list[JudgeSpec]) -> list[str]:
    """The answer-quality judges: --quality-judges, else every --judge."""
    if a.quality_judges is None:
        return [j.name for j in judges]
    names = [n.strip() for n in a.quality_judges.split(",") if n.strip()]
    if not names or len(set(names)) != len(names):
        raise SystemExit("--quality-judges wants distinct judge names")
    return names


async def amain(a: argparse.Namespace, *, client_factory=None) -> int:
    inputs = [parse_run(s) for s in a.run]
    if len({r.arm for r in inputs}) != len(inputs):
        raise SystemExit("each --run needs its own arm name")
    judges = [parse_judge(s) for s in a.judge]
    facts_j, support_j = _judge_names(a, judges, inputs)
    node_kinds = parse_node_kinds(a.node_kinds)
    results: dict[str, Path] = {}
    for spec in a.run_result:
        arm, path = parse_run_result(spec)
        if arm in results:
            raise SystemExit(f"--run-result: arm {arm} given twice")
        results[arm] = path
    if results and not a.reuse_verdicts:
        raise SystemExit("--run-result is read only with --reuse-verdicts")
    if results and "facts" not in a.scores:
        raise SystemExit("--run-result is read only for the facts score: add facts to --scores, or drop "
                         "--run-result")
    gb_arms = {r.arm for r in inputs if r.source == "golden-bench"}
    if sorted(set(results) - gb_arms):
        raise SystemExit(f"--run-result: not a golden-bench arm: {sorted(set(results) - gb_arms)}")
    domain = rubric.Domain(a.domain_assistant, a.domain_operator) if a.domain_assistant else None

    adapter = cases.load_adapter(a.loader)
    qs = adapter.load(a.bundle)
    qs_by_id = {q["id"]: q for q in qs}
    golden_sha = cases.digest(adapter, a.bundle)
    eval_config.check_pin(a.eval_config, golden_sha)
    es = load_expected_sources(a.expected_sources, golden_sha, qs_by_id) if a.expected_sources else None
    exp = expected_sources(adapter, qs, es)
    doc_names = load_doc_names(a.doc_names)
    att_by_arm = {r.arm: load_attempts(r, a.eval) for r in inputs}
    ids = sorted({i.strip() for i in a.ids.split(",") if i.strip()}) if a.ids is not None else None
    if ids is not None:
        unknown_ids = [i for i in ids if i not in qs_by_id]
        if not ids or unknown_ids:
            raise SystemExit(f"--ids: not in the golden set: {unknown_ids[:5] or a.ids!r}")
    if ids is not None or a.only_attempt is not None:
        keep = set(ids) if ids is not None else None
        att_by_arm = {arm: [x for x in atts if (keep is None or x.item_id in keep)
                            and (a.only_attempt is None or x.attempt == a.only_attempt)]
                      for arm, atts in att_by_arm.items()}
    for arm, atts in att_by_arm.items():
        variants = sorted({str(x.variant) for x in atts})
        if len(variants) > 1:
            raise SystemExit(f"{arm}: its answers come from different setups ({variants}); score each separately")
        unknown = sorted({x.item_id for x in atts} - set(qs_by_id))
        if unknown:
            raise SystemExit(f"{arm}: items not in the golden set: {unknown[:5]} ({len(unknown)})")
        keys = [(x.item_id, x.attempt) for x in atts]
        if len(set(keys)) != len(keys):
            raise SystemExit(f"{arm}: an (item, attempt) occurs twice")
    # Reuse: every arm's facts come from stored verdicts, or none do (never mixed with new judgments). Every check
    # below runs before any client exists.
    reuse: dict[str, dict] = {}
    reuse_src: dict[str, dict] = {}
    ext_arms = sorted(r.arm for r in inputs if r.source == "external")
    if a.reuse_verdicts and "facts" in a.scores and ext_arms:
        raise SystemExit(f"--reuse-verdicts: external arms {ext_arms} carry no stored verdicts; score their facts "
                         "with the facts judge (drop --reuse-verdicts)")
    if a.reuse_verdicts and "facts" in a.scores:
        facts_spec = next((j for j in judges if j.name == facts_j), None)
        for r in inputs:
            if r.source == "archi":
                reuse[r.arm] = load_verdicts(r)
                reuse_src[r.arm] = load_archi_judge(r, facts_spec, r.path / "evaluation_results.jsonl")
            else:
                reuse_src[r.arm] = load_run_judge(r, results.get(r.arm), facts_spec, golden_sha,
                                                  effort_of(a, facts_j))
                reuse[r.arm] = load_gb_verdicts(r)
                check_result_matches_records(r, results[r.arm], reuse[r.arm])
                check_records_judge(r, reuse[r.arm], facts_spec, effort_of(a, facts_j))
    reuse_models = {arm: src["model"] for arm, src in reuse_src.items() if "model" in src}
    runner_of = {r.arm: r.source for r in inputs}
    facts_judge_for = lambda arm: REUSED_NAMES[runner_of[arm]] if arm in reuse else facts_j  # noqa: E731

    priv = Path(a.private_dir)
    units = Units(priv / "units.jsonl")
    spec_by_name = {j.name: j for j in judges}
    check_resume(units.done, att_by_arm, spec_by_name)
    fingerprint = check_fingerprint(priv, units.done,
                                    inputs_fingerprint(a, adapter, qs, exp, doc_names, domain, judges, ids, node_kinds,
                                                       es=es, reuse_src=reuse_src,
                                                       external=[r for r in inputs if r.source == "external"]))
    paid = [s for s in a.scores if s not in FREE_SCORES]
    facts_by = judged_by(a, judges, facts_j, reuse, att_by_arm, golden_sha, adapter)

    if a.dry_run:
        pl = plan(att_by_arm, units, a.scores, quality_judge_names(a, judges), facts_j, support_j, reuse, exp,
                  doc_names,
                  node_kinds)
        print(json.dumps({"dry_run": True, "scores": a.scores, "judges": [asdict(j) for j in judges],
                          "judged_by": facts_by,
                          "judge_deviation": (a.eval_config or {}).get("judge_deviation"),
                          "items": len(qs), "items_with_expected_sources": sum(bool(v) for v in exp.values()),
                          "reuse_verdicts": sorted(reuse), **pl.as_dict()}, indent=1))
        return 0

    priv.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(priv, 0o700)
    (priv / FINGERPRINT).write_text(json.dumps(fingerprint, indent=1, sort_keys=True) + "\n")
    os.chmod(priv / FINGERPRINT, 0o600)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    quality_names = quality_judge_names(a, judges) if "quality" in a.scores else []
    needed: list[str] = []
    if "facts" in a.scores and any(arm not in reuse for arm in att_by_arm):
        needed.append(facts_j)
    if "support" in a.scores:
        needed.append(support_j)
    if "quality" in a.scores:
        needed += quality_names
    needed = list(dict.fromkeys(n for n in needed if n))
    if paid and needed and (a.ledger is None or a.budget is None):
        raise SystemExit("paid scores need --ledger and --budget")
    guard = (cross_judge.SpendGuard(a.ledger, a.spend_prefix or a.run_id, a.budget, a.max_call_usd, a.reserve)
             if needed else None)
    spent_before = guard.prefix_spend() if guard else 0.0
    stopped_early = None
    clients: dict[str, Judge] = {}
    async with contextlib.AsyncExitStack() as stack:
        try:
            for name in needed:
                spec = spec_by_name[name]
                ledger = cross_judge.CountingLedger(a.ledger, a.budget, a.reserve, a.run_id,
                                                    guard=guard if spec.backend in PAID_BACKENDS else None)
                client = (client_factory(spec, ledger) if client_factory is not None
                          else await open_judge(spec, ledger, a, stack))
                clients[name] = Judge(spec, client, ledger)
            await score_all(att_by_arm, qs_by_id, units, a.scores, clients, facts_judge=facts_j,
                            support_judge=support_j, quality_names=quality_names, reuse=reuse, exp=exp,
                            doc_names=doc_names, domain=domain, node_kinds=node_kinds, reuse_models=reuse_models)
        except STOPS as e:
            stopped_early = f"{'budget' if isinstance(e, llm.BudgetExceeded) else 'stopped'}: {type(e).__name__}: " \
                            f"{str(e)[:300]}"
            print(f"STOP {stopped_early}", file=sys.stderr, flush=True)

    flat = [x for atts in att_by_arm.values() for x in atts]
    rows = attempt_rows(flat, units.done, facts_judge_for=facts_judge_for, support_judge=support_j,
                        judges=quality_names)
    with (priv / "rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    attempts_mod.dump_jsonl(flat, priv / "attempts.jsonl")
    for name in ("rows.jsonl", "attempts.jsonl"):
        os.chmod(priv / name, 0o600)

    summary = {
        "run_id": a.run_id, "eval": a.eval, "scores": a.scores,
        # true when any arm's answers or this scoring came from an eval.toml experiment: not official numbers
        "exploratory": bool(((a.eval_config or {}).get("variant")) or any(
            x.variant for atts in att_by_arm.values() for x in atts[:1])),
        "run_record": {**run_record(a, inputs, att_by_arm, adapter, judges, exp=exp, facts_judge=facts_j,
                                    support_judge=support_j, domain=domain, ids=ids, node_kinds=node_kinds, es=es,
                                    reuse_src=reuse_src),
                       # the facts judge that graded this run
                       "judged_by": facts_by},
        "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stopped_early": stopped_early,
        "spend_usd_this_invocation": round(guard.prefix_spend() - spent_before, 4) if guard else 0.0,
        **summarize(att_by_arm, rows, qs_by_id, a.scores, facts_judge_for=facts_judge_for, support_judge=support_j,
                    judges=quality_names),
    }
    Path(a.out).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({"rows": len(rows), "units": len(units.done), "stopped_early": stopped_early}))
    return 1 if stopped_early else 0


def main(argv: list[str] | None = None, *, client_factory=None) -> int:
    return asyncio.run(amain(_args(argv), client_factory=client_factory))


if __name__ == "__main__":
    sys.exit(main())
