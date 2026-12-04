"""Score 3, answer quality: the A2rchi paper's reference-free judge.

Source: A2rchi `scripts/run_evaluation.py` at commit
a0e86aa0fecaaad6f3fc4de55516fbf59f744037 (file sha256 98e3d35d7812...).
Lines 125-282 of that file (the RUBRIC_* constants, BASE_DIMENSIONS,
`get_dimensions`, `build_judge_prompt` and `parse_judge_json`) are copied
below byte for byte between the VERBATIM markers; `VERBATIM_SHA256` is the
sha256 of that block and the module refuses to import if the block changed.
The paper's rendered source-free template (paper_data/20260523_114254/
appendix/judge_prompt_template_source_free.txt, sha256 `TEMPLATE_SHA256`) is
`build_judge_prompt("{{QUESTION}}", "{{GENERATED_ANSWER}}")`, also checked at
import.

Judge call, as the paper (`call_llm_judge`, `judge_gpt55_common_success.py`):
system message "You are an expert evaluator. Always respond with valid JSON.",
the prompt as the only user message, `response_format={"type": "json_object"}`,
no temperature, and the paper's `parse_judge_json` (accepts a fenced block).

The one allowed change is `domain`: the two CMS-specific phrases of the
source-free prompt ("CMS Computing Operations" in the opening sentence and
"CMS computing operator" in the helpfulness rubric) are replaced by the
deployment's own phrases. `domain=None` gives the paper's text byte for byte.
The substitution is made on the template before the question and answer are
inserted, so text inside a question or answer is never altered. A run
discloses the phrases it used with `domain_disclosure`.

Differences from the paper's scoring loop, both stricter:
- a score must be a JSON integer 1-5 (an integral float such as 4.0 is
  accepted); the paper's `int()` cast also accepted "4" and truncated 4.7;
- a bad reply (unparseable, a dimension missing, non-integer, out of range) is
  retried once, then the answer is `judge_failed`: never scored, left out of
  every mean and counted per arm.
An empty or whitespace answer scores 1 on all four without a judge call
(status `empty`), as the paper's rubric says a non-response scores 1.

Only the source-free prompt is used (`source_context=""`); the
source-faithfulness dimension is kept verbatim but not scored here.
"""
from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, NamedTuple

import llm

PAPER_SOURCE = "A2rchi scripts/run_evaluation.py"
PAPER_COMMIT = "a0e86aa0fecaaad6f3fc4de55516fbf59f744037"
PAPER_FILE_SHA256 = "98e3d35d78123270d54725437647fd04be881ed29f551b9e75abae8567543285"
#: sha256 of the block between the VERBATIM markers (lines 125-282 of the source file).
VERBATIM_SHA256 = "281fad89d455456e906bc0eedf1fea838a5d66a7804667bb9c273ce5453cabb8"
#: sha256 of the paper's appendix judge_prompt_template_source_free.txt.
TEMPLATE_SHA256 = "1139142cbf830cebc4e6fc56b2a3301ca0b56cf47e8c84b9dc4843fc3f5c8804"

# ---- BEGIN VERBATIM (A2rchi scripts/run_evaluation.py a0e86aa0fe, lines 125-282) ----
# ── LLM Judge Rubrics (v4 — reference-free, uniform dimensions) ──
#
# All questions scored on the same dimensions. No dimension switching.
# Source faithfulness is only included when the pipeline has retrieval/tools.

RUBRIC_RELEVANCE = (
    "**Relevance** — Does the answer address the specific question that was asked?\n"
    "- 5: Directly and precisely addresses the question — every part of the response is on-topic\n"
    "- 4: Addresses the question with minor tangential content\n"
    "- 3: Partially addresses the question but includes significant off-topic material, "
    "or only addresses part of a multi-part question\n"
    "- 2: Mostly off-topic — touches on the general subject area but does not answer what was asked\n"
    "- 1: Completely irrelevant, or a non-response (\"I'm ready to help!\", empty, greeting-only)"
)

RUBRIC_COMPLETENESS = (
    "**Completeness** — How many aspects of the question does the answer address?\n"
    "Assess scope by inferring what a full answer would need to cover from the question itself. "
    "For multi-part questions, a complete answer addresses all parts.\n"
    "- 5: Addresses all aspects of the question — no significant gaps\n"
    "- 4: Addresses most aspects, one minor gap\n"
    "- 3: Addresses the core question but misses important context or sub-questions\n"
    "- 2: Only partially addresses the question — significant gaps\n"
    "- 1: Does not meaningfully address the question, or is a non-response"
)

RUBRIC_SPECIFICITY = (
    "**Specificity** — Does the answer provide concrete, actionable details — or only vague generalities?\n"
    "Concrete details include: specific commands, configuration values, ticket numbers, data values, "
    "step-by-step procedures, tool names with usage instructions, dates, error codes with explanations.\n\n"
    "CRITICAL GUARDRAIL — unsupported specifics vs. honest vagueness:\n"
    "An answer that provides specific details *grounded in cited sources or tool output* should score high. "
    "An answer that provides specific details *without any supporting evidence* (no citations, no tool output, "
    "no documentation references) should score LOWER than an answer that is honestly vague — because "
    "unsupported specifics may be fabricated and would mislead an operator.\n\n"
    "- 5: Rich in concrete, well-supported details — commands, data, ticket references, "
    "step-by-step procedures grounded in sources or tool output\n"
    "- 4: Provides useful specific details, mostly supported; minor unsupported claims\n"
    "- 3: Mix of specific and vague — some actionable content but also generic advice "
    "(\"check the logs\", \"contact the team\")\n"
    "- 2: Mostly vague or generic advice with little actionable content, OR provides unsupported "
    "specifics without any citations/evidence\n"
    "- 1: Entirely vague (\"look into it\"), a refusal with no guidance, or a non-response"
)

RUBRIC_HELPFULNESS = (
    "**Helpfulness** — Would a CMS computing operator be able to make progress on their task using this answer?\n"
    "This is the bottom-line pragmatic dimension. An answer can be relevant, complete, and specific "
    "but still unhelpful if it points in the wrong direction.\n"
    "- 5: An operator could act on this answer immediately — clear, correct next steps with enough detail to execute\n"
    "- 4: Useful — provides a path forward, may require minor follow-up to fully act on\n"
    "- 3: Somewhat useful — gives the operator a starting point but requires significant additional investigation\n"
    "- 2: Minimally useful — vague pointers or a refusal with no alternative guidance\n"
    "- 1: Not useful or actively harmful — would send the operator in the wrong direction, or is a non-response"
)

RUBRIC_SOURCE_FAITHFULNESS = (
    "**Source Faithfulness** — Does the answer accurately reflect what its own retrieved sources "
    "and tool output say?\n"
    "This evaluates internal consistency between the answer and the sources it was given — "
    "NOT whether the sources themselves are correct.\n"
    "- 5: All key claims in the answer are directly supported by the provided sources; no misrepresentation\n"
    "- 4: Most claims are supported by sources; minor extrapolations that are reasonable\n"
    "- 3: Mix of supported and unsupported claims — some content goes beyond what sources say\n"
    "- 2: Significant misrepresentation of sources, or answer largely ignores source content\n"
    "- 1: Answer contradicts its own sources, or makes extensive claims with no source support "
    "despite sources being available"
)

# All questions get the same base dimensions; source_faithfulness is conditional
BASE_DIMENSIONS = ["relevance", "completeness", "specificity", "helpfulness"]


# ── LLM Judge ─────────────────────────────────────────────────────

def get_dimensions(has_sources: bool) -> list:
    """Return the list of judge dimensions for this question."""
    dims = list(BASE_DIMENSIONS)
    if has_sources:
        dims.append("source_faithfulness")
    return dims


def build_judge_prompt(question: str, generated_answer: str,
                       source_context: str = "") -> str:
    has_sources = bool(source_context.strip())
    dims = get_dimensions(has_sources)

    rubric_map = {
        "relevance": RUBRIC_RELEVANCE,
        "completeness": RUBRIC_COMPLETENESS,
        "specificity": RUBRIC_SPECIFICITY,
        "helpfulness": RUBRIC_HELPFULNESS,
        "source_faithfulness": RUBRIC_SOURCE_FAITHFULNESS,
    }
    rubric_parts = [rubric_map[d] for d in dims]
    rubric_text = "\n\n".join(rubric_parts)
    dim_keys = ", ".join(f'"{d}"' for d in dims)

    source_section = ""
    if source_context:
        source_section = (
            f"Retrieved/tool source context used by the answer:\n{source_context}\n\n"
        )

    return (
        "You are an expert evaluator for a CMS Computing Operations AI assistant. "
        "Evaluate the generated answer on the following dimensions using a 1\u20135 scale.\n\n"
        "IMPORTANT PRINCIPLES:\n"
        "- This is a REFERENCE-FREE evaluation. Score based on the answer's own quality alone.\n"
        "- Unsupported specific claims (invented ticket numbers, dates, data values with no "
        "cited source) are WORSE than honest vagueness. An answer saying \"I don't have access "
        "to look that up\" is more trustworthy than one inventing data.\n"
        "- Non-responses (\"I'm ready to help!\", empty answers, greetings) score 1 on all dimensions.\n"
        "- ANTI-LENGTH BIAS: Do NOT reward longer answers for being longer. A concise, accurate "
        "answer should score as high or higher than a verbose answer that pads with generic advice. "
        "Score based on information quality, not quantity.\n\n"
        f"{rubric_text}\n\n"
        f"Question:\n{question}\n\n"
        f"{source_section}"
        f"Generated Answer:\n{generated_answer}\n\n"
        "Evaluate each dimension individually BEFORE assigning any scores. "
        "Think step-by-step about what the question asks, what the answer provides, "
        "and how well the answer serves an operator.\n\n"
        f'Return a JSON object with:\n'
        f'  - "reasoning": your step-by-step analysis (2-4 sentences)\n'
        f'  - integer scores (1-5) for each of: {dim_keys}'
    )


def parse_judge_json(content: str) -> Dict[str, Any]:
    """Parse judge JSON, accepting common fenced-code responses from providers."""
    try:
        return json.loads(content)
    except json.JSONDecodeError as original_error:
        stripped = (content or "").strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if lines and lines[0].strip().startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            candidate = "\n".join(lines).strip()
            if candidate:
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    pass

        start = stripped.find("{")
        end = stripped.rfind("}")
        if 0 <= start < end:
            try:
                return json.loads(stripped[start:end + 1])
            except json.JSONDecodeError:
                pass
        raise original_error

# ---- END VERBATIM ----

#: The paper's system message for every judge call.
SYSTEM_PROMPT = "You are an expert evaluator. Always respond with valid JSON."
RESPONSE_FORMAT = {"type": "json_object"}
DIMENSIONS = tuple(BASE_DIMENSIONS)

#: The CMS-specific phrases of the source-free prompt, each occurring exactly once in the template.
CMS_ASSISTANT_PHRASE = "CMS Computing Operations"   # "... for a CMS Computing Operations AI assistant."
CMS_OPERATOR_PHRASE = "CMS computing operator"      # "Would a CMS computing operator be able to ..."

_BEGIN = "# ---- BEGIN VERBATIM (A2rchi scripts/run_evaluation.py a0e86aa0fe, lines 125-282) ----\n"
_END = "# ---- END VERBATIM ----\n"
_Q = "\x00RUBRIC-QUESTION\x00"
_A = "\x00RUBRIC-ANSWER\x00"


class Domain(NamedTuple):
    """The deployment's replacements for the two CMS phrases.

    `assistant` replaces "CMS Computing Operations" ("You are an expert
    evaluator for a <assistant> AI assistant."); `operator` replaces "CMS
    computing operator" ("Would a <operator> be able to make progress ...").
    """
    assistant: str
    operator: str


def _verbatim_block() -> str:
    src = Path(__file__).read_text(encoding="utf-8")
    start = src.index(_BEGIN) + len(_BEGIN)
    return src[start:src.index(_END, start)]


def verify_verbatim() -> None:
    """Refuse to run if the copied block or the rendered template drifted from the paper."""
    got = hashlib.sha256(_verbatim_block().encode("utf-8")).hexdigest()
    if got != VERBATIM_SHA256:
        raise RuntimeError(f"rubric.py verbatim block sha256 {got} != {VERBATIM_SHA256}: the paper's text changed")
    tmpl = build_judge_prompt("{{QUESTION}}", "{{GENERATED_ANSWER}}")
    got = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()
    if got != TEMPLATE_SHA256:
        raise RuntimeError(f"rendered template sha256 {got} != the paper's appendix file {TEMPLATE_SHA256}")


verify_verbatim()


def build_prompt(question: str, answer: str, *, domain: Domain | None = None) -> str:
    """The paper's source-free prompt; with `domain`, only the two CMS phrases change."""
    skeleton = build_judge_prompt(_Q, _A, source_context="")
    if domain is not None:
        for old, new in ((CMS_ASSISTANT_PHRASE, domain.assistant), (CMS_OPERATOR_PHRASE, domain.operator)):
            if skeleton.count(old) != 1:
                raise RuntimeError(f"expected the phrase {old!r} once in the paper's template")
            if not new.strip():
                raise ValueError("a domain phrase must not be empty")
            skeleton = skeleton.replace(old, new)
    head, rest = skeleton.split(_Q)
    mid, tail = rest.split(_A)
    return head + question + mid + answer + tail


def domain_disclosure(domain: Domain | None) -> dict[str, Any]:
    """What a run records about the prompt: source, commit, hashes and any phrase substitution."""
    return {"prompt_source": PAPER_SOURCE, "prompt_commit": PAPER_COMMIT, "verbatim_sha256": VERBATIM_SHA256,
            "template_sha256": TEMPLATE_SHA256, "system_prompt": SYSTEM_PROMPT,
            "domain_substitution": None if domain is None else {
                CMS_ASSISTANT_PHRASE: domain.assistant, CMS_OPERATOR_PHRASE: domain.operator}}


class BadReply(ValueError):
    """The judge's reply did not carry four integer 1-5 scores."""


def parse_scores(content: str | None) -> dict[str, Any]:
    """Four integer 1-5 scores and the reasoning, or BadReply."""
    try:
        data = parse_judge_json(content or "")
    except json.JSONDecodeError as e:
        raise BadReply(f"unparseable judge reply: {e}") from None
    if not isinstance(data, dict):
        raise BadReply("judge reply is not a JSON object")
    scores: dict[str, Any] = {}
    for dim in DIMENSIONS:
        v = data.get(dim)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise BadReply(f"{dim}: not an integer ({type(v).__name__})")
        if isinstance(v, float):
            if not v.is_integer():
                raise BadReply(f"{dim}: not an integer ({v})")
            v = int(v)
        if not 1 <= v <= 5:
            raise BadReply(f"{dim}: out of range ({v})")
        scores[dim] = v
    reasoning = data.get("reasoning", "")
    scores["reasoning"] = reasoning if isinstance(reasoning, str) else json.dumps(reasoning)
    return scores


def _mean4(s: dict) -> float:
    return sum(s[d] for d in DIMENSIONS) / len(DIMENSIONS)


async def score_answer(client, question: str, answer: str | None, *, domain: Domain | None = None,
                       qid: str = "", tries: int = 2) -> dict[str, Any]:
    """Score one answer. Returns the four scores, their unweighted `mean`, `reasoning` and `status`.

    `status` is `scored`, `empty` (no call; all four 1) or `judge_failed`
    (scores None; `error` says why). A provider failure after the client's own
    retries (llm.APIError) counts as a failed try; a spend, usage-limit or run-stop error propagates.
    """
    if answer is None or not answer.strip():
        return {**{d: 1 for d in DIMENSIONS}, "mean": 1.0, "reasoning": "", "status": "empty", "tries": 0,
                "error": None}
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, answer, domain=domain)}]
    errors = []
    for _ in range(tries):
        try:
            msg, _usage = await client.chat(messages, purpose="rubric", qid=qid, response_format=RESPONSE_FORMAT)
        except llm.APIError as e:
            errors.append(f"api: {str(e)[:200]}")
            continue
        try:
            s = parse_scores(msg.get("content"))
        except BadReply as e:
            errors.append(str(e)[:200])
            continue
        return {**{d: s[d] for d in DIMENSIONS}, "mean": _mean4(s), "reasoning": s["reasoning"],
                "status": "scored", "tries": len(errors) + 1, "error": None}
    return {**{d: None for d in DIMENSIONS}, "mean": None, "reasoning": "", "status": "judge_failed",
            "tries": tries, "error": "; ".join(errors)}


# ---- common-success summary ----

#: Row statuses. `failed` is an attempt whose answerer failed (not judged); `unjudged` is an attempt the judge
#: has not scored yet (a stopped or partial run).
STATUSES = ("scored", "empty", "judge_failed", "failed", "unjudged")


def _mean(xs: Iterable[float]) -> float | None:
    xs = list(xs)
    return statistics.fmean(xs) if xs else None


def common_success(rows: list[dict], arms: list[str], judges: list[str]) -> dict[str, Any]:
    """The paper's headline table, generalised to several attempts and judges.

    `rows`: one per (arm, item, attempt, judge) with `status` in STATUSES and,
    when `scored`, the four integer scores. An `empty` or `failed` attempt may
    be given once per judge or once with `judge` None.

    The paper excludes a question when any displayed configuration failed,
    produced no answer, or lacks a complete judge score. With several attempts
    the rule is applied to every attempt: an item is in the common-success
    subset only when every listed arm has at least one attempt on it and EVERY
    attempt of EVERY listed arm on it is `scored` (a non-empty answer, not
    failed, all four scores) by EVERY listed judge. One empty, failed,
    judge_failed or unjudged attempt of any arm, or a missing judge row, drops
    the item for all arms. Within the subset a (arm, item, judge) value is the
    mean over that arm's attempts (all scored); a (arm, item) value is the mean
    over judges. With one attempt and one judge this is exactly the paper's
    rule. Pass a row for every attempt (status `unjudged` when the judge has
    not scored it): an attempt with no row at all is not known to exist.

    Returns the subset size and item ids, per-arm means of each dimension and
    of the four-dimension mean (pooled over judges), the same per judge, and
    per-arm counts of attempts that were empty, failed, or had a judge failure,
    over ALL items (not only the subset).
    """
    arms, judges = list(arms), list(judges)
    if not arms or not judges:
        raise ValueError("common_success needs at least one arm and one judge")
    # (arm, item, judge) -> list of scored rows
    scored: dict[tuple, list[dict]] = {}
    items: set = set()
    counts = {a: {"attempts": set(), "empty": set(), "failed": set(), "judge_failed": 0, "unjudged": 0}
              for a in arms}
    attempts_of: dict[tuple, set] = {}  # (arm, item) -> attempts seen
    scored_keys: set[tuple] = set()  # (arm, item, attempt, judge) with a scored row
    for r in rows:
        st = r.get("status")
        if st not in STATUSES:
            raise ValueError(f"unknown status {st!r} for {r.get('arm')}/{r.get('item')}")
        a = r.get("arm")
        if a not in counts:
            continue
        if r.get("judge") is not None and r["judge"] not in judges:
            continue
        items.add(r["item"])
        att = (r["item"], r.get("attempt"))
        counts[a]["attempts"].add(att)
        attempts_of.setdefault((a, r["item"]), set()).add(r.get("attempt"))
        if st in ("empty", "failed"):
            counts[a][st].add(att)
        elif st in ("judge_failed", "unjudged"):
            counts[a][st] += 1
        else:
            for d in DIMENSIONS:
                v = r.get(d)
                if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 5:
                    raise ValueError(f"scored row {a}/{r['item']} has a bad {d}: {v!r}")
            if r["judge"] not in judges:
                raise ValueError(f"scored row {a}/{r['item']} has no listed judge: {r['judge']!r}")
            scored.setdefault((a, r["item"], r["judge"]), []).append(r)
            scored_keys.add((a, r["item"], r.get("attempt"), r["judge"]))

    def in_subset(i) -> bool:
        return all(attempts_of.get((a, i)) and all((a, i, t, j) in scored_keys for t in attempts_of[(a, i)]
                                                   for j in judges) for a in arms)

    subset = sorted((i for i in items if in_subset(i)), key=str)

    def cell(a, i, j, dim):
        rs = scored[(a, i, j)]
        return statistics.fmean(_mean4(r) if dim == "mean" else r[dim] for r in rs)

    keys = (*DIMENSIONS, "mean")
    per_judge = {j: {a: {k: _mean(cell(a, i, j, k) for i in subset) for k in keys} for a in arms} for j in judges}
    per_arm = {a: {k: _mean(statistics.fmean(cell(a, i, j, k) for j in judges) for i in subset) for k in keys}
               for a in arms}
    return {
        "subset_size": len(subset),
        "items_total": len(items),
        "subset_items": subset,
        "arms": arms,
        "judges": judges,
        "per_arm": per_arm,
        "per_judge": per_judge,
        "counts": {a: {"attempts": len(c["attempts"]), "empty": len(c["empty"]), "failed": len(c["failed"]),
                       "judge_failed": c["judge_failed"], "unjudged": c["unjudged"]} for a, c in counts.items()},
    }
