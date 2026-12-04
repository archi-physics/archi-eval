"""The three citation checks, on synthetic attempts (no LLM call: the judge is a fake client)."""
from __future__ import annotations

import asyncio
import json

import pytest

import citations
from attempts import Attempt, ToolCall


def _call(ordinal, response=None, *, status="success", error=None, query='{"q": "x"}', truncated=False,
          name="fetch"):
    return ToolCall(ordinal=ordinal, name=name, status=status, query=query, response=response, error=error,
                    duration_ms=1, truncated=truncated)


def _attempt(answer, *calls, recorded=True):
    return Attempt(eval="t", arm="A", item_id="i1", attempt=1, answer=answer, status="answered", failure=None,
                   tool_calls=tuple(calls), source="archi", run_id="r", tool_calls_recorded=recorded)


# --- (a) Archi PR #663's documented cases -----------------------------------------------------------------------

def test_two_of_three_sources_give_two_thirds():
    a = _attempt("answer", _call(1, "see Operations Handbook.PDF and"),
                 _call(2, "https://example.org/policy is the page", name="search"),
                 _call(3, "operations handbook.pdf again"))
    r = citations.expected_source_recall(a, ["Operations Handbook.pdf", "https://example.org/policy",
                                             "Missing Guide.md"])
    assert r["status"] == "partial" and round(r["recall"] * 100, 1) == 66.7
    assert [m["outcome"] for m in r["matches"]] == ["matched", "matched", "missing"]
    assert r["matches"][0]["calls"] == [(1, "fetch"), (3, "fetch")]  # counted once, every matching call listed


def test_inputs_answer_and_failed_or_incomplete_calls_never_match():
    a = _attempt("The answer cites Guide.md",
                 _call(1, "nothing relevant", query='{"doc": "Guide.md"}'),
                 _call(2, status="error", error="Guide.md: HTTP 500"),
                 _call(3, status="incomplete", query='{"doc": "Guide.md"}'))
    r = citations.expected_source_recall(a, ["Guide.md"])
    assert (r["status"], r["recall"], r["matches"][0]["outcome"]) == ("none", 0.0, "missing")


def test_not_found_response_still_matches_a():
    a = _attempt("answer", _call(1, "Document Guide.md was not found."))
    assert citations.expected_source_recall(a, ["guide.md"])["status"] == "matched-all"


def test_no_expected_sources_is_not_applicable_and_empty_trace_is_zero():
    a = _attempt("answer")
    assert citations.expected_source_recall(a, []) == {"status": "not_applicable", "recall": None, "matches": []}
    assert citations.expected_source_recall(a, ["x"])["recall"] == 0.0  # #663: a recorded empty list gives 0


def test_truncated_or_missing_response_is_unavailable_even_when_proven():
    trunc = _attempt("answer", _call(1, "head that names Guide.md", truncated=True))
    r = citations.expected_source_recall(trunc, ["Guide.md", "Other.md"])
    assert (r["status"], r["recall"]) == ("unavailable", None)
    assert [m["outcome"] for m in r["matches"]] == ["matched", "unavailable"]
    # Unlike #663, a source found in a truncated record does not make the attempt score: it is excluded.
    assert citations.expected_source_recall(trunc, ["Guide.md"]) == {
        "status": "unavailable", "recall": None,
        "matches": [{"source": "Guide.md", "outcome": "matched", "calls": [(1, "fetch")]}]}
    # Any truncated call, even a failed one next to a full successful response, excludes the attempt.
    mixed = _attempt("answer", _call(1, "full text naming Guide.md"),
                     _call(2, status="error", error="head", truncated=True))
    assert citations.expected_source_recall(mixed, ["Guide.md"])["status"] == "unavailable"
    legacy = _attempt("answer", _call(1, None, query=None))  # Archi's timing-only record
    assert citations.expected_source_recall(legacy, ["Guide.md"])["status"] == "unavailable"


def test_missing_tool_call_list_is_unavailable_but_an_empty_list_scores_zero():
    missing = _attempt("See OPS-1.", recorded=False)
    assert citations.expected_source_recall(missing, ["Guide.md"])["status"] == "unavailable"
    assert citations.cited_fetched(missing)["status"] == "unavailable"
    with pytest.raises(ValueError):
        citations.support_payload(missing, "OPS-1")
    empty = _attempt("See OPS-1.")
    assert citations.expected_source_recall(empty, ["Guide.md"])["recall"] == 0.0
    assert citations.cited_fetched(empty)["rate"] == 0.0


# --- (b) cited sources fetched -----------------------------------------------------------------------------------

ANSWER = """Restart the agent as in https://wiki.example.org/Ops/Restart/ and ticket OPS-105.
The graph node jira:ABC-7 and file:repo:conf/a.yaml hold the setting; see docs/guide.md, ./run.sh,
/srv/data/runs and ~/notes/x.txt. Status: open, at 10:30, UTF-8 text, SHA-256 digest.
Also the Synthetic Handbook."""


def test_extraction_per_kind():
    got = citations.extract_citations(ANSWER, ["synthetic handbook", "Absent Doc"])
    assert got == [
        {"kind": "url", "citation": "https://wiki.example.org/Ops/Restart"},
        {"kind": "node_id", "citation": "jira:ABC-7"},
        {"kind": "node_id", "citation": "file:repo:conf/a.yaml"},
        {"kind": "path", "citation": "docs/guide.md"},
        {"kind": "path", "citation": "./run.sh"},
        {"kind": "path", "citation": "/srv/data/runs"},
        {"kind": "path", "citation": "~/notes/x.txt"},
        {"kind": "ticket", "citation": "OPS-105"},
        {"kind": "doc_name", "citation": "synthetic handbook"},
    ]


def test_node_ids_need_a_known_okg_kind():
    text = ("Run on localhost:8080 with python:3.12 in el9:latest; set key:value until status:running. "
            "See jira:PROJ-370 and compute-node:submit:node12 and archi_document:abc123.")
    got = citations.extract_citations(text)
    assert [c["citation"] for c in got if c["kind"] == "node_id"] == [
        "jira:PROJ-370", "compute-node:submit:node12", "archi_document:abc123"]
    assert all(":" not in c["citation"] for c in got if c["kind"] != "node_id")
    # the kinds are configurable: a deployment's own kind counts only when listed
    assert citations.extract_citations("see widget:w1", node_kinds={"widget"}) == [
        {"kind": "node_id", "citation": "widget:w1"}]
    assert citations.extract_citations("see widget:w1") == []


def test_tickets_skip_product_and_version_names():
    text = "On EL-9 and RHEL-8, GPT-4 and COVID-19 aside, see OPS-1 and PROJ-370 (UTF-8, SHA-256)."
    assert [c["citation"] for c in citations.extract_citations(text)] == ["OPS-1", "PROJ-370"]


@pytest.mark.parametrize("citation, kind, text, found", [
    ("OPS-1", "ticket", "see OPS-1.5 notes", False),
    ("OPS-1", "ticket", "see OPS-10", False),
    ("OPS-1", "ticket", "see OPS-1. Done", True),
    ("OPS-1", "ticket", "(OPS-1)", True),
    ("docs/a.md", "path", "docs/a.md.bak", False),
    ("https://x.org/a", "url", "https://x.org/a-b", False),
    ("https://x.org/a", "url", "https://x.org/a/child", False),
    ("https://x.org/a", "url", "https://x.org/a.html", False),
    ("https://x.org/a", "url", "https://x.org/a", True),
    ("https://x.org/a", "url", "at https://x.org/a/ ok", True),
    ("https://x.org/a", "url", "[link](https://x.org/a)", True),
    ("https://x.org/a", "url", "<https://x.org/a>", True),
    ("https://x.org/a", "url", "https://x.org/a#top", True),
    ("https://x.org/a", "url", "https://x.org/a?x=1", True),
    ("https://x.org/a", "url", "see https://x.org/a.", True),
    ("https://x.org/a", "url", 'href="https://x.org/a"', True),
    ("https://x.org/a", None, "https://x.org/a-b", False),
])
def test_occurs_ends_at_an_id_boundary(citation, kind, text, found):
    assert citations._occurs(citation, text, kind) is found


def test_extraction_skips_prose_and_handles_empty():
    assert citations.extract_citations("Note: we use UTF-8 and/or ratio 2:1 at 10:30 via mailto:a@b.c") == []
    assert citations.extract_citations(None) == [] and citations.extract_citations("") == []


def test_cited_fetched_counts_and_lists_unfetched():
    a = _attempt("See https://x.example/a/ and OPS-1 and OPS-2 and docs/a.md.",
                 _call(1, "page HTTPS://X.EXAMPLE/A body"), _call(2, "ticket OPS-10 only"),
                 _call(3, status="error", error="OPS-2 failed"), _call(4, "content of docs/a.md"))
    r = citations.cited_fetched(a)
    assert (r["status"], r["cited"], r["fetched"], r["rate"]) == ("scored", 4, 2, 0.5)
    assert r["unfetched"] == [{"kind": "ticket", "citation": "OPS-1"}, {"kind": "ticket", "citation": "OPS-2"}]
    assert [f["call"] for f in r["fetched_list"]] == [(1, "fetch"), (4, "fetch")]
    assert r["by_kind"]["ticket"] == {"cited": 2, "fetched": 0}


def test_url_anchor_is_dropped_so_a_fetched_page_matches():
    a = _attempt("See https://x.example/guide.html#setup.", _call(1, "fetched https://x.example/guide.html ok"))
    assert citations.extract_citations(a.answer) == [{"kind": "url", "citation": "https://x.example/guide.html"}]
    assert citations.cited_fetched(a)["fetched"] == 1


def test_cited_fetched_truncated_is_unavailable_and_no_citations_has_no_rate():
    a = _attempt("See OPS-1.", _call(1, "OPS-1 head", truncated=True))
    r = citations.cited_fetched(a)
    assert (r["status"], r["rate"], r["cited"]) == ("unavailable", None, 1)
    assert citations.cited_fetched(_attempt("No sources here.", _call(1, "x")))["status"] == "no_citations"


# --- (c) citation support ----------------------------------------------------------------------------------------

def test_support_payload_uses_the_full_response():
    full = "OPS-7: " + "synthetic body text. " * 50 + "The limit is 42."
    a = _attempt("Intro line. The limit is 42, per OPS-7. Unrelated close.",
                 _call(1, "search hit list without the key"), _call(2, full, name="inspect"))
    p = citations.support_payload(a, {"kind": "ticket", "citation": "OPS-7"})
    assert p["response"] == full and (p["tool"], p["ordinal"]) == ("inspect", 2)
    assert p["citing_text"] == "The limit is 42, per OPS-7."


@pytest.mark.parametrize("a, cit", [
    (_attempt("Per OPS-7.", _call(1, "OPS-7 head", truncated=True)), "OPS-7"),
    (_attempt("Per OPS-7.", _call(1, "nothing")), "OPS-7"),
    (_attempt("No citation.", _call(1, "OPS-7")), "OPS-7"),
])
def test_support_payload_refusals(a, cit):
    with pytest.raises(ValueError):
        citations.support_payload(a, cit)


class FakeJudge:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent: list[list[dict]] = []

    async def chat(self, messages, *, purpose, qid, **_):
        self.sent.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"role": "assistant", "content": reply}, {"cost": 0.0}


PAYLOAD = {"citation": "OPS-7", "kind": "ticket", "citing_text": "The limit is 42, per OPS-7.", "tool": "inspect",
           "ordinal": 2, "response": "OPS-7 was not found."}


def test_judge_support_retries_once_then_succeeds():
    fake = FakeJudge("not json", json.dumps({"verdict": "unsupported", "reason": "Only a not-found message."}))
    r = asyncio.run(citations.judge_support(fake, PAYLOAD))
    assert (r["status"], r["verdict"], r["tries"]) == ("judged", "unsupported", 2)
    sent = json.loads(fake.sent[0][1]["content"])
    assert sent == {"citation": "OPS-7", "citing_text": PAYLOAD["citing_text"], "response": PAYLOAD["response"]}
    assert fake.sent[0][0]["content"] == citations.SUPPORT_SYSTEM_PROMPT


def test_judge_support_fails_after_two_bad_replies_and_is_not_scored():
    fake = FakeJudge(json.dumps({"verdict": "maybe", "reason": "x"}), RuntimeError("api down"))
    r = asyncio.run(citations.judge_support(fake, PAYLOAD))
    assert r["status"] == "judge_failed" and "verdict" not in r and len(r["errors"]) == 2
    assert len(fake.sent) == 2


def test_judge_support_spend_problems_stop():
    import llm
    with pytest.raises(llm.BudgetExceeded):
        asyncio.run(citations.judge_support(FakeJudge(llm.BudgetExceeded("cap")), PAYLOAD))
