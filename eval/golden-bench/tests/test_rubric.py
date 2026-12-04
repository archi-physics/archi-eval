"""rubric.py: the paper's prompt byte for byte, domain substitution, empty answers, bad replies, common success.

No network and no model: the judge is a fake client. All questions and answers are synthetic. PAPER_TEMPLATE is
A2rchi paper_data/20260523_114254/appendix/judge_prompt_template_source_free.txt (the paper's published judge
prompt, rendered from scripts/run_evaluation.py at a0e86aa0fe), copied here because that file is outside the repo.
"""
from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

import llm
import rubric

PAPER_TEMPLATE = """You are an expert evaluator for a CMS Computing Operations AI assistant. Evaluate the generated answer on the following dimensions using a 1–5 scale.

IMPORTANT PRINCIPLES:
- This is a REFERENCE-FREE evaluation. Score based on the answer's own quality alone.
- Unsupported specific claims (invented ticket numbers, dates, data values with no cited source) are WORSE than honest vagueness. An answer saying "I don't have access to look that up" is more trustworthy than one inventing data.
- Non-responses ("I'm ready to help!", empty answers, greetings) score 1 on all dimensions.
- ANTI-LENGTH BIAS: Do NOT reward longer answers for being longer. A concise, accurate answer should score as high or higher than a verbose answer that pads with generic advice. Score based on information quality, not quantity.

**Relevance** — Does the answer address the specific question that was asked?
- 5: Directly and precisely addresses the question — every part of the response is on-topic
- 4: Addresses the question with minor tangential content
- 3: Partially addresses the question but includes significant off-topic material, or only addresses part of a multi-part question
- 2: Mostly off-topic — touches on the general subject area but does not answer what was asked
- 1: Completely irrelevant, or a non-response ("I'm ready to help!", empty, greeting-only)

**Completeness** — How many aspects of the question does the answer address?
Assess scope by inferring what a full answer would need to cover from the question itself. For multi-part questions, a complete answer addresses all parts.
- 5: Addresses all aspects of the question — no significant gaps
- 4: Addresses most aspects, one minor gap
- 3: Addresses the core question but misses important context or sub-questions
- 2: Only partially addresses the question — significant gaps
- 1: Does not meaningfully address the question, or is a non-response

**Specificity** — Does the answer provide concrete, actionable details — or only vague generalities?
Concrete details include: specific commands, configuration values, ticket numbers, data values, step-by-step procedures, tool names with usage instructions, dates, error codes with explanations.

CRITICAL GUARDRAIL — unsupported specifics vs. honest vagueness:
An answer that provides specific details *grounded in cited sources or tool output* should score high. An answer that provides specific details *without any supporting evidence* (no citations, no tool output, no documentation references) should score LOWER than an answer that is honestly vague — because unsupported specifics may be fabricated and would mislead an operator.

- 5: Rich in concrete, well-supported details — commands, data, ticket references, step-by-step procedures grounded in sources or tool output
- 4: Provides useful specific details, mostly supported; minor unsupported claims
- 3: Mix of specific and vague — some actionable content but also generic advice ("check the logs", "contact the team")
- 2: Mostly vague or generic advice with little actionable content, OR provides unsupported specifics without any citations/evidence
- 1: Entirely vague ("look into it"), a refusal with no guidance, or a non-response

**Helpfulness** — Would a CMS computing operator be able to make progress on their task using this answer?
This is the bottom-line pragmatic dimension. An answer can be relevant, complete, and specific but still unhelpful if it points in the wrong direction.
- 5: An operator could act on this answer immediately — clear, correct next steps with enough detail to execute
- 4: Useful — provides a path forward, may require minor follow-up to fully act on
- 3: Somewhat useful — gives the operator a starting point but requires significant additional investigation
- 2: Minimally useful — vague pointers or a refusal with no alternative guidance
- 1: Not useful or actively harmful — would send the operator in the wrong direction, or is a non-response

Question:
{{QUESTION}}

Generated Answer:
{{GENERATED_ANSWER}}

Evaluate each dimension individually BEFORE assigning any scores. Think step-by-step about what the question asks, what the answer provides, and how well the answer serves an operator.

Return a JSON object with:
  - "reasoning": your step-by-step analysis (2-4 sentences)
  - integer scores (1-5) for each of: "relevance", "completeness", "specificity", "helpfulness\""""

Q = "How do I restart the synthetic widget service?"
A = "Run `widgetctl restart` on the widget host, then check `widgetctl status`."


class FakeClient:
    """Stands in for llm.Client: records every call and returns queued replies (dict -> JSON, str as is)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, **kw):
        self.calls.append({"messages": messages, **kw})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return {"content": r if isinstance(r, str) else json.dumps(r)}, {"cost": 0.0}


def _ok(**over):
    d = {"reasoning": "fine", "relevance": 5, "completeness": 4, "specificity": 3, "helpfulness": 4}
    d.update(over)
    return d


def test_template_file_matches_the_recorded_hash():
    assert hashlib.sha256(PAPER_TEMPLATE.encode("utf-8")).hexdigest() == rubric.TEMPLATE_SHA256


def test_rendered_prompt_equals_the_paper_template_with_placeholders_filled():
    want = PAPER_TEMPLATE.replace("{{QUESTION}}", Q).replace("{{GENERATED_ANSWER}}", A)
    assert rubric.build_prompt(Q, A) == want
    assert rubric.build_prompt(Q, A, domain=None).encode("utf-8") == want.encode("utf-8")
    assert rubric.build_prompt("{{QUESTION}}", "{{GENERATED_ANSWER}}") == PAPER_TEMPLATE


def test_verbatim_block_is_checked_at_import():
    rubric.verify_verbatim()  # does not raise on the committed file


def test_domain_replaces_only_the_two_cms_phrases():
    d = rubric.Domain(assistant="Example Cluster Support", operator="Example Cluster user")
    got = rubric.build_prompt(Q, A, domain=d)
    want = (PAPER_TEMPLATE.replace("CMS Computing Operations", "Example Cluster Support")
            .replace("CMS computing operator", "Example Cluster user")
            .replace("{{QUESTION}}", Q).replace("{{GENERATED_ANSWER}}", A))
    assert got == want
    assert "CMS" not in got
    assert "for a Example Cluster Support AI assistant." in got
    assert "Would a Example Cluster user be able to make progress" in got
    # Text inside the question or answer is never altered.
    q2 = "Is a CMS computing operator the same as CMS Computing Operations?"
    assert q2 in rubric.build_prompt(q2, A, domain=d)
    assert rubric.domain_disclosure(d)["domain_substitution"] == {
        "CMS Computing Operations": "Example Cluster Support", "CMS computing operator": "Example Cluster user"}
    assert rubric.domain_disclosure(None)["domain_substitution"] is None
    with pytest.raises(ValueError):
        rubric.build_prompt(Q, A, domain=rubric.Domain(" ", "x"))


def test_call_uses_the_paper_system_message_and_json_object():
    c = FakeClient([_ok()])
    res = asyncio.run(rubric.score_answer(c, Q, A, qid="s1"))
    (call,) = c.calls
    assert call["messages"] == [
        {"role": "system", "content": "You are an expert evaluator. Always respond with valid JSON."},
        {"role": "user", "content": rubric.build_prompt(Q, A)}]
    assert call["response_format"] == {"type": "json_object"}
    assert "temperature" not in call
    assert res["status"] == "scored"
    assert (res["relevance"], res["completeness"], res["specificity"], res["helpfulness"]) == (5, 4, 3, 4)
    assert res["mean"] == 4.0 and res["reasoning"] == "fine"


def test_fenced_reply_is_parsed_as_the_paper_does():
    c = FakeClient(["```json\n" + json.dumps(_ok()) + "\n```"])
    assert asyncio.run(rubric.score_answer(c, Q, A))["status"] == "scored"


@pytest.mark.parametrize("answer", ["", "   \n\t", None])
def test_empty_answer_scores_one_without_a_call(answer):
    c = FakeClient([])
    res = asyncio.run(rubric.score_answer(c, Q, answer))
    assert c.calls == []
    assert res["status"] == "empty"
    assert [res[d] for d in rubric.DIMENSIONS] == [1, 1, 1, 1] and res["mean"] == 1.0


@pytest.mark.parametrize("bad", [
    {"reasoning": "x", "relevance": 5, "completeness": 4, "specificity": 3},   # a dimension missing
    _ok(helpfulness=6),                                                       # out of range
    _ok(relevance=0),                                                         # out of range
    _ok(specificity="4"),                                                     # not an integer
    _ok(completeness=3.5),                                                    # not an integer
    _ok(relevance=True),                                                      # a bool is not a score
    "not json at all",                                                        # unparseable
    "[1, 2, 3]",                                                              # not an object
])
def test_bad_reply_is_retried_once_then_judge_failed(bad):
    c = FakeClient([bad, bad])
    res = asyncio.run(rubric.score_answer(c, Q, A))
    assert len(c.calls) == 2
    assert res["status"] == "judge_failed"
    assert all(res[d] is None for d in rubric.DIMENSIONS) and res["mean"] is None
    assert res["error"]


def test_bad_reply_then_good_reply_is_scored():
    c = FakeClient([_ok(helpfulness=9), _ok()])
    res = asyncio.run(rubric.score_answer(c, Q, A))
    assert len(c.calls) == 2 and res["status"] == "scored" and res["tries"] == 2


def test_integral_float_is_accepted():
    c = FakeClient([_ok(relevance=5.0)])
    assert asyncio.run(rubric.score_answer(c, Q, A))["relevance"] == 5


def test_api_error_counts_as_a_failed_try_but_a_spend_stop_propagates():
    c = FakeClient([llm.APIError("http 500"), llm.APIError("http 500")])
    assert asyncio.run(rubric.score_answer(c, Q, A))["status"] == "judge_failed"
    c = FakeClient([llm.BudgetExceeded("cap")])
    with pytest.raises(llm.BudgetExceeded):
        asyncio.run(rubric.score_answer(c, Q, A))


def _row(arm, item, judge="astra", attempt=1, status="scored", s=(4, 4, 4, 4)):
    r = {"arm": arm, "item": item, "attempt": attempt, "judge": judge, "status": status}
    if status == "scored":
        r.update(zip(rubric.DIMENSIONS, s))
    return r


def test_common_success_drops_an_item_where_any_arm_failed():
    rows = [
        _row("A", "q1", s=(5, 5, 5, 5)), _row("B", "q1", s=(3, 3, 3, 3)),
        _row("A", "q2", s=(1, 1, 1, 1)), _row("B", "q2", status="failed"),        # B failed q2
        _row("A", "q3", s=(1, 1, 1, 1)), _row("B", "q3", status="empty"),         # B empty on q3
        _row("A", "q4", status="judge_failed"), _row("B", "q4", s=(5, 5, 5, 5)),  # A's judge failed on q4
        _row("A", "q5", s=(4, 2, 2, 4)), _row("B", "q5", s=(2, 2, 2, 2)),
        _row("A", "q6", s=(1, 1, 1, 1)),                                          # B never ran q6
    ]
    out = rubric.common_success(rows, ["A", "B"], ["astra"])
    assert out["subset_items"] == ["q1", "q5"] and out["subset_size"] == 2 and out["items_total"] == 6
    assert out["per_arm"]["A"]["relevance"] == 4.5
    assert out["per_arm"]["A"]["mean"] == pytest.approx((5 + 3) / 2)
    assert out["per_arm"]["B"]["mean"] == pytest.approx((3 + 2) / 2)
    assert out["per_judge"]["astra"]["A"] == out["per_arm"]["A"]
    assert out["counts"]["B"] == {"attempts": 5, "empty": 1, "failed": 1, "judge_failed": 0, "unjudged": 0}
    assert out["counts"]["A"] == {"attempts": 6, "empty": 0, "failed": 0, "judge_failed": 1, "unjudged": 0}


def _both(arm, item, attempt, s=(4, 4, 4, 4), s2=None):
    return [_row(arm, item, "j1", attempt, s=s), _row(arm, item, "j2", attempt, s=s2 or s)]


def test_common_success_attempts_and_judges():
    rows = [
        # q1: A has two attempts, both scored by both judges (j1 mean 3, j2 mean 5); B one attempt. Kept.
        *_both("A", "q1", 1, (4, 4, 4, 4), (5, 5, 5, 5)), *_both("A", "q1", 2, (2, 2, 2, 2), (5, 5, 5, 5)),
        *_both("B", "q1", 1, (2, 2, 2, 2), (4, 4, 4, 4)),
        # q2: judge j2 failed for B on its attempt -> dropped.
        *_both("A", "q2", 1), _row("B", "q2", "j1", 1), _row("B", "q2", "j2", 1, status="judge_failed"),
    ]
    out = rubric.common_success(rows, ["A", "B"], ["j1", "j2"])
    assert out["subset_items"] == ["q1"]
    assert out["per_judge"]["j1"]["A"]["mean"] == 3.0 and out["per_judge"]["j2"]["A"]["mean"] == 5.0
    assert out["per_arm"]["A"]["mean"] == 4.0 and out["per_arm"]["B"]["mean"] == 3.0
    assert out["counts"]["B"]["judge_failed"] == 1


@pytest.mark.parametrize("bad", [
    [_row("A", "q1", None, 3, status="empty")],                                    # one empty attempt
    [_row("A", "q1", None, 3, status="failed")],                                   # one failed attempt
    [_row("A", "q1", "j1", 3), _row("A", "q1", "j2", 3, status="judge_failed")],   # one judge failed once
    [_row("A", "q1", "j1", 3), _row("A", "q1", "j2", 3, status="unjudged")],       # not judged yet
    [_row("A", "q1", "j1", 3)],                                                    # j2's row missing
])
def test_common_success_needs_every_attempt_of_every_arm_scored_by_every_judge(bad):
    """The paper's rule with several attempts: one attempt of one arm that is not fully scored drops the item for
    every arm, even when the arm's other attempts are scored (the old rule kept it on 'at least one')."""
    good = [*_both("A", "q1", 1), *_both("A", "q1", 2), *_both("B", "q1", 1), *_both("A", "q2", 1),
            *_both("B", "q2", 1)]
    assert rubric.common_success(good, ["A", "B"], ["j1", "j2"])["subset_items"] == ["q1", "q2"]
    out = rubric.common_success(good + bad, ["A", "B"], ["j1", "j2"])
    assert out["subset_items"] == ["q2"] and out["items_total"] == 2


def test_common_success_refuses_unknown_status_and_bad_scores():
    with pytest.raises(ValueError):
        rubric.common_success([{"arm": "A", "item": "q", "attempt": 1, "judge": "j", "status": "ok"}], ["A"], ["j"])
    with pytest.raises(ValueError):
        rubric.common_success([_row("A", "q", "j", s=(4, 4, 4, 7))], ["A"], ["j"])
