"""The output limit: each model call in our agent loop asks for at most `max_output_tokens` tokens; a final message
cut there fails the try as `output_limit`, an empty one as `empty_answer`; a normal answer is unchanged; the limit is
a recorded setting the resume check holds. Fake model and mock transport; no model call."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import types

import httpx
import pytest

import answer
import backends
import eval_config as ec
import llm
import run
import scan_private
from test_eval_config import ARMS, BASE, env, write  # noqa: F401 - env is a fixture
from test_tool_reply_cap import _args

LIMIT = 64000  # the standard's default
Q = {"id": "q1", "question": "Q?"}


class _Fake:
    """Answers each call with the next scripted (message, usage); keeps the max_tokens of every call."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.max_tokens: list[int | None] = []

    async def chat(self, messages, *, purpose, qid, tools=None, tool_choice=None, max_tokens=None, **_):
        self.max_tokens.append(max_tokens)
        return self.steps.pop(0)


def _msg(content, finish=None, native=None, **extra):
    return {"role": "assistant", "content": content, "finish_reason": finish, "native_finish_reason": native, **extra}


def _usage(written):
    return {"cost": 0.0, "prompt_tokens": 10, "completion_tokens": written}


def _try(fake, **kw):
    return asyncio.run(answer.answer_multi(fake, [], Q, **kw))


# --- the agent loop ------------------------------------------------------------------------------------------------

def test_an_empty_message_cut_at_the_limit_fails_as_output_limit():
    fake = _Fake((_msg("", "length", "max_tokens"), _usage(LIMIT)))
    out = _try(fake)
    assert (out["stopped"], out["failure"], out["answer"]) == ("failed", "output_limit", "")
    assert out["error"].startswith("OutputLimit: the model stopped at the output limit of 64,000 tokens")
    assert out["llm_turns"][-1]["finish_reason"] == "length"
    assert out["llm_turns"][-1]["native_finish_reason"] == "max_tokens"
    assert fake.max_tokens == [LIMIT] and out["limits"]["max_output_tokens"] == LIMIT


def test_partial_text_cut_at_the_limit_also_fails_as_output_limit():
    """A cut-off answer is incomplete: it is not scored as the model's answer."""
    out = _try(_Fake((_msg("The answer is the first half of", "length"), _usage(LIMIT))))
    assert (out["stopped"], out["failure"], out["answer"]) == ("failed", "output_limit", "")
    assert "with 31 characters of answer text" in out["error"]


@pytest.mark.parametrize("finish, native", [(None, "max_tokens"), ("stop", "max_output_tokens"), ("LENGTH", None)])
def test_a_providers_own_length_reason_counts(finish, native):
    assert _try(_Fake((_msg("x", finish, native), _usage(5))))["failure"] == "output_limit"


def test_with_no_finish_reason_a_full_budget_and_no_text_is_output_limit():
    """A route that reports no finish reason: the token count decides."""
    msg = {"role": "assistant", "content": None}
    assert _try(_Fake((msg, _usage(LIMIT))))["failure"] == "output_limit"
    out = _try(_Fake((dict(msg), _usage(4000))), max_output_tokens=4000)
    assert out["failure"] == "output_limit" and "output limit of 4,000 tokens (4000 written)" in out["error"]


def test_the_token_count_decides_only_when_no_reason_is_given():
    """A provider that says it stopped by itself ("stop") is believed, even at the full budget: an empty message is
    then empty_answer, not output_limit."""
    out = _try(_Fake((_msg("", "stop"), _usage(LIMIT))))
    assert out["failure"] == "empty_answer"
    out = _try(_Fake((_msg(None, None, "end_turn"), _usage(LIMIT))))
    assert out["failure"] == "empty_answer"


@pytest.mark.parametrize("finish, native", [("model_context_window_exceeded", None),
                                            ("length", "model_context_window_exceeded")])
def test_a_full_context_window_fails_as_context_overflow(finish, native):
    out = _try(_Fake((_msg("partial", finish, native), _usage(10))))
    assert (out["stopped"], out["failure"], out["answer"]) == ("failed", "context_overflow", "")
    assert out["error"].startswith("ContextStop: the model stopped because its context window was full")


def test_one_full_call_fits_the_response_wait():
    """A 64,000-token call at about 105 tokens/s takes about 610 s: the client waits as long as the answer limit."""
    assert llm.CALL_TIMEOUT_S >= answer.DEFAULT_ANSWER_TIMEOUT_S >= LIMIT / 105


def test_an_empty_final_message_for_another_reason_fails_as_empty_answer():
    for content in ("", None, "  \n"):
        out = _try(_Fake((_msg(content, "stop"), _usage(300))))
        assert (out["stopped"], out["failure"], out["answer"]) == ("failed", "empty_answer", "")
        assert out["error"].startswith("EmptyAnswer: the model's final message had no text and no tool calls")


def test_a_normal_answer_is_unchanged():
    fake = _Fake((_msg("final", "stop"), _usage(LIMIT)))
    out = _try(fake)  # all the budget used, but the provider says it stopped by itself and there is text
    assert (out["stopped"], out["failure"], out["error"], out["answer"]) == ("answered", None, None, "final")
    assert out["llm_turns"] == [{"ms": out["llm_turns"][0]["ms"], "cost": 0.0, "prompt_tokens": 10,
                                 "completion_tokens": LIMIT, "finish_reason": "stop", "native_finish_reason": None,
                                 # cached and reasoning tokens per turn (none reported here)
                                 "cached_tokens": None, "reasoning_tokens": None}]


def test_a_fake_without_finish_keys_still_answers():
    """Clients that predate this change (test fakes, judges) return no finish keys: an answer with text is kept."""
    out = _try(_Fake(({"role": "assistant", "content": "a"}, _usage(3))))
    assert (out["stopped"], out["answer"]) == ("answered", "a") and out["llm_turns"][0]["finish_reason"] is None


def test_a_tool_turn_cut_at_the_limit_goes_on():
    """The rule is for the final message only; a turn with tool calls goes on."""
    call = {"id": "c1", "type": "function", "function": {"name": "nope", "arguments": "{}"}}
    fake = _Fake((_msg(None, "length", tool_calls=[call]), _usage(LIMIT)), (_msg("done", "stop"), _usage(5)))
    out = _try(fake)
    assert (out["stopped"], out["answer"]) == ("answered", "done")
    assert [t["finish_reason"] for t in out["llm_turns"]] == ["length", "stop"]


def test_the_limit_is_a_setting():
    fake = _Fake((_msg("a", "stop"), _usage(1)))
    out = _try(fake, max_output_tokens=1234)
    assert fake.max_tokens == [1234] and out["limits"]["max_output_tokens"] == 1234


def test_the_labels_and_the_default():
    assert answer.DEFAULT_MAX_OUTPUT_TOKENS == LIMIT
    assert {"output_limit", "empty_answer"} <= set(answer.FAILURE_LABELS)
    assert answer.failure_label(answer.OutputLimit("x")) == "output_limit"
    assert answer.failure_label(answer.EmptyAnswer("x")) == "empty_answer"
    # the output-limit message mentions neither context nor overflow, so it is never relabelled context_overflow
    with pytest.raises(answer.OutputLimit) as e:
        answer.final_answer(_msg("", "length"), _usage(LIMIT), LIMIT)
    assert answer.failure_label(e.value) == "output_limit"


def test_the_harness_backend_passes_the_limit_on(monkeypatch):
    seen = {}

    async def fake_multi(*a, **k):
        seen.update(k)
        return {}

    monkeypatch.setattr(answer, "answer_multi", fake_multi)
    ctx = types.SimpleNamespace(backend=types.SimpleNamespace(run=None), shell="off", final_answer_at_limit=True)
    asyncio.run(backends.answer(ctx, None, [], Q, max_calls=3, base_prompt="p", tool_timeout=1.0, answer_timeout=5.0,
                                setup_retries=0, max_output_tokens=777))
    assert seen["max_output_tokens"] == 777


# --- llm.Client: the finish reasons reach the loop, the limit reaches the request ----------------------------------

def test_the_client_returns_the_finish_reasons_and_sends_max_tokens(tmp_path):
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": ""},
                                                      "finish_reason": "length", "native_finish_reason": "max_tokens"}],
                                         "usage": {"cost": 0.0, "completion_tokens": 9}})

    (tmp_path / "key").write_text("k")
    c = llm.Client(str(tmp_path / "key"), llm.Ledger(tmp_path / "l.jsonl", 1.0, 0.0, "r"), model="anthropic/x")
    c._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    msg, usage = asyncio.run(c.chat([{"role": "user", "content": "x"}], purpose="answer", qid="q", max_tokens=9))
    assert seen["body"]["max_tokens"] == 9
    assert (msg["finish_reason"], msg["native_finish_reason"], msg["content"]) == ("length", "max_tokens", "")
    with pytest.raises(answer.OutputLimit):
        answer.final_answer(msg, usage, 9)


# --- run.py: the flag, the recorded limits, the resume check, the summary --------------------------------------------

def test_run_flag_default_override_and_refusal(tmp_path):
    assert _args(tmp_path).max_output_tokens == LIMIT
    assert run.features(_args(tmp_path))["limits"]["max_output_tokens"] == LIMIT
    assert run.features(_args(tmp_path, "--max-output-tokens", "128000"))["limits"]["max_output_tokens"] == 128000
    for bad in ("0", "-1"):
        with pytest.raises(SystemExit):
            _args(tmp_path, "--max-output-tokens", bad)
    a = _args(tmp_path)
    a.backend = "pi"
    assert run.features(a)["limits"]["max_output_tokens"] is None  # another agent's loop sets its own


def test_a_run_does_not_resume_under_another_limit_or_none(tmp_path):
    a = _args(tmp_path)
    setup = run.setup_identity(a, "base")
    assert setup["max_output_tokens"] == LIMIT
    done = {("q1", 1): {"setup": dict(setup)}}
    run.check_resume_setup(done, setup)  # same limit: resumes
    other = run.setup_identity(_args(tmp_path, "--max-output-tokens", "16000"), "base")
    with pytest.raises(SystemExit, match="resume refused.*max_output_tokens"):
        run.check_resume_setup(done, other)
    before = {("q1", 1): {"setup": {k: v for k, v in setup.items() if k != "max_output_tokens"}}}
    with pytest.raises(SystemExit, match="resume refused"):  # answered before the limit was recorded (16,000)
        run.check_resume_setup(before, setup)
    a.backend = "pi"
    assert "max_output_tokens" not in run.setup_identity(a, "base")


def _row(failure):
    rec = {"answer": {"calls": [], "llm_turns": [], "stopped": "failed" if failure else "answered",
                      "failure": failure, "wall_ms": 5}, "attempt": 1, "score": None}
    return run._summarize_question({"id": "q1", "category": "c", "atoms": []}, rec)


def test_the_summary_counts_the_new_labels_and_passes_the_scan():
    rows = [_row("output_limit"), _row("output_limit"), _row("empty_answer")]
    failures = {lab: sum(r.get("failure") == lab for r in rows) for lab in answer.FAILURE_LABELS}  # as _aggregate
    assert failures["output_limit"] == 2 and failures["empty_answer"] == 1
    assert run.question_table(rows)[0]["failures"] == ["output_limit", "output_limit", "empty_answer"]
    for r in rows:
        assert scan_private.check_result(r) == []
    assert scan_private.check_result({"aggregate": {"failures": failures},
                                      "features": {"limits": {"max_output_tokens": LIMIT}}}) == []


# --- eval.toml / the standard ---------------------------------------------------------------------------------------

def test_the_standard_sets_the_limit_and_run_argv_emits_it(env):  # noqa: F811 - the fixture
    cfg = ec.load(write(env, BASE + ARMS))
    assert ec.STANDARD["limits"]["max_output_tokens"] == LIMIT and ec.STANDARD_VERSION >= "2026-10-09.2"
    argv = ec.run_argv(cfg, "none", False, False)
    assert argv[argv.index("--max-output-tokens") + 1] == str(LIMIT)
    agent = dataclasses.replace(cfg, settings={**cfg.settings, "backend": "pi"})
    assert "--max-output-tokens" not in ec.run_argv(agent, "none", False, False)
    assert agent.record()["settings"]["limits"]["max_output_tokens"] is None
    assert cfg.record()["settings"]["limits"]["max_output_tokens"] == LIMIT
    with pytest.raises(SystemExit, match="set by the config"):
        ec.expand(["--config", write(env, BASE + ARMS), "--arm", "none", "--max-output-tokens", "9"], "run",
                  arm_info=run._arm_info)


def test_the_limit_can_deviate_with_its_own_entry(env):  # noqa: F811 - the fixture
    text = BASE + ARMS + '\n[standard.limits]\nmax_output_tokens = 16000\n' \
        '\n[[deviations]]\nid = "Q2"\nsetting = "limits.max_output_tokens"\nreason = "compare with runs before the change"\n'
    argv, _ = ec.expand(["--config", write(env, text), "--arm", "none"], "run", arm_info=run._arm_info)
    assert argv[argv.index("--max-output-tokens") + 1] == "16000"
    with pytest.raises(SystemExit, match="deviation"):
        ec.load(write(env, BASE + ARMS + '\n[standard.limits]\nmax_output_tokens = 16000\n'))
