"""Prompt caching: the harness answerer sends OpenRouter's top-level cache marker
for an anthropic/ model only, the judge never does, the ledger keeps cache_write_tokens, and the run record says
which client sent the marker. No network and no model: llm.Client runs over an httpx mock transport."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

import llm
import run
import scan_private
from test_eval_standard import FakeLLM, _cases, _patch_run, _q, _run


def _body(tmp_path, model, **kw):
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "a"}}], "usage": {"cost": 0.0}})

    (tmp_path / "key").write_text("k")
    c = llm.Client(str(tmp_path / "key"), llm.Ledger(tmp_path / "l.jsonl", 1.0, 0.0, "r"), model=model, **kw)
    c._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(c.chat([{"role": "user", "content": "x"}], purpose="answer", qid="q"))
    return seen["body"]


def test_anthropic_model_gets_the_top_level_cache_marker(tmp_path):
    body = _body(tmp_path, "anthropic/claude-haiku-5.5", prompt_cache=llm.PROMPT_CACHE_AUTO)
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["usage"] == {"include": True} and body["model"] == "anthropic/claude-haiku-5.5"


def test_openai_model_gets_no_marker(tmp_path):
    assert "cache_control" not in _body(tmp_path, "openai/gpt-6-luna", prompt_cache=llm.PROMPT_CACHE_AUTO)


def test_default_and_off_send_no_marker(tmp_path):
    # the default is off: judges (score.py, rejudge.py, cross_judge.py) send exactly what they sent before
    assert "cache_control" not in _body(tmp_path, "anthropic/claude-fable-5.1")
    assert "cache_control" not in _body(tmp_path, "anthropic/claude-fable-5.1", prompt_cache=llm.PROMPT_CACHE_OFF)


def test_unknown_setting_is_refused(tmp_path):
    with pytest.raises(ValueError, match="prompt_cache must be one of"):
        _body(tmp_path, "anthropic/claude-haiku-5.5", prompt_cache="on")


def test_cache_record():
    assert llm.cache_record("anthropic/x", llm.PROMPT_CACHE_AUTO) == {"setting": "auto-anthropic", "marker_sent": True}
    assert llm.cache_record("openai/x", llm.PROMPT_CACHE_AUTO) == {"setting": "auto-anthropic", "marker_sent": False}
    assert llm.cache_record("anthropic/x", llm.PROMPT_CACHE_OFF) == {"setting": "off", "marker_sent": False}


def test_ledger_row_keeps_cache_write_tokens_when_reported(tmp_path):
    led = llm.Ledger(tmp_path / "l.jsonl", 1.0, 0.0, "r")
    led.add(0.0003, "answer", "q1", {"prompt_tokens": 18840, "completion_tokens": 5,
                                     "prompt_tokens_details": {"cached_tokens": 18818, "cache_write_tokens": 22}})
    led.add(0.002, "answer", "q2", {"prompt_tokens": 100, "completion_tokens": 5,
                                    "prompt_tokens_details": {"cached_tokens": 0}})
    led.add(0.002, "answer", "q3", {"prompt_tokens": 100, "completion_tokens": 5,  # Anthropic, no marker: 0 reported
                                    "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}})
    rows = [json.loads(x) for x in (tmp_path / "l.jsonl").read_text().splitlines()]
    assert (rows[0]["cached_tokens"], rows[0]["cache_write_tokens"], rows[0]["prompt_tokens"]) == (18818, 22, 18840)
    assert rows[2]["cache_write_tokens"] == 0  # kept when reported, 0 included
    # a row whose usage has no cache-write field (an OpenAI call) has the old fields only
    assert "cache_write_tokens" not in rows[1]
    assert set(rows[1]) == {"at", "run", "purpose", "qid", "cost", "prompt_tokens", "completion_tokens",
                            "cached_tokens", "reasoning_tokens"}
    assert led.total() == pytest.approx(0.0043)


def _run_with(monkeypatch, tmp_path, model):
    _cases(monkeypatch, [_q("q1")])
    fake = FakeLLM(lambda f, qid, m, t, tc: {"role": "assistant", "content": "a"})
    _patch_run(monkeypatch, tmp_path, fake)
    made = []

    def client(*_a, **k):
        made.append(k)
        return fake

    monkeypatch.setattr(run.llm, "Client", client)
    return _run(tmp_path, "--model", model), made


def test_run_record_anthropic_answerer_sends_marker_judge_does_not(tmp_path, monkeypatch):
    res, made = _run_with(monkeypatch, tmp_path, "anthropic/claude-haiku-5.5")
    assert res["run_record"]["prompt_cache"] == {"answerer": {"setting": "auto-anthropic", "marker_sent": True},
                                                 "judge": {"setting": "off", "marker_sent": False}}
    # the committed result's field allow-list accepts the new record (its other fields fail on main: a waived test)
    assert scan_private.check_result({"run_record": {"prompt_cache": res["run_record"]["prompt_cache"]}}) == []
    # same model and effort, but the judge does not share the marked client: two clients, one marked
    assert [(k["model"], k["prompt_cache"]) for k in made] == [
        ("anthropic/claude-haiku-5.5", "auto-anthropic"), ("anthropic/claude-haiku-5.5", "off")]


def test_run_record_openai_answerer_sends_no_marker_and_shares_the_judge(tmp_path, monkeypatch):
    res, made = _run_with(monkeypatch, tmp_path, "openai/gpt-6-luna")
    assert res["run_record"]["prompt_cache"] == {"answerer": {"setting": "auto-anthropic", "marker_sent": False},
                                                 "judge": {"setting": "off", "marker_sent": False}}
    assert [(k["model"], k["prompt_cache"]) for k in made] == [("openai/gpt-6-luna", "auto-anthropic")]
