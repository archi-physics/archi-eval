"""OKG_EVAL_OPENROUTER_URL / OKG_EVAL_OPENAI_URL (eval/relay): unset, calls go to the provider; set, every
call goes to the given URL (for example the local pseudonymizing relay), read at call time, with the same request."""
import asyncio
import json
import os

import httpx
import pytest

import llm
import openai_direct

RELAY_OPENROUTER = "http://127.0.0.1:8795/aigw/v1/chat/completions"
RELAY_OPENAI = "http://127.0.0.1:8795/openai/v1/responses"
OR_REPLY = {"provider": "P", "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "cost": 0.001}}
OAI_REPLY = {"id": "resp_1", "object": "response", "status": "completed", "model": "gpt-6-luna-2026-10-01",
             "service_tier": "default",
             "output": [{"type": "message", "id": "msg_1", "role": "assistant",
                         "content": [{"type": "output_text", "text": "ok", "annotations": []}]}],
             "usage": {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 2,
                       "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 12}}
MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q?"}]


def _recorder(reply):
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=reply)

    return seen, httpx.MockTransport(handler)


@pytest.fixture
def openrouter(tmp_path):
    (tmp_path / "key").write_text("k-test")
    seen, transport = _recorder(OR_REPLY)
    c = llm.Client(str(tmp_path / "key"), llm.Ledger(tmp_path / "l.jsonl", 1.0, 0.0, "r"), model="m")
    c._http = httpx.AsyncClient(transport=transport)
    return c, seen


@pytest.fixture
def openai(tmp_path, monkeypatch):
    kf = tmp_path / "openai.key"
    kf.write_text("k-test\n")
    os.chmod(kf, 0o600)
    monkeypatch.setenv("OPENAI_API_KEY_FILE", str(kf))
    monkeypatch.setattr(openai_direct, "_sleep", lambda s: asyncio.sleep(0))
    seen, transport = _recorder(OAI_REPLY)
    c = openai_direct.Client(llm.Ledger(tmp_path / "l.jsonl", 1.0, 0.0, "r"), model="openai-direct/gpt-6-luna",
                             reasoning_effort="medium", transport=transport)
    return c, seen


def _chat(c):
    return asyncio.run(c.chat(MSGS, purpose="answer", qid="q1"))


def test_openrouter_default_url_when_unset(openrouter, monkeypatch):
    monkeypatch.delenv("OKG_EVAL_OPENROUTER_URL", raising=False)
    c, seen = openrouter
    msg, usage = _chat(c)
    assert str(seen[0].url) == llm.URL == "https://openrouter.ai/api/v1/chat/completions"
    assert msg["content"] == "ok" and usage["cost"] == 0.001


def test_openrouter_override_used_and_read_at_call_time(openrouter, monkeypatch):
    monkeypatch.delenv("OKG_EVAL_OPENROUTER_URL", raising=False)
    c, seen = openrouter
    _chat(c)
    monkeypatch.setenv("OKG_EVAL_OPENROUTER_URL", RELAY_OPENROUTER)  # set after the client was made
    _chat(c)
    monkeypatch.delenv("OKG_EVAL_OPENROUTER_URL")
    _chat(c)
    assert [str(r.url) for r in seen] == [llm.URL, RELAY_OPENROUTER, llm.URL]
    assert json.loads(seen[1].content) == json.loads(seen[0].content)  # the same request, only the address differs
    assert seen[1].headers["authorization"] == seen[0].headers["authorization"] == "Bearer k-test"


def test_openrouter_empty_override_means_default(openrouter, monkeypatch):
    monkeypatch.setenv("OKG_EVAL_OPENROUTER_URL", "")
    c, seen = openrouter
    _chat(c)
    assert str(seen[0].url) == llm.URL


def test_openai_direct_default_url_when_unset(openai, monkeypatch):
    monkeypatch.delenv("OKG_EVAL_OPENAI_URL", raising=False)
    c, seen = openai
    msg, usage = _chat(c)
    assert str(seen[0].url) == openai_direct.URL == "https://api.openai.com/v1/responses"
    assert msg["content"] == "ok" and usage["cost"] > 0


def test_openai_direct_override_used_and_read_at_call_time(openai, monkeypatch):
    monkeypatch.delenv("OKG_EVAL_OPENAI_URL", raising=False)
    c, seen = openai
    _chat(c)
    monkeypatch.setenv("OKG_EVAL_OPENAI_URL", RELAY_OPENAI)
    _chat(c)
    monkeypatch.delenv("OKG_EVAL_OPENAI_URL")
    _chat(c)
    assert [str(r.url) for r in seen] == [openai_direct.URL, RELAY_OPENAI, openai_direct.URL]
    assert json.loads(seen[1].content) == json.loads(seen[0].content)
    assert seen[1].headers["authorization"] == seen[0].headers["authorization"] == "Bearer k-test"


def test_each_route_reads_only_its_own_variable(openrouter, openai, monkeypatch):
    monkeypatch.setenv("OKG_EVAL_OPENAI_URL", RELAY_OPENAI)
    monkeypatch.delenv("OKG_EVAL_OPENROUTER_URL", raising=False)
    (c_or, seen_or), (c_oai, seen_oai) = openrouter, openai
    _chat(c_or)
    _chat(c_oai)
    assert str(seen_or[0].url) == llm.URL and str(seen_oai[0].url) == RELAY_OPENAI
