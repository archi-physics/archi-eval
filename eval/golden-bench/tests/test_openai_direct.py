"""openai-direct route: request shape, computed cost, retries, stops, key never written."""
import asyncio
import json
import os

import httpx
import pytest

import llm
import openai_direct
import score

KEY = "sk-not-a-real-key"


def _reply(output, usage=None, status="completed", model="gpt-6-luna-2026-10-01", tier="default"):
    body = {"id": "resp_1", "object": "response", "status": status, "model": model, "output": output,
            "service_tier": tier}
    if usage is not False:
        body["usage"] = usage or {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 600},
                                  "output_tokens": 200, "output_tokens_details": {"reasoning_tokens": 120},
                                  "total_tokens": 1200}
    return body


MSG = [{"type": "reasoning", "id": "rs_1", "encrypted_content": "enc", "summary": []},
       {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "search", "arguments": "{\"q\": \"x\"}"}]
FINAL = [{"type": "message", "id": "msg_1", "role": "assistant",
          "content": [{"type": "output_text", "text": "the answer", "annotations": []}]}]
TOOLS = [{"type": "function", "function": {"name": "search", "description": "find", "parameters": {"type": "object"}}}]


@pytest.fixture
def world(tmp_path, monkeypatch):
    kf = tmp_path / "openai.key"
    kf.write_text(KEY + "\n")
    os.chmod(kf, 0o600)
    monkeypatch.setenv("OPENAI_API_KEY_FILE", str(kf))
    dump = tmp_path / "dump.jsonl"
    monkeypatch.setenv("OKG_EVAL_OR_BODY_DUMP", str(dump))
    monkeypatch.setattr(openai_direct, "_sleep", lambda s: asyncio.sleep(0))
    seen, queue = [], []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        status, headers, body = queue.pop(0)
        if isinstance(body, bytes):  # a raw (unparseable) body
            return httpx.Response(status, headers=headers, content=body)
        return httpx.Response(status, headers=headers, json=body)

    def client(cap=1.0, effort="medium"):
        ledger = llm.Ledger(tmp_path / "ledger.jsonl", cap_usd=cap, reserve_usd=0.0, run_id="t-run")
        return openai_direct.Client(ledger, model="openai-direct/gpt-6-luna", reasoning_effort=effort,
                                    transport=httpx.MockTransport(handler))

    return {"client": client, "seen": seen, "queue": queue, "tmp": tmp_path, "dump": dump}


def _run(coro):
    return asyncio.run(coro)


def test_request_shape_and_computed_cost(world):
    world["queue"].append((200, {"x-ratelimit-remaining-tokens": "1999000", "x-ratelimit-limit-tokens": "2000000"},
                           _reply(MSG)))
    c = world["client"]()
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q?"}]
    msg, usage = _run(c.chat(msgs, purpose="answer", qid="q1", tools=TOOLS, max_tokens=64000))
    req = world["seen"][0]
    assert str(req.url) == "https://api.openai.com/v1/responses"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(req.content)
    assert body["model"] == "gpt-6-luna" and body["instructions"] == "sys" and body["store"] is False
    assert body["reasoning"] == {"effort": "medium"} and body["max_output_tokens"] == 64000
    assert body["include"] == ["reasoning.encrypted_content"]
    assert body["tools"][0]["name"] == "search" and body["parallel_tool_calls"] is True
    for k in ("max_tokens", "usage", "provider", "messages", "reasoning_effort"):
        assert k not in body
    # (1000-600)*0.10 + 600*0.01 + 200*0.50 per 1M = 0.000146
    assert usage["cost"] == pytest.approx(0.000146)
    assert msg["tool_calls"][0]["function"]["name"] == "search" and msg["finish_reason"] == "stop"
    assert msg["responses_output"] == MSG
    row = json.loads((world["tmp"] / "ledger.jsonl").read_text().splitlines()[0])
    assert row["cost"] == pytest.approx(0.000146) and row["route"] == "openai-direct-responses"
    assert row["served_model"] == "gpt-6-luna-2026-10-01" and row["cached_tokens"] == 600
    assert row["reasoning_tokens"] == 120 and row["long_context"] is False
    dumps = [json.loads(line) for line in world["dump"].read_text().splitlines()]
    assert any(d.get("ratelimit", {}).get("x-ratelimit-limit-tokens") == "2000000" for d in dumps)


def test_reasoning_items_replayed_next_turn(world):
    world["queue"] += [(200, {}, _reply(MSG)), (200, {}, _reply(FINAL))]
    c = world["client"]()
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q?"}]
    msg, _ = _run(c.chat(msgs, purpose="answer", qid="q1", tools=TOOLS))
    msgs.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls", "responses_output")})
    msgs.append({"role": "tool", "tool_call_id": "call_1", "content": "rows"})
    msg2, _ = _run(c.chat(msgs, purpose="answer", qid="q1", tools=TOOLS))
    items = json.loads(world["seen"][1].content)["input"]
    assert [i.get("type") for i in items[1:]] == ["reasoning", "function_call", "function_call_output"]
    assert items[1]["encrypted_content"] == "enc" and msg2["content"] == "the answer"


def test_key_never_written(world):
    """The mock echoes the key in a 500 and a 401 body (OpenAI echoes a masked fragment on a 401); the key must
    reach no file, dump, ledger or raised message. Fails if the key or an sk- fragment is copied anywhere."""
    echo = {"error": {"message": f"Incorrect API key provided: {KEY}", "code": "invalid_api_key"}}
    world["queue"] += [(500, {}, echo), (200, {}, _reply(FINAL)), (401, {}, echo)]
    c = world["client"]()
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    _run(c.chat(msgs, purpose="answer", qid="q"))
    with pytest.raises(openai_direct.OpenAIStop) as e:
        _run(c.chat(msgs, purpose="answer", qid="q"))
    assert KEY not in str(e.value) and "sk-<masked>" in str(e.value)
    assert (world["tmp"] / "ledger.jsonl").exists() and world["dump"].exists()
    for f in world["tmp"].iterdir():
        if f.name != "openai.key":
            text = f.read_text()
            assert KEY not in text and KEY[3:20] not in text, f.name


def test_429_retried_then_ok(world):
    world["queue"] += [(429, {}, {"error": {"message": "rate limit", "code": "rate_limit_exceeded"}}),
                       (200, {}, _reply(FINAL))]
    msg, _ = _run(world["client"]().chat([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                                         purpose="answer", qid="q"))
    assert msg["content"] == "the answer" and len(world["seen"]) == 2


def test_gives_up_after_four_5xx(world):
    world["queue"] += [(503, {}, {"error": {}})] * 4
    with pytest.raises(llm.APIError):
        _run(world["client"]().chat([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                                    purpose="answer", qid="q"))


def test_missing_usage_is_spend_unknown(world):
    world["queue"].append((200, {}, _reply(FINAL, usage=False)))
    with pytest.raises(llm.SpendUnknown):
        _run(world["client"]().chat([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                                    purpose="answer", qid="q"))


@pytest.mark.parametrize("status,body,exc", [
    (401, {"error": {"message": "bad key"}}, openai_direct.OpenAIStop),
    (429, {"error": {"message": "x", "code": "insufficient_quota", "type": "insufficient_quota"}}, openai_direct.OpenAIStop),
    (400, {"error": {"message": "unknown parameter"}}, openai_direct.OpenAIStop),
    (400, {"error": {"message": "x", "code": "context_length_exceeded"}}, llm.APIError),
])
def test_refusals(world, status, body, exc):
    world["queue"].append((status, {}, body))
    with pytest.raises(exc):
        _run(world["client"]().chat([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                                    purpose="answer", qid="q"))
    assert issubclass(openai_direct.OpenAIStop, llm.ProviderStop)


def test_cap_refuses_before_call(world):
    (world["tmp"] / "ledger.jsonl").write_text(json.dumps({"cost": 1.5}) + "\n")
    with pytest.raises(llm.BudgetExceeded):
        _run(world["client"](cap=1.0).chat([{"role": "system", "content": "s"}], purpose="answer", qid="q"))
    assert world["seen"] == []


def test_incomplete_at_output_limit_is_length(world):
    r = _reply(FINAL, status="incomplete")
    r["incomplete_details"] = {"reason": "max_output_tokens"}
    world["queue"].append((200, {}, r))
    msg, _ = _run(world["client"]().chat([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                                         purpose="answer", qid="q"))
    assert msg["finish_reason"] == "length"


def test_long_context_priced_higher():
    cost, long = openai_direct.cost_of("gpt-6-luna", 300_000, 0, 0)
    assert long and cost == pytest.approx(0.06)


def test_key_file_must_be_private(tmp_path, monkeypatch):
    kf = tmp_path / "k"
    kf.write_text(KEY)
    os.chmod(kf, 0o644)
    monkeypatch.setenv("OPENAI_API_KEY_FILE", str(kf))
    with pytest.raises(SystemExit):
        openai_direct.key_file_from_env()


@pytest.mark.parametrize("effort", ["max", "minimal", "MEDIUM"])
def test_unsupported_effort_refused_before_any_call(world, effort):
    with pytest.raises(SystemExit, match="not accepted"):
        world["client"](effort=effort)
    assert world["seen"] == []


@pytest.mark.parametrize("effort", ["none", "low", "medium", "high", "xhigh"])  # None: test_unset_effort_refused_at_client_creation
def test_supported_efforts_accepted(world, effort):
    _run(world["client"](effort=effort).aclose())


def test_unpriced_model_refused():
    # gpt-6-sol is priced; an id with no price is still refused
    with pytest.raises(SystemExit):
        openai_direct.bare_model("openai-direct/gpt-6-unpriced")


def test_make_client_routes_prefix(world):
    ledger = llm.Ledger(world["tmp"] / "l2.jsonl", 1.0, 0.0, "r")
    c = llm.make_client(ledger, "openai-direct/gpt-6-luna", "medium")
    assert isinstance(c, openai_direct.Client)
    _run(c.aclose())


def test_score_accepts_openai_direct_judge():
    spec = score.parse_judge("luna=openai-direct:gpt-6-luna")
    assert spec.backend == "openai-direct" and spec.model == "gpt-6-luna"
    assert "openai-direct" in score.PAID_BACKENDS and llm.ProviderStop in score.STOPS


def test_judge_counting_ledger_records_openai_direct_cost(world, tmp_path):
    """score.py judges through cross_judge.CountingLedger; its add() must take the route's `extra` fields.

    Without `extra`, add() raised TypeError after a billed reply, so the judge call was paid but never written to the
    ledger and the try scored judge_error."""
    import cross_judge

    ledger = cross_judge.CountingLedger(tmp_path / "judge-ledger.jsonl", cap_usd=1.0, reserve_usd=0.0, run_id="j-run")
    c = openai_direct.Client(ledger, model="openai-direct/gpt-6-luna", reasoning_effort="xhigh",
                             transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_reply(FINAL))))
    msg, usage = _run(c.chat([{"role": "system", "content": "judge"}, {"role": "user", "content": "judge this"}], purpose="judge", qid="q1", max_tokens=4000))
    assert usage["cost"] == pytest.approx(0.000146) and ledger.added == pytest.approx(0.000146)
    row = json.loads((tmp_path / "judge-ledger.jsonl").read_text().splitlines()[0])
    assert row["route"] == "openai-direct-responses" and row["cost"] == pytest.approx(0.000146)


# --- effort, billing, retries, key masking and refusals ---

def test_unset_effort_refused_at_client_creation(world):
    """no call may run at OpenAI's unstated default effort (score.py's --reasoning-effort defaults to None)."""
    ledger = llm.Ledger(world["tmp"] / "l.jsonl", 1.0, 0.0, "r")
    with pytest.raises(SystemExit, match="explicit reasoning effort"):
        openai_direct.Client(ledger, model="openai-direct/gpt-6-luna", reasoning_effort=None)


def test_effort_none_sent_explicitly_through_make_client(world):
    """the answerer's `none` reaches the request as {"effort": "none"} (run.py _effort_for keeps it)."""
    import run
    assert run._effort_for("openai-direct/gpt-6-luna", "none") == "none"
    assert run._effort_for("openai/gpt-6-luna", "none") is None  # OpenRouter unchanged
    ledger = llm.Ledger(world["tmp"] / "l.jsonl", 1.0, 0.0, "r")
    c = llm.make_client(ledger, "openai-direct/gpt-6-luna", run._effort_for("openai-direct/gpt-6-luna", "none"))
    c._http = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_reply(FINAL))))
    seen = []
    orig = c._http.post

    async def post(*a, **k):
        seen.append(k["json"])
        return await orig(*a, **k)
    c._http.post = post
    _run(c.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}], purpose="answer", qid="q"))
    assert seen[0]["reasoning"] == {"effort": "none"}


def test_failed_200_with_usage_is_ledgered_then_retried(world):
    """a 200 reply with status failed that carries usage is billed: it is ledgered before the retry."""
    failed = _reply([], status="failed")
    failed["error"] = {"code": "server_error", "message": "x"}
    world["queue"] += [(200, {}, failed), (200, {}, _reply(FINAL))]
    msg, _ = _run(world["client"]().chat([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                                         purpose="answer", qid="q"))
    rows = [json.loads(line) for line in (world["tmp"] / "ledger.jsonl").read_text().splitlines()]
    assert msg["content"] == "the answer" and len(rows) == 2
    assert rows[0]["status"] == "failed" and rows[0]["cost"] == pytest.approx(0.000146)


def test_unparseable_200_retried(world):
    """an unparseable 200 body is retried, not a crash."""
    world["queue"] += [(200, {}, b"<html>not json"), (200, {}, _reply(FINAL))]
    msg, _ = _run(world["client"]().chat([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                                         purpose="answer", qid="q"))
    assert msg["content"] == "the answer" and len(world["seen"]) == 2


def test_service_tier_pinned_and_other_tier_is_spend_unknown(world):
    """the request pins service_tier default; a reply on another tier is ledgered, then stops the run."""
    world["queue"].append((200, {}, _reply(FINAL, tier="priority")))
    with pytest.raises(llm.SpendUnknown, match="service tier"):
        _run(world["client"]().chat([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                                    purpose="answer", qid="q"))
    assert json.loads(world["seen"][0].content)["service_tier"] == "default"
    row = json.loads((world["tmp"] / "ledger.jsonl").read_text().splitlines()[0])
    assert row["service_tier"] == "priority"


def test_retried_5xx_leaves_no_ledger_row(world):
    """a retried 5xx is not billed; only the answered call has a ledger row."""
    world["queue"] += [(500, {}, {"error": {"message": "boom"}}), (200, {}, _reply(FINAL))]
    _run(world["client"]().chat([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                                purpose="answer", qid="q"))
    assert len((world["tmp"] / "ledger.jsonl").read_text().splitlines()) == 1


def test_provider_refused_for_openai_direct(world):
    """--provider pins an OpenRouter endpoint; refused for this route."""
    ledger = llm.Ledger(world["tmp"] / "l.jsonl", 1.0, 0.0, "r")
    with pytest.raises(SystemExit, match="openai-direct"):
        llm.make_client(ledger, "openai-direct/gpt-6-luna", "medium", provider="deepinfra/bf16")


def test_key_file_is_a_sandbox_secret(world):
    """the key file is listed among the run's secrets, so sandbox.check_binds keeps it out of the sandbox."""
    import argparse
    import run
    a = argparse.Namespace(okg_token_file=None)
    assert os.environ["OPENAI_API_KEY_FILE"] in run.sandbox_secrets(a, None, None)


def test_mask_hides_key_fragments():
    """sk- fragments (full or OpenAI's masked echo) are masked in any message."""
    assert openai_direct.mask(f"Incorrect API key provided: {KEY}.") == "Incorrect API key provided: sk-<masked>"
    assert "abcd" not in openai_direct.mask("key sk-proj-ab\u2026abcd was refused")


def test_route_recorded_for_openai_direct():
    """records and the launcher name the openai-direct route, never as an OpenRouter run."""
    import run
    assert run._route("openai-direct/gpt-6-luna") == {"route": openai_direct.ROUTE}
    assert run._route("openai/gpt-6-luna") == {}


def test_cached_clamped_to_prompt():
    """a reply claiming more cached than prompt tokens never prices to a negative or discounted cost."""
    cost, _ = openai_direct.cost_of("gpt-6-luna", 100, 500, 0)
    assert cost == pytest.approx(100 * 0.01 / 1e6)


@pytest.mark.parametrize("extra, match", [
    (["--model", "openai-direct/gpt-6-luna", "--backend", "pi"], "answers through the harness's own loop"),
    (["--model", "openai-direct/gpt-6-luna", "--provider", "deepinfra/bf16"], "answers on OpenAI's API"),
])
def test_openai_direct_refused_where_it_cannot_apply(tmp_path, capsys, monkeypatch, extra, match):
    """a non-harness backend or --provider with an openai-direct/ model is refused at argument time."""
    from test_provider_pin import _parse
    with pytest.raises(SystemExit):
        _parse(tmp_path, *extra)
    assert match in capsys.readouterr().err


REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC1"}
CALL = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "echo", "arguments": "{\"x\": 1}",
        "status": "completed"}
FINAL_ITEM = {"type": "message", "id": "msg_2", "role": "assistant", "status": "completed", "phase": "final_answer",
              "content": [{"type": "output_text", "text": "the answer", "annotations": [], "logprobs": []}]}
MSGS = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q?"}]


def test_replay_carries_reasoning_calls_and_outputs():
    msgs = MSGS + [{"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}],
                    "responses_output": [REASONING, CALL]},
                   {"role": "tool", "tool_call_id": "call_1", "content": "1"}]
    instructions, items = openai_direct.to_responses(msgs)
    assert instructions == "SYS"
    assert items[1] == REASONING
    assert items[2] == {"type": "function_call", "call_id": "call_1", "name": "echo", "arguments": "{\"x\": 1}",
                        "id": "fc_1"}
    assert items[3] == {"type": "function_call_output", "call_id": "call_1", "output": "1"}
    _, items2 = openai_direct.to_responses(MSGS + [{"role": "assistant", "content": "x",
                                                    "responses_output": [FINAL_ITEM]}])
    assert items2[1] == {"type": "message", "role": "assistant", "status": "completed", "id": "msg_2",
                         "phase": "final_answer", "content": [{"type": "output_text", "text": "the answer",
                                                               "annotations": []}]}


@pytest.mark.parametrize("terminal, want", [
    ({"status": "completed"}, {"finish_reason": "stop", "native_finish_reason": "completed"}),
    ({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
     {"finish_reason": "length", "native_finish_reason": "max_output_tokens"}),
    ({"status": "incomplete", "incomplete_details": {"reason": "content_filter"}},
     {"finish_reason": "content_filter", "native_finish_reason": "content_filter"}),
])
def test_finish_reasons(terminal, want):
    assert openai_direct.finish_reason_of(terminal) == want
