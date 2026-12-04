"""OpenAI-API client for the harness loop and the judge (route `openai-direct-responses`).

A model id `openai-direct/<model>` (llm.make_client; score.py `--judge NAME=openai-direct:<model>`) gets this
`Client` instead of the OpenRouter `llm.Client`. `chat()` has `llm.Client.chat()`'s shape: it takes the loop's chat
messages and tool specs and returns (assistant message, usage).

Why the Responses API: OpenAI's model page for gpt-6-luna (developers.openai.com, read 2026-10-26) says Chat
Completions supports function calling only with reasoning effort `none`; the loop calls tools at low..max effort.
So the request is one non-streamed POST to https://api.openai.com/v1/responses, built with this module's chat <->
Responses translation (`to_responses`, `from_output`): `instructions` =
the system message, `input` = the other messages as Responses items, `store: false`,
`include: ["reasoning.encrypted_content"]` (each assistant message keeps its output items in `responses_output`
and the next request replays them, so reasoning carries across turns as on OpenRouter), function tools with
`strict: false`, `tool_choice`, `parallel_tool_calls: true`, `reasoning: {effort}` (always sent: an unset effort
is refused when the client is made, so no call runs at an unstated default; `none` is sent as `{"effort": "none"}`),
`service_tier: "default"` (the tier PRICES prices; a reply served on another tier raises llm.SpendUnknown),
`text.verbosity` "medium", the judge's json_schema as `text.format`, and `max_output_tokens` = the loop's
max_tokens.

Spend: OpenAI's reply carries token usage but no cost, so the cost is computed from usage with PRICES (OpenAI's
Standard prices, developers.openai.com/api/docs/pricing, read 2026-10-26). A call whose prompt passes
LONG_CONTEXT_TOKENS is priced with the long-context multipliers (an estimate: the page gives exact long-context
rates for gpt-6-astra only) and its ledger row says `long_context: true`. The ledger cap works as for OpenRouter
(Ledger.check before each call). A reply without usage raises llm.SpendUnknown. A 200 reply with an error or failed
status that carries usage is priced and written to the ledger before it is retried. Known limit (same as llm.Client):
a call cut off by the response timeout or cancelled has no reply, so no usage and no ledger row, though OpenAI may
still bill it; such calls can push real spend past the cap.

Errors: 408/429/5xx and transport errors are retried 3 times (5, 10, 15 s), as llm.Client; a context-length 400 is
this try's APIError; an out-of-quota 429, a 401/403 or any other 4xx stops the run (OpenAIStop, an
llm.ProviderStop), since it would repeat on every call. An unparseable 200 body is retried. Error text in
any raised message has `sk-...` fragments masked (OpenAI echoes a masked key fragment on a 401).

Key: read once from the mode-600 file named by OPENAI_API_KEY_FILE, sent only in the Authorization header, never
logged. OKG_EVAL_OR_BODY_DUMP (as llm.Client) appends each request's settings (no message or tool text) and each
reply's x-ratelimit-* headers.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Any

import httpx

import llm

ROUTE = "openai-direct-responses"
PREFIX = "openai-direct/"
URL = "https://api.openai.com/v1/responses"
#: When set, this URL replaces URL for every call (read at call time), for example the pseudonymizing relay's
#: OpenAI route (eval/relay). Same request, same key header; only the address changes.
URL_ENV = "OKG_EVAL_OPENAI_URL"
KEY_ENV = "OPENAI_API_KEY_FILE"
#: $ per 1M tokens (input, cached input, output); OpenAI Standard prices (read 2026-10-26). gpt-6-sol and gpt-6-astra
#: are priced at the list prices the paper's analysis used (sol 2 / 0.2 / 10, astra 10 / 1 / 50); every call on this
#: route stays under the ledger cap. Check them against OpenAI's pricing page before a paid run: a wrong price
#: misstates spend and moves the cap.
PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6-sol": (2.0, 0.2, 10.0),
    "gpt-6-astra": (10.0, 1.0, 50.0),
}
LONG_CONTEXT_TOKENS = 272_000
LONG_CONTEXT_MULT = (2.0, 2.0, 1.5)  # input, cached, output (gpt-6-astra's published ratio; estimate for others)
RETRY_STATUSES = (408, 429, 500, 502, 503, 504)
#: The service tier requested, and the reply tiers PRICES is right for (anything else: llm.SpendUnknown).
SERVICE_TIER = "default"
PRICED_TIERS = ("default", "auto")
_KEYLIKE = re.compile(r"sk-[A-Za-z0-9_*.\-\u2026]+")
#: A 400 reply whose text says the prompt was too long: this try's context overflow (llm.APIError), not a stop.
_CONTEXT_TEXT = re.compile(r"context_length_exceeded|context length|context window|maximum context|string too long|maximum length", re.I)
#: Reasoning efforts the API takes for gpt-6-luna. A test call got HTTP 400 unsupported_value for "max"
#: (supported: none, low, medium, high, xhigh), so any other value is refused when the
#: client is made, before any call; so is an unset effort (None), so the route never runs at OpenAI's default.
EFFORTS = ("none", "low", "medium", "high", "xhigh")
_sleep = asyncio.sleep  # tests replace it


class OpenAIStop(llm.ProviderStop):
    """The OpenAI API refused in a way that would repeat (key, quota, request shape): the run stops."""


def mask(text: str) -> str:
    """Text with any `sk-...` key fragment masked (OpenAI's 401 body echoes a masked key fragment)."""
    return _KEYLIKE.sub("sk-<masked>", str(text))


def request_url() -> str:
    """Where a call goes: $OKG_EVAL_OPENAI_URL when set, else URL."""
    return os.environ.get(URL_ENV) or URL


def bare_model(model: str) -> str:
    m = model[len(PREFIX):] if model.startswith(PREFIX) else model
    if m not in PRICES:
        raise SystemExit(f"model {model!r} has no price on the openai-direct route; priced: {', '.join(PRICES)}")
    return m


def cost_of(model: str, prompt: int, cached: int, completion: int) -> tuple[float, bool]:
    p_in, p_cached, p_out = PRICES[model]
    cached = max(0, min(cached, prompt))  # never price more cached tokens than the prompt had
    long = prompt > LONG_CONTEXT_TOKENS
    if long:
        p_in, p_cached, p_out = (p * k for p, k in zip((p_in, p_cached, p_out), LONG_CONTEXT_MULT))
    return round(((prompt - cached) * p_in + cached * p_cached + completion * p_out) / 1e6, 8), long


def key_file_from_env() -> str:
    path = os.environ.get(KEY_ENV)
    if not path:
        raise SystemExit(f"set {KEY_ENV} to the mode-600 OpenAI key file")
    mode = stat.S_IMODE(Path(path).stat().st_mode)
    if mode & 0o077:
        raise SystemExit(f"{KEY_ENV} must be mode 600 (it is {oct(mode)})")
    return path


def _dump(row: dict) -> None:
    p = os.environ.get("OKG_EVAL_OR_BODY_DUMP")
    if p:
        with open(p, "a") as f:
            f.write(json.dumps(row) + "\n")


def _rate_headers(h: httpx.Headers) -> dict:
    return {k: v for k, v in h.items() if k.lower().startswith("x-ratelimit-")}


# ---- chat messages <-> Responses items ---------------------------------------------------------------------

def _message_item(it: dict) -> dict:
    text = "".join(c.get("text") or "" for c in it.get("content") or [] if c.get("type") == "output_text")
    out = {"type": "message", "role": "assistant", "status": "completed",
           "content": [{"type": "output_text", "text": text, "annotations": []}]}
    if it.get("id"):
        out["id"] = it["id"]
    if it.get("phase") is not None:
        out["phase"] = it["phase"]
    return out


def replay_items(items: list[dict]) -> list[dict]:
    """A turn's output items as the next request's input: reasoning as received (encrypted), messages and
    function calls rebuilt with only the fields input items take."""
    out = []
    for it in items:
        t = it.get("type")
        if t == "reasoning":
            out.append(it)
        elif t == "message":
            out.append(_message_item(it))
        elif t == "function_call":
            fc = {"type": "function_call", "call_id": it["call_id"], "name": it["name"],
                  "arguments": it.get("arguments") or "{}"}
            if it.get("id"):
                fc["id"] = it["id"]
            out.append(fc)
    return out


def to_responses(messages: list[dict]) -> tuple[str, list[dict]]:
    """(instructions, input items) from the loop's chat messages."""
    if not messages or messages[0].get("role") != "system":
        raise ValueError("the Responses route needs the system message first")
    instructions = messages[0].get("content") or ""
    items: list[dict] = []
    for m in messages[1:]:
        role = m.get("role")
        if role == "user":
            items.append({"role": "user", "content": [{"type": "input_text", "text": m.get("content") or ""}]})
        elif role == "assistant":
            if m.get("responses_output") is not None:
                items.extend(replay_items(m["responses_output"]))
            else:  # an assistant message this client did not produce
                if m.get("content"):
                    items.append(_message_item({"content": [{"type": "output_text", "text": m["content"]}]}))
                for tc in m.get("tool_calls") or []:
                    items.append({"type": "function_call", "call_id": tc["id"], "name": tc["function"]["name"],
                                  "arguments": tc["function"].get("arguments") or "{}"})
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"],
                          "output": m.get("content") or ""})
        else:
            raise ValueError(f"the Responses route cannot send a {role!r} message after the first")
    return instructions, items


def to_tools(tools: list[dict]) -> list[dict]:
    out = []
    for t in tools:
        f = t["function"]
        out.append({"type": "function", "name": f["name"], "description": f.get("description") or "",
                    "parameters": f.get("parameters") or {"type": "object", "properties": {}}, "strict": False})
    return out


def to_text_format(response_format: dict | None) -> dict:
    text: dict[str, Any] = {"verbosity": "medium"}
    if response_format:
        if response_format.get("type") == "json_schema":
            js = response_format["json_schema"]
            text["format"] = {"type": "json_schema", "name": js["name"], "schema": js["schema"],
                              "strict": bool(js.get("strict"))}
        elif response_format.get("type") == "json_object":
            text["format"] = {"type": "json_object"}
        else:
            raise ValueError(f"response format {response_format.get('type')!r} is not supported on this route")
    return text


def finish_reason_of(terminal: dict) -> dict:
    """`finish_reason` and `native_finish_reason` for the loop, from a terminal response: completed -> "stop";
    incomplete for max_output_tokens -> "length" (native "max_output_tokens"); incomplete for another reason ->
    that reason as both (answer.final_answer treats it as no length stop)."""
    status = terminal.get("status")
    reason = (terminal.get("incomplete_details") or {}).get("reason")
    if status == "incomplete":
        return {"finish_reason": "length" if reason == "max_output_tokens" else (reason or "incomplete"),
                "native_finish_reason": reason or "incomplete"}
    return {"finish_reason": "stop" if status in (None, "completed") else str(status), "native_finish_reason": status}


def from_output(items: list[dict]) -> dict:
    """The assistant message the loop expects (content + tool_calls), plus the items to replay."""
    texts = ["".join(c.get("text") or "" for c in it.get("content") or [] if c.get("type") == "output_text")
             for it in items if it.get("type") == "message"]
    calls = [{"id": it["call_id"], "type": "function",
              "function": {"name": it["name"], "arguments": it.get("arguments") or "{}"}}
             for it in items if it.get("type") == "function_call"]
    unknown = sorted({it.get("type") for it in items} - {"reasoning", "message", "function_call"})
    if unknown:
        raise llm.APIError(f"the response holds output items this client cannot handle: {unknown}")
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(texts) or None, "responses_output": items}
    if calls:
        msg["tool_calls"] = calls
    return msg


class Client:
    """llm.Client's `chat()` over the OpenAI Responses API (see the module docstring)."""

    route = ROUTE

    def __init__(self, ledger: llm.Ledger, *, model: str, reasoning_effort: str | None = "medium",
                 key_file: str | None = None, transport: httpx.AsyncBaseTransport | None = None):
        self.model = model
        self.bare = bare_model(model)
        if reasoning_effort is None:
            raise SystemExit(f"the openai-direct route needs an explicit reasoning effort for {self.bare} (one of "
                             f"{', '.join(EFFORTS)}; score.py: --reasoning-effort); it never runs at OpenAI's default")
        if reasoning_effort not in EFFORTS:
            raise SystemExit(f"reasoning effort {reasoning_effort!r} is not accepted by the OpenAI API for "
                             f"{self.bare} (one of {', '.join(EFFORTS)}); set another answerer/judge effort")
        self.ledger = ledger
        self.reasoning_effort = reasoning_effort
        key = Path(key_file or key_file_from_env()).read_text().strip()
        if not key:
            raise SystemExit(f"empty key file ({KEY_ENV})")
        self._headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(llm.CALL_TIMEOUT_S, connect=20.0), transport=transport)

    async def aclose(self) -> None:
        await self._http.aclose()

    def body(self, messages: list[dict], tools: list[dict] | None, tool_choice: str | None,
             response_format: dict | None, max_tokens: int) -> dict:
        instructions, items = to_responses(messages)
        cache_key = "okg-" + hashlib.sha256(
            (instructions + "\0" + json.dumps(items[:1], sort_keys=True)).encode("utf-8")).hexdigest()[:40]
        body: dict[str, Any] = {"model": self.bare, "instructions": instructions, "input": items, "store": False,
                                "include": ["reasoning.encrypted_content"], "prompt_cache_key": cache_key,
                                "text": to_text_format(response_format), "max_output_tokens": max_tokens,
                                "reasoning": {"effort": self.reasoning_effort}, "service_tier": SERVICE_TIER}
        if tools:
            body["tools"] = to_tools(tools)
            body["tool_choice"] = tool_choice or "auto"
            body["parallel_tool_calls"] = True
        return body

    async def chat(self, messages: list[dict], *, purpose: str, qid: str, tools: list[dict] | None = None,
                   tool_choice: str | None = None, response_format: dict | None = None,
                   max_tokens: int = 16000) -> tuple[dict, dict]:
        """One model turn. Returns (assistant message plus finish reasons, usage incl. computed cost)."""
        self.ledger.check()
        body = self.body(messages, tools, tool_choice, response_format, max_tokens)
        shown = {k: v for k, v in body.items() if k not in ("instructions", "input", "tools")}
        shown["input"] = f"<{len(body['input'])} items>"
        shown["tools"] = [t["name"] for t in body.get("tools") or []]
        _dump({"qid": qid, "purpose": purpose, "route": ROUTE, "body": shown})
        last_err = None
        for attempt in range(4):
            try:
                r = await self._http.post(request_url(), headers=self._headers, json=body)
            except httpx.TransportError as e:
                last_err = mask(f"transport: {e!r}")
            else:
                _dump({"qid": qid, "purpose": purpose, "status": r.status_code, "ratelimit": _rate_headers(r.headers),
                       "request_id": r.headers.get("x-request-id")})
                if r.status_code == 200:
                    try:
                        data = r.json()
                    except ValueError:
                        data = None
                        last_err = f"unparseable 200 body ({len(r.content)} bytes)"
                    if data is None:
                        pass
                    elif not isinstance(data, dict):
                        last_err = f"200 body is not an object ({type(data).__name__})"
                    elif data.get("error") or data.get("status") == "failed":
                        self._ledger_failed(data, purpose, qid, max_tokens)  # a billed failure still costs
                        last_err = mask(f"api error: {str(data.get('error'))[:300]} (status {data.get('status')})")
                    else:
                        return self._finish(data, purpose, qid, max_tokens)
                else:
                    text = mask(r.text[:600])
                    if r.status_code == 400 and _CONTEXT_TEXT.search(text):
                        raise llm.APIError(f"http 400 context length exceeded: {text[:300]}")
                    if r.status_code == 429 and "insufficient_quota" in text:
                        raise OpenAIStop(f"http 429 insufficient_quota (account out of credit): {text[:300]}")
                    if r.status_code not in RETRY_STATUSES:
                        raise OpenAIStop(f"http {r.status_code} from the OpenAI API (would repeat): {text[:300]}")
                    last_err = f"http {r.status_code}: {text[:300]}"
            _dump({"qid": qid, "purpose": purpose, "retry": attempt + 1, "error": str(last_err)[:300]})
            if attempt < 3:
                await _sleep(5 * (attempt + 1))
        raise llm.APIError(f"gave up after retries: {last_err}")

    def _finish(self, data: dict, purpose: str, qid: str, max_tokens: int) -> tuple[dict, dict]:
        tier = data.get("service_tier")
        if tier not in PRICED_TIERS:
            self._ledger_usage(data, purpose, qid, max_tokens)  # priced at Standard, flagged, then the run stops
            raise llm.SpendUnknown(f"the OpenAI reply was served on service tier {tier!r}, not {SERVICE_TIER!r}; "
                                   "PRICES does not price it, so spend cannot be capped")
        usage = self._ledger_usage(data, purpose, qid, max_tokens)
        msg = from_output(list(data.get("output") or []))
        msg.update(finish_reason_of(data))
        return msg, usage

    def _ledger_failed(self, data: dict, purpose: str, qid: str, max_tokens: int) -> None:
        """A 200 reply with an error or failed status: ledger its usage if it carries any (it may be billed)."""
        u = data.get("usage")
        if isinstance(u, dict) and isinstance(u.get("input_tokens"), int) and isinstance(u.get("output_tokens"), int):
            self._ledger_usage(data, purpose, qid, max_tokens)

    def _ledger_usage(self, data: dict, purpose: str, qid: str, max_tokens: int) -> dict:
        u = data.get("usage")
        if not isinstance(u, dict) or not isinstance(u.get("input_tokens"), int) \
                or not isinstance(u.get("output_tokens"), int):
            raise llm.SpendUnknown("the OpenAI reply carried no token usage; cannot price or cap spend")
        prompt, completion = u["input_tokens"], u["output_tokens"]
        cached = int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        reasoning = int((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
        cost, long = cost_of(self.bare, prompt, cached, completion)
        usage = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": u.get("total_tokens"),
                 "prompt_tokens_details": {"cached_tokens": cached},
                 "completion_tokens_details": {"reasoning_tokens": reasoning}, "cost": cost, "route": ROUTE}
        extra = {"route": ROUTE, "served_model": data.get("model"), "effort": self.reasoning_effort,
                 "service_tier": data.get("service_tier"), "status": data.get("status"),
                 "incomplete_reason": (data.get("incomplete_details") or {}).get("reason"),
                 "max_output_tokens": max_tokens, "long_context": long, "cost_source": "computed (PRICES)"}
        self.ledger.add(cost, purpose, qid, usage, extra=extra)
        return usage
