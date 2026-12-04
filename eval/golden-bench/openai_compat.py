"""OpenAI-compatible chat-completions client for the harness loop (route `openai-compat-chat`).

A model id `compat/<model>` (llm.make_client) gets this `Client`; `<model>` is sent as the request's `model`. The
address and key come from the run (run.py `--compat-base-url URL`, `--compat-key-file FILE`, or the environment
variables COMPAT_BASE_URL / COMPAT_KEY_FILE): one POST to `<base URL>/chat/completions` per model turn, not streamed,
with the loop's messages, tools (`tool_choice`), `max_tokens`, and `reasoning_effort` only when the run sets one
(open-weight models answer at the server's default: run.py `--answerer-effort none` sends no effort). Through the
pseudonymizing relay, the base URL is the relay's `/aigw/v1` route (eval/relay).

Spend guard: the route answers only for models in FREE_MODELS, each listed with why it costs the eval nothing (the
organisation's AI gateway does not bill per token). Their calls go to the ledger at $0 with their token counts and
`cost_source` saying so; the ledger cap still applies to every other route (OpenRouter, OpenAI). A model not in the
list is refused when the client is made, before any call: add it to FREE_MODELS (reviewed) or use a priced route.

Replies whose text arrives only as reasoning: some servers put the whole output of a reasoning model in
`reasoning_content` (or `reasoning`) and leave `content` empty. Reasoning text is never the answer. The client keeps
only its length (`reasoning_chars`) and marks a final message (no tool calls) that has reasoning but no text as
`reasoning_only`; the agent loop then asks once more for the final answer (answer.REASK_NOTE), and a try whose second
reply is still empty fails as `empty_answer` (answer.py, `reask_reasoning_only`).

Output limit and the context window: the loop asks for max_tokens = the standard's output limit (64,000). A server
whose window cannot hold the prompt plus that many output tokens (vLLM: "maximum context length is N tokens ...
your prompt contains at least M input tokens") is asked again at once with max_tokens = N - M - WINDOW_MARGIN, if that
leaves at least MIN_OUTPUT_TOKENS; M is a lower bound, so this is repeated (at most MAX_LOWERINGS times, each one
smaller) while the server names a larger prompt. The reply then says `max_tokens_lowered_to`. So a 131,072-token model keeps its
whole window for the conversation, as it had under Archi, instead of losing half of it to an output reserve; the
output limit is never raised. A prompt that leaves less is this try's context_overflow.

Errors: 408/409/429/5xx and transport errors are retried 3 times (5, 10, 15 s), as llm.Client; a context-length error
is this try's APIError; 401/403 stops the run (llm.ProviderStop: it would repeat on every call); any other 4xx is
this try's APIError. Error text never carries the key.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import stat
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

import llm

ROUTE = "openai-compat-chat"
PREFIX = "compat/"
URL_ENV = "COMPAT_BASE_URL"
KEY_ENV = "COMPAT_KEY_FILE"
#: Models this route may call, each at $0 to the eval, with the reason (the spend guard's price list for this route).
#: Edit this list for your gateway: list only models it serves without a per-token charge to you, each under the id
#: your gateway gives it. These are the open-weight models of the paper, served through an organisation's AI gateway.
FREE_MODELS: dict[str, str] = {
    "glm-5.3-flash-int4": "organisation's AI gateway: $0 (not billed per token)",
    "qwen3.8-27b-fp16": "organisation's AI gateway: $0 (not billed per token)",
    "gemma-4-12b-it-qat-w4a16-ct": "organisation's AI gateway: $0 (not billed per token)",
    "mimo-v2.6-flash": "organisation's AI gateway: $0 (not billed per token)",
}
RETRY_STATUSES = (408, 409, 429, 500, 502, 503, 504)
_CONTEXT_TEXT = re.compile(r"context_length_exceeded|context length|context window|maximum context|too many tokens"
                           r"|maximum model length|prompt is too long", re.I)
_WINDOW = re.compile(r"maximum context length is (\d+) tokens.*?(?:prompt contains at least|messages resulted in) "
                     r"(\d+) (?:input )?tokens", re.I | re.S)
#: Tokens kept free under the window when max_tokens is lowered, and the least output worth asking for.
WINDOW_MARGIN = 256
MIN_OUTPUT_TOKENS = 4096
MAX_LOWERINGS = 3
_KEYLIKE = re.compile(r"(sk-|Bearer\s+)[A-Za-z0-9_*.\-]+")
_sleep = asyncio.sleep  # tests replace it


class CompatStop(llm.ProviderStop):
    """The server refused in a way that would repeat (key, access): the run stops."""


def mask(text: str) -> str:
    return _KEYLIKE.sub(r"\1<masked>", str(text))


def bare_model(model: str) -> str:
    m = model[len(PREFIX):] if model.startswith(PREFIX) else model
    if m not in FREE_MODELS:
        raise SystemExit(f"model {model!r} is not on the openai-compat route's price list (FREE_MODELS: "
                         f"{', '.join(PREFIX + k for k in FREE_MODELS)}); add it there, with why it costs $0, or use a "
                         "priced route")
    return m


def is_loopback(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def base_url_of(url: str | None) -> str:
    url = (url or os.environ.get(URL_ENV) or "").strip().rstrip("/")
    if not url:
        raise SystemExit(f"the openai-compat route needs a base URL (run.py --compat-base-url, or ${URL_ENV}), e.g. "
                         "the gateway's https://<host>/v1 or the relay's http://127.0.0.1:8795/aigw/v1")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise SystemExit(f"--compat-base-url {url!r} is not an http(s) URL")
    if parts.scheme == "http" and not is_loopback(url):
        raise SystemExit(f"--compat-base-url {url!r}: plain http only to this host (the relay); use https")
    if parts.username or parts.password or parts.query:
        raise SystemExit("--compat-base-url carries no credentials or query; the key comes from --compat-key-file")
    return url


def key_file_of(path: str | None) -> str:
    path = path or os.environ.get(KEY_ENV)
    if not path:
        raise SystemExit(f"the openai-compat route needs a key file (run.py --compat-key-file, or ${KEY_ENV})")
    mode = stat.S_IMODE(Path(path).stat().st_mode)
    if mode & 0o077:
        raise SystemExit(f"the openai-compat key file must be mode 600 (it is {oct(mode)})")
    return path


def route_record(base_url: str) -> dict:
    """What a record says about the route: its name and address (no key, no key path)."""
    p = urlsplit(base_url)
    return {"route": ROUTE, "base_url": f"{p.scheme}://{p.netloc}{p.path}"}


class Client:
    """llm.Client's `chat()` over an OpenAI-compatible /chat/completions endpoint (module docstring)."""

    route = ROUTE
    #: the agent loop asks once more when a final reply holds reasoning but no text (answer.py)
    reask_reasoning_only = True

    def __init__(self, ledger: llm.Ledger, *, model: str, reasoning_effort: str | None = None,
                 base_url: str | None = None, key_file: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.model = model
        self.bare = bare_model(model)
        self.free_reason = FREE_MODELS[self.bare]
        self.reasoning_effort = reasoning_effort
        self.base_url = base_url_of(base_url)
        self.ledger = ledger
        key = Path(key_file_of(key_file)).read_text().strip()
        if not key:
            raise SystemExit(f"empty key file ({KEY_ENV})")
        self._headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(llm.CALL_TIMEOUT_S, connect=20.0), transport=transport)

    async def aclose(self) -> None:
        await self._http.aclose()

    def body(self, messages: list[dict], tools: list[dict] | None, tool_choice: str | None,
             response_format: dict | None, max_tokens: int) -> dict:
        body: dict[str, Any] = {"model": self.bare, "messages": [_wire(m) for m in messages],
                                "max_tokens": max_tokens, "stream": False}
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice or "auto"
        if response_format:
            body["response_format"] = response_format
        return body

    async def chat(self, messages: list[dict], *, purpose: str, qid: str, tools: list[dict] | None = None,
                   tool_choice: str | None = None, response_format: dict | None = None,
                   max_tokens: int = 16000) -> tuple[dict, dict]:
        """One model turn. Returns (assistant message plus finish reason, usage with cost 0)."""
        self.ledger.check()
        body = self.body(messages, tools, tool_choice, response_format, max_tokens)
        url = self.base_url + "/chat/completions"
        last_err = None
        lowered = None
        lowerings = 0
        attempt = 0
        while attempt < 4:
            try:
                r = await self._http.post(url, headers=self._headers, json=body)
            except httpx.TransportError as e:
                last_err = mask(f"transport: {e!r}")
            else:
                if r.status_code == 200:
                    try:
                        data = r.json()
                    except ValueError:
                        data = None
                        last_err = f"unparseable 200 body ({len(r.content)} bytes)"
                    if isinstance(data, dict) and data.get("error"):
                        last_err = mask(f"api error: {str(data['error'])[:300]}")
                    elif isinstance(data, dict) and data.get("choices"):
                        msg, usage = self._finish(data, purpose, qid)
                        if lowered is not None:
                            msg["max_tokens_lowered_to"] = lowered
                        return msg, usage
                    elif data is not None:
                        last_err = "200 body without choices"
                else:
                    text = mask(r.text[:2000])
                    if _CONTEXT_TEXT.search(text) and r.status_code in (400, 413, 422):
                        fit = self._fit(text, body["max_tokens"]) if lowerings < MAX_LOWERINGS else None
                        if fit is not None:  # the window holds the prompt but not the output reserve: ask again
                            lowered = body["max_tokens"] = fit
                            lowerings += 1
                            continue  # not a retry: the attempt count is unchanged
                        raise llm.APIError(f"http {r.status_code} context length exceeded: {text[:300]}")
                    if r.status_code in (401, 403):
                        raise CompatStop(f"http {r.status_code} from {self.base_url} (key or access; would repeat): "
                                         f"{text[:300]}")
                    if r.status_code not in RETRY_STATUSES:
                        raise llm.APIError(f"http {r.status_code}: {text[:300]}")
                    last_err = f"http {r.status_code}: {text[:300]}"
            if attempt < 3:
                await _sleep(5 * (attempt + 1))
            attempt += 1
        raise llm.APIError(f"gave up after retries: {last_err}")

    @staticmethod
    def _fit(text: str, asked: int) -> int | None:
        """The max_tokens that fits the window a context error names, or None (not parsable, or too little left)."""
        m = _WINDOW.search(text.replace('\\"', '"'))
        if not m:
            return None
        window, prompt = int(m.group(1)), int(m.group(2))
        fit = window - prompt - WINDOW_MARGIN
        return fit if MIN_OUTPUT_TOKENS <= fit < asked else None

    def _finish(self, data: dict, purpose: str, qid: str) -> tuple[dict, dict]:
        choice = data["choices"][0] or {}
        m = choice.get("message") or {}
        u = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
        if not isinstance(reasoning, str):
            reasoning = json.dumps(reasoning)
        content = m.get("content") or ""
        if isinstance(content, list):  # content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        tool_calls = []
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            tool_calls.append({"id": tc.get("id") or f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                               "function": {"name": fn.get("name") or "",
                                            "arguments": args if isinstance(args, str) else json.dumps(args or {})}})
        details = u.get("completion_tokens_details") if isinstance(u.get("completion_tokens_details"), dict) else {}
        usage = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                 "total_tokens": u.get("total_tokens"),
                 "prompt_tokens_details": u.get("prompt_tokens_details") or {},
                 "completion_tokens_details": {"reasoning_tokens": details.get("reasoning_tokens")},
                 "cost": 0.0, "route": ROUTE}
        self.ledger.add(0.0, purpose, qid, usage,
                        extra={"route": ROUTE, "model": self.bare, "served_model": data.get("model"),
                               "cost_source": f"free model list ({self.free_reason})",
                               "reasoning_chars": len(reasoning)})
        msg: dict[str, Any] = {"role": "assistant", "content": content,
                               "finish_reason": choice.get("finish_reason"),
                               "native_finish_reason": choice.get("finish_reason"),
                               "reasoning_chars": len(reasoning)}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        # a final message whose text is only reasoning: never scored, the loop asks once more (module docstring)
        msg["reasoning_only"] = bool(reasoning.strip()) and not content.strip() and not tool_calls
        return msg, usage


def _wire(m: dict) -> dict:
    """A loop message as an OpenAI chat message: no harness-only keys, no null content for a tool-call message."""
    out = {k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id", "name")}
    if out.get("role") == "assistant" and out.get("content") is None:
        out["content"] = ""
    return out
