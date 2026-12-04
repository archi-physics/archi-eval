"""OpenRouter chat client with a hard, persistent spend cap.

Which models answer and judge is the eval standard's (eval_config.STANDARD);
`MODEL` below is only the default without a config. Every call's cost comes
from OpenRouter's own `usage.cost` and is appended to a JSONL ledger shared by
all runs; a call is refused once the ledger total plus a per-call reserve would
pass the cap. A call whose response carries no cost stops the run: spend that
cannot be counted cannot be capped.

The key is read from a file (mode 600) and never logged.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

URL = "https://openrouter.ai/api/v1/chat/completions"
#: When set, this URL replaces URL for every call (read at call time), for example the pseudonymizing relay's
#: OpenRouter route (eval/relay). Same request, same key header; only the address changes.
URL_ENV = "OKG_EVAL_OPENROUTER_URL"
MODEL = "openai/gpt-6-luna"


def request_url() -> str:
    """Where a chat call goes: $OKG_EVAL_OPENROUTER_URL when set, else URL."""
    return os.environ.get(URL_ENV) or URL

#: Prompt caching. OpenRouter caches an Anthropic prompt only when the request carries a cache marker; with the
#: top-level `cache_control` below it caches the whole prompt, and the next turn of the same conversation reads it
#: back at a tenth of the input price (a write costs 1.25x the input price). OpenAI models cache by themselves.
#: "auto-anthropic" sends the marker for `anthropic/` models only: the agent loop, whose turns repeat the prompt.
#: "off" never sends it: a single-turn call (a judge) would pay the write premium and never read the cache back.
PROMPT_CACHE_AUTO = "auto-anthropic"
PROMPT_CACHE_OFF = "off"
PROMPT_CACHE_SETTINGS = (PROMPT_CACHE_AUTO, PROMPT_CACHE_OFF)
CACHE_MARKER = {"type": "ephemeral"}


def cache_marker(model: str, prompt_cache: str) -> dict | None:
    """The top-level `cache_control` a request for `model` carries under `prompt_cache`, or None for none."""
    if prompt_cache not in PROMPT_CACHE_SETTINGS:
        raise ValueError(f"prompt_cache must be one of {PROMPT_CACHE_SETTINGS}, not {prompt_cache!r}")
    return dict(CACHE_MARKER) if prompt_cache == PROMPT_CACHE_AUTO and model.startswith("anthropic/") else None


def cache_record(model: str, prompt_cache: str) -> dict:
    """What a run record says about prompt caching: the setting and whether the requests carry the marker."""
    return {"setting": prompt_cache, "marker_sent": cache_marker(model, prompt_cache) is not None}


#: Seconds to wait for one response (httpx read timeout; the request is not streamed). A 64,000-token call
#: (answer.DEFAULT_MAX_OUTPUT_TOKENS) at about 105 tokens/s takes about 610 s, so this is the standard's answer time
#: limit (900 s). In the agent loop that limit cuts a try first; a try whose one call nearly fills it still ends as
#: answer_timeout. Spend gap: the ledger records a call only when its response arrives. A call cut off by this timeout
#: (then retried) or by the answer time limit may still be billed by OpenRouter and is not in the ledger. The wait
#: applies to every call of this client, judge calls included, so a stuck judge call waits 900 s.
CALL_TIMEOUT_S = 900.0


class BudgetExceeded(RuntimeError):
    """Spend plus the reserve would pass the cap: the run stops."""


class SpendUnknown(RuntimeError):
    """A response carried no cost: spend that cannot be counted cannot be capped, so the run stops."""


class APIError(RuntimeError):
    """The provider refused or failed the call after retries. The attempt fails; the run continues."""


class ProviderStop(RuntimeError):
    """A model route refused in a way that would repeat on every call (key, quota, request shape): the run stops."""


class Ledger:
    def __init__(self, path: str | Path, cap_usd: float, reserve_usd: float, run_id: str):
        self.path = Path(path)
        self.cap = cap_usd
        self.reserve = reserve_usd
        self.run_id = run_id

    def total(self) -> float:
        if not self.path.exists():
            return 0.0
        return sum(json.loads(line)["cost"] for line in self.path.read_text().split("\n") if line.strip())

    def check(self) -> None:
        spent = self.total()
        if spent + self.reserve > self.cap:
            raise BudgetExceeded(f"spent ${spent:.4f}; reserve ${self.reserve} would pass cap ${self.cap}")

    def add(self, cost: float, purpose: str, qid: str, usage: dict, extra: dict | None = None) -> None:
        row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": self.run_id,
               "purpose": purpose, "qid": qid, "cost": cost,
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
               "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
               "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")}
        cache_write = (usage.get("prompt_tokens_details") or {}).get("cache_write_tokens")
        # Kept whenever OpenRouter reports it, 0 included: it reports 0 on an Anthropic call without a marker. A row
        # whose usage has no such field (an OpenAI call) carries no cache_write_tokens key.
        if cache_write is not None:
            row["cache_write_tokens"] = cache_write
        row.update(extra or {})  # a route's own fields (openai-direct: route, served model, effort, tier)
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")


class Client:
    def __init__(self, key_file: str, ledger: Ledger, model: str = MODEL, reasoning_effort: str | None = "medium",
                 prompt_cache: str = PROMPT_CACHE_OFF, provider: str | None = None):
        key = Path(key_file).read_text().strip()
        if not key:
            raise SystemExit(f"empty key file {key_file}")
        self._headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                         "X-Title": "okg eval harness"}
        self.ledger = ledger
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.prompt_cache = prompt_cache
        self.provider = provider or None
        self.cache_marker = cache_marker(model, prompt_cache)  # None: no marker is sent
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(CALL_TIMEOUT_S, connect=20.0))

    async def aclose(self) -> None:
        await self._http.aclose()

    async def chat(self, messages: list[dict], *, purpose: str, qid: str, tools: list[dict] | None = None,
                   tool_choice: str | None = None, response_format: dict | None = None,
                   max_tokens: int = 16000) -> tuple[dict, dict]:
        """One completion. Returns (assistant message plus `finish_reason` and `native_finish_reason`, usage incl.
        cost)."""
        self.ledger.check()
        body: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                                "usage": {"include": True}}
        # None sends no "reasoning" field: the provider's default.
        if self.reasoning_effort is not None:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.cache_marker is not None:
            body["cache_control"] = dict(self.cache_marker)
        if self.provider:
            body["provider"] = provider_routing(self.provider)
        if tools:
            body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice
        if response_format:
            body["response_format"] = response_format
        last_err = None
        for attempt in range(4):
            try:
                r = await self._http.post(request_url(), headers=self._headers, json=body)
            except httpx.TransportError as e:
                last_err = f"transport: {e!r}"
            else:
                if r.status_code == 200:
                    data = r.json()
                    if "error" in data:
                        last_err = f"api error: {str(data['error'])[:300]}"
                    else:
                        usage = data.get("usage") or {}
                        cost = usage.get("cost")
                        if not isinstance(cost, (int, float)):
                            raise SpendUnknown("response carried no usage.cost; cannot cap spend")
                        self.ledger.add(float(cost), purpose, qid, usage,
                                        {"provider": data.get("provider")} if self.provider else None)
                        choice = data["choices"][0]
                        # why the model stopped ("length": the max_tokens limit); kept on the message, which the
                        # agent loop filters before sending it back, so no request carries these keys
                        msg = {**choice["message"], "finish_reason": choice.get("finish_reason"),
                               "native_finish_reason": choice.get("native_finish_reason")}
                        return msg, usage
                elif r.status_code in (408, 429, 500, 502, 503, 504):
                    last_err = f"http {r.status_code}: {r.text[:300]}"
                else:
                    raise APIError(f"http {r.status_code}: {r.text[:500]}")
            await asyncio.sleep(5 * (attempt + 1))
        raise APIError(f"gave up after retries: {last_err}")


def provider_routing(provider: str) -> dict:
    """OpenRouter's `provider` request field for one pinned endpoint: no fallback to another provider, and only
    an endpoint that supports every parameter sent (tools, reasoning)."""
    return {"order": [provider], "allow_fallbacks": False, "require_parameters": True}


def make_client(ledger: Ledger, model: str, reasoning_effort: str | None, prompt_cache: str = PROMPT_CACHE_OFF,
                provider: str | None = None, compat_base_url: str | None = None, compat_key_file: str | None = None):
    """The client for `model`: an `openai-direct/` id answers through OpenAI's own API with an OpenAI key
    (openai_direct.Client); any other id through OpenRouter. A `compat/` id answers through an OpenAI-compatible chat
    endpoint (openai_compat.Client; base URL and key file from `compat_base_url` / `compat_key_file` or the
    environment), for the $0 models it lists only."""
    if model.startswith("compat/"):
        if provider:
            raise SystemExit("--provider pins an OpenRouter endpoint; a compat/ model answers on --compat-base-url")
        import openai_compat
        return openai_compat.Client(ledger, model=model, reasoning_effort=reasoning_effort,
                                    base_url=compat_base_url, key_file=compat_key_file)
    if model.startswith("openai-direct/"):
        if provider:
            raise SystemExit("--provider pins an OpenRouter endpoint; an openai-direct/ model answers on OpenAI's API")
        import openai_direct
        return openai_direct.Client(ledger, model=model, reasoning_effort=reasoning_effort)
    # provider is passed only when set, so an unpinned client is built exactly as before
    return Client(key_file_from_env(), ledger, model=model, reasoning_effort=reasoning_effort,
                  prompt_cache=prompt_cache, **({"provider": provider} if provider else {}))


def key_file_from_env() -> str:
    path = os.environ.get("OPENROUTER_KEY_FILE")
    if not path:
        raise SystemExit("set OPENROUTER_KEY_FILE to the mode-600 key file")
    return path
