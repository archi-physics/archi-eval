#!/usr/bin/env python3
"""Pseudonymizing OpenAI-compatible relay.

Masks personal data in every request before it goes to a model provider and un-masks the reply
before it goes back to the client, so providers only see placeholders. See README.md. Routes:

  POST /{upstream}/v1/responses          OpenAI Responses API (streaming and not)
  POST /{upstream}/v1/chat/completions   Chat Completions (streaming and not)
  GET  /{upstream}/v1/models             pass-through, no masking
  GET  /healthz                          {"ok": true}
  GET  /stats                            counts only

{upstream} is a name configured through RELAY_UPSTREAM_<NAME> (openai, aigw, openrouter).
The log (RELAY_LOG) holds counts only: never text, arguments, headers or keys.
"""
from __future__ import annotations

import asyncio
import email.utils
import hashlib
import importlib
import json
import logging
import os
import ssl
import sys
import threading
import time
import traceback
import uuid
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import aiohttp
from aiohttp import web

HERE = os.path.dirname(os.path.abspath(__file__))
THIS_FILE = os.path.abspath(__file__)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from masker_interface import check_masker  # noqa: E402

# ------------------------------------------------------------------------------------------
# configuration
# ------------------------------------------------------------------------------------------
UPSTREAM_NAMES = ("openai", "aigw", "openrouter")


class Config:
    def __init__(self, env: Optional[Dict[str, str]] = None) -> None:
        env = dict(os.environ if env is None else env)
        self.host = env.get("RELAY_HOST", "127.0.0.1")
        self.port = int(env.get("RELAY_PORT", "8795"))
        # no default: a relay must never run with the test masker by accident
        self.masker_spec = env.get("RELAY_MASKER", "")
        self.upstreams: Dict[str, str] = {}
        for name in UPSTREAM_NAMES:
            v = env.get("RELAY_UPSTREAM_" + name.upper(), "").strip().rstrip("/")
            if v:
                self.upstreams[name] = v
        self.log_path = env.get("RELAY_LOG") or os.path.join(HERE, "logs", "relay.jsonl")
        self.keepalive_s = float(env.get("RELAY_KEEPALIVE_S", "10"))
        self.upstream_timeout_s = float(env.get("RELAY_UPSTREAM_TIMEOUT_S", "900"))
        self.connect_timeout_s = float(env.get("RELAY_CONNECT_TIMEOUT_S", "30"))
        self.cache_entries = int(env.get("RELAY_CACHE_ENTRIES", "200000"))
        self.cache_bytes = int(float(env.get("RELAY_CACHE_MB", "512")) * 1024 * 1024)
        self.workers = int(env.get("RELAY_WORKERS", "8"))
        self.max_body_bytes = int(float(env.get("RELAY_MAX_BODY_MB", "256")) * 1024 * 1024)
        self.max_conns = int(env.get("RELAY_MAX_CONNS", "512"))
        self.inline_bytes = int(env.get("RELAY_INLINE_BYTES", "16384"))
        self.ca_file = env.get("RELAY_CA_FILE") or None
        self.trust_env = env.get("RELAY_TRUST_ENV", "0") == "1"
        self.debug = env.get("RELAY_DEBUG", "0") == "1"
        # relay-side retries, only once the client stream is committed (before that the SDK retries itself)
        self.retries = int(env.get("RELAY_RETRIES", "2"))
        self.retry_backoff = [float(x) for x in env.get("RELAY_RETRY_BACKOFF_S", "3,10").split(",") if x.strip()] \
            or [3.0, 10.0]
        self.retry_after_max_s = float(env.get("RELAY_RETRY_AFTER_MAX_S", "30"))
        extra = [h.strip().lower() for h in env.get("RELAY_FORWARD_HEADERS", "").split(",") if h.strip()]
        self.forward_headers = set(FORWARD_HEADERS) | set(extra)


# request headers passed to the upstream (anything else is dropped)
FORWARD_HEADERS = (
    "authorization", "api-key", "x-api-key", "openai-organization", "openai-project", "openai-beta",
    "user-agent", "accept", "content-type", "idempotency-key",
)
FORWARD_PREFIXES = ("x-stainless-",)
# response headers never passed back to the client
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "trailers",
    "transfer-encoding", "upgrade", "content-length", "content-encoding", "set-cookie", "server", "date",
}

# Responses-API streaming tables
TEXT_DONE_FIELD = {  # delta kind -> field of the matching .done event that carries the full text
    "response.output_text": "text",
    "response.refusal": "refusal",
    "response.function_call_arguments": "arguments",
    "response.reasoning_summary_text": "text",
    "response.reasoning_text": "text",
    "response.custom_tool_call_input": "input",
    "response.mcp_call_arguments": "arguments",
    "response.code_interpreter_call_code": "code",
}
ARGS_KINDS = {"response.function_call_arguments", "response.mcp_call_arguments"}
SEED_KINDS = {  # delta kind -> mask function seeded with (unmasked -> original) after un-masking
    "response.output_text": "mask_text",
    "response.refusal": "mask_text",
    "response.reasoning_summary_text": "mask_text",
    "response.reasoning_text": "mask_text",
    "response.function_call_arguments": "mask_args",
    "response.custom_tool_call_input": "mask_text",
}
TERMINAL_EVENTS = {"response.completed", "response.incomplete", "response.failed"}
OPAQUE_KEYS = {"encrypted_content", "id", "call_id", "item_id", "signature", "partial_image_b64", "b64_json"}
# output parts whose text is seeded into the mask cache (type -> (key, mask function))
SEED_PARTS = {
    "output_text": ("text", "mask_text"),
    "summary_text": ("text", "mask_text"),
    "reasoning_text": ("text", "mask_text"),
    "refusal": ("refusal", "mask_text"),
    "function_call": ("arguments", "mask_args"),
    "custom_tool_call": ("input", "mask_text"),
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _exc_info(e: BaseException) -> Dict[str, Any]:
    """Exception type and the relay's own (deepest) line number; never the message."""
    line = None
    for frame, lineno in traceback.walk_tb(e.__traceback__):
        if os.path.abspath(frame.f_code.co_filename) == THIS_FILE:
            line = lineno
    return {"type": type(e).__name__, "line": line}


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _reasoning_details(msg: dict) -> List[dict]:
    """The dict items of a chat message's `reasoning_details` list (OpenRouter), or []."""
    rds = msg.get("reasoning_details")
    return [rd for rd in rds if isinstance(rd, dict)] if isinstance(rds, list) else []


def _error_body(message: str, etype: str = "relay_error", code: Optional[str] = None) -> bytes:
    return _dumps({"error": {"message": message, "type": etype, "param": None, "code": code}}).encode()


def _json_error(status: int, message: str, etype: str = "relay_error", code: Optional[str] = None) -> web.Response:
    return web.Response(status=status, body=_error_body(message, etype, code), content_type="application/json")


RETRYABLE_EXC = (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, asyncio.TimeoutError, ConnectionError)


def _exc_retryable(e: BaseException) -> bool:
    """Connection and timeout errors (refused, reset, dropped, truncated body, read timeout)."""
    return isinstance(e, RETRYABLE_EXC)


def _status_retryable(status: int, headers: Any) -> bool:
    """As the openai SDK decides: x-should-retry wins; else 408, 409, 429 and 5xx."""
    sr = (headers or {}).get("x-should-retry")
    if sr == "true":
        return True
    if sr == "false":
        return False
    return status in (408, 409, 429) or status >= 500


def _retry_after_s(headers: Any) -> Optional[float]:
    """Seconds from retry-after-ms / retry-after (number or HTTP date), as the openai SDK reads them."""
    if not headers:
        return None
    v = headers.get("retry-after-ms")
    if v:
        try:
            return float(v) / 1000.0
        except ValueError:
            pass
    v = headers.get("retry-after")
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(v)
        return max(0.0, (dt - datetime.now(dt.tzinfo or timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


class _Stats:
    """Per-request cache statistics (one request is processed by one task at a time)."""
    __slots__ = ("hits", "misses", "seed_hits", "seeds", "seed_skips")

    def __init__(self) -> None:
        self.hits = self.misses = self.seed_hits = self.seeds = self.seed_skips = 0


# ------------------------------------------------------------------------------------------
# mask cache
# ------------------------------------------------------------------------------------------
class MaskCache:
    """LRU in memory: sha256(function, string) -> (result, counts, seeded).

    Thread-safe; the lock only guards the dict, never a masker call or an upstream call.
    Seeded entries (unmasked output -> original model output) let a resent history string go
    back to the model byte-for-byte.
    """

    def __init__(self, masker: Any, max_entries: int, max_bytes: int) -> None:
        self.masker = masker
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.lock = threading.Lock()
        self.d: "OrderedDict[bytes, Tuple[str, Optional[Dict[str, int]], bool, int]]" = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = self.seed_hits = self.seeds = self.evictions = 0

    @staticmethod
    def key(fname: str, s: str) -> bytes:
        h = hashlib.sha256(fname.encode())
        h.update(b"\x00")
        h.update(s.encode("utf-8", "surrogatepass"))
        return h.digest()

    @staticmethod
    def norm_args(s: str) -> Optional[str]:
        try:
            return json.dumps(json.loads(s), sort_keys=True, ensure_ascii=False)
        except (ValueError, TypeError, RecursionError):
            return None

    def _get(self, k: bytes) -> Optional[Tuple[str, Optional[Dict[str, int]], bool, int]]:
        with self.lock:
            e = self.d.get(k)
            if e is not None:
                self.d.move_to_end(k)
                if e[2]:
                    self.seed_hits += 1
                else:
                    self.hits += 1
            return e

    def _put(self, k: bytes, val: str, counts: Optional[Dict[str, int]], seeded: bool, size: int) -> None:
        if size > self.max_bytes // 4:
            return
        with self.lock:
            old = self.d.pop(k, None)
            if old is not None:
                self.bytes -= old[3]
            self.d[k] = (val, counts, seeded, size)
            self.bytes += size
            while self.d and (len(self.d) > self.max_entries or self.bytes > self.max_bytes):
                _, ev = self.d.popitem(last=False)
                self.bytes -= ev[3]
                self.evictions += 1

    def call(self, fname: str, s: str, counts: Counter, st: _Stats) -> str:
        if not s:
            return s
        k = self.key(fname, s)
        e = self._get(k)
        if e is None and fname == "mask_args":
            n = self.norm_args(s)
            if n is not None:
                e2 = self._get(self.key("mask_args#norm", n))
                if e2 is not None and e2[2]:
                    st.seed_hits += 1
                    return e2[0]
        if e is not None:
            if e[2]:
                st.seed_hits += 1
            else:
                st.hits += 1
            if e[1]:
                counts.update(e[1])
            return e[0]
        c: Counter = Counter()
        val = getattr(self.masker, fname)(s, c)
        if not isinstance(val, str):
            raise TypeError("masker returned a non-string")
        with self.lock:
            self.misses += 1
        st.misses += 1
        if c:
            counts.update(c)
        self._put(k, val, dict(c) if c else None, False, 2 * (len(s) + len(val)) + 120)
        return val

    def seed(self, fname: str, u: str, o: str, st: _Stats) -> None:
        """After un-masking model output o into u, make fname(u) return o byte-for-byte:
        exact key u -> o and, for arguments, also normalized JSON of u -> o (LangChain
        re-serializes tool-call arguments). Skipped when fname(o) != o, i.e. when o itself holds a value
        the masker would mask: never send back a real value the masker would have caught."""
        if not isinstance(u, str) or not isinstance(o, str):
            return
        k = self.key(fname, u)
        nk = None
        if fname == "mask_args":
            n = self.norm_args(u)
            if n is not None:
                nk = self.key("mask_args#norm", n)
        if u == o and nk is None:
            return  # nothing to restore: the masker returns o for o (checked below when it matters)
        with self.lock:
            e = self.d.get(nk if u == o else k)
        if e is not None and e[2] and e[0] == o:
            return  # already seeded (the same output appears in several events)
        if self.call(fname, o, Counter(), _Stats()) != o:
            st.seed_skips += 1
            return
        size = 2 * (len(u) + len(o)) + 120
        if u != o:
            self._put(k, o, None, True, size)
        if nk is not None:
            self._put(nk, o, None, True, size)
        with self.lock:
            self.seeds += 1
        st.seeds += 1

    def snapshot(self) -> Dict[str, int]:
        with self.lock:
            return {"entries": len(self.d), "bytes": self.bytes, "hits": self.hits, "misses": self.misses,
                    "seed_hits": self.seed_hits, "seeds": self.seeds, "evictions": self.evictions}


# ------------------------------------------------------------------------------------------
# per-request context
# ------------------------------------------------------------------------------------------
class Req:
    def __init__(self, route: str) -> None:
        self.rid = uuid.uuid4().hex[:12]
        self.t0 = time.monotonic()
        self.route = route
        self.model: Optional[str] = None
        self.stream = False
        self.n_input: Optional[int] = None
        self.masked: Counter = Counter()
        self.unmasked: Counter = Counter()
        self.st = _Stats()
        self.up_status: Optional[int] = None
        self.up_ms: Optional[float] = None
        self.req_bytes = 0
        self.up_req_bytes = 0
        self.resp_bytes = 0
        self.prev_id = False
        self.keepalives = 0
        self.events_in = 0
        self.events_out = 0
        self.deltas_withheld = 0
        self.client_gone = False
        self.retries = 0
        self.retry_causes: Counter = Counter()
        self.retry_wait_ms = 0.0
        self.upstream_error: Optional[Dict[str, Any]] = None
        self.error: Optional[Dict[str, Any]] = None
        self.status: Optional[int] = None

    def record(self) -> Dict[str, Any]:
        r = {
            "ts": _now_iso(), "rid": self.rid, "route": self.route, "model": self.model, "stream": self.stream,
            "n_input": self.n_input, "masked": dict(self.masked), "unmasked": dict(self.unmasked),
            "cache_hits": self.st.hits, "cache_misses": self.st.misses, "seed_hits": self.st.seed_hits,
            "seeds": self.st.seeds, "seed_skips": self.st.seed_skips,
            "status": self.status, "upstream_status": self.up_status,
            "upstream_ms": None if self.up_ms is None else round(self.up_ms, 1),
            "total_ms": round((time.monotonic() - self.t0) * 1000, 1),
            "req_bytes": self.req_bytes, "upstream_req_bytes": self.up_req_bytes, "resp_bytes": self.resp_bytes,
            "previous_response_id": self.prev_id, "keepalives": self.keepalives, "retries": self.retries,
        }
        if self.retries:
            r.update(retry_causes=dict(self.retry_causes), retry_wait_ms=round(self.retry_wait_ms))
        if self.stream:
            r.update(events_in=self.events_in, events_out=self.events_out, deltas_withheld=self.deltas_withheld)
        if self.client_gone:
            r["client_disconnected"] = True
        if self.upstream_error:
            r["upstream_error"] = self.upstream_error
        if self.error:
            r["error"] = self.error
        return r


class JsonlLog:
    def __init__(self, path: str) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.fh = None
        self.warned = False
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.fh = open(path, "a", encoding="utf-8")
        except OSError as e:
            self._warn(e)

    def _warn(self, e: BaseException) -> None:
        if not self.warned:
            self.warned = True
            print("relay: cannot write log %s (%s)" % (self.path, type(e).__name__), file=sys.stderr)

    def write(self, rec: Dict[str, Any]) -> None:
        if self.fh is None:
            return
        line = _dumps(rec) + "\n"
        with self.lock:
            try:
                self.fh.write(line)
                self.fh.flush()
            except OSError as e:
                self._warn(e)


# ------------------------------------------------------------------------------------------
# the relay
# ------------------------------------------------------------------------------------------
class Relay:
    def __init__(self, cfg: Config, masker: Any = None) -> None:
        self.cfg = cfg
        if masker is None:
            masker = load_masker(cfg.masker_spec)
        check_masker(masker)
        self.masker = masker
        self.cache = MaskCache(masker, cfg.cache_entries, cfg.cache_bytes)
        self.pool = ThreadPoolExecutor(max_workers=cfg.workers, thread_name_prefix="mask")
        self.log = JsonlLog(cfg.log_path)
        self.session: Optional[aiohttp.ClientSession] = None
        self.stats_lock = threading.Lock()
        self.g: Counter = Counter()  # global counters
        self.g_masked: Counter = Counter()
        self.g_unmasked: Counter = Counter()
        self.g_status: Counter = Counter()
        self.inflight = 0

    # ---- cache-backed masker calls -----------------------------------------------------
    def m_text(self, s: str, req: Req) -> str:
        return self.cache.call("mask_text", s, req.masked, req.st)

    def m_args(self, s: str, req: Req) -> str:
        return self.cache.call("mask_args", s, req.masked, req.st)

    def u_call(self, fname: str, s: str, counts: Counter, req: Req) -> str:
        return self.cache.call(fname, s, counts, req.st)

    # ---- request masking (explicit fields only, README "What is masked") --------------
    def _mask_parts(self, parts: list, req: Req) -> None:
        for part in parts:
            if not isinstance(part, dict):
                continue
            if isinstance(part.get("text"), str):
                part["text"] = self.m_text(part["text"], req)
            if isinstance(part.get("refusal"), str):
                part["refusal"] = self.m_text(part["refusal"], req)

    def mask_chat_request(self, body: dict, req: Req) -> None:
        msgs = body.get("messages")
        if not isinstance(msgs, list):
            return
        req.n_input = len(msgs)
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            c = msg.get("content")
            if isinstance(c, str):
                msg["content"] = self.m_text(c, req)
            elif isinstance(c, list):
                self._mask_parts(c, req)
            for key in ("reasoning_content", "reasoning", "refusal"):
                if isinstance(msg.get(key), str):
                    msg[key] = self.m_text(msg[key], req)
            # OpenRouter's `reasoning_details`, which some clients send back on every turn:
            # its `text` and `summary` are masked; `data` (encrypted) and `signature` are left as they are
            for rd in _reasoning_details(msg):
                for key in ("text", "summary"):
                    if isinstance(rd.get(key), str):
                        rd[key] = self.m_text(rd[key], req)
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        fn["arguments"] = self.m_args(fn["arguments"], req)
            fc = msg.get("function_call")
            if isinstance(fc, dict) and isinstance(fc.get("arguments"), str):
                fc["arguments"] = self.m_args(fc["arguments"], req)

    def mask_responses_request(self, body: dict, req: Req) -> None:
        if isinstance(body.get("instructions"), str):
            body["instructions"] = self.m_text(body["instructions"], req)
        req.prev_id = bool(body.get("previous_response_id"))
        inp = body.get("input")
        if isinstance(inp, str):
            req.n_input = 1
            body["input"] = self.m_text(inp, req)
            return
        if not isinstance(inp, list):
            return
        req.n_input = len(inp)
        for item in inp:
            if not isinstance(item, dict):
                continue
            t = item.get("type")
            if t == "message" or (t is None and "role" in item):
                c = item.get("content")
                if isinstance(c, str):
                    item["content"] = self.m_text(c, req)
                elif isinstance(c, list):
                    self._mask_parts(c, req)
            elif t == "function_call":
                if isinstance(item.get("arguments"), str):
                    item["arguments"] = self.m_args(item["arguments"], req)
            elif t in ("function_call_output", "custom_tool_call_output"):
                out = item.get("output")
                if isinstance(out, str):
                    item["output"] = self.m_text(out, req)
                elif isinstance(out, list):
                    self._mask_parts(out, req)
            elif t == "reasoning":
                for key in ("summary", "content"):
                    if isinstance(item.get(key), list):
                        for part in item[key]:
                            if isinstance(part, dict) and isinstance(part.get("text"), str):
                                part["text"] = self.m_text(part["text"], req)
            elif t == "custom_tool_call":
                if isinstance(item.get("input"), str):
                    item["input"] = self.m_text(item["input"], req)
            # item_reference and anything else: untouched

    # ---- response un-masking (README "What is masked") --------------------------------
    def _collect_seed_points(self, obj: Any, out: list, chat: bool = False) -> None:
        """Find (mask function, original string, container, key) of model-output strings."""
        if isinstance(obj, dict):
            t = obj.get("type")
            sp = SEED_PARTS.get(t) if isinstance(t, str) else None
            if sp is not None and isinstance(obj.get(sp[0]), str):
                out.append((sp[1], obj[sp[0]], obj, sp[0]))
            if chat and obj.get("role") == "assistant":
                for key in ("content", "refusal", "reasoning_content", "reasoning"):
                    if isinstance(obj.get(key), str):
                        out.append(("mask_text", obj[key], obj, key))
                for rd in _reasoning_details(obj):  # resent as received, so a signed text stays valid
                    for key in ("text", "summary"):
                        if isinstance(rd.get(key), str):
                            out.append(("mask_text", rd[key], rd, key))
                for tc in obj.get("tool_calls") or []:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        out.append(("mask_args", fn["arguments"], fn, "arguments"))
                fc = obj.get("function_call")
                if isinstance(fc, dict) and isinstance(fc.get("arguments"), str):
                    out.append(("mask_args", fc["arguments"], fc, "arguments"))
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    self._collect_seed_points(v, out, chat)
        elif isinstance(obj, list):
            for v in obj:
                if isinstance(v, (dict, list)):
                    self._collect_seed_points(v, out, chat)

    def _remap_annotations(self, part: dict, counts: Counter, req: Req) -> None:
        """start_index/end_index of annotations refer to the masked text; shift them."""
        text, anns = part.get("text"), part.get("annotations")
        if not isinstance(text, str) or not isinstance(anns, list):
            return
        for a in anns:
            if isinstance(a, dict):
                self._remap_one_annotation(a, text)

    def _remap_one_annotation(self, a: dict, masked_text: str) -> None:
        for key in ("start_index", "end_index"):
            v = a.get(key)
            if isinstance(v, int) and not isinstance(v, bool) and 0 < v <= len(masked_text):
                a[key] = len(self.masker.unmask_text(masked_text[:v], None))

    def _walk(self, obj: Any, counts: Counter, req: Req) -> Any:
        if isinstance(obj, dict):
            if obj.get("type") == "output_text" and obj.get("annotations"):
                self._remap_annotations(obj, counts, req)
            for k, v in obj.items():
                if isinstance(v, str):
                    if k in OPAQUE_KEYS or not v:
                        continue
                    obj[k] = self.u_call("unmask_args" if k == "arguments" else "unmask_text", v, counts, req)
                elif isinstance(v, (dict, list)):
                    self._walk(v, counts, req)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                if isinstance(v, str):
                    if v:
                        obj[i] = self.u_call("unmask_text", v, counts, req)
                elif isinstance(v, (dict, list)):
                    self._walk(v, counts, req)
        return obj

    def unmask_obj(self, obj: Any, counts: Counter, req: Req, chat: bool = False) -> Any:
        """Un-mask a whole JSON value in place and seed the cache with the model outputs."""
        points: list = []
        self._collect_seed_points(obj, points, chat)
        resp = obj.get("response") if isinstance(obj, dict) else None
        holder = resp if isinstance(resp, dict) else obj
        if isinstance(holder, dict) and isinstance(holder.get("instructions"), str) and holder["instructions"]:
            # the echoed instructions are not model output: un-mask them without counting
            instr = holder["instructions"]
            holder["instructions"] = ""  # _walk skips empty strings
            self._walk(obj, counts, req)
            holder["instructions"] = self.u_call("unmask_text", instr, Counter(), req)
        else:
            self._walk(obj, counts, req)
        for fname, o, container, key in points:
            u = container.get(key)
            if isinstance(u, str):
                self.cache.seed(fname, u, o, req.st)
        return obj

    # ---- helpers -----------------------------------------------------------------------
    async def cpu(self, size: int, fn: Callable, *args: Any) -> Any:
        if size <= self.cfg.inline_bytes:
            return fn(*args)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.pool, fn, *args)

    def upstream_headers(self, request: web.Request) -> Dict[str, str]:
        out = {}
        for k, v in request.headers.items():
            lk = k.lower()
            if lk == "content-type":
                continue
            if lk in self.cfg.forward_headers or lk.startswith(FORWARD_PREFIXES):
                out[k] = v
        out["Content-Type"] = "application/json"
        return out

    @staticmethod
    def client_headers(up_headers: Any) -> Dict[str, str]:
        out: Dict[str, str] = {}
        if up_headers is None:
            return out
        for k, v in up_headers.items():
            lk = k.lower()
            if lk in HOP_BY_HOP or lk == "content-type":
                continue
            out[k] = v
        return out

    def finish(self, req: Req) -> None:
        rec = req.record()
        with self.stats_lock:
            self.g["requests"] += 1
            self.g["requests:" + req.route] += 1
            if req.error or (req.status is not None and req.status >= 500 and req.up_status is None):
                self.g["errors"] += 1
            if req.upstream_error:
                self.g["upstream_errors"] += 1
            if req.client_gone:
                self.g["client_disconnects"] += 1
            self.g["keepalives"] += req.keepalives
            self.g["retries"] += req.retries
            if req.up_status is not None:
                self.g_status[str(req.up_status)] += 1
            self.g_masked.update(req.masked)
            self.g_unmasked.update(req.unmasked)
        self.log.write(rec)

    def resolve(self, request: web.Request) -> Tuple[Optional[str], Optional[web.Response]]:
        name = request.match_info.get("up", "")
        if name not in UPSTREAM_NAMES:
            return None, _json_error(404, "relay: unknown upstream", "invalid_request_error", "not_found")
        base = self.cfg.upstreams.get(name)
        if not base:
            return None, _json_error(503, "relay: upstream %s is not configured" % name, "relay_error", "upstream_not_configured")
        return base, None

    async def read_body(self, request: web.Request, req: Req) -> Tuple[Optional[dict], Optional[web.Response]]:
        if request.headers.get("Content-Encoding", "identity").lower() not in ("", "identity"):
            return None, _json_error(415, "relay: compressed request bodies are not supported", "invalid_request_error")
        try:
            raw = await request.read()
        except web.HTTPRequestEntityTooLarge:
            return None, _json_error(413, "relay: request body too large", "invalid_request_error")
        req.req_bytes = len(raw)
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return None, _json_error(400, "relay: request body is not valid JSON", "invalid_request_error")
        if not isinstance(body, dict):
            return None, _json_error(400, "relay: request body must be a JSON object", "invalid_request_error")
        return body, None

    def _decode_error_body(self, body: bytes, req: Req) -> bytes:
        """Un-mask an upstream error body (JSON walked, anything else as text)."""
        try:
            obj = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            text = body.decode("utf-8", "replace")
            return self.u_call("unmask_text", text, req.unmasked, req).encode()
        return _dumps(self.unmask_obj(obj, req.unmasked, req)).encode()

    async def passthrough(self, status: int, headers: Any, body: bytes, req: Req) -> web.Response:
        out = await self.cpu(len(body), self._decode_error_body, body, req)
        ct = (headers or {}).get("Content-Type", "application/json")
        req.status = status
        req.resp_bytes = len(out)
        return web.Response(status=status, body=out, headers={**self.client_headers(headers), "Content-Type": ct})

    def timeout(self) -> aiohttp.ClientTimeout:
        return aiohttp.ClientTimeout(total=None, connect=None, sock_connect=self.cfg.connect_timeout_s,
                                     sock_read=self.cfg.upstream_timeout_s)

    # ---- handlers ----------------------------------------------------------------------
    async def h_health(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    async def h_stats(self, request: web.Request) -> web.Response:
        with self.stats_lock:
            data = {
                "requests": {k: v for k, v in self.g.items() if k.startswith("requests")},
                "errors": self.g["errors"], "upstream_errors": self.g["upstream_errors"],
                "client_disconnects": self.g["client_disconnects"], "keepalives": self.g["keepalives"],
                "retries": self.g["retries"],
                "upstream_status": dict(self.g_status), "masked": dict(self.g_masked),
                "unmasked": dict(self.g_unmasked), "inflight": self.inflight,
            }
        data["cache"] = self.cache.snapshot()
        return web.json_response(data)

    async def h_models(self, request: web.Request) -> web.Response:
        req = Req("%s/models" % request.match_info.get("up", "?"))
        try:
            base, err = self.resolve(request)
            if err is not None:
                req.status = err.status
                return err
            url = base + "/models" + (("?" + request.query_string) if request.query_string else "")
            hdrs = self.upstream_headers(request)
            hdrs.pop("Content-Type", None)
            t0 = time.monotonic()
            async with self.session.get(url, headers=hdrs, timeout=self.timeout()) as r:
                body = await r.read()
                req.up_status, req.up_ms = r.status, (time.monotonic() - t0) * 1000
                req.status, req.resp_bytes = r.status, len(body)
                return web.Response(status=r.status, body=body,
                                    headers={**self.client_headers(r.headers),
                                             "Content-Type": r.headers.get("Content-Type", "application/json")})
        except Exception as e:  # noqa: BLE001
            req.error = _exc_info(e)
            req.status = 502
            return _json_error(502, "relay: upstream request failed (%s)" % type(e).__name__, "relay_upstream_error")
        finally:
            self.finish(req)

    async def h_responses(self, request: web.Request) -> web.StreamResponse:
        return await self._handle(request, "responses")

    async def h_chat(self, request: web.Request) -> web.StreamResponse:
        return await self._handle(request, "chat")

    async def _handle(self, request: web.Request, api: str) -> web.StreamResponse:
        up = request.match_info.get("up", "?")
        req = Req("%s/%s" % (up, api))
        with self.stats_lock:
            self.inflight += 1
        try:
            base, err = self.resolve(request)
            if err is not None:
                req.status = err.status
                return err
            body, err = await self.read_body(request, req)
            if err is not None:
                req.status = err.status
                return err
            req.model = body.get("model") if isinstance(body.get("model"), str) else None
            req.stream = bool(body.get("stream"))
            if api == "chat":
                return await self.chat(request, req, base, body)
            return await self.responses(request, req, base, body)
        except Exception as e:  # noqa: BLE001
            req.error = _exc_info(e)
            req.status = 500
            return _json_error(500, "relay: internal error (%s)" % type(e).__name__, "relay_error")
        finally:
            with self.stats_lock:
                self.inflight -= 1
            self.finish(req)

    def _mask_body(self, api: str, body: dict, req: Req) -> bytes:
        if api == "chat":
            self.mask_chat_request(body, req)
        else:
            self.mask_responses_request(body, req)
        return _dumps(body).encode("utf-8")

    def _url(self, base: str, path: str, request: web.Request) -> str:
        return base + path + (("?" + request.query_string) if request.query_string else "")

    # ---- SSE plumbing ------------------------------------------------------------------
    async def start_sse(self, request: web.Request, req: Req, up_headers: Any) -> "SSEWriter":
        passed = {k: v for k, v in self.client_headers(up_headers).items()
                  if k.lower() not in ("cache-control", "x-accel-buffering")}
        resp = web.StreamResponse(status=200, headers={
            **passed,
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        })
        try:
            await resp.prepare(request)
        except (ConnectionResetError, ConnectionError, RuntimeError) as e:
            raise ClientGone() from e  # the client hung up while we waited for the upstream
        req.status = 200
        return SSEWriter(resp, req)

    async def await_with_keepalive(self, task: "asyncio.Future", sse: Optional["SSEWriter"]) -> Any:
        """Wait for task; if an SSE stream is open, write a comment every keepalive_s meanwhile."""
        while True:
            timeout = None if sse is None else max(0.05, self.cfg.keepalive_s - (time.monotonic() - sse.last_write))
            done, _ = await asyncio.wait({task}, timeout=timeout)
            if done:
                return task.result()
            await sse.keepalive()

    async def sleep_with_keepalive(self, seconds: float, sse: "SSEWriter") -> None:
        end = time.monotonic() + max(0.0, seconds)
        while True:
            now = time.monotonic()
            if now - sse.last_write >= self.cfg.keepalive_s:
                await sse.keepalive()
                now = time.monotonic()
            if now >= end:
                return
            await asyncio.sleep(min(end - now, max(0.05, self.cfg.keepalive_s - (now - sse.last_write))))

    def retry_wait(self, attempt: int, retry_after: Optional[float]) -> float:
        """Retry-After if it is <= RELAY_RETRY_AFTER_MAX_S, else the backoff list (3 s, then 10 s)."""
        if retry_after is not None and 0 <= retry_after <= self.cfg.retry_after_max_s:
            return retry_after
        b = self.cfg.retry_backoff
        return b[min(attempt - 1, len(b) - 1)]

    async def retry_pause(self, req: Req, sse: "SSEWriter", attempt: int, cause: str,
                          retry_after: Optional[float]) -> None:
        wait = self.retry_wait(attempt, retry_after)
        req.retries += 1
        req.retry_causes[cause] += 1
        req.retry_wait_ms += wait * 1000.0
        await self.sleep_with_keepalive(wait, sse)

    # ---- chat completions --------------------------------------------------------------
    async def chat(self, request: web.Request, req: Req, base: str, body: dict) -> web.StreamResponse:
        client_stream = req.stream
        include_usage = client_stream and bool((body.get("stream_options") or {}).get("include_usage"))
        if client_stream:  # upstream never streams chat: placeholders could be split across deltas
            body["stream"] = False
            body.pop("stream_options", None)
        payload = await self.cpu(req.req_bytes, self._mask_body, "chat", body, req)
        req.up_req_bytes = len(payload)
        url = self._url(base, "/chat/completions", request)
        hdrs = self.upstream_headers(request)
        t0 = time.monotonic()

        async def call() -> Tuple[int, Any, bytes]:
            async with self.session.post(url, data=payload, headers=hdrs, timeout=self.timeout()) as r:
                data = await r.read()
                return r.status, r.headers, data

        task = asyncio.ensure_future(call())
        sse: Optional[SSEWriter] = None
        attempt = 0
        try:
            if client_stream:
                done, _ = await asyncio.wait({task}, timeout=self.cfg.keepalive_s)
                if not done:  # slow upstream: commit to 200 and keep the client alive
                    sse = await self.start_sse(request, req, None)
                    await sse.keepalive()
            while True:  # relay retries only once committed (sse open); before that errors pass through
                try:
                    status, up_headers, data = await self.await_with_keepalive(task, sse)
                except ClientGone:
                    raise
                except Exception as e:  # noqa: BLE001
                    if sse is not None and attempt < self.cfg.retries and _exc_retryable(e):
                        attempt += 1
                        await self.retry_pause(req, sse, attempt, type(e).__name__, None)
                        task = asyncio.ensure_future(call())
                        continue
                    req.upstream_error = _exc_info(e)
                    req.up_ms = (time.monotonic() - t0) * 1000
                    msg = "relay: upstream request failed (%s)" % type(e).__name__
                    if sse is None:
                        req.status = 504 if isinstance(e, asyncio.TimeoutError) else 502
                        return _json_error(req.status, msg, "relay_upstream_error", "upstream_unreachable")
                    await sse.data(_dumps({"error": {"message": msg, "type": "relay_upstream_error",
                                                     "param": None, "code": "upstream_unreachable"}}))
                    return await sse.close()
                if (status != 200 and sse is not None and attempt < self.cfg.retries
                        and _status_retryable(status, up_headers)):
                    attempt += 1
                    await self.retry_pause(req, sse, attempt, "http_%d" % status, _retry_after_s(up_headers))
                    task = asyncio.ensure_future(call())
                    continue
                break
            req.up_status, req.up_ms = status, (time.monotonic() - t0) * 1000
            if status != 200:
                if sse is None:
                    return await self.passthrough(status, up_headers, data, req)
                err = await self.cpu(len(data), self._decode_error_body, data, req)
                try:
                    eobj = json.loads(err)
                except ValueError:
                    eobj = None
                e = eobj.get("error") if isinstance(eobj, dict) and isinstance(eobj.get("error"), dict) else \
                    {"message": "relay: upstream returned HTTP %d" % status, "type": "relay_upstream_error"}
                e = dict(e)
                e["relay_upstream_status"] = status
                if not isinstance(e.get("message"), str) or not e["message"]:
                    e["message"] = "relay: upstream returned HTTP %d" % status
                await sse.data(_dumps({"error": e}))
                return await sse.close()
            out_obj = await self.cpu(len(data), self._unmask_chat_bytes, data, req)
            if not client_stream:
                out = out_obj.encode() if isinstance(out_obj, str) else _dumps(out_obj).encode()
                req.status, req.resp_bytes = 200, len(out)
                return web.Response(status=200, body=out, headers={**self.client_headers(up_headers),
                                                                   "Content-Type": "application/json"})
            if sse is None:
                sse = await self.start_sse(request, req, up_headers)
            if not isinstance(out_obj, dict) or out_obj.get("error") or not isinstance(out_obj.get("choices"), list):
                # gateway error object with HTTP 200: the SDK raises on {"error": ...} in a stream
                await sse.data(out_obj if isinstance(out_obj, str) else _dumps(out_obj))
                return await sse.close()
            for chunk in synth_chat_chunks(out_obj, include_usage):
                await sse.data(_dumps(chunk))
            await sse.data("[DONE]")
            return await sse.close()
        except ClientGone:
            req.client_gone = True
            task.cancel()
            return sse.resp if sse is not None else web.Response(status=499)
        except Exception as e:  # noqa: BLE001
            if sse is None:
                raise
            req.error = _exc_info(e)
            return await self._abort_sse(sse, {"error": {"message": "relay: internal error (%s)" % type(e).__name__,
                                                         "type": "relay_error", "param": None, "code": "relay_error"}})
        finally:
            if not task.done():
                task.cancel()

    async def _abort_sse(self, sse: "SSEWriter", payload: dict) -> web.StreamResponse:
        """Best effort: tell the client (the openai SDK raises APIError on it) and end the stream."""
        try:
            if payload.get("type") == "error":
                await sse.event(payload)
            else:
                await sse.data(_dumps(payload))
            return await sse.close()
        except ClientGone:
            sse.req.client_gone = True
            return sse.resp

    def _unmask_chat_bytes(self, data: bytes, req: Req) -> Any:
        try:
            obj = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            return self.u_call("unmask_text", data.decode("utf-8", "replace"), req.unmasked, req)
        return self.unmask_obj(obj, req.unmasked, req, chat=True)

    # ---- responses API -----------------------------------------------------------------
    async def responses(self, request: web.Request, req: Req, base: str, body: dict) -> web.StreamResponse:
        payload = await self.cpu(req.req_bytes, self._mask_body, "responses", body, req)
        req.up_req_bytes = len(payload)
        url = self._url(base, "/responses", request)
        hdrs = self.upstream_headers(request)
        t0 = time.monotonic()
        if not req.stream:
            try:
                async with self.session.post(url, data=payload, headers=hdrs, timeout=self.timeout()) as r:
                    data = await r.read()
                    status, up_headers = r.status, r.headers
            except Exception as e:  # noqa: BLE001
                req.upstream_error = _exc_info(e)
                req.status = 504 if isinstance(e, asyncio.TimeoutError) else 502
                return _json_error(req.status, "relay: upstream request failed (%s)" % type(e).__name__,
                                   "relay_upstream_error", "upstream_unreachable")
            req.up_status, req.up_ms = status, (time.monotonic() - t0) * 1000
            if status != 200:
                return await self.passthrough(status, up_headers, data, req)
            out = await self.cpu(len(data), self._unmask_responses_bytes, data, req)
            req.status, req.resp_bytes = 200, len(out)
            return web.Response(status=200, body=out, headers={**self.client_headers(up_headers),
                                                               "Content-Type": "application/json"})

        # streaming: upstream streams too; buffer every text delta until its .done event
        def post() -> "asyncio.Future":
            return asyncio.ensure_future(self.session.post(url, data=payload, headers=hdrs, timeout=self.timeout()))

        task = post()
        sse: Optional[SSEWriter] = None
        up: Optional[aiohttp.ClientResponse] = None
        reader: Optional[asyncio.Future] = None
        tr = ResponsesStream(self, req)
        attempt = 0
        try:
            done, _ = await asyncio.wait({task}, timeout=self.cfg.keepalive_s)
            if not done:  # slow upstream: commit to 200 and keep the client alive
                sse = await self.start_sse(request, req, None)
                await sse.keepalive()
            while True:  # one pass per upstream attempt
                # relay retries only once committed (sse open) and while no event reached the client
                may_retry = sse is not None and req.events_out == 0 and attempt < self.cfg.retries
                try:
                    up = await self.await_with_keepalive(task, sse)
                except ClientGone:
                    raise
                except Exception as e:  # noqa: BLE001
                    if may_retry and _exc_retryable(e):
                        attempt += 1
                        await self.retry_pause(req, sse, attempt, type(e).__name__, None)
                        task = post()
                        continue
                    req.upstream_error = _exc_info(e)
                    req.up_ms = (time.monotonic() - t0) * 1000
                    msg = "relay: upstream request failed (%s)" % type(e).__name__
                    if sse is None:
                        req.status = 504 if isinstance(e, asyncio.TimeoutError) else 502
                        return _json_error(req.status, msg, "relay_upstream_error", "upstream_unreachable")
                    await sse.event(relay_error_event(0, msg))
                    return await sse.close()
                req.up_status = up.status
                ctype = up.headers.get("Content-Type", "")
                if up.status != 200 or "text/event-stream" not in ctype:
                    data = await self.await_with_keepalive(asyncio.ensure_future(up.read()), sse)
                    req.up_ms = (time.monotonic() - t0) * 1000
                    if up.status != 200 and may_retry and _status_retryable(up.status, up.headers):
                        ra, cause = _retry_after_s(up.headers), "http_%d" % up.status
                        up.close()
                        up = None
                        attempt += 1
                        await self.retry_pause(req, sse, attempt, cause, ra)
                        task = post()
                        continue
                    if up.status == 200:
                        # gateway ignored stream=true: un-mask the full response, then synthesize its events
                        obj = await self.cpu(len(data), self._unmask_responses_obj, data, req)
                        if isinstance(obj, dict) and obj.get("object") == "response":
                            if sse is None:
                                sse = await self.start_sse(request, req, up.headers)
                            for ev in synth_response_events(obj):
                                await sse.event(ev)
                            return await sse.close()
                        if sse is None:
                            req.status, out = 200, (obj.encode() if isinstance(obj, str) else _dumps(obj).encode())
                            req.resp_bytes = len(out)
                            return web.Response(status=200, body=out, content_type="application/json")
                    if sse is None:
                        return await self.passthrough(up.status, up.headers, data, req)
                    err = await self.cpu(len(data), self._decode_error_body, data, req)
                    await sse.event(relay_error_event(0, "relay: upstream returned HTTP %d" % up.status,
                                                      upstream_status=up.status, upstream_body=err))
                    return await sse.close()
                if sse is None:
                    sse = await self.start_sse(request, req, up.headers)
                queue: asyncio.Queue = asyncio.Queue()
                reader = asyncio.ensure_future(_pump_sse(up, queue))
                cause = await self._stream_events(sse, queue, tr, req, attempt)
                if cause is None:
                    break
                # the upstream stream failed before any event reached the client: try again
                reader.cancel()
                reader = None
                up.close()
                up = None
                tr = ResponsesStream(self, req)
                attempt += 1
                await self.retry_pause(req, sse, attempt, cause, None)
                task = post()
            req.up_ms = (time.monotonic() - t0) * 1000
            return await sse.close()
        except ClientGone:
            req.client_gone = True
            return sse.resp if sse is not None else web.Response(status=499)
        except Exception as e:  # noqa: BLE001
            if sse is None:
                raise
            req.error = _exc_info(e)
            return await self._abort_sse(sse, relay_error_event(tr.next_seq(), "relay: internal error (%s)"
                                                                % type(e).__name__))
        finally:
            tr.finish_counts()
            if reader is not None and not reader.done():
                reader.cancel()
            if not task.done():
                task.cancel()
            elif up is None and not task.cancelled() and task.exception() is None:
                task.result().close()
            if up is not None:
                up.close()

    async def _stream_events(self, sse: "SSEWriter", queue: asyncio.Queue, tr: "ResponsesStream", req: Req,
                             attempt: int) -> Optional[str]:
        """Forward one upstream attempt's events. Returns None when done (normally or after an error event
        to the client), or a retry cause when the attempt failed before any event reached the client."""
        get_task: Optional[asyncio.Future] = None
        events_in0 = req.events_in
        try:
            while True:
                # nothing written for keepalive_s (upstream silent, or every event was a withheld delta)
                if time.monotonic() - sse.last_write >= self.cfg.keepalive_s:
                    await sse.keepalive()
                if get_task is None:
                    get_task = asyncio.ensure_future(queue.get())
                timeout = max(0.0, self.cfg.keepalive_s - (time.monotonic() - sse.last_write))
                done, _ = await asyncio.wait({get_task}, timeout=timeout)
                if not done:
                    continue
                item = get_task.result()
                get_task = None
                may_retry = req.events_out == 0 and attempt < self.cfg.retries
                if item is _EOF:
                    if may_retry and req.events_in == events_in0:
                        return "empty_stream"
                    break
                if isinstance(item, BaseException):
                    if may_retry and _exc_retryable(item):
                        return type(item).__name__
                    req.upstream_error = _exc_info(item)
                    for ev in tr.flush_all():
                        await sse.event(ev)
                    await sse.event(relay_error_event(tr.next_seq(), "relay: upstream stream failed (%s)"
                                                      % type(item).__name__))
                    return None
                req.events_in += 1
                for out in await self.cpu(len(item[1]), tr.feed, item):
                    if isinstance(out, str):
                        await sse.raw_data(out)
                    else:
                        await sse.event(out)
            if not tr.terminal_seen and not req.upstream_error:
                for ev in tr.flush_all():  # stream ended without response.completed: emit what we hold
                    await sse.event(ev)
            return None
        finally:
            if get_task is not None and not get_task.done():
                get_task.cancel()

    def _unmask_responses_obj(self, data: bytes, req: Req) -> Any:
        try:
            obj = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            return self.u_call("unmask_text", data.decode("utf-8", "replace"), req.unmasked, req)
        return self.unmask_obj(obj, req.unmasked, req)

    def _unmask_responses_bytes(self, data: bytes, req: Req) -> bytes:
        try:
            obj = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            return self.u_call("unmask_text", data.decode("utf-8", "replace"), req.unmasked, req).encode()
        return _dumps(self.unmask_obj(obj, req.unmasked, req)).encode()

    # ---- app ---------------------------------------------------------------------------
    async def on_startup(self, app: web.Application) -> None:
        ssl_ctx: Any = None
        try:
            if self.cfg.ca_file:
                ssl_ctx = ssl.create_default_context(cafile=self.cfg.ca_file)
            else:
                import certifi  # same CA bundle as the openai SDK / langchain-openai
                ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        except Exception:  # noqa: BLE001
            ssl_ctx = None  # aiohttp default verification
        conn = aiohttp.TCPConnector(limit=self.cfg.max_conns, limit_per_host=0, ttl_dns_cache=300,
                                    ssl=ssl_ctx if ssl_ctx is not None else True)
        self.session = aiohttp.ClientSession(connector=conn, timeout=self.timeout(), auto_decompress=True,
                                             trust_env=self.cfg.trust_env)

    async def on_cleanup(self, app: web.Application) -> None:
        if self.session is not None:
            await self.session.close()
        self.pool.shutdown(wait=False)

    def make_app(self) -> web.Application:
        app = web.Application(client_max_size=self.cfg.max_body_bytes)
        app.router.add_post("/{up}/v1/responses", self.h_responses)
        app.router.add_post("/{up}/v1/chat/completions", self.h_chat)
        app.router.add_get("/{up}/v1/models", self.h_models)
        app.router.add_get("/healthz", self.h_health)
        app.router.add_get("/stats", self.h_stats)
        app.on_startup.append(self.on_startup)
        app.on_cleanup.append(self.on_cleanup)
        return app


# ------------------------------------------------------------------------------------------
# SSE helpers
# ------------------------------------------------------------------------------------------
class ClientGone(Exception):
    pass


class SSEWriter:
    def __init__(self, resp: web.StreamResponse, req: Req) -> None:
        self.resp = resp
        self.req = req
        self.last_write = time.monotonic()

    async def _write(self, b: bytes) -> None:
        try:
            await self.resp.write(b)
        except (ConnectionResetError, ConnectionError, RuntimeError) as e:
            raise ClientGone() from e
        self.last_write = time.monotonic()
        self.req.resp_bytes += len(b)

    async def keepalive(self) -> None:
        await self._write(b": keep-alive\n\n")
        self.req.keepalives += 1

    async def data(self, s: str) -> None:
        await self._write(("data: %s\n\n" % s).encode("utf-8"))
        self.req.events_out += 1

    async def raw_data(self, s: str) -> None:
        await self.data(s)

    async def event(self, ev: dict) -> None:
        t = ev.get("type")
        head = ("event: %s\n" % t) if isinstance(t, str) and "\n" not in t else ""
        await self._write(("%sdata: %s\n\n" % (head, _dumps(ev))).encode("utf-8"))
        self.req.events_out += 1

    async def close(self) -> web.StreamResponse:
        try:
            await self.resp.write_eof()
        except (ConnectionResetError, ConnectionError, RuntimeError) as e:
            raise ClientGone() from e
        return self.resp


def relay_error_event(seq: int, message: str, upstream_status: Optional[int] = None,
                      upstream_body: Optional[bytes] = None) -> dict:
    """An `error` event the openai SDK raises as openai.APIError (it carries an `error` object)."""
    err: Dict[str, Any] = {"type": "relay_upstream_error", "code": "relay_upstream_error", "message": message,
                           "param": None}
    if upstream_status is not None:
        err["upstream_status"] = upstream_status
    if upstream_body is not None:
        try:
            ub = json.loads(upstream_body)
            if isinstance(ub, dict) and isinstance(ub.get("error"), dict):
                inner = ub["error"]
                if isinstance(inner.get("message"), str) and inner["message"]:
                    err["message"] = inner["message"]
                err["upstream_error"] = inner
        except (ValueError, UnicodeDecodeError):
            pass
    return {"type": "error", "code": err["code"], "message": err["message"], "param": None,
            "sequence_number": seq, "error": err}


_EOF = object()


async def _pump_sse(up: aiohttp.ClientResponse, queue: asyncio.Queue) -> None:
    """Parse the upstream SSE byte stream into (event_name, data) tuples on the queue."""
    buf = b""
    try:
        async for chunk in up.content.iter_any():
            buf += chunk
            while True:
                i = _find_event_end(buf)
                if i is None:
                    break
                block, buf = buf[:i[0]], buf[i[1]:]
                ev = _parse_block(block)
                if ev is not None:
                    await queue.put(ev)
        if buf.strip():
            ev = _parse_block(buf)
            if ev is not None:
                await queue.put(ev)
        await queue.put(_EOF)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        await queue.put(e)


def _find_event_end(buf: bytes) -> Optional[Tuple[int, int]]:
    """(end of the first complete SSE block, start of the rest) or None."""
    best = -1
    sep_len = 0
    for sep in (b"\r\n\r\n", b"\n\n", b"\r\r"):
        j = buf.find(sep)
        if j >= 0 and (best < 0 or j < best):
            best, sep_len = j, len(sep)
    return None if best < 0 else (best, best + sep_len)


def _parse_block(block: bytes) -> Optional[Tuple[Optional[str], str]]:
    event: Optional[str] = None
    data: List[str] = []
    for raw in block.splitlines():
        line = raw.decode("utf-8")
        if not line or line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
    if not data:
        return None
    return event, "\n".join(data)


# ------------------------------------------------------------------------------------------
# Responses-API stream transformer
# ------------------------------------------------------------------------------------------
class ResponsesStream:
    """Withholds every text-bearing *.delta event; at the matching *.done emits ONE delta with the
    full un-masked text, then the un-masked done event. Other events are un-masked and forwarded in
    order. sequence_number is renumbered so it stays contiguous."""

    def __init__(self, relay: Relay, req: Req) -> None:
        self.r = relay
        self.req = req
        self.seq: Optional[int] = None
        self.pending: "OrderedDict[tuple, dict]" = OrderedDict()
        self.done_texts: Dict[tuple, str] = {}
        self.terminal_seen = False
        self.stream_counts: Counter = Counter()  # un-masked counts seen while streaming
        self.terminal_counts: Counter = Counter()  # counts from the final response object

    def next_seq(self) -> int:
        return 0 if self.seq is None else self.seq

    def _emit(self, ev: dict) -> dict:
        if "sequence_number" in ev:
            if self.seq is None:
                s = ev.get("sequence_number")
                self.seq = s if isinstance(s, int) and not isinstance(s, bool) else 0
            ev["sequence_number"] = self.seq
            self.seq += 1
        return ev

    @staticmethod
    def _key(kind: str, ev: dict) -> tuple:
        return (kind, ev.get("item_id"), ev.get("output_index"), ev.get("content_index"), ev.get("summary_index"))

    def _unmask_event(self, ev: dict, counts: Optional[Counter] = None) -> dict:
        return self.r.unmask_obj(ev, self.stream_counts if counts is None else counts, self.req)

    def _synth(self, kind: str, p: dict, masked_full: str) -> List[dict]:
        fname = "unmask_args" if kind in ARGS_KINDS else "unmask_text"
        u = self.r.u_call(fname, masked_full, self.stream_counts, self.req)
        seed_fn = SEED_KINDS.get(kind)
        if seed_fn is not None:
            self.r.cache.seed(seed_fn, u, masked_full, self.req.st)
        ev = dict(p["tmpl"])
        ev["delta"] = u
        ev.pop("obfuscation", None)
        if isinstance(ev.get("logprobs"), list):
            ev["logprobs"] = self.r._walk(p["logprobs"], Counter(), self.req)
        out = [self._emit(ev)]
        for a in p["ann"]:
            if isinstance(a.get("annotation"), dict):
                self.r._remap_one_annotation(a["annotation"], masked_full)
            out.append(self._emit(self._unmask_event(a, Counter())))
        return out

    def _flush(self, pred: Callable[[tuple], bool]) -> List[dict]:
        out: List[dict] = []
        for k in [k for k in self.pending if pred(k)]:
            p = self.pending.pop(k)
            out.extend(self._synth(k[0], p, "".join(p["deltas"])))
        return out

    def flush_all(self) -> List[dict]:
        return self._flush(lambda k: True)

    def finish_counts(self) -> None:
        self.req.unmasked.update(self.terminal_counts if self.terminal_seen else self.stream_counts)

    def feed(self, item: Tuple[Optional[str], str]) -> List[Any]:
        name, data = item
        if data.strip() == "[DONE]":
            out: List[Any] = list(self.flush_all())
            out.append("[DONE]")
            return out
        try:
            ev = json.loads(data)
        except ValueError:
            return [self.r.u_call("unmask_text", data, self.stream_counts, self.req)]
        if not isinstance(ev, dict):
            return [_dumps(self.r._walk(ev, self.stream_counts, self.req))]
        t = ev.get("type")
        if not isinstance(t, str) and isinstance(name, str):
            t = name
        out = []
        if isinstance(t, str) and t.endswith(".delta") and isinstance(ev.get("delta"), str):
            kind = t[: -len(".delta")]
            k = self._key(kind, ev)
            p = self.pending.get(k)
            if p is None:
                p = self.pending[k] = {"tmpl": ev, "deltas": [], "logprobs": [], "ann": []}
            p["deltas"].append(ev["delta"])
            if isinstance(ev.get("logprobs"), list):
                p["logprobs"].extend(ev["logprobs"])
            self.req.deltas_withheld += 1
            return out
        if t == "response.output_text.annotation.added":
            k = self._key("response.output_text", ev)
            p = self.pending.get(k)
            if p is not None:
                p["ann"].append(ev)
                return out
            if isinstance(ev.get("annotation"), dict) and k in self.done_texts:
                self.r._remap_one_annotation(ev["annotation"], self.done_texts[k])
            out.append(self._emit(self._unmask_event(ev, Counter())))
            return out
        if isinstance(t, str) and t.endswith(".done"):
            kind = t[: -len(".done")]
            k = self._key(kind, ev)
            p = self.pending.pop(k, None)
            field = TEXT_DONE_FIELD.get(kind)
            masked_full = ev.get(field) if field and isinstance(ev.get(field), str) else None
            if p is not None:
                out.extend(self._synth(kind, p, masked_full if masked_full is not None else "".join(p["deltas"])))
            if kind == "response.output_text" and masked_full is not None:
                self.done_texts[k] = masked_full
            out.append(self._emit(self._unmask_event(ev, Counter())))
            return out
        if t == "response.output_item.done":
            oi = ev.get("output_index")
            item_id = (ev.get("item") or {}).get("id") if isinstance(ev.get("item"), dict) else None
            out.extend(self._flush(lambda key: key[2] == oi or (item_id is not None and key[1] == item_id)))
            out.append(self._emit(self._unmask_event(ev, Counter())))
            return out
        if t in TERMINAL_EVENTS or t == "error":
            out.extend(self.flush_all())
            if t in TERMINAL_EVENTS:
                self.terminal_seen = True
                out.append(self._emit(self._unmask_event(ev, self.terminal_counts)))
            else:
                out.append(self._emit(self._unmask_event(ev)))
            return out
        out.append(self._emit(self._unmask_event(ev, Counter())))
        return out


# ------------------------------------------------------------------------------------------
# full (un-masked) Response object -> stream events (fallback for gateways that ignore stream=true)
# ------------------------------------------------------------------------------------------
def synth_response_events(r: dict) -> List[dict]:
    seq = [0]

    def ev(d: dict) -> dict:
        d["sequence_number"] = seq[0]
        seq[0] += 1
        return d

    out: List[dict] = []
    start = {**r, "status": "in_progress", "output": [], "usage": None}
    out.append(ev({"type": "response.created", "response": start}))
    out.append(ev({"type": "response.in_progress", "response": dict(start)}))
    for oi, item in enumerate(r.get("output") or []):
        if not isinstance(item, dict):
            continue
        t, iid = item.get("type"), item.get("id")
        if t == "message":
            out.append(ev({"type": "response.output_item.added", "output_index": oi,
                           "item": {**item, "status": "in_progress", "content": []}}))
            for ci, part in enumerate(item.get("content") or []):
                if not isinstance(part, dict):
                    continue
                loc = {"item_id": iid, "output_index": oi, "content_index": ci}
                if part.get("type") == "output_text":
                    text = part.get("text") or ""
                    out.append(ev({"type": "response.content_part.added", **loc,
                                   "part": {**part, "text": "", "annotations": []}}))
                    out.append(ev({"type": "response.output_text.delta", **loc, "delta": text, "logprobs": []}))
                    for ai, ann in enumerate(part.get("annotations") or []):
                        out.append(ev({"type": "response.output_text.annotation.added", **loc,
                                       "annotation_index": ai, "annotation": ann}))
                    out.append(ev({"type": "response.output_text.done", **loc, "text": text, "logprobs": []}))
                elif part.get("type") == "refusal":
                    ref = part.get("refusal") or ""
                    out.append(ev({"type": "response.content_part.added", **loc, "part": {**part, "refusal": ""}}))
                    out.append(ev({"type": "response.refusal.delta", **loc, "delta": ref}))
                    out.append(ev({"type": "response.refusal.done", **loc, "refusal": ref}))
                else:
                    out.append(ev({"type": "response.content_part.added", **loc, "part": part}))
                out.append(ev({"type": "response.content_part.done", **loc, "part": part}))
        elif t == "reasoning":
            out.append(ev({"type": "response.output_item.added", "output_index": oi, "item": {**item, "summary": []}}))
            for si, s in enumerate(item.get("summary") or []):
                if not isinstance(s, dict):
                    continue
                loc = {"item_id": iid, "output_index": oi, "summary_index": si}
                text = s.get("text") or ""
                out.append(ev({"type": "response.reasoning_summary_part.added", **loc,
                               "part": {"type": "summary_text", "text": ""}}))
                out.append(ev({"type": "response.reasoning_summary_text.delta", **loc, "delta": text}))
                out.append(ev({"type": "response.reasoning_summary_text.done", **loc, "text": text}))
                out.append(ev({"type": "response.reasoning_summary_part.done", **loc,
                               "part": {"type": "summary_text", "text": text}}))
        elif t == "function_call":
            args = item.get("arguments") or ""
            out.append(ev({"type": "response.output_item.added", "output_index": oi,
                           "item": {**item, "arguments": "", "status": "in_progress"}}))
            out.append(ev({"type": "response.function_call_arguments.delta", "item_id": iid, "output_index": oi,
                           "delta": args}))
            out.append(ev({"type": "response.function_call_arguments.done", "item_id": iid, "output_index": oi,
                           "name": item.get("name"), "arguments": args}))
        else:
            out.append(ev({"type": "response.output_item.added", "output_index": oi, "item": item}))
        out.append(ev({"type": "response.output_item.done", "output_index": oi, "item": item}))
    status = r.get("status")
    final = {"completed": "response.completed", "incomplete": "response.incomplete",
             "failed": "response.failed"}.get(status, "response.completed")
    out.append(ev({"type": final, "response": r}))
    return out


# ------------------------------------------------------------------------------------------
# chat completion -> chunks
# ------------------------------------------------------------------------------------------
def synth_chat_chunks(c: dict, include_usage: bool) -> List[dict]:
    """Build chat.completion.chunk objects from a full (un-masked) chat.completion."""
    base: Dict[str, Any] = {"id": c.get("id"), "object": "chat.completion.chunk", "created": c.get("created"),
                            "model": c.get("model")}
    for k in ("service_tier", "system_fingerprint"):
        if k in c:
            base[k] = c[k]
    tail: Dict[str, Any] = {"usage": None} if include_usage else {}
    chunks: List[dict] = []
    for ch in c.get("choices") or []:
        if not isinstance(ch, dict):
            continue
        idx = ch.get("index", 0)
        msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}

        def mk(delta: dict, finish: Any = None, logprobs: Any = None) -> dict:
            return {**base, "choices": [{"index": idx, "delta": delta, "logprobs": logprobs,
                                         "finish_reason": finish}], **tail}

        content = msg.get("content")
        first: Dict[str, Any] = {"role": msg.get("role") or "assistant",
                                 "content": "" if isinstance(content, str) else None}
        chunks.append(mk(first))
        for key in ("reasoning_content", "reasoning"):
            if isinstance(msg.get(key), str) and msg[key]:
                chunks.append(mk({key: msg[key]}))
        if isinstance(content, str) and content:
            chunks.append(mk({"content": content}, logprobs=ch.get("logprobs")))
        elif isinstance(content, list) and content:
            chunks.append(mk({"content": content}, logprobs=ch.get("logprobs")))
        if isinstance(msg.get("refusal"), str) and msg["refusal"]:
            chunks.append(mk({"refusal": msg["refusal"]}))
        for j, tc in enumerate(msg.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            chunks.append(mk({"tool_calls": [{"index": j, "id": tc.get("id"), "type": tc.get("type", "function"),
                                              "function": {"name": fn.get("name"),
                                                           "arguments": fn.get("arguments", "")}}]}))
        fc = msg.get("function_call")
        if isinstance(fc, dict):
            chunks.append(mk({"function_call": {"name": fc.get("name"), "arguments": fc.get("arguments", "")}}))
        chunks.append(mk({}, finish=ch.get("finish_reason")))
    if include_usage and c.get("usage") is not None:
        chunks.append({**base, "choices": [], "usage": c["usage"]})
    return chunks


# ------------------------------------------------------------------------------------------
# start-up
# ------------------------------------------------------------------------------------------
def load_masker(spec: str) -> Any:
    if not spec:
        raise ValueError("set RELAY_MASKER: masker.masker_v6:Masker for the real masker (see README.md), "
                         "fake_masker:FakeMasker only for tests (it knows made-up people only)")
    mod_name, _, cls_name = spec.partition(":")
    if not mod_name or not cls_name:
        raise ValueError("RELAY_MASKER must look like module:Class")
    if os.getcwd() not in sys.path:
        sys.path.append(os.getcwd())
    cls = getattr(importlib.import_module(mod_name), cls_name)
    return cls()


def main() -> None:
    cfg = Config()
    if not cfg.debug:
        logging.getLogger("aiohttp").setLevel(logging.CRITICAL)  # its tracebacks can quote request bytes
    relay = Relay(cfg)
    ups = ", ".join("%s=%s" % (k, v) for k, v in sorted(cfg.upstreams.items())) or "none"
    print("relay: listening on %s:%d masker=%s upstreams: %s log=%s" % (
        cfg.host, cfg.port, cfg.masker_spec, ups, cfg.log_path), file=sys.stderr, flush=True)
    web.run_app(relay.make_app(), host=cfg.host, port=cfg.port, access_log=None, print=None,
                shutdown_timeout=5.0)


if __name__ == "__main__":
    main()
