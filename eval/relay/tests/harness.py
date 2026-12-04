"""Test harness: starts the mock upstream and the relay as subprocesses on free ports >= 18800.

Synthetic data only, no real upstreams, dummy API key. Used by the test modules via `get()`.
"""
from __future__ import annotations

import atexit
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional

RELAY_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# logs and stderr of the test relays; RELAY_TEST_OUT moves them, e.g. when the code is mounted read-only
OUT_DIR = os.environ.get("RELAY_TEST_OUT") or os.path.join(RELAY_DIR, "tests", "_out")
if RELAY_DIR not in sys.path:
    sys.path.insert(0, RELAY_DIR)

DUMMY_KEY = "dummy-not-a-real-key"


def free_port() -> int:
    for _ in range(200):
        p = random.randint(18800, 19799)
        if p == 8795:
            continue
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("127.0.0.1", p))
            return p
        except OSError:
            continue
        finally:
            s.close()
    raise RuntimeError("no free port")


def http_json(url: str, method: str = "GET", data: Optional[bytes] = None, timeout: float = 10) -> Any:
    req = urllib.request.Request(url, method=method, data=data)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Harness:
    def __init__(self) -> None:
        os.makedirs(OUT_DIR, exist_ok=True)
        self.mock_port = free_port()
        self.relay_port = free_port()
        while self.relay_port == self.mock_port:
            self.relay_port = free_port()
        self.log_path = os.path.join(OUT_DIR, "relay_test.jsonl")
        if os.path.exists(self.log_path):
            os.remove(self.log_path)
        self.mock_url = "http://127.0.0.1:%d" % self.mock_port
        self.relay_url = "http://127.0.0.1:%d" % self.relay_port
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI", "RELAY_"))}
        self.mock = subprocess.Popen([sys.executable, os.path.join(RELAY_DIR, "mock_upstream.py"),
                                      "--port", str(self.mock_port)], cwd=RELAY_DIR, env=env,
                                     stdout=open(os.path.join(OUT_DIR, "mock.stderr"), "w"),
                                     stderr=subprocess.STDOUT)
        renv = dict(env)
        renv.update({
            "RELAY_HOST": "127.0.0.1", "RELAY_PORT": str(self.relay_port),
            "RELAY_MASKER": "fake_masker:FakeMasker",
            "RELAY_UPSTREAM_OPENAI": self.mock_url + "/masked/v1",
            "RELAY_UPSTREAM_AIGW": self.mock_url + "/masked/v1",
            "RELAY_LOG": self.log_path, "RELAY_KEEPALIVE_S": "10",
        })
        self.relay = subprocess.Popen([sys.executable, os.path.join(RELAY_DIR, "relay.py")], cwd=RELAY_DIR,
                                      env=renv, stdout=open(os.path.join(OUT_DIR, "relay.stderr"), "w"),
                                      stderr=subprocess.STDOUT)
        atexit.register(self.stop)
        self._wait(self.mock_url + "/_mock/state")
        self._wait(self.relay_url + "/healthz")

    def _wait(self, url: str) -> None:
        t0 = time.time()
        while time.time() - t0 < 30:
            try:
                http_json(url, timeout=2)
                return
            except Exception:  # noqa: BLE001
                time.sleep(0.2)
        raise RuntimeError("service did not start: " + url)

    def stop(self) -> None:
        for p in (getattr(self, "relay", None), getattr(self, "mock", None)):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()

    # ---- URLs ------------------------------------------------------------------------
    def direct(self) -> str:
        return self.mock_url + "/direct/v1"

    def relay_openai(self) -> str:
        return self.relay_url + "/openai/v1"

    def relay_aigw(self) -> str:
        return self.relay_url + "/aigw/v1"

    def mock_state(self) -> Dict[str, Any]:
        return http_json(self.mock_url + "/_mock/state")

    def relay_stats(self) -> Dict[str, Any]:
        return http_json(self.relay_url + "/stats")

    def log_records(self) -> List[dict]:
        with open(self.log_path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]


_H: Optional[Harness] = None


def run_async(coro: Any) -> Any:
    """asyncio.run() with fresh LangChain async clients: langchain-openai caches one httpx.AsyncClient per
    (base_url, timeout) for the whole process, and its pooled connections must not outlive their event loop
    (Archi has one loop; these tests start several)."""
    import asyncio
    from langchain_openai.chat_models import _client_utils
    _client_utils._cached_async_httpx_client.cache_clear()
    return asyncio.run(coro)
_EXTRA: List[subprocess.Popen] = []


def extra_relay(overrides: Dict[str, str]) -> "tuple[subprocess.Popen, str]":
    """Start another relay subprocess with env overrides (e.g. an unreachable upstream).
    Its log is OUT_DIR/relay_extra.jsonl, emptied at every start."""
    port = free_port()
    log = os.path.join(OUT_DIR, "relay_extra.jsonl")
    if os.path.exists(log):
        os.remove(log)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI", "RELAY_"))}
    env.update({"RELAY_HOST": "127.0.0.1", "RELAY_PORT": str(port), "RELAY_MASKER": "fake_masker:FakeMasker",
                "RELAY_LOG": log, "RELAY_CONNECT_TIMEOUT_S": "3"})
    env.update(overrides)
    p = subprocess.Popen([sys.executable, os.path.join(RELAY_DIR, "relay.py")], cwd=RELAY_DIR, env=env,
                         stdout=open(os.path.join(OUT_DIR, "relay_extra.stderr"), "w"), stderr=subprocess.STDOUT)
    _EXTRA.append(p)
    url = "http://127.0.0.1:%d" % port
    t0 = time.time()
    while time.time() - t0 < 30:
        try:
            http_json(url + "/healthz", timeout=2)
            return p, url
        except Exception:  # noqa: BLE001
            time.sleep(0.2)
    raise RuntimeError("extra relay did not start")


def stop_extra() -> None:
    while _EXTRA:
        p = _EXTRA.pop()
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


atexit.register(stop_extra)


def get() -> Harness:
    global _H
    if _H is None:
        _H = Harness()
    return _H


# ---- LangChain clients --------------------------------------------------------------------
TOOLS = [
    {"type": "function", "function": {"name": "lookup_user", "description": "Look up an account record.",
                                      "parameters": {"type": "object", "properties": {
                                          "user": {"type": "string"}, "email": {"type": "string"}},
                                          "required": ["user"]}}},
    {"type": "function", "function": {"name": "get_dn", "description": "Find accounts by certificate DN.",
                                      "parameters": {"type": "object", "properties": {
                                          "dn": {"type": "string"}, "names": {"type": "array", "items": {"type": "string"}},
                                          "limit": {"type": "integer"}, "note": {"type": "string"}},
                                          "required": ["dn"]}}},
    {"type": "function", "function": {"name": "find_owner", "description": "Owner of a dataset.",
                                      "parameters": {"type": "object", "properties": {
                                          "dataset": {"type": "string"}}, "required": ["dataset"]}}},
    {"type": "function", "function": {"name": "get_owner", "description": "Owner of a dataset (catalog).",
                                      "parameters": {"type": "object", "properties": {
                                          "dataset": {"type": "string"}}, "required": ["dataset"]}}},
    {"type": "function", "function": {"name": "get_quota", "description": "Storage quota of an account.",
                                      "parameters": {"type": "object", "properties": {
                                          "user": {"type": "string"}}, "required": ["user"]}}},
]


def responses_llm(base_url: str, streaming: bool, timeout: Optional[float] = None, tools: bool = True, **kw: Any):
    from langchain_openai import ChatOpenAI
    kw.setdefault("max_retries", 0)
    llm = ChatOpenAI(model="gpt-6-luna", use_responses_api=True, streaming=streaming, base_url=base_url,
                     api_key=DUMMY_KEY, timeout=timeout,
                     reasoning={"effort": "low", "summary": "auto"}, include=["reasoning.encrypted_content"],
                     store=False, **kw)
    return llm.bind_tools(TOOLS) if tools else llm


def chat_llm(base_url: str, streaming: bool, timeout: Optional[float] = None, tools: bool = True, **kw: Any):
    from langchain_openai import ChatOpenAI
    kw.setdefault("stream_usage", True)
    kw.setdefault("max_retries", 0)
    llm = ChatOpenAI(model="kimi-k2-mock", streaming=streaming, base_url=base_url, api_key=DUMMY_KEY,
                     timeout=timeout, **kw)
    return llm.bind_tools(TOOLS) if tools else llm


# ---- AIMessage normalization ----------------------------------------------------------------
def _jsonable(o: Any) -> Any:
    if hasattr(o, "model_dump"):
        return _jsonable(o.model_dump())
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def msg_dict(m: Any) -> Dict[str, Any]:
    """Everything a caller can see on an AIMessage (run-specific LangChain ids normalized)."""
    mid = m.id
    if isinstance(mid, str) and (mid.startswith("lc_run-") or mid.startswith("run-")):
        mid = "<langchain-run-id>"
    return _jsonable({
        "content": m.content, "additional_kwargs": m.additional_kwargs, "response_metadata": m.response_metadata,
        "tool_calls": m.tool_calls, "invalid_tool_calls": m.invalid_tool_calls,
        "usage_metadata": m.usage_metadata, "id": mid, "name": m.name, "type": m.type,
    })


def semantic(m: Any) -> Dict[str, Any]:
    """Content-level view for comparing the streaming and the non-streaming path."""
    texts, refusals, reasoning, annotations = [], [], [], []
    content = m.content
    if isinstance(content, str):
        texts.append(content)
    else:
        for b in content:
            if not isinstance(b, dict):
                continue
            t = b.get("type")
            if t == "text":
                texts.append(b.get("text", ""))
                for a in b.get("annotations") or []:
                    annotations.append({k: a.get(k) for k in ("type", "start_index", "end_index", "url", "title")})
            elif t == "refusal":
                refusals.append(b.get("refusal"))
            elif t == "reasoning":
                reasoning.append((b.get("id"), [s.get("text") for s in b.get("summary") or []],
                                  b.get("encrypted_content")))
    return _jsonable({
        "text": "".join(texts), "refusals": refusals, "reasoning": reasoning, "annotations": annotations,
        "tool_calls": [(tc["name"], tc["args"], tc["id"]) for tc in m.tool_calls],
        "usage": m.usage_metadata, "parsed": m.additional_kwargs.get("parsed"),
        "id": m.id if isinstance(m.id, str) and m.id.startswith("resp_") else None,
    })


def diff(a: Any, b: Any, path: str = "$") -> List[str]:
    """Human-readable differences between two JSON-like values (for failure messages)."""
    out: List[str] = []
    if type(a) != type(b):  # noqa: E721
        return ["%s: type %s != %s" % (path, type(a).__name__, type(b).__name__)]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append("%s.%s: only in %s" % (path, k, "first" if k in a else "second"))
            else:
                out.extend(diff(a[k], b[k], "%s.%s" % (path, k)))
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append("%s: len %d != %d" % (path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(diff(x, y, "%s[%d]" % (path, i)))
    elif a != b:
        out.append("%s: %r != %r" % (path, a if not isinstance(a, str) else a[:120],
                                     b if not isinstance(b, str) else b[:120]))
    return out


def assert_same(a: Any, b: Any, what: str) -> None:
    d = diff(a, b)
    if d:
        raise AssertionError("%s differ:\n  " % what + "\n  ".join(d[:12]))
