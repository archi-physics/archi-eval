#!/usr/bin/env python3
"""Mock OpenAI-compatible upstream for the relay tests. Synthetic data only.

Routes (mode = "direct" or "masked"):
  POST /{mode}/v1/responses          Responses API, streaming (real openai 2.20.0 event sequence) or not
  POST /{mode}/v1/chat/completions   Chat Completions, streaming (chunks) or not
  GET  /{mode}/v1/models
  GET  /_mock/state                  what was received, leaks found, round-trip violations
  POST /_mock/reset

"direct": scripted outputs use the real (synthetic) values: what a client sees without the relay.
"masked": scripted outputs use the placeholders (what a model that only saw placeholders would
write). Every request body is scanned for real values (leaks) and every resent model output from an
earlier turn is compared byte-for-byte with what the mock produced (round-trip violations).

The scenario is chosen by a tag "[scenario:NAME]" or "[scenario:NAME:SECONDS]" anywhere in the request;
the turn is the number of tool results in the request. Text deltas are cut into chunks of 3..11
characters, so every placeholder (13+ characters) is split across deltas.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from aiohttp import web

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import fake_masker  # noqa: E402

CREATED = 1760000000
_TPL = re.compile(r"\{(P\d|S\d)\.(name|username|email|dn)\}")
_SCEN = re.compile(r"\[scenario:([a-z_0-9]+)((?::[A-Za-z0-9.]+)*)\]")
_NONCE = re.compile(r"\[nonce:([A-Za-z0-9_-]+)\]")
CHUNK_SIZES = [5, 9, 3, 11, 7, 4, 10]


def render(s: str, mode: str) -> str:
    def rep(m: "re.Match[str]") -> str:
        p = fake_masker.BY_KEY[m.group(1)]
        field = m.group(2)
        return p["ph_" + field] if mode == "masked" else p[field]
    return _TPL.sub(rep, s)


def render_obj(o: Any, mode: str) -> Any:
    if isinstance(o, str):
        return render(o, mode)
    if isinstance(o, list):
        return [render_obj(v, mode) for v in o]
    if isinstance(o, dict):
        return {k: render_obj(v, mode) for k, v in o.items()}
    return o


def split_deltas(s: str) -> List[str]:
    out, i, j = [], 0, 0
    while i < len(s):
        n = CHUNK_SIZES[j % len(CHUNK_SIZES)]
        out.append(s[i:i + n])
        i += n
        j += 1
    return out or [""]


def enc_blob(seed: str) -> str:
    h = hashlib.sha256(seed.encode()).hexdigest()
    return "gAAAAAB" + (h * 4)  # opaque, deterministic, hex only


def obf(i: int) -> str:
    return hashlib.md5(str(i).encode()).hexdigest()[:6]


# ------------------------------------------------------------------------------------------
# scenarios: list of output item specs (templates) per (scenario, turn)
# ------------------------------------------------------------------------------------------
DS_A = "/FakeData/Run2099A/RAW"
DS_B = "/FakeData/Run2099B/RAW"


def scenario_items(name: str, turn: int) -> Tuple[List[dict], Dict[str, int]]:
    R = lambda i, s: {"kind": "reasoning", "id": "rs_%s_%d_%d" % (name, turn, i), "summary": s,
                      "enc": enc_blob("%s/%d/%d" % (name, turn, i))}
    M = lambda i, t, **kw: {"kind": "message", "id": "msg_%s_%d_%d" % (name, turn, i), "text": t, **kw}
    F = lambda i, fn, args: {"kind": "function_call", "id": "fc_%s_%d_%d" % (name, turn, i),
                             "call_id": "call_%s_%d_%d" % (name, turn, i), "name": fn, "args": args}
    usage = {"input": 1000 + 17 * turn, "output": 120 + turn, "reasoning": 64, "cached": 256 * turn}
    if name in ("plain", "conc", "slow", "slowstart", "nostream_json", "flaky"):
        items = [M(0, "Hello, this is a plain answer with no personal data at all.")]
        if name in ("conc", "slow", "slowstart", "nostream_json", "flaky"):
            items = [R(0, ["Looking up {P1.name} and {P2.email}."]),
                     M(1, "Owner: {P1.name} <{P1.email}>, backup {P2.username}; DN {P3.dn}.")]
    elif name in ("split", "gzip"):
        items = [R(0, ["**Checking ownership**\n\nThe record names {P1.name} ({P1.email}); cross-check {P3.name}.",
                       "**Second thought**\n\nAccount {S1.username} belongs to no person."]),
                 M(1, "The dataset belongs to {P1.name} (user {P1.username}, {P1.email}). "
                      "{P3.name} is the contact; certificate DN {P2.dn}. Service account: {S1.username}.")]
    elif name == "tool_one":
        items = [R(0, ["Need the account record of {P1.name}."]),
                 F(1, "lookup_user", {"user": "{P1.username}", "email": "{P1.email}"})]
    elif name == "tool_parallel":
        items = [R(0, ["Two lookups in parallel: {P2.name} and the DN of {P3.name}."]),
                 F(1, "lookup_user", {"user": "{P2.username}"}),
                 F(2, "get_dn", {"dn": "{P3.dn}", "names": ["{P3.name}", "{P1.name}"], "limit": 5,
                                 "note": "quote \" and backslash \\ stay escaped"})]
    elif name == "agent":
        if turn == 0:
            items = [R(0, ["I will look up {P1.username} and the owner of the dataset."]),
                     F(1, "lookup_user", {"user": "{P1.username}"}),
                     F(2, "find_owner", {"dataset": DS_A})]
        else:
            items = [R(0, ["Both tools answered; {P1.name} owns it, {P2.name} is backup."]),
                     M(1, "Dataset %s is owned by {P1.name} ({P1.email}); the backup contact is "
                          "{P2.name}, DN {P2.dn}." % DS_A)]
    elif name == "judge":
        verdict = {"verdict": "correct", "score": 4,
                   "rationale": "The answer names {P1.name} <{P1.email}> as owner, matching the gold; "
                                "{P3.name} is correctly listed as contact."}
        items = [R(0, ["Compare the answer with the gold for {P1.name}."]),
                 M(1, verdict, json_text=True)]
    elif name == "refusal":
        items = [{"kind": "refusal", "id": "msg_%s_%d_0" % (name, turn),
                  "refusal": "I can't share the private contact details of {P2.name}."}]
    elif name == "reasoning_text":
        items = [{"kind": "reasoning_text", "id": "rs_%s_%d_0" % (name, turn),
                  "text": "Thinking about {P5.name} and the service account {S1.username}."},
                 M(1, "Done for {P5.username}.")]
    elif name == "annotated":
        items = [M(0, "See the profile of {P1.name} for the details.",
                   annotations=[{"type": "url_citation", "span": "{P1.name}",
                                 "url": "https://people.example.org/{P1.username}", "title": "{P1.name}"}])]
    elif name == "shortuser":  # 3-letter username P4 ("pax")
        if turn <= 1:
            items = [M(0, "The owner of %s is {P4.username} ({P4.name}). I will check the quota of "
                          "{P4.username}." % DS_B),
                     F(1, "get_quota", {"user": "{P4.username}"})]
        else:
            items = [M(0, "Quota for {P4.username} is fine: 3.1 of 12.5 TB used.")]
    elif name == "fastlong":  # long answer, deltas arrive continuously
        items = [M(0, " ".join("Line %d: {P1.name} asked {P2.username} about {P3.email}." % i for i in range(150)))]
    elif name == "explode":  # the exploding test masker raises on this text
        items = [M(0, "This text will explode in the relay for {P1.name}.")]
    elif name in ("midstream_error", "midstream_drop"):
        items = [M(0, "Partial answer about {P2.name} that never finishes because the upstream breaks here.")]
    else:
        items = [M(0, "Unknown scenario.")]
    return items, usage


# ------------------------------------------------------------------------------------------
# rendering of items for one mode
# ------------------------------------------------------------------------------------------
def render_items(items: List[dict], mode: str) -> List[dict]:
    out = []
    for it in items:
        r = dict(it)
        if it["kind"] == "reasoning":
            r["summary"] = [render(s, mode) for s in it["summary"]]
        elif it["kind"] == "message":
            if it.get("json_text"):
                r["text"] = json.dumps(render_obj(it["text"], mode), ensure_ascii=False, separators=(",", ":"))
            else:
                r["text"] = render(it["text"], mode)
            anns = []
            for a in it.get("annotations", []):
                span = render(a["span"], mode)
                start = r["text"].index(span)
                anns.append({"type": a["type"], "start_index": start, "end_index": start + len(span),
                             "url": render(a["url"], mode), "title": render(a["title"], mode)})
            r["annotations"] = anns
        elif it["kind"] == "refusal":
            r["refusal"] = render(it["refusal"], mode)
        elif it["kind"] == "reasoning_text":
            r["text"] = render(it["text"], mode)
        elif it["kind"] == "function_call":
            r["arguments"] = json.dumps(render_obj(it["args"], mode), ensure_ascii=False, separators=(",", ":"))
        out.append(r)
    return out


def full_item(it: dict) -> dict:
    k = it["kind"]
    if k == "reasoning":
        return {"id": it["id"], "type": "reasoning", "encrypted_content": it["enc"],
                "summary": [{"type": "summary_text", "text": s} for s in it["summary"]]}
    if k == "reasoning_text":
        return {"id": it["id"], "type": "reasoning", "summary": [],
                "content": [{"type": "reasoning_text", "text": it["text"]}]}
    if k == "message":
        return {"id": it["id"], "type": "message", "status": "completed", "role": "assistant",
                "content": [{"type": "output_text", "annotations": it.get("annotations", []), "logprobs": [],
                             "text": it["text"]}]}
    if k == "refusal":
        return {"id": it["id"], "type": "message", "status": "completed", "role": "assistant",
                "content": [{"type": "refusal", "refusal": it["refusal"]}]}
    if k == "function_call":
        return {"id": it["id"], "type": "function_call", "status": "completed", "arguments": it["arguments"],
                "call_id": it["call_id"], "name": it["name"]}
    raise ValueError(k)


def response_obj(body: dict, rid: str, output: list, usage: Optional[dict], status: str) -> dict:
    u = None
    if usage is not None:
        u = {"input_tokens": usage["input"], "input_tokens_details": {"cached_tokens": usage["cached"]},
             "output_tokens": usage["output"], "output_tokens_details": {"reasoning_tokens": usage["reasoning"]},
             "total_tokens": usage["input"] + usage["output"]}
    return {
        "id": rid, "object": "response", "created_at": CREATED, "status": status, "background": False,
        "error": None, "incomplete_details": None, "instructions": body.get("instructions"),
        "max_output_tokens": body.get("max_output_tokens"), "max_tool_calls": None, "model": body.get("model"),
        "output": output, "parallel_tool_calls": True, "previous_response_id": body.get("previous_response_id"),
        "prompt_cache_key": None, "reasoning": body.get("reasoning") or {"effort": None, "summary": None},
        "safety_identifier": None, "service_tier": "default", "store": body.get("store", True),
        "temperature": 1.0, "text": body.get("text") or {"format": {"type": "text"}, "verbosity": "medium"},
        "tool_choice": body.get("tool_choice", "auto"), "tools": body.get("tools") or [], "top_logprobs": 0,
        "top_p": 1.0, "truncation": "disabled", "usage": u, "user": None, "metadata": {},
    }


def stream_events(body: dict, rid: str, items: List[dict], usage: dict) -> List[dict]:
    """The event sequence the OpenAI Responses API emits (openai 2.20.0 types)."""
    evs: List[dict] = []

    def add(d: dict) -> None:
        d["sequence_number"] = len(evs)
        evs.append(d)

    base = response_obj(body, rid, [], None, "in_progress")
    add({"type": "response.created", "response": base})
    add({"type": "response.in_progress", "response": json.loads(json.dumps(base))})
    n = 0
    for oi, it in enumerate(items):
        k, iid = it["kind"], it["id"]
        if k == "reasoning":
            add({"type": "response.output_item.added", "output_index": oi,
                 "item": {"id": iid, "type": "reasoning", "encrypted_content": it["enc"], "summary": []}})
            for si, s in enumerate(it["summary"]):
                loc = {"item_id": iid, "output_index": oi, "summary_index": si}
                add({"type": "response.reasoning_summary_part.added", **loc, "part": {"type": "summary_text", "text": ""}})
                for d in split_deltas(s):
                    n += 1
                    add({"type": "response.reasoning_summary_text.delta", **loc, "delta": d, "obfuscation": obf(n)})
                add({"type": "response.reasoning_summary_text.done", **loc, "text": s})
                add({"type": "response.reasoning_summary_part.done", **loc, "part": {"type": "summary_text", "text": s}})
        elif k == "reasoning_text":
            add({"type": "response.output_item.added", "output_index": oi,
                 "item": {"id": iid, "type": "reasoning", "summary": [], "content": []}})
            loc = {"item_id": iid, "output_index": oi, "content_index": 0}
            add({"type": "response.content_part.added", **loc, "part": {"type": "reasoning_text", "text": ""}})
            for d in split_deltas(it["text"]):
                add({"type": "response.reasoning_text.delta", **loc, "delta": d})
            add({"type": "response.reasoning_text.done", **loc, "text": it["text"]})
            add({"type": "response.content_part.done", **loc, "part": {"type": "reasoning_text", "text": it["text"]}})
        elif k in ("message", "refusal"):
            add({"type": "response.output_item.added", "output_index": oi,
                 "item": {"id": iid, "type": "message", "status": "in_progress", "content": [], "role": "assistant"}})
            loc = {"item_id": iid, "output_index": oi, "content_index": 0}
            if k == "message":
                add({"type": "response.content_part.added", **loc,
                     "part": {"type": "output_text", "annotations": [], "logprobs": [], "text": ""}})
                text = it["text"]
                anns = it.get("annotations", [])
                pos = 0
                emitted = set()
                for d in split_deltas(text):
                    n += 1
                    add({"type": "response.output_text.delta", **loc, "delta": d, "logprobs": [], "obfuscation": obf(n)})
                    pos += len(d)
                    for ai, a in enumerate(anns):  # annotation right after the text it covers
                        if ai not in emitted and a["end_index"] <= pos:
                            emitted.add(ai)
                            add({"type": "response.output_text.annotation.added", **loc, "annotation_index": ai,
                                 "annotation": a})
                add({"type": "response.output_text.done", **loc, "text": text, "logprobs": []})
                add({"type": "response.content_part.done", **loc,
                     "part": {"type": "output_text", "annotations": anns, "logprobs": [], "text": text}})
            else:
                add({"type": "response.content_part.added", **loc, "part": {"type": "refusal", "refusal": ""}})
                for d in split_deltas(it["refusal"]):
                    add({"type": "response.refusal.delta", **loc, "delta": d})
                add({"type": "response.refusal.done", **loc, "refusal": it["refusal"]})
                add({"type": "response.content_part.done", **loc, "part": {"type": "refusal", "refusal": it["refusal"]}})
        elif k == "function_call":
            add({"type": "response.output_item.added", "output_index": oi,
                 "item": {"id": iid, "type": "function_call", "status": "in_progress", "arguments": "",
                          "call_id": it["call_id"], "name": it["name"]}})
            for d in split_deltas(it["arguments"]):
                n += 1
                add({"type": "response.function_call_arguments.delta", "item_id": iid, "output_index": oi,
                     "delta": d, "obfuscation": obf(n)})
            add({"type": "response.function_call_arguments.done", "item_id": iid, "output_index": oi,
                 "name": it["name"], "arguments": it["arguments"]})
        add({"type": "response.output_item.done", "output_index": oi, "item": full_item(it)})
    add({"type": "response.completed",
         "response": response_obj(body, rid, [full_item(it) for it in items], usage, "completed")})
    return evs


def chat_completion(body: dict, cid: str, items: List[dict], usage: dict) -> dict:
    content = None
    reasoning = []
    tool_calls = []
    refusal = None
    for it in items:
        if it["kind"] == "reasoning":
            reasoning.extend(it["summary"])
        elif it["kind"] == "reasoning_text":
            reasoning.append(it["text"])
        elif it["kind"] == "message":
            content = it["text"]
        elif it["kind"] == "refusal":
            refusal = it["refusal"]
        elif it["kind"] == "function_call":
            tool_calls.append({"id": it["call_id"], "type": "function",
                               "function": {"name": it["name"], "arguments": it["arguments"]}})
    msg: Dict[str, Any] = {"role": "assistant", "content": content, "refusal": refusal}
    if reasoning:
        msg["reasoning_content"] = "\n\n".join(reasoning)
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "id": cid, "object": "chat.completion", "created": CREATED, "model": body.get("model"),
        "system_fingerprint": "fp_mock_kimi", "service_tier": "default",
        "choices": [{"index": 0, "message": msg, "logprobs": None,
                     "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": usage["input"], "completion_tokens": usage["output"],
                  "total_tokens": usage["input"] + usage["output"],
                  "prompt_tokens_details": {"cached_tokens": usage["cached"]},
                  "completion_tokens_details": {"reasoning_tokens": usage["reasoning"]}},
    }


def chat_chunks(c: dict, include_usage: bool) -> List[dict]:
    """How an OpenAI-compatible server streams the same completion (many small deltas)."""
    base = {k: c[k] for k in ("id", "created", "model", "system_fingerprint", "service_tier")}
    base["object"] = "chat.completion.chunk"
    tail = {"usage": None} if include_usage else {}
    ch = c["choices"][0]
    msg = ch["message"]
    out = []

    def mk(delta: dict, finish: Any = None) -> dict:
        return {**base, "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}], **tail}

    out.append(mk({"role": "assistant", "content": "", "refusal": None}))
    if msg.get("reasoning_content"):
        for d in split_deltas(msg["reasoning_content"]):
            out.append(mk({"reasoning_content": d}))
    if msg.get("content"):
        for d in split_deltas(msg["content"]):
            out.append(mk({"content": d}))
    if msg.get("refusal"):
        for d in split_deltas(msg["refusal"]):
            out.append(mk({"refusal": d}))
    for j, tc in enumerate(msg.get("tool_calls") or []):
        out.append(mk({"tool_calls": [{"index": j, "id": tc["id"], "type": "function",
                                       "function": {"name": tc["function"]["name"], "arguments": ""}}]}))
        for d in split_deltas(tc["function"]["arguments"]):
            out.append(mk({"tool_calls": [{"index": j, "function": {"arguments": d}}]}))
    out.append(mk({}, ch["finish_reason"]))
    if include_usage:
        out.append({**base, "choices": [], "usage": c["usage"]})
    return out


# ------------------------------------------------------------------------------------------
# leak scan and round-trip check (masked mode)
# ------------------------------------------------------------------------------------------
def _leak_patterns() -> List[Tuple[str, "re.Pattern[str]"]]:
    pats = []
    for label, v in fake_masker.real_values():
        ci = label.endswith(".name") or label.endswith(".email")
        for variant in {v, json.dumps(v)[1:-1]}:
            pats.append((label, re.compile(r"(?<!\w)%s(?!\w)" % re.escape(variant), re.I if ci else 0)))
    return pats


LEAK_PATTERNS = _leak_patterns()


def find_paths(obj: Any, pat: "re.Pattern[str]", path: str = "$") -> List[str]:
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if pat.search(k):
                out.append(path + ".<key " + k[:20] + ">")
            out.extend(find_paths(v, pat, "%s.%s" % (path, k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(find_paths(v, pat, "%s[%d]" % (path, i)))
    elif isinstance(obj, str) and pat.search(obj):
        out.append(path)
    return out


class State:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.requests: List[dict] = []
        self.leaks: List[dict] = []
        self.violations: List[dict] = []
        self.checked = 0
        self.aborted = 0  # streams whose client (the relay) went away mid-stream
        self.attempts: Dict[str, int] = {}  # "mode|api|nonce" -> requests seen
        # masked-mode outputs produced earlier: kind -> id -> value
        self.produced: Dict[str, Dict[str, Any]] = {"args": {}, "reasoning": {}, "message": {}, "content": {}}

    def scan(self, raw: str, body: Any, scen: str, api: str) -> None:
        for label, pat in LEAK_PATTERNS:
            if pat.search(raw):
                self.leaks.append({"label": label, "scenario": scen, "api": api,
                                   "paths": find_paths(body, pat)[:5] or ["<raw body only>"]})

    def check_responses_input(self, body: dict, scen: str) -> None:
        inp = body.get("input")
        if not isinstance(inp, list):
            return
        for item in inp:
            if not isinstance(item, dict):
                continue
            t = item.get("type")
            if t == "function_call" and item.get("call_id") in self.produced["args"]:
                self._cmp(scen, "function_call.arguments", item["call_id"],
                          self.produced["args"][item["call_id"]], item.get("arguments"))
            elif t == "reasoning" and item.get("id") in self.produced["reasoning"]:
                exp_sum, exp_enc = self.produced["reasoning"][item["id"]]
                got = [p.get("text") for p in item.get("summary") or []]
                self._cmp(scen, "reasoning.summary", item["id"], exp_sum, got)
                self._cmp(scen, "reasoning.encrypted_content", item["id"], exp_enc, item.get("encrypted_content"))
            elif t == "message" and item.get("role") == "assistant" and item.get("id") in self.produced["message"]:
                got = [p.get("text") for p in item.get("content") or [] if isinstance(p, dict)]
                self._cmp(scen, "message.text", item["id"], self.produced["message"][item["id"]], got)

    def check_chat_input(self, body: dict, scen: str) -> None:
        for msg in body.get("messages") or []:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                if tc.get("id") in self.produced["args"]:
                    self._cmp(scen, "tool_calls.arguments", tc["id"], self.produced["args"][tc["id"]],
                              (tc.get("function") or {}).get("arguments"))
            c = msg.get("content")
            if isinstance(c, str) and c:
                known = self.produced["content"].get(scen, [])
                self.checked += 1
                if c not in known:
                    self.violations.append({"scenario": scen, "what": "assistant.content", "id": None,
                                            "expected_one_of": known, "got": c})

    def _cmp(self, scen: str, what: str, iid: str, exp: Any, got: Any) -> None:
        self.checked += 1
        if exp != got:
            self.violations.append({"scenario": scen, "what": what, "id": iid, "expected": exp, "got": got})

    def remember(self, items: List[dict], scen: str, api: str) -> None:
        for it in items:
            if it["kind"] == "function_call":
                self.produced["args"][it["call_id"]] = it["arguments"]
            elif it["kind"] == "reasoning":
                self.produced["reasoning"][it["id"]] = (it["summary"], it["enc"])
            elif it["kind"] == "message":
                self.produced["message"][it["id"]] = [it["text"]]
                self.produced["content"].setdefault(scen, []).append(it["text"])


STATE = State()


def scenario_of(raw: str) -> Tuple[str, float, List[str]]:
    """[scenario:NAME:ARG1:ARG2...] -> (NAME, ARG1 as seconds if numeric, [ARGS])."""
    m = _SCEN.search(raw)
    if not m:
        return "plain", 0.0, []
    args = [a for a in m.group(2).split(":") if a]
    try:
        secs = float(args[0]) if args else 0.0
    except ValueError:
        secs = 0.0
    return m.group(1), secs, args


def count_attempt(mode: str, api: str, raw: str) -> int:
    """Requests seen for this [nonce:...] (SDK and relay retries resend the same nonce); 0 without nonce."""
    n = _NONCE.search(raw)
    if not n:
        return 0
    key = "%s|%s|%s" % (mode, api, n.group(1))
    STATE.attempts[key] = STATE.attempts.get(key, 0) + 1
    return STATE.attempts[key]


def flaky_error(status: int, mode: str, api: str, retry_after: Optional[str], should_retry: Optional[str]) -> web.Response:
    etype = {400: "invalid_request_error", 429: "rate_limit_error"}.get(status, "server_error")
    msg = render("Flaky mock %d for account {P1.username} on the %s API." % (status, api), mode)
    headers = {"x-request-id": "req_flaky_%d" % status}
    if retry_after is not None:
        headers["retry-after"] = retry_after
    if should_retry is not None:
        headers["x-should-retry"] = should_retry
    body = {"error": {"message": msg, "type": etype, "param": None, "code": "flaky_%d" % status}}
    return web.Response(status=status, body=json.dumps(body).encode(), content_type="application/json",
                        headers=headers)


async def flaky(request: web.Request, args: List[str], attempt: int, mode: str, api: str) -> Optional[web.StreamResponse]:
    """[scenario:flaky:N:DELAY:KIND[:RETRY_AFTER]]: the first N attempts (per nonce) fail after DELAY s.

    KIND: 500, 503, 429, 400 (HTTP error, no x-should-retry), 500x (with x-should-retry: false),
    drop (connection closed, no response), hang (answers normally but only after DELAY s),
    dropmid (Responses: HTTP 200 SSE headers at once, connection dropped after DELAY s before any event).
    Returns None when this attempt should answer normally."""
    n, delay, kind = int(args[0]), float(args[1]), args[2]
    retry_after = args[3] if len(args) > 3 else None
    if attempt > n:
        return None
    if kind == "dropmid" and api == "responses":
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream; charset=utf-8"})
        await resp.prepare(request)
        await asyncio.sleep(delay)
        request.transport.abort()
        return resp
    await asyncio.sleep(delay)
    if kind == "hang":
        return None
    if kind in ("drop", "dropmid"):
        request.transport.abort()
        return web.Response(status=500)
    return flaky_error(int(kind.rstrip("x")), mode, api, retry_after, "false" if kind.endswith("x") else None)


def error_response(kind: str, mode: str, api: str) -> web.Response:
    status = {"err400": 400, "err429": 429, "err500": 500, "slowerr": 500}[kind]
    etype = {400: "invalid_request_error", 429: "rate_limit_error", 500: "server_error"}[status]
    msg = render("Mock %d for account {P1.username} ({P1.email}) on the %s API." % (status, api), mode)
    body = {"error": {"message": msg, "type": etype, "param": None, "code": "mock_%d" % status}}
    return web.Response(status=status, body=json.dumps(body).encode(), content_type="application/json",
                        headers={"x-request-id": "req_mock_%d" % status, "x-should-retry": "false",
                                 "retry-after": "1"})


async def h_responses(request: web.Request) -> web.StreamResponse:
    mode = request.match_info["mode"]
    raw = (await request.read()).decode("utf-8")
    body = json.loads(raw)
    scen, secs, args = scenario_of(raw)
    inp = body.get("input") if isinstance(body.get("input"), list) else []
    turn = sum(1 for it in inp if isinstance(it, dict) and it.get("type") == "function_call_output")
    STATE.requests.append({"mode": mode, "api": "responses", "scenario": scen, "turn": turn,
                           "stream": bool(body.get("stream")), "n_input": len(inp),
                           "has_previous_response_id": "previous_response_id" in body})
    attempt = count_attempt(mode, "responses", raw)
    STATE.requests[-1]["attempt"] = attempt
    if mode == "masked":
        STATE.scan(raw, body, scen, "responses")
        STATE.check_responses_input(body, scen)
    if scen == "flaky":
        failed = await flaky(request, args, attempt, mode, "responses")
        if failed is not None:
            return failed
    if scen in ("err400", "err429", "err500"):
        return error_response(scen, mode, "responses")
    if scen == "slowerr":
        await asyncio.sleep(secs)
        return error_response(scen, mode, "responses")
    if scen == "slowstart":
        await asyncio.sleep(secs)
    tmpl, usage = scenario_items(scen, turn)
    items = render_items(tmpl, mode)
    if mode == "masked":
        STATE.remember(items, scen, "responses")
    rid = "resp_mock_%s_%d" % (scen, turn)
    if not body.get("stream") or scen == "nostream_json":
        obj = response_obj(body, rid, [full_item(it) for it in items], usage, "completed")
        r = web.json_response(obj)
        if scen == "gzip":
            r.enable_compression(web.ContentCoding.gzip)
        return r
    evs = stream_events(body, rid, items, usage)
    resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream; charset=utf-8",
                                                   "x-request-id": "req_mock_stream"})
    if scen == "gzip":
        resp.enable_compression(web.ContentCoding.gzip)
    try:
        await resp.prepare(request)
        return await _write_events(request, resp, evs, scen, secs, mode)
    except (ConnectionResetError, ConnectionError, RuntimeError):
        STATE.aborted += 1
        return resp


async def _write_events(request: web.Request, resp: web.StreamResponse, evs: List[dict], scen: str, secs: float,
                        mode: str) -> web.StreamResponse:
    n_delta = sum(1 for e in evs if e["type"].endswith(".delta"))
    pause = (secs / max(1, n_delta)) if scen in ("slow", "fastlong") else 0.0
    for i, e in enumerate(evs):
        if scen in ("midstream_error", "midstream_drop") and e["type"] == "response.output_text.delta" \
                and e["sequence_number"] > 8:
            if scen == "midstream_error":
                err = {"type": "error", "code": "server_error", "param": None, "sequence_number": e["sequence_number"],
                       "message": render("The server had an error while answering about {P2.name}.", mode)}
                await resp.write(("event: error\ndata: %s\n\n" % json.dumps(err)).encode())
                await resp.write_eof()
                return resp
            await asyncio.sleep(0.05)
            request.transport.abort()  # connection dropped mid-stream
            return resp
        await resp.write(("event: %s\ndata: %s\n\n" % (e["type"], json.dumps(e, ensure_ascii=False))).encode())
        if scen == "conc" and i == 3:
            await asyncio.sleep(1.5)
        if pause and e["type"].endswith(".delta"):
            await asyncio.sleep(pause)
    await resp.write_eof()
    return resp


async def h_chat(request: web.Request) -> web.StreamResponse:
    mode = request.match_info["mode"]
    raw = (await request.read()).decode("utf-8")
    body = json.loads(raw)
    scen, secs, args = scenario_of(raw)
    msgs = body.get("messages") or []
    turn = sum(1 for m in msgs if isinstance(m, dict) and m.get("role") == "tool")
    STATE.requests.append({"mode": mode, "api": "chat", "scenario": scen, "turn": turn,
                           "stream": bool(body.get("stream")), "n_input": len(msgs),
                           "stream_options": "stream_options" in body})
    attempt = count_attempt(mode, "chat", raw)
    STATE.requests[-1]["attempt"] = attempt
    if mode == "masked":
        STATE.scan(raw, body, scen, "chat")
        STATE.check_chat_input(body, scen)
    if scen == "flaky":
        failed = await flaky(request, args, attempt, mode, "chat")
        if failed is not None:
            return failed
    if scen in ("err400", "err429", "err500"):
        return error_response(scen, mode, "chat")
    if scen == "slowerr":
        await asyncio.sleep(secs)
        return error_response(scen, mode, "chat")
    if scen in ("slow", "slowstart"):
        await asyncio.sleep(secs)
    if scen == "conc":
        await asyncio.sleep(1.5)
    tmpl, usage = scenario_items(scen, turn)
    items = render_items(tmpl, mode)
    if mode == "masked":
        STATE.remember(items, scen, "chat")
    c = chat_completion(body, "chatcmpl-mock-%s-%d" % (scen, turn), items, usage)
    if not body.get("stream"):
        r = web.json_response(c, headers={"x-request-id": "req_mock_chat"})
        if scen == "gzip":
            r.enable_compression(web.ContentCoding.gzip)
        return r
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream; charset=utf-8"})
    await resp.prepare(request)
    for ch in chat_chunks(c, include_usage):
        await resp.write(("data: %s\n\n" % json.dumps(ch, ensure_ascii=False)).encode())
    await resp.write(b"data: [DONE]\n\n")
    await resp.write_eof()
    return resp


async def h_models(request: web.Request) -> web.Response:
    return web.json_response({"object": "list", "data": [
        {"id": "gpt-6-luna", "object": "model", "created": CREATED, "owned_by": "mock"},
        {"id": "kimi-k2-mock", "object": "model", "created": CREATED, "owned_by": "mock"}]})


async def h_state(request: web.Request) -> web.Response:
    return web.json_response({"requests": STATE.requests, "leaks": STATE.leaks, "violations": STATE.violations,
                              "checked": STATE.checked, "aborted": STATE.aborted,
                              "attempts": STATE.attempts})


async def h_reset(request: web.Request) -> web.Response:
    STATE.reset()
    return web.json_response({"ok": True})


def make_app() -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_post("/{mode:direct|masked}/v1/responses", h_responses)
    app.router.add_post("/{mode:direct|masked}/v1/chat/completions", h_chat)
    app.router.add_get("/{mode:direct|masked}/v1/models", h_models)
    app.router.add_get("/_mock/state", h_state)
    app.router.add_post("/_mock/reset", h_reset)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    a = ap.parse_args()
    web.run_app(make_app(), host=a.host, port=a.port, access_log=None, print=None)


if __name__ == "__main__":
    main()
