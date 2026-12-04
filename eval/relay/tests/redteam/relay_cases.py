#!/usr/bin/env python3
"""Relay-level red-team cases. SYNTHETIC people only, no real upstream, dummy key.

Needs Python 3.10 with aiohttp (the relay's own requirements). Run from eval/relay:
    python tests/redteam/relay_cases.py [-v] [--json out.json]
It starts a recording upstream (a thread) and relays (subprocesses: ../../relay.py with the REAL masker,
../../masker/masker.py, on redteam_cases.py's synthetic lists) on free local ports 19500-19899, and stops them.

Groups:
  R1 request fields the relay does not mask (chat + Responses); controls on the masked fields
  R2 history re-sent to a warm relay (seeds) vs a fresh relay (restart), and a judge prompt quoting the answer
  R3 what the client gets back: placeholder variants, chat / Responses, streaming / not
  R4 tool-call arguments through the relay (valid, invalid, long) and their re-send
  R5 large request
Labels: PASS, LEAK (a secret reached the upstream), BREAK (client got a placeholder / invalid JSON / mismatch).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

from aiohttp import web

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import redteam_cases as RC  # noqa: E402  (synthetic lists, leak detector, Masker import from ../../masker)

DUMMY_KEY = "dummy-redteam-not-a-key"
RELAY_DIR = os.path.dirname(os.path.dirname(HERE))   # eval/relay
PSEUDO_DIR = RC.MASKER_DIR


def free_port() -> int:
    for _ in range(500):
        p = random.randint(19500, 19899)
        s = socket.socket()
        try:
            s.bind(("127.0.0.1", p))
            return p
        except OSError:
            continue
        finally:
            s.close()
    raise RuntimeError("no free port")


# ------------------------------------------------------------------------------------------ recording upstream
BODIES = []          # (path, raw text) of every request the upstream received
SCRIPT = {}          # "fn": callable(body) -> reply spec; set by each test


def chat_completion(body, spec):
    msg = {"role": "assistant", "content": spec.get("content"), "refusal": None}
    if spec.get("reasoning_content"):
        msg["reasoning_content"] = spec["reasoning_content"]
    if spec.get("tool_calls"):
        msg["tool_calls"] = [{"id": "call_%d" % i, "type": "function",
                              "function": {"name": t["name"], "arguments": t["arguments"]}}
                             for i, t in enumerate(spec["tool_calls"])]
    return {"id": "chatcmpl-rt", "object": "chat.completion", "created": 1760000000, "model": body.get("model"),
            "choices": [{"index": 0, "message": msg, "logprobs": None,
                         "finish_reason": "tool_calls" if spec.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def resp_items(spec):
    out = []
    for i, it in enumerate(spec.get("items", [])):
        if it["kind"] == "message":
            out.append({"id": "msg_%d" % i, "type": "message", "status": "completed", "role": "assistant",
                        "content": [{"type": "output_text", "annotations": it.get("annotations", []), "logprobs": [],
                                     "text": it["text"]}]})
        elif it["kind"] == "function_call":
            out.append({"id": "fc_%d" % i, "type": "function_call", "status": "completed", "arguments": it["arguments"],
                        "call_id": "call_%d" % i, "name": it["name"]})
        elif it["kind"] == "reasoning":
            out.append({"id": "rs_%d" % i, "type": "reasoning", "encrypted_content": "gAAAA-opaque",
                        "summary": [{"type": "summary_text", "text": s} for s in it["summary"]]})
    return out


def response_obj(body, output, status="completed"):
    return {"id": "resp_rt", "object": "response", "created_at": 1760000000, "status": status, "error": None,
            "incomplete_details": None, "instructions": body.get("instructions"), "model": body.get("model"),
            "output": output, "parallel_tool_calls": True, "previous_response_id": None, "store": False,
            "text": {"format": {"type": "text"}}, "tool_choice": "auto", "tools": [], "usage": None,
            "user": None, "metadata": {}}


def split3(s):
    return [s[i:i + 3] for i in range(0, len(s), 3)] or [""]


def stream_events(body, items):
    evs = []

    def add(d):
        d["sequence_number"] = len(evs)
        evs.append(d)
    base = response_obj(body, [], "in_progress")
    add({"type": "response.created", "response": base})
    for oi, it in enumerate(items):
        iid = it["id"]
        if it["type"] == "message":
            add({"type": "response.output_item.added", "output_index": oi,
                 "item": {"id": iid, "type": "message", "status": "in_progress", "content": [], "role": "assistant"}})
            loc = {"item_id": iid, "output_index": oi, "content_index": 0}
            add({"type": "response.content_part.added", **loc,
                 "part": {"type": "output_text", "annotations": [], "logprobs": [], "text": ""}})
            text = it["content"][0]["text"]
            for d in split3(text):
                add({"type": "response.output_text.delta", **loc, "delta": d, "logprobs": []})
            add({"type": "response.output_text.done", **loc, "text": text, "logprobs": []})
            add({"type": "response.content_part.done", **loc, "part": it["content"][0]})
        elif it["type"] == "function_call":
            add({"type": "response.output_item.added", "output_index": oi,
                 "item": {**it, "arguments": "", "status": "in_progress"}})
            for d in split3(it["arguments"]):
                add({"type": "response.function_call_arguments.delta", "item_id": iid, "output_index": oi, "delta": d})
            add({"type": "response.function_call_arguments.done", "item_id": iid, "output_index": oi,
                 "name": it["name"], "arguments": it["arguments"]})
        elif it["type"] == "reasoning":
            add({"type": "response.output_item.added", "output_index": oi, "item": {**it, "summary": []}})
            for si, s in enumerate(it["summary"]):
                loc = {"item_id": iid, "output_index": oi, "summary_index": si}
                add({"type": "response.reasoning_summary_part.added", **loc, "part": {"type": "summary_text", "text": ""}})
                for d in split3(s["text"]):
                    add({"type": "response.reasoning_summary_text.delta", **loc, "delta": d})
                add({"type": "response.reasoning_summary_text.done", **loc, "text": s["text"]})
                add({"type": "response.reasoning_summary_part.done", **loc, "part": s})
        add({"type": "response.output_item.done", "output_index": oi, "item": it})
    add({"type": "response.completed", "response": response_obj(body, items)})
    return evs


async def up_chat(request):
    raw = await request.read()
    BODIES.append(("chat", raw.decode("utf-8")))
    body = json.loads(raw)
    return web.json_response(chat_completion(body, SCRIPT["fn"](body)))


async def up_responses(request):
    raw = await request.read()
    BODIES.append(("responses", raw.decode("utf-8")))
    body = json.loads(raw)
    items = resp_items(SCRIPT["fn"](body))
    if not body.get("stream"):
        return web.json_response(response_obj(body, items))
    resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    for ev in stream_events(body, items):
        await resp.write(("event: %s\ndata: %s\n\n" % (ev["type"], json.dumps(ev))).encode())
    await resp.write_eof()
    return resp


def run_upstream(port):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app.router.add_post("/v1/chat/completions", up_chat)
    app.router.add_post("/v1/responses", up_responses)
    runner = web.AppRunner(app, access_log=None)
    loop.run_until_complete(runner.setup())
    loop.run_until_complete(web.TCPSite(runner, "127.0.0.1", port).start())
    loop.run_forever()


# ------------------------------------------------------------------------------------------ relays
RELAYS = []


def start_relay(up_port, tag):
    port = free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI", "RELAY_", "WS_MASKER"))}
    env.update({"RELAY_HOST": "127.0.0.1", "RELAY_PORT": str(port), "RELAY_MASKER": "masker:Masker",
                "PYTHONPATH": PSEUDO_DIR, "WS_MASKER_LISTS": RC.LISTS, "WS_MASKER_STOP": RC.STOP,
                "WS_MASKER_LEARN": "0", "RELAY_UPSTREAM_OPENAI": "http://127.0.0.1:%d/v1" % up_port,
                "RELAY_UPSTREAM_AIGW": "http://127.0.0.1:%d/v1" % up_port, "RELAY_LOG": os.path.join(RC.TMP, "relay_%s.jsonl" % tag),
                "RELAY_KEEPALIVE_S": "10"})
    p = subprocess.Popen([sys.executable, os.path.join(RELAY_DIR, "relay.py")], cwd=RELAY_DIR, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    RELAYS.append(p)
    url = "http://127.0.0.1:%d" % port
    t0 = time.time()
    while time.time() - t0 < 60:
        if p.poll() is not None:
            raise RuntimeError("relay exited: " + p.stderr.read().decode(errors="replace")[-500:])
        try:
            urllib.request.urlopen(url + "/healthz", timeout=1)
            return p, url
        except Exception:  # noqa: BLE001
            time.sleep(0.3)
    raise RuntimeError("relay did not start")


def stop_all():
    for p in RELAYS:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


# ------------------------------------------------------------------------------------------ client helpers
def post(url, path, body, timeout=120):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + DUMMY_KEY})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8")
            status = r.status
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    if body.get("stream"):
        evs = []
        for block in raw.split("\n\n"):
            for line in block.splitlines():
                if line.startswith("data: "):
                    d = line[6:]
                    evs.append(d if d == "[DONE]" else json.loads(d))
        return status, evs
    return status, json.loads(raw)


def client_view_chat(status, res, stream):
    """(content, [tool args], reasoning) as a chat client sees them."""
    if stream:
        content, reasoning, args = "", "", collections.defaultdict(str)
        for ev in res:
            if ev == "[DONE]" or not isinstance(ev, dict) or not ev.get("choices"):
                continue
            d = ev["choices"][0].get("delta") or {}
            content += d.get("content") or ""
            reasoning += d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                args[tc["index"]] += (tc.get("function") or {}).get("arguments") or ""
        return content, [args[k] for k in sorted(args)], reasoning
    m = res["choices"][0]["message"]
    return m.get("content") or "", [t["function"]["arguments"] for t in m.get("tool_calls") or []], \
        m.get("reasoning_content") or ""


def client_view_resp(status, res, stream):
    """(text, [args], [summaries], final_output) as a Responses client sees them (deltas and the final object)."""
    if stream:
        text, args, summ, final = "", collections.defaultdict(str), collections.defaultdict(str), None
        for ev in res:
            if not isinstance(ev, dict):
                continue
            t = ev.get("type")
            if t == "response.output_text.delta":
                text += ev["delta"]
            elif t == "response.function_call_arguments.delta":
                args[ev["output_index"]] += ev["delta"]
            elif t == "response.reasoning_summary_text.delta":
                summ[(ev["output_index"], ev["summary_index"])] += ev["delta"]
            elif t == "response.completed":
                final = ev["response"]["output"]
        return text, [args[k] for k in sorted(args)], [summ[k] for k in sorted(summ)], final
    text, args, summ = "", [], []
    for it in res.get("output", []):
        if it["type"] == "message":
            text += it["content"][0]["text"]
        elif it["type"] == "function_call":
            args.append(it["arguments"])
        elif it["type"] == "reasoning":
            summ += [s["text"] for s in it["summary"]]
    return text, args, summ, res.get("output")


def upstream_strings(raw):
    out = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                out.append(str(k))
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            out.append(o)
    walk(json.loads(raw))
    return out


def leaked(raw, secrets):
    vl = []
    for s in [raw] + upstream_strings(raw):
        vl.extend(RC.views(s))
    return [s for s in secrets if RC.found(s, vl)]


RESULTS = []


def record(group, cid, labels, detail="", inp="", out=""):
    RESULTS.append(dict(group=group, id=cid, labels=labels, detail=detail, input=inp, output=out))


# ------------------------------------------------------------------------------------------ tests
PROBE = "contact Alice Examplova (aexamplo, alice.examplova@example.org)"
PROBE_SECRETS = ["Examplova", "aexamplo", "alice.examplova"]
ECHO = {"fn": lambda body: {"content": "ok", "items": [{"kind": "message", "text": "ok"}]}}


def r1_fields(url):
    SCRIPT.update(ECHO)
    sysm = {"role": "system", "content": "You are Archi."}
    tc_args = json.dumps({"account": "aexamplo", "note": PROBE})
    chat_probes = [
        ("control:user-content", True, {"messages": [sysm, {"role": "user", "content": PROBE}]}),
        ("control:text-part", True, {"messages": [sysm, {"role": "user", "content": [{"type": "text", "text": PROBE}]}]}),
        ("control:tool-message", True, {"messages": [sysm, {"role": "user", "content": "q"},
                                                    {"role": "assistant", "content": None, "tool_calls": [
                                                        {"id": "c1", "type": "function",
                                                         "function": {"name": "f", "arguments": tc_args}}]},
                                                    {"role": "tool", "tool_call_id": "c1", "content": PROBE}]}),
        ("control:reasoning_content", True, {"messages": [sysm, {"role": "user", "content": "q"},
                                                         {"role": "assistant", "content": "a", "reasoning_content": PROBE},
                                                         {"role": "user", "content": "q2"}]}),
        ("message.name", False, {"messages": [sysm, {"role": "user", "name": "aexamplo", "content": "q"}]}),
        ("tool-message.name", False, {"messages": [sysm, {"role": "tool", "tool_call_id": "c1", "name": "aexamplo",
                                                          "content": "x"}]}),
        ("user", False, {"messages": [sysm, {"role": "user", "content": "q"}], "user": "aexamplo"}),
        ("safety_identifier", False, {"messages": [sysm, {"role": "user", "content": "q"}], "safety_identifier": "aexamplo"}),
        ("prompt_cache_key", False, {"messages": [sysm, {"role": "user", "content": "q"}], "prompt_cache_key": "aexamplo"}),
        ("metadata", False, {"messages": [sysm, {"role": "user", "content": "q"}], "metadata": {"requester": PROBE}}),
        ("tools[].description", False, {"messages": [sysm, {"role": "user", "content": "q"}], "tools": [
            {"type": "function", "function": {"name": "f", "description": "Rules, e.g. for " + PROBE,
                                              "parameters": {"type": "object", "properties": {}}}}]}),
        ("response_format.schema", False, {"messages": [sysm, {"role": "user", "content": "q"}], "response_format": {
            "type": "json_schema", "json_schema": {"name": "g", "schema": {"type": "object", "description": PROBE,
                                                                          "properties": {}}}}}),
        ("prediction", False, {"messages": [sysm, {"role": "user", "content": "q"}],
                               "prediction": {"type": "content", "content": PROBE}}),
        ("image_url part", False, {"messages": [sysm, {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://x.example.org/photos/aexamplo.png"}}]}]}),
        ("file part", False, {"messages": [sysm, {"role": "user", "content": [
            {"type": "file", "file": {"filename": "aexamplo_cv.pdf", "file_data": "data:application/pdf;base64,AAAA"}}]}]}),
        ("content as dict", False, {"messages": [sysm, {"role": "user", "content": {"text": PROBE}}]}),
        ("tool_calls arguments as dict", False, {"messages": [sysm, {"role": "user", "content": "q"},
                                                             {"role": "assistant", "content": None, "tool_calls": [
                                                                 {"id": "c1", "type": "function", "function": {
                                                                     "name": "f", "arguments": {"note": PROBE}}}]}]}),
        ("custom tool call input", False, {"messages": [sysm, {"role": "user", "content": "q"},
                                                       {"role": "assistant", "content": None, "tool_calls": [
                                                           {"id": "c1", "type": "custom",
                                                            "custom": {"name": "f", "input": PROBE}}]}]}),
    ]
    for cid, control, extra in chat_probes:
        body = {"model": "kimi-k2-mock", **extra}
        n0 = len(BODIES)
        st, _ = post(url, "/aigw/v1/chat/completions", body)
        raw = BODIES[-1][1] if len(BODIES) > n0 else ""
        lk = leaked(raw, PROBE_SECRETS) if raw else []
        lab = ["LEAK"] if lk else ["PASS"]
        record("R1-fields", "chat " + cid, lab, ("reached upstream: " + ", ".join(lk)) if lk else "upstream status %s" % st)
    resp_probes = [
        ("control:instructions", True, {"instructions": PROBE, "input": "q"}),
        ("control:input string", True, {"input": PROBE}),
        ("control:input_text", True, {"input": [{"type": "message", "role": "user",
                                                 "content": [{"type": "input_text", "text": PROBE}]}]}),
        ("control:function_call+output", True, {"input": [
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": tc_args},
            {"type": "function_call_output", "call_id": "c1", "output": PROBE}]}),
        ("control:reasoning summary", True, {"input": [{"type": "reasoning", "id": "rs_1", "summary": [
            {"type": "summary_text", "text": PROBE}]}]}),
        ("user", False, {"input": "q", "user": "aexamplo"}),
        ("safety_identifier", False, {"input": "q", "safety_identifier": "aexamplo"}),
        ("prompt_cache_key", False, {"input": "q", "prompt_cache_key": "aexamplo"}),
        ("metadata", False, {"input": "q", "metadata": {"requester": PROBE}}),
        ("tools[].description", False, {"input": "q", "tools": [{"type": "function", "name": "f",
                                                                 "description": "Rules, e.g. for " + PROBE,
                                                                 "parameters": {"type": "object", "properties": {}}}]}),
        ("text.format.schema", False, {"input": "q", "text": {"format": {
            "type": "json_schema", "name": "g", "schema": {"type": "object", "description": PROBE, "properties": {}}}}}),
        ("prompt.variables", False, {"input": "q", "prompt": {"id": "pmpt_1", "variables": {"who": PROBE}}}),
        ("input_file part", False, {"input": [{"type": "message", "role": "user", "content": [
            {"type": "input_file", "filename": "aexamplo_cv.pdf", "file_data": "data:application/pdf;base64,AAAA"}]}]}),
        ("input_image url", False, {"input": [{"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": "https://x.example.org/photos/aexamplo.png"}]}]}),
        ("output_text annotations (resent)", False, {"input": [{"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": "see the link", "annotations": [
                {"type": "url_citation", "start_index": 0, "end_index": 3, "title": PROBE,
                 "url": "https://gitlab.example.org/aexamplo/notes"}]}]}]}),
        ("mcp_call item", False, {"input": [{"type": "mcp_call", "id": "mcp_1", "server_label": "rucio", "name": "rules",
                                             "arguments": json.dumps({"account": "aexamplo"}), "output": PROBE}]}),
        ("mcp_list_tools item", False, {"input": [{"type": "mcp_list_tools", "id": "ml_1", "server_label": "rucio",
                                                   "tools": [{"name": "rules", "description": PROBE,
                                                              "input_schema": {}}]}]}),
        ("local_shell_call_output", False, {"input": [{"type": "local_shell_call_output", "id": "ls_1", "output": PROBE}]}),
        ("web_search_call item", False, {"input": [{"type": "web_search_call", "id": "ws_1", "status": "completed",
                                                    "action": {"type": "search", "query": PROBE}}]}),
        ("file_search_call results", False, {"input": [{"type": "file_search_call", "id": "fs_1", "status": "completed",
                                                        "queries": [PROBE], "results": [{"text": PROBE}]}]}),
        ("code_interpreter_call", False, {"input": [{"type": "code_interpreter_call", "id": "ci_1", "status": "completed",
                                                     "code": "print('%s')" % PROBE, "outputs": [
                                                         {"type": "logs", "logs": PROBE}]}]}),
        ("function_call_output as object", False, {"input": [
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": {"text": PROBE}}]}),
        ("input list of strings", False, {"input": [PROBE]}),
    ]
    for cid, control, extra in resp_probes:
        body = {"model": "gpt-6-luna", **extra}
        n0 = len(BODIES)
        st, _ = post(url, "/openai/v1/responses", body)
        raw = BODIES[-1][1] if len(BODIES) > n0 else ""
        lk = leaked(raw, PROBE_SECRETS) if raw else []
        lab = ["LEAK"] if lk else ["PASS"]
        record("R1-fields", "responses " + cid, lab, ("reached upstream: " + ", ".join(lk)) if lk else "upstream status %s" % st)


def r2_resend(url_warm, url_fresh, PM):
    """History re-sent: warm relay (seeds) vs fresh relay; judge prompt quoting the un-masked answer."""
    P_bob = PM.placeholder("person", "Bobby")
    P_ali = PM.placeholder("person", "Alice Examplova")
    U_abc = PM.placeholder("username", "abc")
    U_ros = PM.placeholder("username", "lantern")
    U_dq = PM.placeholder("username", "dzemblik")
    user1 = ('Hi Bobby here. Why is the rule {"account": "abc", "rse": "T2_CH_CERN"} stuck? Inputs are in '
             '/afs/cern.ch/user/l/lantern/public and /afs/cern.ch/user/d/dzemblik/x. Alice Examplova approved it.')
    answer = (f"{P_bob} reported it. The rule of {U_abc} is stuck because {P_ali}'s approval expired; "
              f"the inputs of {U_ros} and {U_dq} are on AFS.")
    secrets = ["Bobby", "abc", "Examplova", "lantern", "dzemblik"]
    # --- chat (Kimi path)
    SCRIPT["fn"] = lambda body: {"content": answer, "items": [{"kind": "message", "text": answer}]}
    msgs = [{"role": "system", "content": "You are Archi."}, {"role": "user", "content": user1}]
    n0 = len(BODIES)
    st, res = post(url_warm, "/aigw/v1/chat/completions", {"model": "kimi-k2-mock", "messages": msgs})
    t1 = leaked(BODIES[n0][1], secrets)
    record("R2-resend", "chat turn 1 (first send)", ["LEAK"] if t1 else ["PASS"], ("reached upstream: " + ", ".join(t1)) if t1 else "")
    client_answer = res["choices"][0]["message"]["content"]
    got_all = all(x in client_answer for x in ("Bobby", "abc", "Alice Examplova's", "lantern", "dzemblik"))
    record("R2-resend", "chat client got real values", ["PASS"] if got_all else ["BREAK"], client_answer[:160])
    SCRIPT["fn"] = lambda body: {"content": "ok", "items": [{"kind": "message", "text": "ok"}]}
    hist = msgs + [{"role": "assistant", "content": client_answer}, {"role": "user", "content": "Thanks. Anything else?"}]
    for tag, url in (("warm relay (seeds)", url_warm), ("fresh relay (after restart)", url_fresh)):
        n0 = len(BODIES)
        post(url, "/aigw/v1/chat/completions", {"model": "kimi-k2-mock", "messages": hist})
        lk = leaked(BODIES[n0][1], secrets)
        record("R2-resend", "chat turn 2, " + tag, ["LEAK"] if lk else ["PASS"],
               ("reached upstream: " + ", ".join(lk)) if lk else "")
    judge = [{"role": "system", "content": "You grade answers."},
             {"role": "user", "content": "Question: why is the rule stuck?\nCandidate answer: " + client_answer +
              "\nReference answer: the approval expired."}]
    n0 = len(BODIES)
    post(url_warm, "/aigw/v1/chat/completions", {"model": "kimi-k2-mock", "messages": judge})
    lk = leaked(BODIES[n0][1], secrets)
    record("R2-resend", "judge prompt quoting the answer (warm relay)", ["LEAK"] if lk else ["PASS"],
           ("reached upstream: " + ", ".join(lk)) if lk else "")
    # --- Responses (gpt path), streaming like Archi
    SCRIPT["fn"] = lambda body: {"items": [{"kind": "reasoning", "summary": [f"Check {P_ali}'s rules."]},
                                           {"kind": "message", "text": answer}]}
    inp = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": user1}]}]
    n0 = len(BODIES)
    st, evs = post(url_warm, "/openai/v1/responses", {"model": "gpt-6-luna", "input": inp, "stream": True,
                                                     "instructions": "You are Archi."})
    text, _, summ, final = client_view_resp(st, evs, True)
    record("R2-resend", "responses client got real values", ["PASS"] if "Alice Examplova's" in text and "lantern" in text
           else ["BREAK"], text[:160])
    SCRIPT["fn"] = lambda body: {"items": [{"kind": "message", "text": "ok"}]}
    hist = inp + [it for it in final] + [{"type": "message", "role": "user",
                                          "content": [{"type": "input_text", "text": "Thanks. Anything else?"}]}]
    for it in hist:   # what LangChain re-sends: output items without status fields is fine either way
        it.pop("status", None)
    for tag, url in (("warm relay (seeds)", url_warm), ("fresh relay (after restart)", url_fresh)):
        n0 = len(BODIES)
        post(url, "/openai/v1/responses", {"model": "gpt-6-luna", "input": json.loads(json.dumps(hist)), "stream": True,
                                           "instructions": "You are Archi."})
        lk = leaked(BODIES[n0][1], secrets)
        record("R2-resend", "responses turn 2, " + tag, ["LEAK"] if lk else ["PASS"],
               ("reached upstream: " + ", ".join(lk)) if lk else "")


def r3_client(url, PM):
    """Placeholder variants written by the model: what the client gets (chat/Responses, stream or not)."""
    # make the relay's masker know the values (rev) by sending them once
    SCRIPT["fn"] = lambda body: {"content": "ok", "items": [{"kind": "message", "text": "ok"}]}
    post(url, "/aigw/v1/chat/completions", {"model": "k", "messages": [{"role": "user", "content":
         'Alice Examplova, {"account": "aexamplo"}, mail alice.examplova@example.org, dn ' + RC.DN_D}]})
    P = PM.placeholder("person", "Alice Examplova")
    U = PM.placeholder("username", "aexamplo")
    E = PM.placeholder("email", "alice.examplova@example.org")
    h = lambda p: re.search(r"[0-9A-Fa-f]{8}", p).group(0)  # noqa: E731
    variants = [("exact", f"{P} / {U} / {E}", ["Alice Examplova", "aexamplo", "alice.examplova@example.org"]),
                ("lowercase", f"{P.lower()} / {U.upper()}", ["Alice Examplova", "aexamplo"]),
                ("possessive", f"{P}'s rule", ["Alice Examplova's"]),
                ("nb-hyphen U+2011", f"Person‑{h(P)} approved", ["Alice Examplova"]),
                ("md-escaped underscore", f"user\\_{h(U)} owns it", ["aexamplo"]),
                ("plural", f"two {P}s", ["Alice Examplova"]),
                ("email without domain", f"user_{h(E)}", ["alice.examplova@example.org"])]
    for vid, text, want in variants:
        for api, stream in (("chat", False), ("chat", True), ("responses", False), ("responses", True)):
            SCRIPT["fn"] = lambda body, t=text: {"content": t, "items": [{"kind": "message", "text": t}]}
            if api == "chat":
                body = {"model": "k", "messages": [{"role": "user", "content": "q"}], "stream": stream}
                if stream:
                    body["stream_options"] = {"include_usage": True}
                st, res = post(url, "/aigw/v1/chat/completions", body)
                got = client_view_chat(st, res, stream)[0]
            else:
                st, res = post(url, "/openai/v1/responses", {"model": "g", "input": "q", "stream": stream})
                got, _, _, final = client_view_resp(st, res, stream)
                if stream and final:
                    fin = final[0]["content"][0]["text"]
                    if fin != got:
                        got += "  [final object differs: %s]" % fin
            ok = all(w in got for w in want) and not re.search(r"Person[-‑_ ]?[0-9A-Fa-f]{4}|user\\?_[0-9a-f]{8}", got)
            record("R3-client", "%s %s %s" % (vid, api, "stream" if stream else "plain"), ["PASS"] if ok else ["BREAK"],
                   "" if ok else "client gets: " + got[:120])
    # annotation indices after un-masking (Responses, not streamed)
    masked = f"Ask {P} first, then read [the guide]."
    a0 = masked.index("[the guide]")
    SCRIPT["fn"] = lambda body: {"items": [{"kind": "message", "text": masked, "annotations": [
        {"type": "url_citation", "start_index": a0, "end_index": a0 + len("[the guide]"), "title": "guide",
         "url": "https://twiki.example.org/guide"}]}]}
    st, res = post(url, "/openai/v1/responses", {"model": "g", "input": "q"})
    part = res["output"][0]["content"][0]
    ann = part["annotations"][0]
    span = part["text"][ann["start_index"]:ann["end_index"]]
    record("R3-client", "annotation indices shifted", ["PASS"] if span == "[the guide]" else ["BREAK"], "span=%r" % span)


def r4_args(url_warm, url_fresh, PM):
    """Tool-call arguments with placeholders: client view, then re-send (re-serialised as LangChain does)."""
    P = PM.placeholder("person", "Alice Examplova")
    U = PM.placeholder("username", "abc")
    UA = PM.placeholder("username", "aexamplo")
    seed_msg = 'Rule {"account": "abc"} and {"account": "aexamplo"}; Alice Examplova approved.'
    SCRIPT["fn"] = lambda body: {"content": "ok", "items": [{"kind": "message", "text": "ok"}]}
    for u in (url_warm, url_fresh):   # both relays learn the same placeholders (rev) from the request
        post(u, "/openai/v1/responses", {"model": "g", "input": seed_msg})
    cases = [
        ("valid compact", json.dumps({"account": U, "query": f"rules of {U}", "note": f"for {P}'s team"},
                                     separators=(",", ":"))),
        ("invalid JSON (cut)", '{"account":"%s","note":"for %s\'s te' % (UA, P)),
        ("long 300 kB", json.dumps({"account": UA, "query": "x " * 150000 + f"rules of {UA} for {P}"},
                                   separators=(",", ":"))),
    ]
    secrets = ["abc", "Examplova", "aexamplo"]
    for cid, args in cases:
        for stream in (False, True):
            SCRIPT["fn"] = lambda body, a=args: {"items": [{"kind": "function_call", "name": "rucio_rules", "arguments": a}]}
            n0 = len(BODIES)
            st, res = post(url_warm, "/openai/v1/responses", {"model": "g", "input": seed_msg, "stream": stream})
            _, got_args, _, final = client_view_resp(st, res, stream)
            a = got_args[0] if got_args else ""
            valid_in = RC.is_json(args)
            ok = ("abc" in a or "aexamplo" in a) and "user_" not in a and "Person-" not in a and \
                (RC.is_json(a) if valid_in else True)
            record("R4-args", "client view, %s, %s" % (cid, "stream" if stream else "plain"), ["PASS"] if ok else ["BREAK"],
                   "" if ok else "client args: " + a[:120])
        # re-send: LangChain parses the arguments and serialises them again (json.dumps default separators)
        if not RC.is_json(a):
            resent_args = a
        else:
            resent_args = json.dumps(json.loads(a))
        hist = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": seed_msg}]},
                {"type": "function_call", "call_id": "call_0", "name": "rucio_rules", "arguments": resent_args},
                {"type": "function_call_output", "call_id": "call_0", "output": "[]"}]
        SCRIPT["fn"] = lambda body: {"items": [{"kind": "message", "text": "ok"}]}
        for tag, u in (("warm relay", url_warm), ("fresh relay", url_fresh)):
            n0 = len(BODIES)
            post(u, "/openai/v1/responses", {"model": "g", "input": hist})
            raw = BODIES[n0][1]
            fc = [it for it in json.loads(raw)["input"] if it.get("type") == "function_call"][0]["arguments"]
            lk = leaked(json.dumps({"a": fc}), secrets)
            record("R4-args", "re-send %s, %s" % (cid, tag), ["LEAK"] if lk else ["PASS"],
                   ("reached upstream: " + ", ".join(lk)) if lk else ("byte-identical to model output" if fc == args
                                                                     else "re-masked (not byte-identical)"))


def r5_large(url):
    line = 'rule %d account=aexamplo owner "Alice Examplova" mail alice.examplova@example.org /afs/cern.ch/user/a/aexamplo\n'
    big = "".join(line % i for i in range(20000))
    SCRIPT["fn"] = lambda body: {"content": "ok", "items": [{"kind": "message", "text": "ok"}]}
    n0 = len(BODIES)
    t0 = time.time()
    st, _ = post(url, "/aigw/v1/chat/completions", {"model": "k", "messages": [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": big}]}, timeout=300)
    dt = time.time() - t0
    lk = leaked(BODIES[n0][1], PROBE_SECRETS) if len(BODIES) > n0 else ["no upstream request"]
    record("R5-large", "%.1f MB tool output" % (len(big) / 1e6), ["LEAK"] if lk else ["PASS"],
           ("reached upstream: " + ", ".join(lk)) if lk else "relay round trip %.1f s" % dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError("relay_cases timeout")))
    signal.alarm(900)
    RC.build_lists()
    PM = RC.new_masker()   # same synthetic lists and key as the relay: computes the placeholders the model "writes"
    up_port = free_port()
    threading.Thread(target=run_upstream, args=(up_port,), daemon=True).start()
    try:
        _, warm = start_relay(up_port, "warm")
        _, fresh_a = start_relay(up_port, "fresh_a")
        r1_fields(warm)
        r3_client(warm, PM)
        _, fresh_b = start_relay(up_port, "fresh_b")
        r2_resend(warm, fresh_b, PM)
        _, fresh_c = start_relay(up_port, "fresh_c")
        r4_args(warm, fresh_c, PM)
        r5_large(fresh_a)
    finally:
        stop_all()
    summ = collections.OrderedDict()
    for r in RESULTS:
        c = summ.setdefault(r["group"], collections.Counter())
        c["tried"] += 1
        for lab in r["labels"]:
            c[lab] += 1
        print("%-6s %-10s %-55s %s" % ("/".join(r["labels"]), r["group"], r["id"], r["detail"]))
    print("\nSUMMARY")
    for g, c in summ.items():
        print("  %-10s LEAK %2d  BREAK %2d  PASS %2d  / %2d" % (g, c["LEAK"], c["BREAK"], c["PASS"], c["tried"]))
    print("relays stopped:", all(p.poll() is not None for p in RELAYS), "| upstream requests:", len(BODIES))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(RESULTS, f, indent=1)


if __name__ == "__main__":
    main()
