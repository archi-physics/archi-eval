"""Integration tests: real langchain-openai 1.1.10 / openai 2.20.0 clients -> relay -> mock upstream.

Every check compares what the client gets through the relay (mock in "masked" mode: the model only
ever sees and writes placeholders) with what the same client gets from the mock directly ("direct"
mode: the same scripted model output with the real values), i.e. as if no masking happened.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
import uuid
import urllib.error
import urllib.request
from typing import Any, List

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import openai  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import fake_masker  # noqa: E402
import harness as H  # noqa: E402

P = fake_masker.BY_KEY
DS_A, DS_B = "/FakeData/Run2099A/RAW", "/FakeData/Run2099B/RAW"
SYS = ("You are the CMS data-operations assistant. Escalations go to Bob Fakeman <bob.fakeman@example.org>. "
       "[scenario:%s]")
USER = ("Who owns the dataset? The catalog lists Alice Examplova (aexamplo, alice.examplova@example.org), "
        "DN %s; also ask zoë fictiva or the service account cmsfakeprod." % P["P1"]["dn"])

RESPONSES_SCENARIOS = ["plain", "split", "tool_one", "tool_parallel", "refusal", "reasoning_text", "annotated"]
CHAT_SCENARIOS = ["plain", "split", "tool_parallel", "refusal", "reasoning_text"]


class Verdict(BaseModel):
    verdict: str
    score: int
    rationale: str


def conv(scen: str) -> list:
    return [SystemMessage(SYS % scen), HumanMessage(USER)]


def tool_result(tc: dict) -> str:
    """What Archi's tools would return: JSON with real values (both ensure_ascii forms)."""
    if tc["name"] == "lookup_user":
        return json.dumps({"user": tc["args"]["user"], "name": "Alice Examplova", "email": "alice.examplova@example.org",
                           "dn": P["P1"]["dn"], "manager": "Carlos Fictorio", "peers": ["bfakeman", "zfictiva"]})
    if tc["name"] == "find_owner":
        return json.dumps({"dataset": tc["args"]["dataset"], "owner": "aexamplo", "backup": "Bob Fakeman",
                           "backup_dn": P["P2"]["dn"], "contact": "Zoë Fictiva"}, ensure_ascii=False)
    if tc["name"] == "get_quota":
        return json.dumps({"user": tc["args"]["user"], "quota_tb": 12.5, "used_tb": 3.1})
    return json.dumps({"ok": True})


def both(make, msgs: list, stream: bool, **kw: Any):
    h = H.get()
    relay_base = h.relay_openai() if make is H.responses_llm else h.relay_aigw()
    d = make(h.direct(), stream, **kw).invoke(msgs)
    r = make(relay_base, stream, **kw).invoke(msgs)
    return d, r


# ------------------------------------------------------------------------------------------
# Responses API (gpt-6 path)
# ------------------------------------------------------------------------------------------
def test_responses_equal_direct_stream_and_nonstream() -> None:
    for scen in RESPONSES_SCENARIOS:
        sem = {}
        for stream in (True, False):
            d, r = both(H.responses_llm, conv(scen), stream)
            H.assert_same(H.msg_dict(d), H.msg_dict(r), "responses %s stream=%s direct vs relay" % (scen, stream))
            sem[stream] = H.semantic(r)
        H.assert_same(sem[True], sem[False], "responses %s relay stream vs non-stream" % scen)
    # sanity: the content really carried real values and tool calls
    d, r = both(H.responses_llm, conv("tool_parallel"), True)
    assert [tc["name"] for tc in r.tool_calls] == ["lookup_user", "get_dn"]
    assert r.tool_calls[1]["args"]["dn"] == P["P3"]["dn"] and r.tool_calls[0]["args"] == {"user": "bfakeman"}
    reasoning = [b for b in r.content if b.get("type") == "reasoning"]
    assert reasoning and reasoning[0]["encrypted_content"].startswith("gAAAAAB")
    assert "Zoë Fictiva" in reasoning[0]["summary"][0]["text"]
    assert r.usage_metadata["output_token_details"]["reasoning"] == 64


def test_responses_raw_sdk_events_and_accumulator() -> None:
    h = H.get()
    for scen in ("split", "tool_parallel", "reasoning_text", "annotated", "refusal"):
        outs = {}
        for name, base in (("direct", h.direct()), ("relay", h.relay_openai())):
            cl = openai.OpenAI(base_url=base, api_key=H.DUMMY_KEY, max_retries=0)
            kw = dict(model="gpt-6-luna", instructions=SYS % scen, input=USER,
                      reasoning={"effort": "low", "summary": "auto"}, include=["reasoning.encrypted_content"],
                      store=False)
            evs = [e.model_dump() for e in cl.responses.create(stream=True, **kw)]
            with cl.responses.stream(**kw) as s:  # the SDK's own accumulator over the same events
                for _ in s:
                    pass
                final = s.get_final_response().model_dump()
            outs[name] = (evs, final)
        (de, df), (re_, rf) = outs["direct"], outs["relay"]
        H.assert_same(df, rf, "responses.stream final response %s" % scen)
        assert [e["sequence_number"] for e in re_] == list(range(len(re_))), scen

        def nondelta(evs):
            return [{k: v for k, v in e.items() if k not in ("sequence_number", "obfuscation")}
                    for e in evs if not e["type"].endswith(".delta")]

        H.assert_same(nondelta(de), nondelta(re_), "non-delta events %s" % scen)

        def texts(evs):
            acc = {}
            for e in evs:
                if e["type"].endswith(".delta"):
                    k = "%s|%s|%s|%s" % (e["type"], e.get("output_index"), e.get("content_index"), e.get("summary_index"))
                    acc[k] = acc.get(k, "") + e["delta"]
            return acc

        H.assert_same(texts(de), texts(re_), "streamed texts %s" % scen)
        n_delta_relay = sum(1 for e in re_ if e["type"].endswith(".delta"))
        assert n_delta_relay == len(texts(de)), (scen, n_delta_relay)  # one delta per text
        blob = json.dumps(re_, ensure_ascii=False)
        for _, ph in fake_masker.placeholders():
            assert ph not in blob, (scen, ph)


def test_responses_structured_output_judge() -> None:
    payload = json.dumps({"question": "Who owns %s?" % DS_A,
                          "answer": "Alice Examplova (alice.examplova@example.org) owns it; contact Zoë Fictiva.",
                          "gold": {"owner": "aexamplo", "dn": P["P1"]["dn"], "contact": "zfictiva"}})
    msgs = [SystemMessage(SYS % "judge"), HumanMessage(payload)]
    for stream in (True, False):
        h = H.get()
        res = {}
        for name, base in (("direct", h.direct()), ("relay", h.relay_openai())):
            llm = H.responses_llm(base, stream, tools=False).with_structured_output(
                Verdict, method="json_schema", include_raw=True)
            res[name] = llm.invoke(msgs)
        d, r = res["direct"], res["relay"]
        assert r["parsing_error"] is None and d["parsing_error"] is None
        assert r["parsed"] == d["parsed"], (r["parsed"], d["parsed"])
        assert "Alice Examplova <alice.examplova@example.org>" in r["parsed"].rationale
        H.assert_same(H.msg_dict(d["raw"]), H.msg_dict(r["raw"]), "judge raw stream=%s" % stream)


def _agent_turns(make, scen: str, stream: bool, base: str, **kw: Any) -> List[Any]:
    llm = make(base, stream, **kw)
    msgs = conv(scen)
    ai1 = llm.invoke(msgs)
    msgs2 = msgs + [ai1] + [ToolMessage(tool_result(tc), tool_call_id=tc["id"]) for tc in ai1.tool_calls]
    ai2 = llm.invoke(msgs2)
    return [ai1, ai2]


def test_responses_multiturn_history_resend() -> None:
    """History resend under every LangChain output_version (they rebuild the input items differently)."""
    h = H.get()
    for ov, stream in [(None, True), (None, False), ("v0", True), ("v0", False), ("responses/v1", True),
                       ("v1", True), ("v1", False)]:
        kw = {} if ov is None else {"output_version": ov}
        before = len(h.log_records())
        d = _agent_turns(H.responses_llm, "agent", stream, h.direct(), **kw)
        r = _agent_turns(H.responses_llm, "agent", stream, h.relay_openai(), **kw)
        for i in range(2):
            H.assert_same(H.msg_dict(d[i]), H.msg_dict(r[i]), "agent turn %d stream=%s output_version=%s"
                          % (i + 1, stream, ov))
        assert len(r[0].tool_calls) == 2 and "Bob Fakeman" in H.semantic(r[1])["text"]
        recs = h.log_records()[before:]
        turn2 = [x for x in recs if x["route"] == "openai/responses" and x["n_input"] and x["n_input"] > 2][-1]
        assert turn2["cache_hits"] > 0, turn2  # resent system/user/tool strings come from the cache
        assert turn2["seed_hits"] > 0, turn2  # resent model outputs come back byte-for-byte
    viol = [v for v in h.mock_state()["violations"] if v["scenario"] == "agent"]
    assert viol == [], viol


def test_responses_previous_response_id() -> None:
    h = H.get()
    for stream in (True, False):
        before = len(h.log_records())
        d = _agent_turns(H.responses_llm, "agent", stream, h.direct(), use_previous_response_id=True)
        r = _agent_turns(H.responses_llm, "agent", stream, h.relay_openai(), use_previous_response_id=True)
        for i in range(2):
            H.assert_same(H.msg_dict(d[i]), H.msg_dict(r[i]), "prev-id agent turn %d stream=%s" % (i + 1, stream))
        recs = [x for x in h.log_records()[before:] if x["route"] == "openai/responses"]
        assert [x["previous_response_id"] for x in recs] == [False, True], recs
        assert recs[1]["n_input"] == 2  # only the two tool results are sent with previous_response_id


def _pax_history() -> list:
    return [SystemMessage(SYS % "shortuser"), HumanMessage("Who owns %s, and is their quota OK?" % DS_B),
            AIMessage(content="", tool_calls=[{"name": "get_owner", "args": {"dataset": DS_B}, "id": "call_seed_1"}]),
            ToolMessage(json.dumps({"dataset": DS_B, "owner": "pax", "site": "T2_XX_Fake"}), tool_call_id="call_seed_1")]


def _pax_run(make, stream: bool, base: str) -> List[Any]:
    llm = make(base, stream)
    hist = _pax_history()
    ai1 = llm.invoke(hist)
    hist2 = hist + [ai1, ToolMessage(tool_result(ai1.tool_calls[0]), tool_call_id=ai1.tool_calls[0]["id"])]
    ai2 = llm.invoke(hist2)
    return [ai1, ai2]


def test_short_username_placeholder_survives_two_turns() -> None:
    """Spec addition: a 3-letter username the FakeMasker does not re-mask in free text keeps its placeholder
    when the client resends the model's own output (seeded mask cache, exact and normalized-JSON keys)."""
    h = H.get()
    ph = P["P4"]["ph_username"]
    for make in (H.responses_llm, H.chat_llm):
        for stream in (True, False):
            st0 = h.mock_state()
            n0 = len(st0["violations"])
            c0 = st0["checked"]
            base = h.relay_openai() if make is H.responses_llm else h.relay_aigw()
            d = _pax_run(make, stream, h.direct())
            r = _pax_run(make, stream, base)
            for i in range(2):
                H.assert_same(H.msg_dict(d[i]), H.msg_dict(r[i]), "pax %s turn %d stream=%s"
                              % (make.__name__, i + 1, stream))
            text1 = H.semantic(r[0])["text"]
            assert "is pax (Pia Axelsson-Fake)" in text1 and r[0].tool_calls[0]["args"] == {"user": "pax"}, text1
            st = h.mock_state()
            assert st["violations"][n0:] == [], st["violations"][n0:]
            # the mock compared the resent text and arguments byte-for-byte with its turn-1 output,
            # which holds the placeholder `ph` (not "pax")
            assert st["checked"] >= c0 + 2, (st["checked"], c0)
    assert ph.startswith("user_")
    assert not [x for x in h.mock_state()["leaks"] if x["label"] == "P4.username"]


# ------------------------------------------------------------------------------------------
# Chat Completions (a Kimi-like model via the /aigw gateway route)
# ------------------------------------------------------------------------------------------
def test_chat_equal_direct_stream_and_nonstream() -> None:
    h = H.get()
    for scen in CHAT_SCENARIOS:
        sem = {}
        for stream in (True, False):
            d, r = both(H.chat_llm, conv(scen), stream)
            H.assert_same(H.msg_dict(d), H.msg_dict(r), "chat %s stream=%s direct vs relay" % (scen, stream))
            sem[stream] = H.semantic(r)
        H.assert_same(sem[True], sem[False], "chat %s relay stream vs non-stream" % scen)
    # the relay never asks the gateway to stream
    reqs = [q for q in h.mock_state()["requests"] if q["mode"] == "masked" and q["api"] == "chat"]
    assert reqs and not any(q["stream"] or q["stream_options"] for q in reqs)
    # spec form: stream_options={"include_usage": True} passed to ChatOpenAI
    d, r = both(H.chat_llm, conv("tool_parallel"), True, stream_usage=None,
                model_kwargs={"stream_options": {"include_usage": True}})
    H.assert_same(H.msg_dict(d), H.msg_dict(r), "chat stream_options include_usage")
    assert r.usage_metadata and r.usage_metadata["output_tokens"] == 120


def test_chat_raw_sdk_reasoning_content_and_tool_calls() -> None:
    h = H.get()
    for scen in ("split", "tool_parallel", "refusal"):
        got = {}
        for name, base in (("direct", h.direct()), ("relay", h.relay_aigw())):
            cl = openai.OpenAI(base_url=base, api_key=H.DUMMY_KEY, max_retries=0)
            acc = {"content": "", "reasoning_content": "", "refusal": "", "tools": {}, "finish": None, "usage": None,
                   "ids": set(), "fp": set()}
            for ch in cl.chat.completions.create(model="kimi-k2-mock", stream=True, stream_options={"include_usage": True},
                                                  messages=[{"role": "system", "content": SYS % scen},
                                                            {"role": "user", "content": USER}]):
                acc["ids"].add(ch.id)
                acc["fp"].add(ch.system_fingerprint)
                if ch.usage:
                    acc["usage"] = ch.usage.model_dump()
                for c in ch.choices:
                    dl = c.delta
                    acc["content"] += dl.content or ""
                    acc["refusal"] += dl.refusal or ""
                    acc["reasoning_content"] += getattr(dl, "reasoning_content", None) or ""
                    for tc in dl.tool_calls or []:
                        t = acc["tools"].setdefault(tc.index, {"id": None, "name": "", "args": ""})
                        t["id"] = t["id"] or tc.id
                        t["name"] += (tc.function.name or "") if tc.function else ""
                        t["args"] += (tc.function.arguments or "") if tc.function else ""
                    if c.finish_reason:
                        acc["finish"] = c.finish_reason
            acc["ids"], acc["fp"] = sorted(acc["ids"]), sorted(acc["fp"])
            acc["tools"] = [acc["tools"][k] for k in sorted(acc["tools"])]
            got[name] = acc
        H.assert_same(got["direct"], got["relay"], "raw chat stream %s" % scen)
        if scen == "split":
            assert "Zoë Fictiva" in got["relay"]["reasoning_content"]


def test_chat_structured_output_judge() -> None:
    payload = json.dumps({"answer": "Alice Examplova owns it", "gold": {"owner": "aexamplo"}})
    msgs = [SystemMessage(SYS % "judge"), HumanMessage(payload)]
    h = H.get()
    for stream in (True, False):
        res = {}
        for name, base in (("direct", h.direct()), ("relay", h.relay_aigw())):
            llm = H.chat_llm(base, stream, tools=False).with_structured_output(
                Verdict, method="json_schema", include_raw=True)
            res[name] = llm.invoke(msgs)
        d, r = res["direct"], res["relay"]
        assert r["parsing_error"] is None and r["parsed"] == d["parsed"], (r, d)
        H.assert_same(H.msg_dict(d["raw"]), H.msg_dict(r["raw"]), "chat judge raw stream=%s" % stream)


def test_chat_multiturn_history_resend() -> None:
    h = H.get()
    for stream in (True, False):
        d = _agent_turns(H.chat_llm, "agent", stream, h.direct())
        r = _agent_turns(H.chat_llm, "agent", stream, h.relay_aigw())
        for i in range(2):
            H.assert_same(H.msg_dict(d[i]), H.msg_dict(r[i]), "chat agent turn %d stream=%s" % (i + 1, stream))
    viol = [v for v in h.mock_state()["violations"] if v["scenario"] == "agent"]
    assert viol == [], viol


# ------------------------------------------------------------------------------------------
# errors, broken streams, gateway quirks
# ------------------------------------------------------------------------------------------
def _outcome(fn) -> Any:
    try:
        return ("ok", fn())
    except Exception as e:  # noqa: BLE001
        return ("raise", e)


def test_upstream_errors_pass_through() -> None:
    h = H.get()
    for make in (H.responses_llm, H.chat_llm):
        base_r = h.relay_openai() if make is H.responses_llm else h.relay_aigw()
        for scen in ("err400", "err429", "err500"):
            for stream in (True, False):
                d = _outcome(lambda: make(h.direct(), stream).invoke(conv(scen)))
                r = _outcome(lambda: make(base_r, stream).invoke(conv(scen)))
                assert d[0] == r[0] == "raise", (scen, d, r)
                de, rexc = d[1], r[1]
                assert type(de) is type(rexc), (scen, type(de), type(rexc))
                assert rexc.status_code == de.status_code and rexc.message == de.message, (rexc, de)
                assert rexc.body == de.body and rexc.request_id == de.request_id == "req_mock_%d" % de.status_code
                assert "aexamplo" in rexc.message  # un-masked on the way back
                hd = rexc.response.headers  # retry hints reach the SDK unchanged
                assert hd.get("x-should-retry") == "false" and hd.get("retry-after") == "1", dict(hd)


def test_midstream_error_and_drop() -> None:
    h = H.get()
    # upstream sends an OpenAI `error` event mid-stream: same outcome class as without the relay
    d = _outcome(lambda: H.responses_llm(h.direct(), True).invoke(conv("midstream_error")))
    r = _outcome(lambda: H.responses_llm(h.relay_openai(), True).invoke(conv("midstream_error")))
    assert d[0] == r[0] == "ok", (d, r)  # LangChain ignores an `error` event: partial message, no exception
    if d[0] == "ok":
        dt, rt = H.semantic(d[1])["text"], H.semantic(r[1])["text"]
        assert dt.startswith("Partial answer about ") and rt.startswith("Partial answer about "), (dt, rt)
        assert d[1].usage_metadata is None and r[1].usage_metadata is None
    # upstream connection dropped mid-stream: the client gets an exception in both cases
    d = _outcome(lambda: H.responses_llm(h.direct(), True).invoke(conv("midstream_drop")))
    r = _outcome(lambda: H.responses_llm(h.relay_openai(), True).invoke(conv("midstream_drop")))
    assert d[0] == "raise" and r[0] == "raise", (d, r)
    assert isinstance(r[1], openai.APIError), type(r[1])


def test_gateway_ignoring_stream_flag() -> None:
    h = H.get()
    d = H.responses_llm(h.direct(), False).invoke(conv("nostream_json"))
    r = H.responses_llm(h.relay_openai(), True).invoke(conv("nostream_json"))
    H.assert_same(H.semantic(d), H.semantic(r), "synthesized stream vs direct non-stream")


def test_gzip_from_upstream() -> None:
    h = H.get()
    raw = urllib.request.urlopen(urllib.request.Request(
        h.direct() + "/responses", method="POST", headers={"Accept-Encoding": "gzip"},
        data=json.dumps({"model": "m", "input": "[scenario:gzip]"}).encode()), timeout=10)
    assert raw.headers.get("Content-Encoding") == "gzip"  # the mock really compresses
    for make in (H.responses_llm, H.chat_llm):
        for stream in (True, False):
            d, r = both(make, conv("gzip"), stream)
            H.assert_same(H.msg_dict(d), H.msg_dict(r), "gzip %s stream=%s" % (make.__name__, stream))


def test_upstream_unreachable_and_unconfigured() -> None:
    dead = H.free_port()  # nothing listens there
    _, url = H.extra_relay({"RELAY_UPSTREAM_OPENAI": "http://127.0.0.1:%d/v1" % dead, "RELAY_UPSTREAM_AIGW": ""})
    try:
        for stream in (True, False):
            e = _outcome(lambda: H.responses_llm(url + "/openai/v1", stream).invoke(conv("plain")))
            assert e[0] == "raise" and isinstance(e[1], openai.InternalServerError), e
            assert e[1].status_code == 502 and "upstream request failed" in e[1].message, e[1]
            e = _outcome(lambda: H.chat_llm(url + "/aigw/v1", stream).invoke(conv("plain")))
            assert e[0] == "raise" and isinstance(e[1], openai.APIStatusError) and e[1].status_code == 503, e
    finally:
        H.stop_extra()


def test_large_history_list_tool_output_and_cache() -> None:
    h = H.get()
    rows = [{"user": "aexamplo", "name": "Alice Examplova", "email": "alice.examplova@example.org",
             "dn": P["P1"]["dn"], "peer": "Zoë Fictiva", "i": i} for i in range(12000)]
    big = json.dumps({"rows": rows})  # ensure_ascii form, ~2.5 MB
    msgs = conv("plain") + [
        AIMessage(content="", tool_calls=[{"name": "find_owner", "args": {"dataset": DS_A}, "id": "call_big_1"}]),
        ToolMessage(big, tool_call_id="call_big_1"),
        AIMessage(content="", tool_calls=[{"name": "lookup_user", "args": {"user": "bfakeman"}, "id": "call_big_2"}]),
        ToolMessage([{"type": "text", "text": "Owner Alice Examplova (aexamplo)"},
                     {"type": "text", "text": "Backup bob.fakeman@example.org, DN %s" % P["P2"]["dn"]}],
                    tool_call_id="call_big_2"),
        HumanMessage("Summarize for Carlos Fictorio."),
    ]
    for make in (H.responses_llm, H.chat_llm):
        base = h.relay_openai() if make is H.responses_llm else h.relay_aigw()
        ref = H.msg_dict(make(h.direct(), True).invoke(msgs))
        times = []
        for _ in range(2):
            before = len(h.log_records())
            t0 = time.time()
            got = H.msg_dict(make(base, True).invoke(msgs))
            times.append(time.time() - t0)
            H.assert_same(ref, got, "large history %s" % make.__name__)
            rec = h.log_records()[before:][-1]
            assert rec["req_bytes"] > 2_000_000 and rec["masked"]["person"] >= 24000, rec
        assert rec["cache_misses"] == 0 and rec["cache_hits"] > 0, rec  # second pass: all from the cache
    leaks = h.mock_state()["leaks"]
    assert leaks == [], leaks[:3]


def test_client_disconnect_cancels_upstream() -> None:
    import httpx
    h = H.get()
    aborted0 = h.mock_state()["aborted"]
    n0 = len(h.log_records())
    body = {"model": "gpt-6-luna", "input": "[scenario:slow:40] hello", "stream": True}
    with httpx.Client(timeout=30) as c:
        with c.stream("POST", h.relay_openai() + "/responses", json=body,
                      headers={"Authorization": "Bearer " + H.DUMMY_KEY}) as r:
            assert r.status_code == 200
            next(r.iter_raw())  # the first events arrive, then we hang up
    t0 = time.time()
    gone = []
    while time.time() - t0 < 30:
        gone = [x for x in h.log_records()[n0:] if x.get("client_disconnected")]
        if gone and h.mock_state()["aborted"] > aborted0:
            break
        time.sleep(0.5)
    assert gone, "relay did not log the disconnect"
    assert h.mock_state()["aborted"] > aborted0, "upstream stream was not closed"


def test_masker_failure_fails_closed() -> None:
    """A masker exception never lets unmasked text through: 500 before the stream starts, an error
    event (openai.APIError) after it started. The log keeps the exception type and line only."""
    h = H.get()
    _, url = H.extra_relay({"RELAY_MASKER": "tests.exploding_masker:ExplodingMasker",
                            "RELAY_UPSTREAM_OPENAI": h.mock_url + "/masked/v1",
                            "RELAY_UPSTREAM_AIGW": h.mock_url + "/masked/v1"})
    try:
        n_up = len(h.mock_state()["requests"])
        bad = [SystemMessage(SYS % "plain"), HumanMessage("Alice Examplova says [explode-mask]")]
        for make, base in ((H.responses_llm, url + "/openai/v1"), (H.chat_llm, url + "/aigw/v1")):
            for stream in (True, False):
                e = _outcome(lambda: make(base, stream).invoke(bad))
                assert e[0] == "raise" and isinstance(e[1], openai.InternalServerError), e
        assert len(h.mock_state()["requests"]) == n_up  # nothing reached the upstream
        for make, base in ((H.responses_llm, url + "/openai/v1"), (H.chat_llm, url + "/aigw/v1")):
            for stream in (True, False):
                e = _outcome(lambda: make(base, stream).invoke(conv("explode")))
                assert e[0] == "raise" and isinstance(e[1], openai.APIError), (make.__name__, stream, e)
        assert H.http_json(url + "/healthz") == {"ok": True}
        log = open(os.path.join(H.OUT_DIR, "relay_extra.jsonl"), encoding="utf-8").read()
        recs = [json.loads(x) for x in log.splitlines() if x.strip()]
        errs = [r["error"] for r in recs if r.get("error")]
        assert len(errs) == 8 and all(e["type"] == "ValueError" and isinstance(e["line"], int) for e in errs), errs
        assert "on purpose" not in log and "explode" not in log
    finally:
        H.stop_extra()


def test_models_404_health_stats() -> None:
    h = H.get()
    ids = [m.id for m in openai.OpenAI(base_url=h.relay_openai(), api_key=H.DUMMY_KEY).models.list()]
    assert ids == ["gpt-6-luna", "kimi-k2-mock"]
    for path in ("/openai/v1/embeddings", "/openai/v1/responses/resp_x", "/nope/v1/responses", "/openai/v2/models"):
        try:
            urllib.request.urlopen(urllib.request.Request(h.relay_url + path, data=b"{}", method="POST"), timeout=5)
            raise AssertionError("expected 404 for " + path)
        except urllib.error.HTTPError as e:
            assert e.code in (404, 405), (path, e.code)
    assert H.http_json(h.relay_url + "/healthz") == {"ok": True}
    st = h.relay_stats()
    assert st["requests"]["requests"] > 10 and "cache" in st and st["masked"]["person"] > 0


# ------------------------------------------------------------------------------------------
# concurrency and keep-alive
# ------------------------------------------------------------------------------------------
def test_concurrency_50_streams() -> None:
    h = H.get()
    ref_r = H.msg_dict(H.responses_llm(h.direct(), True).invoke(conv("conc")))
    ref_c = H.msg_dict(H.chat_llm(h.direct(), True).invoke(conv("conc")))

    async def go():
        rl, cl = H.responses_llm(h.relay_openai(), True), H.chat_llm(h.relay_aigw(), True)
        jobs = [rl.ainvoke(conv("conc")) for _ in range(25)] + [cl.ainvoke(conv("conc")) for _ in range(25)]
        return await asyncio.gather(*jobs)

    t0 = time.time()
    outs = H.run_async(go())
    dt = time.time() - t0
    for i, m in enumerate(outs):
        H.assert_same(ref_r if i < 25 else ref_c, H.msg_dict(m), "concurrent result %d" % i)
    assert dt < 15, dt  # each upstream call takes >= 1.5 s; 50 sequential calls would take > 75 s


def test_keepalive_slow_upstreams_60s() -> None:
    """Relay withholds deltas / waits on a slow upstream; SSE comments every 10 s keep a client with a
    15 s read timeout alive. Without them the same client times out (checked on the direct path)."""
    h = H.get()

    async def run(make, base, scen, timeout, stream=True):
        try:
            return ("ok", await make(base, stream, timeout=timeout).ainvoke(conv(scen)))
        except Exception as e:  # noqa: BLE001
            return ("raise", e)

    async def go():
        return await asyncio.gather(
            run(H.responses_llm, h.relay_openai(), "slow:60", 15),       # 0 deltas spread over 60 s
            run(H.responses_llm, h.direct(), "slow:60", 120),            # 1 reference
            run(H.responses_llm, h.relay_openai(), "slowstart:25", 15),  # 2 upstream headers after 25 s
            run(H.responses_llm, h.direct(), "slowstart:25", 15),        # 3 direct: times out
            run(H.chat_llm, h.relay_aigw(), "slow:60", 15),              # 4 gateway answers after 60 s
            run(H.chat_llm, h.direct(), "slow:60", 120),                 # 5 reference
            run(H.chat_llm, h.relay_aigw(), "slowerr:15", 15),           # 6 HTTP 500 after commit
            run(H.responses_llm, h.relay_openai(), "slowerr:15", 15),    # 7 HTTP 500 after commit
            run(H.responses_llm, h.relay_openai(), "fastlong:25", 15),   # 8 deltas every ~15 ms for 25 s
            run(H.responses_llm, h.direct(), "fastlong:25", 120),        # 9 reference
        )

    before = len(h.log_records())
    t0 = time.time()
    res = H.run_async(go())
    assert time.time() - t0 >= 55
    for i in (0, 2, 4, 8):
        assert res[i][0] == "ok", (i, res[i])
    H.assert_same(H.msg_dict(res[9][1]), H.msg_dict(res[8][1]), "fastlong responses relay vs direct")
    H.assert_same(H.msg_dict(res[1][1]), H.msg_dict(res[0][1]), "slow responses relay vs direct")
    H.assert_same(H.msg_dict(res[5][1]), H.msg_dict(res[4][1]), "slow chat relay vs direct")
    assert res[3][0] == "raise" and isinstance(res[3][1], openai.APITimeoutError), res[3]
    for i in (6, 7):
        assert res[i][0] == "raise" and isinstance(res[i][1], openai.APIError), (i, res[i])
        assert "aexamplo" in str(res[i][1]), res[i][1]  # upstream error message, un-masked
    recs = [x for x in h.log_records()[before:] if x["keepalives"]]
    assert recs and max(x["keepalives"] for x in recs) >= 5, recs


# ------------------------------------------------------------------------------------------
# relay-side retries once the client stream is committed
# ------------------------------------------------------------------------------------------
def _nonce() -> str:
    return uuid.uuid4().hex[:12]


def flaky_conv(spec: str, nonce: str, scen: str = "flaky") -> list:
    tag = scen + (":" + spec if spec else "")
    return [SystemMessage(SYS % tag), HumanMessage(USER + " [nonce:%s]" % nonce)]


async def _arun(make, base: str, msgs: list, timeout: Any = None, stream: bool = True, **kw: Any):
    try:
        return ("ok", await make(base, stream, timeout=timeout, **kw).ainvoke(msgs))
    except Exception as e:  # noqa: BLE001
        return ("raise", e)


def _flaky_refs(stream: bool = True) -> dict:
    """What the client gets when the flaky upstream answers at once (no failure), without the relay."""
    h = H.get()
    return {make: H.msg_dict(make(h.direct(), stream).invoke(flaky_conv("0:0:500", _nonce())))
            for make in (H.responses_llm, H.chat_llm)}


def test_relay_retries_after_commit_default_backoff() -> None:
    """A slow upstream (12 s, after the 10 s commit) fails twice with HTTP 500: the relay retries after
    3 s and 10 s, keeps a 15 s-timeout client alive meanwhile, and the client gets the normal answer."""
    h = H.get()
    refs = _flaky_refs()
    n1, n2 = _nonce(), _nonce()
    before = len(h.log_records())

    async def go():
        return await asyncio.gather(
            _arun(H.responses_llm, h.relay_openai(), flaky_conv("2:12:500", n1), timeout=15),
            _arun(H.chat_llm, h.relay_aigw(), flaky_conv("2:12:500", n2), timeout=15))

    t0 = time.time()
    res = H.run_async(go())
    dt = time.time() - t0
    for (st, val), make in zip(res, (H.responses_llm, H.chat_llm)):
        assert st == "ok", (make.__name__, val)
        H.assert_same(refs[make], H.msg_dict(val), "retried %s" % make.__name__)
    att = h.mock_state()["attempts"]
    assert att.get("masked|responses|" + n1) == 3 and att.get("masked|chat|" + n2) == 3, att
    recs = [r for r in h.log_records()[before:] if r["retries"]]
    assert len(recs) == 2, recs
    for r in recs:
        assert r["retries"] == 2 and r["retry_causes"] == {"http_500": 2} and r["retry_wait_ms"] == 13000, r
        assert r["keepalives"] >= 3 and r["status"] == 200 and r["upstream_status"] == 200, r
    assert 36 <= dt < 50, dt


def test_relay_retry_rules_fast_relay() -> None:
    """Retry rules on a relay with a 2 s commit, 4 s upstream read timeout and 0.5 s / 1 s backoff:
    Retry-After <= 30 s honoured (else backoff), 429/5xx/drop/timeout retried, at most 2 retries,
    x-should-retry: false and 400 not retried, Responses retried only while no event reached the client."""
    h = H.get()
    _, url = H.extra_relay({"RELAY_UPSTREAM_OPENAI": h.mock_url + "/masked/v1",
                            "RELAY_UPSTREAM_AIGW": h.mock_url + "/masked/v1", "RELAY_KEEPALIVE_S": "2",
                            "RELAY_UPSTREAM_TIMEOUT_S": "4", "RELAY_RETRY_BACKOFF_S": "0.5,1"})
    try:
        refs = _flaky_refs()
        bases = {H.responses_llm: url + "/openai/v1", H.chat_llm: url + "/aigw/v1"}
        apis = {H.responses_llm: "responses", H.chat_llm: "chat"}
        # (spec, outcome, upstream attempts, relay retries, relay wait ms)
        cases = [("1:3:429:2", "ok", 2, 1, 2000),     # Retry-After 2 s honoured
                 ("1:3:429:45", "ok", 2, 1, 500),     # Retry-After > 30 s: backoff instead
                 ("3:3:503", "raise", 3, 2, 1500),    # retries exhausted: in-stream error
                 ("1:3:drop", "ok", 2, 1, 500),       # connection dropped without a response
                 ("1:6:hang", "ok", 2, 1, 500),       # upstream read timeout (4 s)
                 ("1:3:500x", "raise", 1, 0, 0),      # x-should-retry: false (as the SDK)
                 ("1:3:400", "raise", 1, 0, 0)]       # not retryable
        jobs = [(make, "flaky") + c for make in (H.responses_llm, H.chat_llm) for c in cases]
        jobs.append((H.responses_llm, "flaky", "1:1:dropmid", "ok", 2, 1, 500))   # 200, dropped before any event
        jobs.append((H.responses_llm, "midstream_drop", "", "raise", 1, 0, 0))    # dropped after events: no retry
        nonces = [_nonce() for _ in jobs]

        async def go():
            return await asyncio.gather(*[_arun(j[0], bases[j[0]], flaky_conv(j[2], n, j[1]), timeout=15)
                                          for j, n in zip(jobs, nonces)])

        res = H.run_async(go())
        att = h.mock_state()["attempts"]
        for (make, scen, spec, outcome, attempts, _r, _w), n, (st, val) in zip(jobs, nonces, res):
            label = "%s %s %s" % (apis[make], scen, spec)
            assert st == outcome, (label, val)
            if st == "ok":
                H.assert_same(refs[make], H.msg_dict(val), label)
            else:
                assert isinstance(val, openai.APIError), (label, type(val))
                if spec.endswith("503"):
                    assert "aexamplo" in str(val), (label, str(val))  # upstream message, un-masked
            assert att.get("masked|%s|%s" % (apis[make], n)) == attempts, (label, att.get("masked|%s|%s" % (apis[make], n)))
        log = os.path.join(H.OUT_DIR, "relay_extra.jsonl")
        recs = [json.loads(x) for x in open(log, encoding="utf-8") if x.strip()]
        got = sorted((r["route"].split("/")[1], r["retries"], r.get("retry_wait_ms", 0)) for r in recs)
        exp = sorted((apis[j[0]], j[5], j[6]) for j in jobs)
        assert got == exp, (got, exp)
        assert all(r["status"] == 200 for r in recs), [r["status"] for r in recs]  # all were committed
    finally:
        H.stop_extra()


def test_no_relay_retry_before_commit_or_for_plain_clients() -> None:
    """Before the commit the relay passes errors through unchanged and does not retry, so the SDK's own
    retries work; plain (non-streaming) clients are never committed, so the same holds for them."""
    h = H.get()
    refs = {True: _flaky_refs(True), False: _flaky_refs(False)}
    # (make, client streams, spec, SDK max_retries, outcome, upstream attempts)
    jobs = []
    for make in (H.responses_llm, H.chat_llm):
        jobs += [(make, True, "1:1:500", 0, "raise", 1),    # fails at 1 s, before the 10 s commit
                 (make, True, "1:1:500", 2, "ok", 2),       # ... so the SDK's own retry gets it
                 (make, False, "1:12:500", 2, "ok", 2),     # plain client, slow failure: SDK retries
                 (make, False, "1:1:503", 0, "raise", 1)]
    nonces = [_nonce() for _ in jobs]
    before = len(h.log_records())

    async def go():
        return await asyncio.gather(*[
            _arun(j[0], h.relay_openai() if j[0] is H.responses_llm else h.relay_aigw(), flaky_conv(j[2], n),
                  stream=j[1], max_retries=j[3]) for j, n in zip(jobs, nonces)])

    res = H.run_async(go())
    att = h.mock_state()["attempts"]
    for (make, stream, spec, sdk_r, outcome, attempts), n, (st, val) in zip(jobs, nonces, res):
        api = "responses" if make is H.responses_llm else "chat"
        label = "%s stream=%s %s sdk_retries=%d" % (api, stream, spec, sdk_r)
        assert st == outcome, (label, val)
        if st == "ok":
            H.assert_same(refs[stream][make], H.msg_dict(val), label)
        else:
            assert isinstance(val, openai.InternalServerError), (label, type(val))
            assert val.status_code == int(spec.split(":")[2]) and "aexamplo" in val.message, (label, val)
        assert att.get("masked|%s|%s" % (api, n)) == attempts, (label, att.get("masked|%s|%s" % (api, n)))
    recs = h.log_records()[before:]
    assert len(recs) == sum(j[5] for j in jobs), len(recs)  # one relay request per upstream attempt
    assert all(r["retries"] == 0 for r in recs), [r["retries"] for r in recs]


# ------------------------------------------------------------------------------------------
# privacy checks over everything above (run last)
# ------------------------------------------------------------------------------------------
def test_zz_upstream_never_saw_real_values() -> None:
    st = H.get().mock_state()
    masked = [q for q in st["requests"] if q["mode"] == "masked"]
    assert len(masked) > 50, len(masked)
    assert st["leaks"] == [], st["leaks"][:5]
    assert st["violations"] == [], st["violations"][:5]
    assert st["checked"] > 10, st["checked"]


def test_zz_log_has_counts_only() -> None:
    h = H.get()
    raw = open(h.log_path, encoding="utf-8").read()
    raw += open(os.path.join(H.OUT_DIR, "relay.stderr"), encoding="utf-8").read()
    needles = [v for _, v in fake_masker.real_values()] + [v for _, v in fake_masker.placeholders()]
    needles += [H.DUMMY_KEY, "Bearer", "scenario:", "dataset", "Fictiva", "fictiva", "Examplova", "catalog",
                "Partial answer", "rationale", "/FakeData", "lookup_user"]
    low = raw.lower()
    hits = [n for n in needles if (re.search(r"(?<!\w)%s(?!\w)" % re.escape(n.lower()), low) if len(n) <= 3
                                   else n.lower() in low)]
    assert hits == [], hits
    recs = h.log_records()
    required = {"ts", "rid", "route", "model", "stream", "n_input", "masked", "unmasked", "cache_hits",
                "cache_misses", "upstream_status", "upstream_ms", "total_ms", "req_bytes", "resp_bytes",
                "previous_response_id"}
    for rec in recs:
        missing = required - set(rec)
        assert not missing, missing
    assert any(r["masked"] for r in recs) and any(r["unmasked"] for r in recs)
