"""Unit tests (no network): FakeMasker, mask cache + seeding, SSE comments, stream transformer."""
from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import fake_masker  # noqa: E402
import mock_upstream as MU  # noqa: E402
import relay as R  # noqa: E402
from harness import OUT_DIR  # noqa: E402
from masker_interface import Masker  # noqa: E402

FM = fake_masker.FakeMasker()
P = fake_masker.BY_KEY


def test_masker_protocol() -> None:
    assert isinstance(FM, Masker)


def test_fake_masker_masks_all_forms() -> None:
    c: Counter = Counter()
    s = ("Alice Examplova <ALICE.EXAMPLOVA@example.org> aka aexamplo; DN %s; zoë fictiva; svc cmsfakeprod; "
         "short user pax stays in free text" % P["P1"]["dn"])
    m = FM.mask_text(s, c)
    for label, v in fake_masker.real_values():
        if label == "P4.username":
            continue
        assert v.lower() not in m.lower(), (label, m)
    assert P["P1"]["ph_dn"] in m and P["P1"]["ph_email"] in m and P["P1"]["ph_name"] in m
    assert " pax " in m  # deliberately not masked in free text
    assert c["dn"] == 1 and c["email"] == 1 and c["person"] == 2 and c["account"] == 2, c
    # JSON text, both ensure_ascii forms, short username as an exact value
    obj = {"owner": "pax", "name": "Zoë Fictiva", "note": "pax is the owner", "dn": P["P3"]["dn"]}
    for txt in (json.dumps(obj), json.dumps(obj, ensure_ascii=False), json.dumps(obj, indent=2)):
        mm = FM.mask_text(txt)
        back = json.loads(mm)
        assert back["owner"] == P["P4"]["ph_username"]
        assert back["name"] == P["P3"]["ph_name"]
        assert back["note"] == "pax is the owner"
        assert back["dn"] == P["P3"]["ph_dn"]
        assert "Fictiva" not in mm and "\\u00eb" not in mm
    # format preservation: only the changed tokens change
    compact = '{"user":"aexamplo","limit":5,"x":[1,2]}'
    assert FM.mask_args(compact) == '{"user":"%s","limit":5,"x":[1,2]}' % P["P1"]["ph_username"]
    # unparsable arguments fall back to text rules with JSON-escaping
    broken = '{"name":"%s","cut' % P["P3"]["ph_name"]
    assert FM.unmask_args(broken) == '{"name":"Zo\\u00eb Fictiva","cut'
    assert FM.mask_args(FM.unmask_args(broken)) == broken


def _random_output(rng: random.Random, json_mode: bool) -> str:
    phs = [v for _, v in fake_masker.placeholders()]
    short_ph = P["P4"]["ph_username"]
    long_phs = [p for p in phs if p != short_ph]
    words = ["the", "owner", "is", "dataset", "T2_XX_Fake", "(", ")", ",", ".", "été", "\n", "-", "/", "'s",
             '"quoted"', "back\\slash", "user", "Person", "@", "example.org"]
    if json_mode:
        def val():
            if rng.random() < 0.5:
                return rng.choice(phs)  # an exact value: the short username too
            return " ".join(rng.choice(words + long_phs) for _ in range(rng.randint(1, 6)))
        obj = {"a": val(), "list": [val() for _ in range(rng.randint(0, 3))], "n": rng.randint(0, 9),
               "nested": {"b": val()}}
        if rng.random() < 0.5:
            return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        return json.dumps(obj, ensure_ascii=False)
    toks = []
    for _ in range(rng.randint(1, 25)):
        toks.append(rng.choice(phs) if rng.random() < 0.3 else rng.choice(words))
    sep = rng.choice([" ", "", "  "])
    return sep.join(toks)


def test_roundtrip_property_fake_masker() -> None:
    """mask(unmask(o)) == o for model outputs (free text without short-username placeholders)."""
    rng = random.Random(20261015)
    short_ph = P["P4"]["ph_username"]
    n = 0
    for _ in range(3000):
        o = _random_output(rng, json_mode=False)
        if short_ph in o:
            continue  # free-text short usernames are the case the relay's seed handles
        assert FM.mask_text(FM.unmask_text(o)) == o, o
        n += 1
    for _ in range(2000):
        o = _random_output(rng, json_mode=True)
        assert FM.mask_args(FM.unmask_args(o)) == o, o  # JSON: also the short username
        assert FM.mask_text(FM.unmask_text(o)) == o, o
    assert n > 1000


def test_cache_seed_restores_original() -> None:
    cache = R.MaskCache(FM, 1000, 10 * 1024 * 1024)
    st = R._Stats()
    o_text = "The owner is %s, see %s." % (P["P4"]["ph_username"], P["P1"]["ph_email"])
    u_text = FM.unmask_text(o_text)
    assert "pax" in u_text
    assert FM.mask_text(u_text) != o_text  # the masker alone loses the short username
    cache.seed("mask_text", u_text, o_text, st)
    assert cache.call("mask_text", u_text, Counter(), st) == o_text
    o_args = '{"user":"%s","limit":3}' % P["P4"]["ph_username"]
    u_args = FM.unmask_args(o_args)
    cache.seed("mask_args", u_args, o_args, st)
    assert cache.call("mask_args", u_args, Counter(), st) == o_args
    reser = json.dumps(json.loads(u_args), ensure_ascii=False)  # LangChain re-serialization
    assert reser != u_args
    assert cache.call("mask_args", reser, Counter(), st) == o_args
    reser2 = json.dumps({"limit": 3, "user": "pax"})  # other key order, ensure_ascii
    assert cache.call("mask_args", reser2, Counter(), st) == o_args
    assert st.seeds == 2 and st.seed_hits == 4, (st.seeds, st.seed_hits)  # text, args exact, 2 normalized
    # safety: never seed an output that itself holds a maskable real value
    o_bad = "Ask Alice Examplova or %s" % P["P2"]["ph_name"]
    u_bad = FM.unmask_text(o_bad)
    cache.seed("mask_text", u_bad, o_bad, st)
    assert st.seed_skips == 1
    assert "Alice" not in cache.call("mask_text", u_bad, Counter(), st)


def test_chat_reasoning_details_masked_and_resent_unchanged() -> None:
    """OpenRouter's `reasoning_details` (the shared eval harness sends them back on every turn): the client gets the
    un-masked text, and the next request carries the original masked text again, byte for byte (so a signed
    reasoning text stays valid); `signature` and `data` are never changed."""
    relay = R.Relay(R.Config({"RELAY_LOG": os.path.join(OUT_DIR, "unit.jsonl")}), masker=FM)
    p1, p4 = P["P1"], P["P4"]
    details = [{"type": "reasoning.summary", "summary": "Owner %s (%s), backup %s." % (
                    p1["ph_name"], p1["ph_email"], p4["ph_username"]), "format": "openai-responses-v1", "index": 0},
               {"type": "reasoning.text", "text": "Ask %s about it." % p1["ph_name"], "signature": "c2lnLW9wYXF1ZQ==",
                "format": "anthropic-claude-v1", "index": 1},
               {"type": "reasoning.encrypted", "data": "gAAAA-opaque-blob", "id": "rs_1", "index": 2}]
    reply = {"id": "gen-1", "object": "chat.completion", "provider": "SomeProvider",
             "choices": [{"index": 0, "finish_reason": "stop", "message": {
                 "role": "assistant", "content": "%s owns it." % p1["ph_name"],
                 "reasoning": "Owner %s." % p1["ph_name"], "reasoning_details": details}}],
             "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001}}
    req = R.Req("aigw/chat")
    out = relay.unmask_obj(json.loads(json.dumps(reply)), req.unmasked, req, chat=True)
    msg = out["choices"][0]["message"]
    got = msg["reasoning_details"]
    assert got[0]["summary"] == "Owner %s (%s), backup pax." % (p1["name"], p1["email"]), got[0]
    assert got[1]["text"] == "Ask %s about it." % p1["name"] and got[1]["signature"] == details[1]["signature"]
    assert got[2] == details[2]
    assert out["usage"]["cost"] == 0.001
    # the next turn, as the harness builds it: the assistant message with role, content and reasoning_details
    body = {"model": "m", "messages": [
        {"role": "user", "content": "Who owns the dataset of %s?" % p1["name"]},
        {k: v for k, v in msg.items() if k in ("role", "content", "tool_calls", "reasoning_details")},
        {"role": "user", "content": "Thanks."}]}
    req2 = R.Req("aigw/chat")
    payload = relay._mask_body("chat", body, req2).decode("utf-8")
    low = payload.lower()
    for label, v in fake_masker.real_values():
        hit = re.search(r"(?<!\w)%s(?!\w)" % re.escape(v.lower()), low) if len(v) <= 3 else v.lower() in low
        assert not hit, (label, payload)
    sent = json.loads(payload)["messages"][1]
    assert sent["reasoning_details"] == details  # exactly what the provider sent
    assert sent["content"] == reply["choices"][0]["message"]["content"]
    assert req2.st.seed_hits >= 3, req2.st.seed_hits  # content, summary and text came from the seeds


def test_cache_lru_bounds() -> None:
    cache = R.MaskCache(FM, 50, 10 * 1024 * 1024)
    st = R._Stats()
    for i in range(200):
        cache.call("mask_text", "text %d about Alice Examplova" % i, Counter(), st)
    snap = cache.snapshot()
    assert snap["entries"] <= 50 and snap["evictions"] >= 150, snap
    c: Counter = Counter()
    cache.call("mask_text", "text 199 about Alice Examplova", c, st)
    assert c["person"] == 1  # a hit still reports the counts of the cached string


def test_sse_comments_ignored_by_openai_sdk() -> None:
    from openai._streaming import SSEDecoder
    raw = (b": keep-alive\n\n"
           b"event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0}\n\n"
           b": keep-alive\n\n: keep-alive\n\n"
           b"data: {\"a\":1}\n\n")
    for chunks in ([raw], [raw[i:i + 7] for i in range(0, len(raw), 7)]):
        evs = list(SSEDecoder().iter_bytes(iter(chunks)))
        assert [e.data for e in evs] == ['{"type":"response.created","sequence_number":0}', '{"a":1}'], evs


def _transform(evs: list, relay: "R.Relay") -> list:
    req = R.Req("unit/responses")
    tr = R.ResponsesStream(relay, req)
    out = []
    for e in evs:
        for o in tr.feed((e["type"], json.dumps(e, ensure_ascii=False))):
            out.append(o)
    out.extend(tr.flush_all())
    return out


def test_stream_transformer_unit() -> None:
    relay = R.Relay(R.Config({"RELAY_LOG": os.path.join(OUT_DIR, "unit.jsonl")}), masker=FM)
    for scen in ("split", "tool_parallel", "refusal", "reasoning_text", "annotated", "judge", "agent"):
        tmpl, usage = MU.scenario_items(scen, 0)
        body = {"model": "gpt-6-luna", "instructions": "Be brief, %s." % P["P1"]["ph_name"]}
        masked = MU.stream_events(body, "resp_x", MU.render_items(tmpl, "masked"), usage)
        direct = MU.stream_events({**body, "instructions": "Be brief, %s." % P["P1"]["name"]}, "resp_x",
                                  MU.render_items(tmpl, "direct"), usage)
        out = _transform(masked, relay)
        # 1. sequence numbers contiguous from 0
        assert [e["sequence_number"] for e in out] == list(range(len(out))), scen
        # 2. no placeholder anywhere in what the client gets
        blob = json.dumps(out, ensure_ascii=False)
        for _, ph in fake_masker.placeholders():
            assert ph not in blob, (scen, ph)
        # 3. exactly one delta per done, right before the done (annotations may sit in between)
        n_done = sum(1 for e in direct if e["type"].endswith(".done") and e["type"][:-5] + ".delta" in
                     {x["type"] for x in direct})
        deltas = [e for e in out if e["type"].endswith(".delta")]
        assert len(deltas) == n_done, (scen, len(deltas), n_done)
        for i, e in enumerate(out):
            if e["type"].endswith(".delta"):
                j = i + 1
                while out[j]["type"] == "response.output_text.annotation.added":
                    j += 1
                assert out[j]["type"] == e["type"][:-6] + ".done", (scen, e["type"], out[j]["type"])
        # 4. client-visible texts equal the direct texts; events other than deltas equal the direct ones
        def strip(evs):
            return [{k: v for k, v in e.items() if k not in ("sequence_number", "obfuscation")}
                    for e in evs if not e["type"].endswith(".delta")]
        assert strip(out) == strip(direct), scen
        def texts(evs):
            acc = {}
            for e in evs:
                if e["type"].endswith(".delta"):
                    k = (e["type"], e.get("item_id"), e.get("output_index"), e.get("content_index"),
                         e.get("summary_index"))
                    acc[k] = acc.get(k, "") + e["delta"]
            return acc
        assert texts(out) == texts(direct), scen


def test_synth_chat_chunks_unit() -> None:
    tmpl, usage = MU.scenario_items("tool_parallel", 0)
    c = MU.chat_completion({"model": "kimi"}, "chatcmpl-1", MU.render_items(tmpl, "direct"), usage)
    chunks = R.synth_chat_chunks(c, include_usage=True)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == c["usage"]
    assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"
    tcs = [ch["choices"][0]["delta"]["tool_calls"][0] for ch in chunks if ch["choices"] and
           "tool_calls" in ch["choices"][0]["delta"]]
    assert [t["function"]["arguments"] for t in tcs] == [t["function"]["arguments"]
                                                         for t in c["choices"][0]["message"]["tool_calls"]]
    assert all(ch["usage"] is None for ch in chunks[:-1])
    assert all(ch["id"] == "chatcmpl-1" and ch["system_fingerprint"] == "fp_mock_kimi" for ch in chunks)
    no_usage = R.synth_chat_chunks(c, include_usage=False)
    assert all("usage" not in ch for ch in no_usage)


def test_synth_response_events_unit() -> None:
    tmpl, usage = MU.scenario_items("split", 0)
    items = MU.render_items(tmpl, "direct")
    full = MU.response_obj({"model": "m"}, "resp_1", [MU.full_item(it) for it in items], usage, "completed")
    evs = R.synth_response_events(full)
    assert evs[0]["type"] == "response.created" and evs[-1]["type"] == "response.completed"
    assert [e["sequence_number"] for e in evs] == list(range(len(evs)))
    text = "".join(e["delta"] for e in evs if e["type"] == "response.output_text.delta")
    assert text == items[1]["text"]
