"""The tool-reply cap: a tool reply over the cap is cut, with a note, before the model sees it; the call record and
the limits say so; a reply under the cap is unchanged. Loopback fixture server and a fake model; no model call."""
from __future__ import annotations

import asyncio
import json
import socket
import types

import pytest

import answer
import backends
import fixtures
import run
import scan_private
import serve

MiB = 1 << 20
CAP = 512 * 1024  # the standard's default
TOOLS = [
    {"name": "dbs_list_blocks", "description": "list blocks", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "search", "description": "find", "inputSchema": {"type": "object", "properties": {}}},
]
SMALL = {"rows": ["é-row " * 20, "ok"]}  # multibyte text, well under the cap
BIG_LINE = '{"block_name": "/A/B/RAW#0123456789abcdef", "open": false}\n'
BIG = BIG_LINE * (30 * MiB // len(BIG_LINE) + 1)  # about 30 MB, as the DBS listings that broke runs


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def big_server(tmp_path_factory):
    """A loopback MCP server whose `dbs_list_blocks` answers with about 30 MB of text and `search` with a small
    reply (both for case q1)."""
    d = tmp_path_factory.mktemp("cap")
    (d / "tools.json").write_text(json.dumps(TOOLS))
    (d / "fx.json").write_text(json.dumps({"q1": [{"tool": "dbs_list_blocks", "match": {}, "returns": BIG},
                                                  {"tool": "search", "match": {}, "returns": SMALL}]},
                                          ensure_ascii=False))
    port = _free_port()
    proc, token = fixtures.start(tools=d / "tools.json", fixtures=d / "fx.json", port=port, log=d / "serve.log",
                                 call_log=d / "calls.jsonl")
    try:
        yield {"url": f"http://127.0.0.1:{port}/mcp", "token": token}
    finally:
        serve.stop(proc)


class _FakeLLM:
    """Calls each scripted batch of tools in turn, then answers "final"; keeps every tool message it was sent."""

    def __init__(self, script):
        self.script = list(script)
        self.tool_messages: list[str] = []
        self.largest_request = 0

    async def chat(self, messages, *, purpose, qid, tools=None, tool_choice=None, **_):
        self.tool_messages = [m["content"] for m in messages if m["role"] == "tool"]
        self.largest_request = max(self.largest_request,
                                   sum(len((m.get("content") or "").encode("utf-8")) for m in messages))
        usage = {"cost": 0.0, "prompt_tokens": 1, "completion_tokens": 1}
        step = self.script.pop(0)
        if step is None:
            return {"role": "assistant", "content": "final"}, usage
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": "{}"}}
            for i, n in enumerate(step)]}, usage


def _eps(srv):
    return [answer.Endpoint("fixtures", srv["url"], srv["token"], headers={fixtures.CASE_HEADER: "q1"},
                            instructions=False)]


# --- cap_reply ---------------------------------------------------------------------------------------------------

def test_a_reply_at_or_under_the_cap_is_unchanged():
    for text in ("", "short", "x" * 100):
        out, cut = answer.cap_reply(text, 100)
        assert (out, cut) == (text, None) and out.encode("utf-8") == text.encode("utf-8")


def test_a_reply_over_the_cap_is_cut_with_a_note():
    out, cut = answer.cap_reply("abcdefghij" * 10, 25)
    assert cut == 100
    head, note = out.split("\n\n", 1)
    assert head == "abcdefghij" * 2 + "abcde"
    assert note == ("[tool reply cut: showed the first 25 of 100 bytes, so the text above is incomplete and may not "
                    "be valid JSON. Ask a narrower question (fewer items, a filter, or a smaller page) to see the rest.]")


@pytest.mark.parametrize("char", ["é", "€", "𝄞"])  # 2, 3 and 4 bytes in UTF-8
def test_the_cut_never_splits_a_character(char):
    text = char * 1000
    width = len(char.encode("utf-8"))
    for cap in range(1, 3 * width + 2):
        out, cut = answer.cap_reply(text, cap)
        head = out.split("\n\n[tool reply cut", 1)[0]
        assert cut == 1000 * width
        assert head == char * (cap // width)  # whole characters only, never more than the cap
        assert len(head.encode("utf-8")) <= cap
        assert f"showed the first {len(head.encode('utf-8')):,} of {1000 * width:,} bytes" in out


def test_a_cap_of_zero_cuts_nothing():
    assert answer.cap_reply("x" * 5000, 0) == ("x" * 5000, None)


def test_the_default_cap_is_512_kib():
    assert answer.DEFAULT_TOOL_REPLY_CAP_BYTES == CAP


# --- the agent loop --------------------------------------------------------------------------------------------

def test_a_30_mb_reply_is_cut_and_the_try_goes_on(big_server):
    fake = _FakeLLM([["dbs_list_blocks"], ["search"], None])
    out = asyncio.run(answer.answer_multi(fake, _eps(big_server), {"id": "q1", "question": "Q?"}, max_calls=5))
    assert (out["stopped"], out["failure"], out["answer"]) == ("answered", None, "final")
    assert out["limits"]["tool_reply_cap_bytes"] == CAP
    big, small = out["calls"]
    full = json.dumps(BIG, ensure_ascii=False, indent=1)  # what the server sent
    assert len(full.encode("utf-8")) > 30_000_000
    assert big["cut_from_bytes"] == len(full.encode("utf-8")) and big["error"] is False
    assert big["response"].startswith(full[:1000])
    assert big["response"].endswith("to see the rest.]")
    assert f"showed the first {CAP:,} of {big['cut_from_bytes']:,} bytes" in big["response"]
    assert CAP < big["bytes"] < CAP + 300 and big["bytes"] == len(big["response"].encode("utf-8"))
    # the model saw the cut text, never the 30 MB, and the whole request stayed far under 8 MB
    assert fake.tool_messages[0] == big["response"]
    assert fake.largest_request < MiB
    # a reply under the cap reaches the model byte for byte
    want = json.dumps(SMALL, ensure_ascii=False, indent=1)
    assert small["cut_from_bytes"] is None and small["response"] == want
    assert fake.tool_messages[1].encode("utf-8") == want.encode("utf-8")
    assert small["bytes"] == len(want.encode("utf-8"))


def test_the_cap_is_a_setting(big_server):
    fake = _FakeLLM([["dbs_list_blocks"], None])
    out = asyncio.run(answer.answer_multi(fake, _eps(big_server), {"id": "q1", "question": "Q?"}, max_calls=5,
                                          tool_reply_cap=4096))
    assert out["limits"]["tool_reply_cap_bytes"] == 4096
    assert len(out["calls"][0]["response"].split("\n\n[tool reply cut", 1)[0].encode("utf-8")) == 4096


def test_the_harness_backend_passes_the_cap_on(monkeypatch):
    seen = {}

    async def fake_multi(*a, **k):
        seen.update(k)
        return {}

    monkeypatch.setattr(answer, "answer_multi", fake_multi)
    ctx = types.SimpleNamespace(backend=types.SimpleNamespace(run=None), shell="off", final_answer_at_limit=True)
    asyncio.run(backends.answer(ctx, None, [], {"id": "q1", "question": "Q?"}, max_calls=3, base_prompt="p",
                                tool_timeout=1.0, answer_timeout=5.0, setup_retries=0, tool_reply_cap=777))
    assert seen["tool_reply_cap"] == 777


# --- run.py: the flag, the recorded limits, the per-try count ---------------------------------------------------

BASE_ARGS = ["--bundle", "b", "--okg-bin", "/x/bin/okg", "--port", "1", "--mode", "off", "--run-id", "r",
             "--code-rev", "c", "--generation", "g", "--private-dir", "PRIV", "--out", "o.json", "--ledger", "l.jsonl"]


def _args(tmp_path, *extra):
    return run._args([a.replace("PRIV", str(tmp_path)) for a in BASE_ARGS] + list(extra))


def test_run_flag_default_override_and_refusal(tmp_path):
    assert _args(tmp_path).tool_reply_cap == CAP
    assert run.features(_args(tmp_path))["limits"]["tool_reply_cap_bytes"] == CAP
    assert run.features(_args(tmp_path, "--tool-reply-cap", "0"))["limits"]["tool_reply_cap_bytes"] == 0
    with pytest.raises(SystemExit):
        _args(tmp_path, "--tool-reply-cap", "-1")


def test_another_agents_loop_records_no_cap(tmp_path):
    a = _args(tmp_path)
    a.backend = "pi"
    assert run.features(a)["limits"]["tool_reply_cap_bytes"] is None


def test_attempt_rows_count_cut_replies_and_pass_the_scan():
    calls = [{"tool": "t", "endpoint": "e", "ms": 1, "bytes": 10, "error": False, "cut_from_bytes": 31_000_000},
             {"tool": "t", "endpoint": "e", "ms": 1, "bytes": 10, "error": False, "cut_from_bytes": None},
             {"tool": "t", "endpoint": "e", "ms": 1, "bytes": 10, "error": False}]  # a record from before the cap
    rec = {"answer": {"calls": calls, "llm_turns": [], "stopped": "answered", "failure": None, "wall_ms": 5},
           "attempt": 1, "score": None}
    row = run._summarize_question({"id": "q1", "category": "c", "atoms": []}, rec)
    assert row["tool_replies_cut"] == 1
    assert scan_private.check_result(row) == []  # the committed row passes the field allow-list
    assert scan_private.check_result({"limits": {"tool_reply_cap_bytes": MiB}, "tool_replies_cut": 1,
                                      "cut_from_bytes": 31_000_000}) == []


def test_a_run_does_not_resume_under_another_cap_or_none(tmp_path):
    """One records file never mixes caps: the harness's setup identity holds the cap; an agent backend's does not."""
    a = _args(tmp_path)
    setup = run.setup_identity(a, "base")
    assert setup["tool_reply_cap_bytes"] == CAP
    done = {("q1", 1): {"setup": dict(setup)}}
    run.check_resume_setup(done, setup)  # same cap: resumes
    other = run.setup_identity(_args(tmp_path, "--tool-reply-cap", "0"), "base")
    with pytest.raises(SystemExit, match="resume refused.*tool_reply_cap_bytes"):
        run.check_resume_setup(done, other)
    before = {("q1", 1): {"setup": {k: v for k, v in setup.items() if k != "tool_reply_cap_bytes"}}}
    with pytest.raises(SystemExit, match="resume refused"):  # answered before the cap existed
        run.check_resume_setup(before, setup)
    a.backend = "pi"
    assert "tool_reply_cap_bytes" not in run.setup_identity(a, "base")
