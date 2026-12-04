"""The paper's setups: the openai-compat route and its $0 price list, the reasoning-only
re-ask, the local embedder and its spend guard, the corpus file tools, the paper-rerun config and live-tools file, the
relay URLs on records and judge summaries, and the results CSV."""
import asyncio
import csv
import json
import os
from pathlib import Path

import httpx
import pytest

import answer
import build_index
import corpus_index as ci
import eval_config
import live_tools
import llm
import openai_compat
import openai_direct
import paper_csv
import qwen3_embed
import run
import score

EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "compops"
CFG = EXAMPLES / "paper-rerun.toml"
KEY = "test-key-not-real"


@pytest.fixture
def ledger(tmp_path):
    return llm.Ledger(tmp_path / "ledger.jsonl", 1.0, 0.0, "t")


@pytest.fixture
def keyfile(tmp_path):
    kf = tmp_path / "gw.key"
    kf.write_text(KEY + "\n")
    os.chmod(kf, 0o600)
    return kf


def _compat(ledger, keyfile, handler, **kw):
    openai_compat._sleep = lambda s: asyncio.sleep(0)
    return openai_compat.Client(ledger, model=kw.pop("model", "compat/glm-5.3-flash-int4"),
                                base_url=kw.pop("base_url", "http://127.0.0.1:8795/aigw/v1"), key_file=str(keyfile),
                                transport=httpx.MockTransport(handler), **kw)


def _chat_reply(content="the answer", tool_calls=None, reasoning=None, finish="stop"):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    return {"id": "c1", "model": "served-name", "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150,
                      "completion_tokens_details": {"reasoning_tokens": 20}}}


# ---- the openai-compat route ------------------------------------------------------------------------------------

def test_compat_request_shape_free_cost_and_no_key_in_the_ledger(ledger, keyfile, tmp_path):
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json=_chat_reply())

    c = _compat(ledger, keyfile, handler)
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]
    msg, usage = asyncio.run(c.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                                    purpose="answer", qid="q1", tools=tools, tool_choice="auto", max_tokens=64000))
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == "http://127.0.0.1:8795/aigw/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert body["model"] == "glm-5.3-flash-int4" and body["max_tokens"] == 64000 and body["tool_choice"] == "auto"
    assert "reasoning_effort" not in body  # open-weight models answer at the server's default
    assert msg["content"] == "the answer" and msg["reasoning_only"] is False and usage["cost"] == 0.0
    row = json.loads((tmp_path / "ledger.jsonl").read_text())
    assert row["cost"] == 0.0 and "free model list" in row["cost_source"] and row["prompt_tokens"] == 120
    assert KEY not in (tmp_path / "ledger.jsonl").read_text()


def test_compat_tool_calls_and_a_reasoning_only_reply(ledger, keyfile):
    replies = iter([_chat_reply(content=None, tool_calls=[{"id": "x1", "type": "function", "function": {
        "name": "f", "arguments": {"a": 1}}}]), _chat_reply(content="", reasoning="long thoughts")])
    c = _compat(ledger, keyfile, lambda req: httpx.Response(200, json=next(replies)))
    m1, _ = asyncio.run(c.chat([{"role": "user", "content": "q"}], purpose="answer", qid="q"))
    assert m1["tool_calls"][0]["function"] == {"name": "f", "arguments": '{"a": 1}'} and not m1["reasoning_only"]
    m2, _ = asyncio.run(c.chat([{"role": "user", "content": "q"}], purpose="answer", qid="q"))
    assert m2["reasoning_only"] is True and m2["content"] == "" and m2["reasoning_chars"] == len("long thoughts")
    assert "long thoughts" not in json.dumps(m2)  # the reasoning text never travels on


@pytest.mark.parametrize("status, text, exc", [
    (401, "bad key", openai_compat.CompatStop),
    (400, "This model's maximum context length is 131072 tokens", llm.APIError),
    (422, "unprocessable", llm.APIError),
])
def test_compat_errors(ledger, keyfile, status, text, exc):
    c = _compat(ledger, keyfile, lambda req: httpx.Response(status, text=text))
    with pytest.raises(exc):
        asyncio.run(c.chat([{"role": "user", "content": "q"}], purpose="answer", qid="q"))


def test_compat_retries_a_504_then_answers(ledger, keyfile):
    n = []

    def handler(req):
        n.append(1)
        return httpx.Response(504, text="gateway timeout") if len(n) < 3 else httpx.Response(200, json=_chat_reply())
    c = _compat(ledger, keyfile, handler)
    msg, _ = asyncio.run(c.chat([{"role": "user", "content": "q"}], purpose="answer", qid="q"))
    assert msg["content"] == "the answer" and len(n) == 3


def test_compat_refuses_unpriced_models_bad_urls_and_open_key_files(ledger, keyfile, tmp_path):
    with pytest.raises(SystemExit, match="price list"):
        _compat(ledger, keyfile, None, model="compat/some-paid-model")
    with pytest.raises(SystemExit, match="plain http only"):
        _compat(ledger, keyfile, None, base_url="http://aigw.example.org/v1")
    with pytest.raises(SystemExit, match="credentials"):
        _compat(ledger, keyfile, None, base_url="https://user:pw@aigw.example.org/v1")
    open_key = tmp_path / "open.key"
    open_key.write_text(KEY)
    os.chmod(open_key, 0o644)
    with pytest.raises(SystemExit, match="mode 600"):
        openai_compat.Client(ledger, model="compat/qwen3.8-27b-fp16", base_url="https://aigw.example.org/v1",
                             key_file=str(open_key))
    assert openai_compat.route_record("http://127.0.0.1:8795/aigw/v1") == {
        "route": "openai-compat-chat", "base_url": "http://127.0.0.1:8795/aigw/v1"}


def test_make_client_gives_compat_models_the_compat_client(ledger, keyfile):
    c = llm.make_client(ledger, "compat/qwen3.8-27b-fp16", None, compat_base_url="https://aigw.example.org/v1",
                        compat_key_file=str(keyfile))
    assert isinstance(c, openai_compat.Client) and c.reask_reasoning_only
    asyncio.run(c.aclose())


# ---- the reasoning-only re-ask in the agent loop ----------------------------------------------------------------

class _Scripted:
    def __init__(self, replies, reask=True):
        self.replies, self.calls = list(replies), []
        if reask:
            self.reask_reasoning_only = True

    async def chat(self, messages, **kw):
        self.calls.append({"messages": [dict(m) for m in messages], **kw})
        return self.replies.pop(0), {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0}


def _reasoning_only():
    return {"role": "assistant", "content": "", "reasoning_only": True, "reasoning_chars": 40, "finish_reason": "stop"}


def _text(t):
    return {"role": "assistant", "content": t, "reasoning_only": False, "reasoning_chars": 0, "finish_reason": "stop"}


def test_a_reasoning_only_reply_is_asked_once_more_and_never_scored():
    c = _Scripted([_reasoning_only(), _text("final words")])
    out = asyncio.run(answer.answer_multi(c, [], {"id": "q1", "question": "Q?"}))
    assert out["stopped"] == "answered" and out["answer"] == "final words"
    assert out["reasoning_only_reask"] is True and out["reasoning_only_empty"] is False
    assert c.calls[1]["messages"][-1] == {"role": "user", "content": answer.REASK_NOTE}
    assert out["llm_turns"][1]["reasoning_only_reask"] is True and out["llm_turns"][0]["reasoning_only"] is True


def test_two_reasoning_only_replies_fail_the_try_as_empty():
    c = _Scripted([_reasoning_only(), _reasoning_only()])
    out = asyncio.run(answer.answer_multi(c, [], {"id": "q1", "question": "Q?"}))
    assert out["stopped"] == "failed" and out["failure"] == "empty_answer" and out["answer"] == ""
    assert out["reasoning_only_empty"] is True and len(c.calls) == 2


def test_the_guarded_client_keeps_the_reask_opt_in():
    class G:
        def admit(self):
            pass
        inflight = 0
    assert run.GuardedClient(_Scripted([]), G()).reask_reasoning_only is True
    assert not hasattr(run.GuardedClient(_Scripted([], reask=False), G()), "reask_reasoning_only")
    c = run.GuardedClient(_Scripted([_reasoning_only(), _text("final words")]), G())
    c.guard.inflight = 0
    out = asyncio.run(answer.answer_multi(c, [], {"id": "q1", "question": "Q?"}))
    assert out["answer"] == "final words" and out["reasoning_only_reask"] is True


def test_other_clients_are_unchanged():
    c = _Scripted([{"role": "assistant", "content": "", "reasoning_only": True}], reask=False)
    out = asyncio.run(answer.answer_multi(c, [], {"id": "q1", "question": "Q?"}))
    assert out["failure"] == "empty_answer" and len(c.calls) == 1 and "reasoning_only_reask" not in out


# ---- the local embedder and its spend guard ---------------------------------------------------------------------

def test_local_free_embedder_only_on_loopback_and_unpriced_models_refused():
    assert ci.embed_price("Qwen/Qwen3-Embedding-4B", "http://127.0.0.1:8811/v1/embeddings")[0] == 0.0
    with pytest.raises(SystemExit, match="loopback"):
        ci.embed_price("Qwen/Qwen3-Embedding-4B", "https://embed.example.org/v1/embeddings")
    with pytest.raises(SystemExit, match="no price"):
        ci.embed_price("some/model", "http://127.0.0.1:1/v1/embeddings")
    assert ci.embed_price(ci.EMBED_MODEL, ci.EMBED_URL) == (ci.EMBED_PRICE_PER_M, None)


def test_local_embedder_needs_no_key_adds_the_query_prefix_and_charges_zero(ledger, tmp_path):
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i in
                                                  range(len(body["input"]))],
                                         "usage": {"prompt_tokens": 7, "cost": 5.0}})
    e = ci.Embedder(None, ledger, model="Qwen/Qwen3-Embedding-4B", dimensions=2,
                    url="http://127.0.0.1:8811/v1/embeddings", query_prefix="Instruct: x\nQuery:",
                    transport=httpx.MockTransport(handler))
    e.embed(["what is it"], purpose="search-query")
    e.embed(["a document"], purpose="index")
    assert seen[0]["input"] == ["Instruct: x\nQuery:what is it"] and seen[1]["input"] == ["a document"]
    rows = [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert [r["cost"] for r in rows] == [0.0, 0.0] and rows[0]["cost_source"].startswith("free")
    assert e.record()["endpoint"] == "http://127.0.0.1:8811/v1/embeddings" and e.record()["free"]
    with pytest.raises(SystemExit, match="needs a key file"):
        ci.Embedder(None, ledger)  # the OpenRouter default still needs its key


def test_qwen3_server_app_shape_and_refusals():
    from starlette.testclient import TestClient
    import numpy as np

    class Fake:
        def encode(self, texts):
            return np.ones((len(texts), qwen3_embed.DIMENSIONS), dtype=np.float32), [3] * len(texts), 0
    cl = TestClient(qwen3_embed.make_app(Fake()))
    r = cl.post("/v1/embeddings", json={"model": qwen3_embed.MODEL, "input": ["a", "b"]})
    assert r.status_code == 200 and len(r.json()["data"]) == 2 and r.json()["usage"]["prompt_tokens"] == 6
    assert len(r.json()["data"][1]["embedding"]) == qwen3_embed.DIMENSIONS
    assert cl.post("/v1/embeddings", json={"model": "other", "input": "a"}).status_code == 404
    assert cl.post("/v1/embeddings", json={"model": qwen3_embed.MODEL, "input": "a", "dimensions": 768}).status_code == 400
    assert cl.post("/v1/embeddings", json={"model": qwen3_embed.MODEL,
                                           "input": ["a"] * (qwen3_embed.MAX_INPUTS + 1)}).status_code == 413
    assert cl.get("/v1/models").json()["data"][0]["revision"] == qwen3_embed.REVISION
    assert qwen3_embed.loopback("127.0.0.1") and not qwen3_embed.loopback("0.0.0.0")
    with pytest.raises(SystemExit):
        qwen3_embed.main(["serve", "--host", "0.0.0.0", "--port", "1"])


def test_build_settings_for_a_local_qwen3_index():
    s = build_index.build_settings("Qwen/Qwen3-Embedding-4B", 2560, embedded_text="chunk",
                                   endpoint="local server(s) on this host /v1/embeddings",
                                   query_prefix=qwen3_embed.QUERY_PREFIX)
    assert s["chunker"]["embedded_text"] == "chunk" and s["embedding"]["query_prefix"].startswith("Instruct:")
    assert build_index.build_settings(ci.EMBED_MODEL, 768) == {  # the default (plus the corpus root's _* lists skipped)
        "chunker": {"version": ci.CHUNKER_VERSION, "chunk_chars": ci.CHUNK_CHARS, "overlap": ci.CHUNK_OVERLAP,
                    "units": "Jira issue, git commit or file", "embedded_text": "corpus path, then chunk",
                    "skipped": "files at the corpus root named _*"},
        "embedding": {"model": ci.EMBED_MODEL, "dimensions": 768, "endpoint": "openrouter /api/v1/embeddings"}}


# ---- the corpus file tools --------------------------------------------------------------------------------------

@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    (root / "tickets").mkdir(parents=True)
    (root / "code" / "repo").mkdir(parents=True)
    (root / "tickets" / "ticket_ABC-1.txt").write_text("ABC-1: file cleaner\nThe Cleaner removes temporary files.\n")
    (root / "tickets" / "ticket_ABC-2.txt").write_text("ABC-2: nothing here\n")
    (root / "code" / "repo" / "conf.yaml").write_text("cleaner:\n  batchSize: 37\n" + "x" * (ci.READ_CHARS + 50))
    (tmp_path / "outside.txt").write_text("secret")
    (root / "link.txt").symlink_to(tmp_path / "outside.txt")
    return root


def test_grep_files_finds_files_lines_folders_and_refuses_bad_input(corpus):
    out = ci.grep_files(corpus, {"pattern": "cleaner"})
    assert out.startswith("2 files match") and "/corpus/tickets/ticket_ABC-1.txt" in out and "1: ABC-1" in out
    assert "/corpus/code/repo/conf.yaml" in out
    only = ci.grep_files(corpus, {"pattern": "cleaner", "folder": "/corpus/tickets", "case_sensitive": True})
    assert only.startswith("0 files match") or "conf.yaml" not in only
    assert "conf.yaml" in ci.grep_files(corpus, {"pattern": "batchSize: 3", "fixed": True})
    assert "1 more files not shown" in ci.grep_files(corpus, {"pattern": "cleaner", "max_files": 1})
    assert "secret" not in ci.grep_files(corpus, {"pattern": "secret"})  # a symlink out is not followed
    for bad, match in (({"pattern": ""}, "non-empty"), ({"pattern": "a", "folder": "../"}, r"\.\."),
                       ({"pattern": "a", "max_files": 0}, "max_files"), ({"pattern": "(", "fixed": False}, "refused"),
                       ({"pattern": "a\nb"}, "one line")):
        with pytest.raises(ValueError, match=match):
            ci.grep_files(corpus, bad)


def test_read_document_pages_and_stays_inside_the_corpus(corpus):
    first = ci.read_document(corpus, {"path": "/corpus/code/repo/conf.yaml"})
    assert first.startswith("/corpus/code/repo/conf.yaml, characters 0 to 60,000 of") and "offset 60000" in first
    rest = ci.read_document(corpus, {"path": "code/repo/conf.yaml", "offset": 60000})
    assert "the document continues" not in rest and rest.endswith("x")
    for bad in ({"path": "/corpus/../outside.txt"}, {"path": "/corpus/link.txt"}, {"path": "/corpus/tickets"},
                {"path": "/corpus/nope.txt"}, {"path": "tickets/ticket_ABC-2.txt", "offset": 10_000}):
        with pytest.raises(ValueError):
            ci.read_document(corpus, bad)
    names = [t.name for t in ci.file_tools(corpus)]
    assert names == ["grep_files", "read_document"]


def test_file_tools_narrow_to_read_document_or_grep_files(corpus):
    # paper setups: vector = search + read_document (corpus_grep = false); grep-only = grep_files (corpus_read = false)
    assert [t.name for t in ci.file_tools(corpus, grep=False)] == ["read_document"]
    assert [t.name for t in ci.file_tools(corpus, read=False)] == ["grep_files"]
    with pytest.raises(ValueError):
        ci.file_tools(corpus, grep=False, read=False)
    rec = ci.file_tools_record(grep=False)
    assert rec["tools"] == ["read_document"] and rec["grep"] is None and "read_chars" in rec
    rec = ci.file_tools_record(read=False)
    assert rec["tools"] == ["grep_files"] and rec["grep"] and "read_chars" not in rec
    assert ci.file_tools_record()["tools"] == ["grep_files", "read_document"]


def test_the_search_tool_points_at_read_document_without_a_shell():
    tool = ci.search_tool(None, lambda q: [1.0], read_hint=ci.SEARCH_READ_HINT_FILE_TOOLS)
    assert tool.description.endswith("read the whole document with read_document for more.")
    assert "bash" not in tool.description and "bash" in ci.search_tool(None, lambda q: [1.0]).description


# ---- run.py flags -----------------------------------------------------------------------------------------------

@pytest.fixture
def live_env(monkeypatch, tmp_path):
    tok = tmp_path / "tok"
    tok.write_text("t")
    tok.chmod(0o600)
    for k in ("CMS_LIVE_RUCIO_URL", "CMS_LIVE_DBS_URL"):
        monkeypatch.setenv(k, "http://127.0.0.1:9/mcp")
    monkeypatch.setenv("CMS_LIVE_TOKEN_FILE", str(tok))
    monkeypatch.delenv("OKG_EVAL_OPENAI_URL", raising=False)


def _base(tmp_path, arm="corpus-live"):
    return ["--bundle", str(tmp_path / "b.zip"), "--run-id", "r", "--code-rev", "x", "--private-dir", str(tmp_path / "p"),
            "--out", str(tmp_path / "o.json"), "--ledger", str(tmp_path / "l"), "--arm", arm,
            "--corpus", str(tmp_path), "--live-tools", str(EXAMPLES / "live-tools-rucio-dbs.toml")]


@pytest.mark.parametrize("extra, match", [
    ([], "--corpus-file-tools or --corpus-search"),
    (["--corpus-no-read"], "only narrow --corpus-file-tools"),
    (["--corpus-file-tools", "--corpus-no-grep", "--corpus-no-read"], "leaves no file tool"),
    (["--corpus-file-tools", "--embed-url", "http://127.0.0.1:1/v1/embeddings"], "--embed-url goes with --corpus-search"),
    (["--corpus-file-tools", "--compat-base-url", "https://x.org/v1"], "for a compat/ answerer"),
    (["--corpus-file-tools", "--backend", "pi"], "harness backend"),
])
def test_run_refuses_incomplete_paper_setups(tmp_path, live_env, capsys, extra, match):
    with pytest.raises(SystemExit):
        run._args(_base(tmp_path) + extra)
    assert match in capsys.readouterr().err


def test_a_vector_setup_without_a_shell_parses_and_records_it(tmp_path, live_env):
    a = run._args(_base(tmp_path) + ["--corpus-file-tools", "--corpus-search", "--corpus-index", "/i",
                                     "--embed-ledger", "/e", "--embed-cap", "0",
                                     "--embed-url", "http://127.0.0.1:8811/v1/embeddings",
                                     "--model", "compat/glm-5.3-flash-int4", "--effort", "none",
                                     "--compat-base-url", "http://127.0.0.1:8795/aigw/v1"])
    setup = run.setup_identity(a, "S")
    assert setup["corpus_file_tools"] is True and "shell" not in setup
    ident = run.answerer_identity(a)
    assert ident == {"model": "compat/glm-5.3-flash-int4", "reasoning_effort": None, "route": "openai-compat-chat",
                     "base_url": "http://127.0.0.1:8795/aigw/v1"}


def test_vector_only_and_grep_only_parse_and_record_their_switches(tmp_path, live_env):
    vec = ["--corpus-search", "--corpus-index", "/i", "--embed-ledger", "/e", "--embed-cap", "0",
           "--embed-url", "http://127.0.0.1:8811/v1/embeddings"]
    a = run._args(_base(tmp_path) + vec)  # vector-only: search, no file tools, no shell
    setup = run.setup_identity(a, "S")
    assert setup["corpus_search"] is True and "corpus_file_tools" not in setup and "shell" not in setup
    a = run._args(_base(tmp_path) + ["--corpus-file-tools", "--corpus-no-read"])  # grep-only
    setup = run.setup_identity(a, "S")
    assert setup["corpus_no_read"] is True and "corpus_no_grep" not in setup
    tool = ci.search_tool(None, lambda q: [1.0], read_hint=ci.SEARCH_READ_HINT_NONE)
    assert tool.description.endswith("there is no tool to open the whole file.") and "bash" not in tool.description


def test_openai_direct_records_the_relay_url_only_when_set(tmp_path, live_env, monkeypatch):
    a = run._args(_base(tmp_path) + ["--corpus-file-tools", "--model", "openai-direct/gpt-6-sol"])
    assert "request_url" not in run.answerer_identity(a)
    monkeypatch.setenv("OKG_EVAL_OPENAI_URL", "http://127.0.0.1:8795/openai/v1/responses?x=1")
    assert run.answerer_identity(a)["request_url"] == "http://127.0.0.1:8795/openai/v1/responses"
    assert openai_direct.bare_model("openai-direct/gpt-6-astra") == "gpt-6-astra"
    assert set(openai_direct.PRICES) >= {"gpt-6-luna", "gpt-6-sol", "gpt-6-astra"}


def test_the_judge_url_keeps_no_credentials_or_query():
    assert score._url_only("http://u:p@127.0.0.1:8795/openai/v1/responses?q#f") == \
        "http://127.0.0.1:8795/openai/v1/responses"


# ---- the paper-rerun config and its live-tools file -------------------------------------------------------------

def test_the_live_tools_file_is_rucio_and_dbs_only(live_env):
    spec = live_tools.load(str(EXAMPLES / "live-tools-rucio-dbs.toml"))
    rec = spec.record()
    text = json.dumps(rec)
    assert [e.name for e in spec.endpoints] == ["rucio", "dbs"] and "events" not in text.lower()
    assert spec.okg_instructions is False


@pytest.fixture
def paper_env(monkeypatch, tmp_path, live_env):
    monkeypatch.setenv("CMS_PAPER_KEY_DIR", str(tmp_path / "key"))
    monkeypatch.setenv("CMS_EVAL_HOME", str(tmp_path))


@pytest.mark.parametrize("variant, arm, flags, absent", [
    ("paper-none", "none", [], ["--live-tools", "--corpus-search", "--shell"]),
    ("paper-vector", "corpus-live", ["--live-tools", "--corpus-search", "--corpus-file-tools", "--corpus-no-grep"],
     ["--shell", "--corpus-no-read"]),
    ("paper-grep", "corpus-live", ["--live-tools", "--corpus-file-tools"],
     ["--shell", "--corpus-search", "--corpus-no-grep", "--corpus-no-read"]),
    ("paper-hybrid", "corpus-live", ["--live-tools", "--corpus-search", "--corpus-file-tools"],
     ["--shell", "--corpus-no-grep", "--corpus-no-read"]),
    ("paper-vector-only", "corpus-live", ["--live-tools", "--corpus-search"], ["--shell", "--corpus-file-tools"]),
    ("paper-grep-only", "corpus-live", ["--live-tools", "--corpus-file-tools", "--corpus-no-read"],
     ["--shell", "--corpus-search", "--corpus-no-grep"]),
    ("paper-graph", "okg-live", ["--live-tools", "--okg-tools"], ["--corpus-search", "--okg-allow-query"]),
    ("paper-shell", "corpus-live", ["--live-tools", "--shell", "--shell-timeout"], ["--corpus-search"]),
    ("paper-shell-nolive", "corpus", ["--shell", "--shell-timeout"], ["--live-tools", "--corpus-search"]),
    ("paper-live-only", "live", ["--live-tools"], ["--shell", "--corpus-search", "--corpus-file-tools", "--okg-tools"]),
])
def test_paper_variants_expand_to_their_setups(paper_env, variant, arm, flags, absent):
    argv, rec = eval_config.expand(["--config", str(CFG), "--variant", variant], "run", arm_info=run._arm_info)
    assert argv[argv.index("--arm") + 1] == arm
    for f in flags:
        assert f in argv, (variant, f)
    for f in absent:
        assert f not in argv, (variant, f)
    assert argv[argv.index("--model") + 1] == "openai-direct/gpt-6-luna"
    assert argv[argv.index("--judge-after") + 1] == "openai-direct:gpt-6-luna"
    assert argv[argv.index("--judge-effort") + 1] == "xhigh"
    if variant == "paper-graph":
        assert argv[argv.index("--okg-tools") + 1].split(",") == ["inspect", "search", "expand", "filter", "map",
                                                                   "aggregate", "run"]
    assert rec["variant"]["name"] == variant


def test_the_paper_config_reads_an_export_and_has_one_judge_pass(paper_env):
    cfg = eval_config.load(CFG)
    assert cfg.raw["golden_set"] == {"loader": "export_dir", "path": "${CMS_PAPER_KEY_DIR}"}
    assert cfg.judge["passes"] == 1 and cfg.judge["model"] == "gpt-6-luna" and cfg.judge["reasoning_effort"] == "xhigh"
    prompts = {v: (CFG.parent / t["system_prompt"]).read_text() for v, t in cfg.variants.items()}
    tail = {v: p[p.index("\nAnswering:"):] for v, p in prompts.items()}
    assert len(set(tail.values())) == 1  # every setup's prompt ends with the same answering lines
    assert "query" not in prompts["paper-graph"].split("Knowledge store:")[1].split("\n")[0]
    assert "MONIT" not in "".join(prompts.values())


# ---- the results CSV --------------------------------------------------------------------------------------------

def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_paper_csv_rows_in_the_agreed_format(tmp_path):
    runs = tmp_path / "runs"
    relay = "http://127.0.0.1:8795"
    _write(runs / "glm-vector-1" / "records.jsonl", [
        {"qid": "q1", "attempt": a, "answerer": {"model": "compat/glm-5.3-flash-int4", "route": "openai-compat-chat",
                                                  "base_url": relay + "/aigw/v1"},
         "setup": {"variant": "paper-vector"}} for a in (1, 2, 3)])
    _write(runs / "luna-none-1" / "records.jsonl", [
        {"qid": "q1", "attempt": 1, "answerer": {"model": "openai-direct/gpt-6-luna"}, "setup": {"variant": "paper-none"}}])
    sc = tmp_path / "score"
    _write(sc / "rows.jsonl", [
        {"arm": "a", "item_id": "q1", "attempt": 1, "run_id": "glm-vector-1", "status": "answered", "failure": None,
         "facts": {"score": {"required_recall": 0.75, "contradicted": 1}, "evaluation_failed": None}},
        {"arm": "a", "item_id": "q1", "attempt": 2, "run_id": "glm-vector-1", "status": "failed",
         "failure": "empty_answer", "facts": {"score": {"required_recall": 0.0, "contradicted": 0}}},
        {"arm": "a", "item_id": "q1", "attempt": 3, "run_id": "glm-vector-1", "status": "answered", "failure": None,
         "facts": {"score": None, "evaluation_failed": "judge_error"}},
        {"arm": "b", "item_id": "q1", "attempt": 1, "run_id": "luna-none-1", "status": "answered", "failure": None,
         "facts": {"score": {"required_recall": 1.0, "contradicted": 0}}}])
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"run_record": {"judged_by": {"request_url": relay + "/openai/v1/responses"}}}))
    out = tmp_path / "results.csv"
    assert paper_csv.main(["--runs-root", str(runs), "--pass", f"1={sc},{summary}", "--relay-url", relay,
                           "--out", str(out)]) == 0
    rows = list(csv.DictReader(out.open()))
    assert list(rows[0]) == paper_csv.COLUMNS and len(rows) == 3  # the ungraded try is left out
    by = {(r["model"], r["try"]): r for r in rows}
    assert by[("glm-5.3-flash-int4", "1")] | {} == {"run_id": "glm-vector-1", "model": "glm-5.3-flash-int4",
                                                    "setup": "vector", "question_id": "q1", "try": "1",
                                                    "judge_pass": "1", "recall": "0.7500", "wrong": "1",
                                                    "failed": "0", "empty": "0", "relay": "1"}
    assert by[("glm-5.3-flash-int4", "2")]["failed"] == "1" and by[("glm-5.3-flash-int4", "2")]["empty"] == "1"
    assert by[("gpt-6-luna", "1")]["relay"] == "0" and by[("gpt-6-luna", "1")]["setup"] == "none"


def test_compat_lowers_max_tokens_once_to_fit_the_window(ledger, keyfile):
    sent = []
    err = ('{"error":{"message":"litellm.ContextWindowExceededError: Hosted_vllmException - {\\"error\\":{\\"message\\":'
           '\\"This model\'s maximum context length is 131072 tokens. However, you requested 64000 output tokens and '
           'your prompt contains at least 67073 input tokens, for a total of at least 131073 tokens.\\"}}"}}')

    def handler(req):
        sent.append(json.loads(req.content)["max_tokens"])
        return httpx.Response(400, text=err) if len(sent) == 1 else httpx.Response(200, json=_chat_reply())
    c = _compat(ledger, keyfile, handler)
    msg, _ = asyncio.run(c.chat([{"role": "user", "content": "q"}], purpose="answer", qid="q", max_tokens=64000))
    assert sent == [64000, 131072 - 67073 - openai_compat.WINDOW_MARGIN] and msg["max_tokens_lowered_to"] == sent[1]
    # a prompt that leaves less than MIN_OUTPUT_TOKENS is a real overflow; and the limit is lowered only once
    full = err.replace("67073", "129000")
    c2 = _compat(ledger, keyfile, lambda req: httpx.Response(400, text=full))
    with pytest.raises(llm.APIError, match="context length"):
        asyncio.run(c2.chat([{"role": "user", "content": "q"}], purpose="answer", qid="q", max_tokens=64000))
    n = []

    def always(req):
        n.append(1)
        return httpx.Response(400, text=err)
    c3 = _compat(ledger, keyfile, always)
    with pytest.raises(llm.APIError, match="context length"):
        asyncio.run(c3.chat([{"role": "user", "content": "q"}], purpose="answer", qid="q", max_tokens=64000))
    assert len(n) == 2  # the same numbers again: no smaller fit, so the error stands
    # "at least M" is a lower bound: a second error naming a larger prompt lowers again, at most MAX_LOWERINGS times
    errs = iter([err, err.replace("67073", "70000").replace("64000 output", "63743 output")])
    got = []

    def growing(req):
        got.append(json.loads(req.content)["max_tokens"])
        e = next(errs, None)
        return httpx.Response(400, text=e) if e else httpx.Response(200, json=_chat_reply())
    c4 = _compat(ledger, keyfile, growing)
    msg, _ = asyncio.run(c4.chat([{"role": "user", "content": "q"}], purpose="answer", qid="q", max_tokens=64000))
    assert got == [64000, 63743, 131072 - 70000 - 256] and msg["max_tokens_lowered_to"] == got[-1]
