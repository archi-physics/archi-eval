"""The non-okg baselines: the corpus-live setup, the corpus mount and the okgq-free sandbox, the egress proxy's
request checks, empty and cut answers from agent backends, and the new record keys. All text is synthetic; no model is
called. The sandbox tests need Linux with bubblewrap, as test_sandbox.py's."""
from __future__ import annotations

import asyncio
import json
import shutil
import socket
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import answer
import arms
import backends
import eval_config as ec
import fixtures
import llm
import run
import sandbox
import scan_private
import serve

BWRAP = shutil.which("bwrap") or "/usr/bin/bwrap"
EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "compops"
PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
SYSTEM = "You answer synthetic questions."
QUESTION = "What does the synthetic flag frob do?"


@pytest.fixture
def bwrap_ready():
    if not (sys.platform.startswith("linux") and Path(BWRAP).exists() and Path("/usr/bin/python3").exists()):
        pytest.fail("the sandbox tests need Linux with bubblewrap and /usr/bin/python3")


linux_bwrap = pytest.mark.usefixtures("bwrap_ready")


# ---- eval.toml ---------------------------------------------------------------------------------------------------


def test_the_flags_the_config_sets_are_refused_on_the_command_line():
    for flag in ("--shell-timeout", "--corpus-search"):
        assert flag in ec.MANAGED["run"]


# ---- the arm and run.py's checks ------------------------------------------------------------------------------

def test_corpus_live_is_registered_with_no_okg():
    arm = arms.resolve("corpus-live")
    assert arm.corpus_kind == "directory" and arm.takes_live_tools and not arm.uses_okg and arm.okgq is False


def _base(tmp_path):
    return ["--bundle", str(tmp_path / "b.zip"), "--run-id", "t", "--code-rev", "r", "--private-dir", str(tmp_path),
            "--out", str(tmp_path / "o.json"), "--ledger", str(tmp_path / "l"), "--arm", "corpus-live",
            "--corpus", str(tmp_path), "--live-tools", str(EXAMPLES / "live-tools-rucio-dbs.toml")]


@pytest.fixture
def live_env(monkeypatch, tmp_path):
    tok = tmp_path / "tok"
    tok.write_text("t")
    tok.chmod(0o600)
    for k in ("CMS_LIVE_RUCIO_URL", "CMS_LIVE_DBS_URL"):
        monkeypatch.setenv(k, "http://127.0.0.1:9/mcp")
    monkeypatch.setenv("CMS_LIVE_TOKEN_FILE", str(tok))


@pytest.mark.parametrize("extra, match", [
    ([], "reads its corpus with a shell"),
    (["--shell", "with-tools", "--sandbox-bind", "/x", "--corpus-search", "--backend", "pi"], "harness backend"),
    (["--shell", "with-tools", "--sandbox-bind", "/x", "--corpus-search"], "needs --corpus-index"),
    (["--shell", "with-tools", "--sandbox-bind", "/x", "--corpus-index", "/i"], "go with --corpus-search"),
    (["--shell", "with-tools", "--sandbox-bind", "/x", "--shell-timeout", "120", "--backend", "pi"],
     "harness's own bash limit"),
])
def test_run_refuses_an_incomplete_corpus_setup(tmp_path, live_env, capsys, extra, match):
    with pytest.raises(SystemExit):
        run._args(_base(tmp_path) + extra)
    assert match in capsys.readouterr().err


def test_a_complete_corpus_setup_parses(tmp_path, live_env):
    a = run._args(_base(tmp_path) + ["--shell", "with-tools", "--sandbox-bind", "/x", "--effort", "xhigh",
                                     "--shell-timeout", "120", "--corpus-search", "--corpus-index", "/i",
                                     "--embed-ledger", "/e", "--embed-cap", "100"])
    assert a.shell_timeout == 120
    setup = run.setup_identity(a, SYSTEM)
    assert setup["shell_timeout_s"] == 120 and setup["corpus_search"] is True and "model_credential" not in setup
    assert run.features(a)["limits"]["shell_timeout_s"] == 120
    plain = run._args(_base(tmp_path) + ["--shell", "with-tools", "--sandbox-bind", "/x"])
    assert "shell_timeout_s" not in run.setup_identity(plain, SYSTEM)  # the default leaves earlier setups unchanged
    assert "shell_timeout_s" not in run.features(plain)["limits"]


# ---- the corpus-live toolset (a fixture MCP server stands in for the live servers) ---------------------------

TOOLS = [{"name": "list_rses", "description": "List synthetic RSEs.",
          "inputSchema": {"type": "object", "properties": {"expr": {"type": "string"}}}}]


@pytest.fixture(scope="module")
def mcp_server(tmp_path_factory):
    d = tmp_path_factory.mktemp("mcp")
    (d / "tools.json").write_text(json.dumps(TOOLS))
    (d / "fx.json").write_text(json.dumps({}))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc, token = fixtures.start(tools=d / "tools.json", fixtures=d / "fx.json", port=port, log=d / "serve.log",
                                 call_log=d / "calls.jsonl")
    try:
        yield {"url": f"http://127.0.0.1:{port}/mcp", "token": token}
    finally:
        serve.stop(proc)


def _live_file(tmp_path, srv) -> Path:
    tok = tmp_path / "live-token"
    tok.write_text(srv["token"])
    tok.chmod(0o600)
    f = tmp_path / "live.toml"
    f.write_text(f'schema = "okg-live-tools/1"\nmethod = "live"\nokg_instructions = false\n\n[[endpoints]]\n'
                 f'name = "rucio"\nurl = "{srv["url"]}"\ntoken_file = "{tok}"\ntools = "all"\nserver = "fixture"\n')
    return f


def _corpus(root: Path) -> Path:
    c = root / "corpus"
    (c / "jira" / "P").mkdir(parents=True)
    (c / "jira" / "P" / "P-1.json").write_text(json.dumps({"key": "P-1", "summary": "synthetic frob"}))
    (c / "README.md").write_text("# synthetic\n")
    return c


def test_the_corpus_toolset_has_only_the_live_tools_and_names_the_corpus(tmp_path, mcp_server, monkeypatch):
    import argparse
    import corpus_arm
    import corpus_index
    c = _corpus(tmp_path)
    a = argparse.Namespace(live_tools=str(_live_file(tmp_path, mcp_server)), corpus=str(c), corpus_search=False,
                           run_id="t")
    ts = corpus_arm.build(arms.ArmContext(args=a, corpus=str(c)))
    assert [e.name for e in ts.endpoints] == ["rucio"] and ts.local_tools == []
    assert ts.record["okg_server"] is None and ts.record["okgq"] is False and ts.record["corpus_mount"] == "/corpus"
    out = asyncio.run(ts.prepare())
    digest = corpus_index.corpus_digest(c)
    assert out["corpus"] == digest and out["setup"]["corpus_sha256"] == digest["sha256"]
    assert out["live_endpoints"]["rucio"]["server_tools"] == ["list_rses"]
    assert str(tmp_path) not in json.dumps({k: v for k, v in out.items() if k != "live_endpoints"})


def test_an_index_of_another_corpus_is_refused(tmp_path, mcp_server, monkeypatch):
    import argparse
    import build_index
    import corpus_arm
    import corpus_index
    c = _corpus(tmp_path)
    settings = build_index.build_settings(corpus_index.EMBED_MODEL, 4)
    con, digest = build_index.prepare(c, tmp_path / "idx", settings)
    import numpy as np
    for (cid,) in con.execute("SELECT id FROM chunks").fetchall():
        con.execute("INSERT INTO vectors (id, v) VALUES (?, ?)", (cid, (np.ones(4, dtype=np.float32) / 2).tobytes()))
    con.commit()
    build_index.finish(con, tmp_path / "idx", digest, settings, 0.0)
    (c / "README.md").write_text("# changed\n")
    key = tmp_path / "k"
    key.write_text("k")
    monkeypatch.setenv("EMBED_KEY_FILE", str(key))
    a = argparse.Namespace(live_tools=str(_live_file(tmp_path, mcp_server)), corpus=str(c), corpus_search=True,
                           corpus_index=str(tmp_path / "idx"), embed_ledger=str(tmp_path / "el"), embed_cap=1.0,
                           run_id="t")
    ts = corpus_arm.build(arms.ArmContext(args=a, corpus=str(c)))
    assert [t.name for t in ts.local_tools] == ["search"] and ts.record["search"]["chunks"] >= 2
    with pytest.raises(SystemExit, match="built from another corpus"):
        asyncio.run(ts.prepare())
    ts.close()


# ---- the corpus mount ----------------------------------------------------------------------------------------

def test_the_corpus_mount_is_checked_and_read_only(tmp_path, monkeypatch):
    user_tmp = tmp_path / "vt"
    lane = user_tmp / "work-a"
    corpus = lane / "corpus" / "v1"
    corpus.mkdir(parents=True)
    other = user_tmp / "work-b" / "corpus"
    other.mkdir(parents=True)
    cfg = sandbox.SandboxConfig(corpus=str(corpus), lane_root=str(lane))
    sandbox.check_corpus(cfg, [], user_tmp=user_tmp)
    with pytest.raises(SystemExit, match="outside this run's own folder"):
        sandbox.check_corpus(sandbox.SandboxConfig(corpus=str(other), lane_root=str(lane)), [], user_tmp=user_tmp)
    with pytest.raises(SystemExit, match="secret of this run"):
        sandbox.check_corpus(cfg, [str(corpus / "key")], user_tmp=user_tmp)
    with pytest.raises(SystemExit, match="not an existing absolute folder"):
        sandbox.check_corpus(sandbox.SandboxConfig(corpus="rel"), [], user_tmp=user_tmp)
    with pytest.raises(SystemExit, match="shared folder"):
        sandbox.check_corpus(sandbox.SandboxConfig(corpus=str(user_tmp)), [], user_tmp=user_tmp)
    argv = sandbox.bwrap_argv(cfg, tmp_path, cwd=tmp_path, routes={}, program=["true"])
    i = argv.index(str(corpus))
    assert argv[i - 1] == "--ro-bind" and argv[i + 1] == "/corpus"
    assert cfg.record()["corpus_mount"] == "/corpus" and cfg.record()["okgq"] is True
    assert "corpus_mount" not in sandbox.SandboxConfig().record()  # earlier setups' records unchanged


def test_the_bash_description_names_its_limit():
    assert sandbox.shell_description() == sandbox.SHELL_DESCRIPTION and "30 s per command" in sandbox.SHELL_DESCRIPTION
    tool = sandbox.shell_tool(sandbox.SandboxConfig(shell_timeout_s=120))
    assert "120 s per command" in tool.description


@pytest.fixture
def short_tmp():
    d = Path(tempfile.mkdtemp(prefix="okgn-", dir="/tmp"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _eps(srv):
    return [answer.Endpoint(name="rucio", url=srv["url"], token=srv["token"], allow=["list_rses"],
                            instructions=False)]


def _harness_ctx(short_tmp, corpus):
    ctx = backends.make_context("harness", model="openai/gpt-6-luna", effort="xhigh", ledger=None, run_id="t",
                                log_dir=short_tmp / "logs")
    ctx.shell = "with-tools"
    ctx.sandbox = sandbox.SandboxConfig(bwrap=BWRAP, corpus=str(corpus), okgq=False, shell_timeout_s=120)
    ctx.tmp_root = str(short_tmp / "agent-tmp")
    (short_tmp / "agent-tmp").mkdir(exist_ok=True)
    return ctx


@linux_bwrap
def test_our_shell_check_sees_the_corpus_read_only_and_no_okgq(short_tmp, mcp_server):
    corpus = _corpus(short_tmp)
    out = asyncio.run(backends.shell_check(_harness_ctx(short_tmp, corpus), _eps(mcp_server), base_prompt=SYSTEM,
                                           tool_timeout=30, setup_retries=0, secret_values=[], secret_paths=[]))
    assert out["passed"] and out["corpus_read_only"] and out["okgq_absent"] and out["okgq_tools"] is None
    assert out["mcp_servers"] == ["rucio"] and out["nothing_left"]


@linux_bwrap
def test_a_harness_try_reads_the_corpus_writes_nothing_and_has_no_tool_route(short_tmp, mcp_server):
    corpus = _corpus(short_tmp)
    ctx = _harness_ctx(short_tmp, corpus)

    class Model:
        """Asks bash three things, then answers."""
        def __init__(self):
            self.n = 0

        async def chat(self, messages, **kw):
            self.n += 1
            cmds = ["cat /corpus/jira/P/P-1.json", "touch /corpus/new 2>&1; echo rc=$?",
                    "command -v okgq || echo no-okgq; ls /corpus"]
            if self.n <= len(cmds):
                return {"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"c{self.n}", "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": cmds[self.n - 1]})}}]}, {}
            return {"role": "assistant", "content": "done", "finish_reason": "stop"}, {}

        async def aclose(self):
            return None
    ans = asyncio.run(backends.answer(ctx, Model(), _eps(mcp_server), {"id": "q1", "question": QUESTION},
                                      max_calls=5, base_prompt=SYSTEM, tool_timeout=60, answer_timeout=120,
                                      setup_retries=0))
    assert ans["stopped"] == "answered", ans["error"]
    a, b, c = (x["response"] for x in ans["calls"])
    assert "synthetic frob" in a and "rc=1" in b and "no-okgq" in c and "README.md" in c
    assert not (corpus / "new").exists()
    assert ans["backend"]["native_shell"]["time_limit"] == "120 s per command"


# ---- the egress proxy -------------------------------------------------------------------------------------------

@pytest.fixture
def upstream():
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("content-length") or 0)
            seen.append({"path": self.path, "authorization": self.headers.get("authorization"),
                         "body": self.rfile.read(n).decode("utf-8", "replace")})
            out = b"data: {}\n\n"
            self.send_response(200)
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *_a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield {"url": f"http://127.0.0.1:{srv.server_address[1]}", "seen": seen}
    srv.shutdown()
    srv.server_close()


async def _raw(sock_path: Path, request: bytes) -> bytes:
    r, w = await asyncio.open_unix_connection(str(sock_path))
    w.write(request)
    await w.drain()
    data = await r.read()
    w.close()
    return data


def _post(path, body, headers=b""):
    b = json.dumps(body).encode()
    return b"POST %s HTTP/1.1\r\nhost: x\r\n%scontent-length: %d\r\n\r\n%s" % (path.encode(), headers, len(b), b)


P = "/api/v1/chat/completions"


def _pi_ctx(tmp_path, effort="xhigh"):
    return backends.BackendContext(backend=backends.resolve("pi"), model="openai/gpt-6-luna",
                                   agent_model="openrouter/openai/gpt-6-luna", effort=effort, ledger=None, run_id="r",
                                   log_dir=tmp_path)


# ---- empty and cut answers from agents --------------------------------------------------------------------------

@pytest.mark.parametrize("final, label", [("", "empty_answer"), ("   \n", "empty_answer"), ("an answer", None)])
def test_an_agents_empty_final_answer_fails_as_empty_answer(tmp_path, monkeypatch, final, label):
    async def fake_run(ctx, endpoints, q, **kw):
        return final
    b = backends.Backend("fake-agent", fake_run)
    ctx = backends.BackendContext(backend=b, model="m", agent_model="m", effort=None, ledger=None, run_id="r",
                                  log_dir=tmp_path)
    ans = asyncio.run(backends.answer(ctx, None, [], {"id": "q", "question": QUESTION}, max_calls=1,
                                      base_prompt=SYSTEM, tool_timeout=1, answer_timeout=10, setup_retries=0))
    assert ans["failure"] == label and ans["stopped"] == ("failed" if label else "answered")


def test_pi_stopping_at_its_output_limit_fails_as_output_limit(tmp_path):
    class Proc:
        returncode = 0

        async def events(self):
            yield {"type": "message_end", "message": {"role": "assistant", "stopReason": "length",
                                                       "usage": {"input": 10, "output": 128000},
                                                       "content": [{"type": "text", "text": "partial"}]}}

        async def stop(self, *_a):
            return None
    st = {"calls": [], "llm_turns": [], "info": {}}
    with pytest.raises(backends.AgentFailed) as e:
        asyncio.run(backends._pi_events(_pi_ctx(tmp_path), Proc(), {"id": "q"}, {}, st, 5))
    assert e.value.label == "output_limit"


@pytest.mark.parametrize("text, label", [("string too long. Expected a string with maximum length", "context_overflow"),
                                         ("http 507: exceeded request buffer limit", "context_overflow"),
                                         ("response incomplete: max_output_tokens", "output_limit"),
                                         ("pi: output limit: stop reason length", "output_limit"),
                                         ("unknown parameter max_output_tokens", "api_error"),
                                         ("http 500", "api_error")])
def test_provider_texts_are_classified(text, label):
    assert backends.classify(text) == label


# ---- committed results ----------------------------------------------------------------------------------------

def test_the_new_record_keys_pass_the_committed_result_check(tmp_path):
    ctx = backends.make_context("harness", model="openai/gpt-6-luna", effort="xhigh", ledger=None, run_id="t",
                                log_dir=tmp_path)
    ctx.shell, ctx.sandbox = "with-tools", sandbox.SandboxConfig(corpus="/x", okgq=False, shell_timeout_s=120)
    pi = _pi_ctx(tmp_path)
    # the new keys only: the sandbox's `routes` text and Pi's `prompt_added` are earlier keys, checked elsewhere
    harness_rec = {k: v for k, v in ctx.record().items() if k != "sandbox"}
    harness_rec["sandbox_new_keys"] = {k: v for k, v in ctx.sandbox.record().items() if k in ("corpus_mount", "okgq")}
    pi_rec = {k: v for k, v in pi.record().items() if k != "prompt_added"}
    summary = {"run_record": {"backend": harness_rec, "answerer": {"model": "openai/gpt-6-luna",
                                                                    "reasoning_effort": "xhigh"},
                              "limits": {"shell_timeout_s": 120}},
               "shell_check": {"corpus_read_only": True, "okgq_absent": True, "mcp_servers": ["rucio"]},
               "arm": {"toolset": {"corpus_mount": "/corpus", "okg_server": None, "okgq": False,
                                   "search": {"index_sha256": "a" * 64, "corpus_sha256": "b" * 64, "chunks": 3,
                                              "embedding": {"model": "m", "dimensions": 768, "endpoint": "e"},
                                              "chunker": {"version": "1", "chunk_chars": 1000, "overlap": 0},
                                              "embed_cap_usd": 100.0, "top_k_default": 5, "reply_cap_bytes": 20480}},
                       "corpus": {"kind": "directory", "path_name": "v1"}}}
    problems = [x for x in scan_private.check_result(summary) if "sandbox_new_keys: key" not in x]
    problems += scan_private.check_result({"run_record": {"backend": pi_rec}})
    assert problems == [], problems


# ---- spend stops, search counts, request bodies ------------------------------------------------------------------


def test_a_spend_stop_inside_a_local_tool_stops_the_run():
    """The search tool's query embedding past its cap stops the run, not just that call."""
    class Model:
        async def chat(self, messages, **kw):
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"query": "x"}'}}]}, {}

    def broke(_args):
        raise llm.BudgetExceeded("embeddings: synthetic cap")
    tool = answer.LocalTool("search", "d", {"type": "object"}, broke)
    with pytest.raises(llm.BudgetExceeded):
        asyncio.run(answer.answer_multi(Model(), [], {"id": "q", "question": QUESTION}, local_tools=[tool],
                                        base_prompt=SYSTEM))


def test_search_calls_and_failures_are_counted_per_try():
    calls = [{"tool": "search", "endpoint": answer.LOCAL, "error": False, "ms": 1, "bytes": 1},
             {"tool": "search", "endpoint": answer.LOCAL, "error": True, "ms": 1, "bytes": 1},
             {"tool": "bash", "endpoint": answer.LOCAL, "error": True, "ms": 1, "bytes": 1}]
    q = {"id": "q", "category": "c"}
    rec = {"answer": {"calls": calls, "llm_turns": [], "stopped": "answered", "failure": None, "wall_ms": 1,
                      "tools_offered": ["bash", "search"]}, "score": None}
    row = run._summarize_question(q, rec)
    assert (row["search_calls"], row["search_failures"]) == (2, 1)
    rec["answer"]["tools_offered"] = ["bash"]
    assert "search_calls" not in run._summarize_question(q, rec)  # other setups' rows are unchanged


def test_a_zstd_bomb_is_refused_without_filling_memory():
    import subprocess
    small = subprocess.run(["/usr/bin/zstd", "-q", "-c"], input=b"{}" * 10, capture_output=True).stdout
    assert sandbox.unzstd(small) == b"{}" * 10
    bomb = subprocess.run(["/usr/bin/zstd", "-q", "-c", "-19"], input=b"\0" * (2 << 20), capture_output=True).stdout
    assert len(bomb) < 4096
    assert sandbox.unzstd(bomb, limit=1 << 20) is None and sandbox.unzstd(bomb, limit=4 << 20) == b"\0" * (2 << 20)
    assert sandbox.unzstd(b"not zstd") is None


def test_a_request_body_over_the_cap_is_refused(tmp_path, upstream, monkeypatch):
    monkeypatch.setattr(sandbox, "MAX_REQUEST_BYTES", 100)

    async def go():
        async with sandbox.EgressProxy(tmp_path / "m.sock", upstream=upstream["url"], allow_paths=(P,)) as eg:
            big = await _raw(eg.sock_path, _post(P, {"model": "m", "x": "y" * 200}))
            chunked = await _raw(eg.sock_path, b"POST %s HTTP/1.1\r\ntransfer-encoding: chunked\r\n\r\n"
                                 b"c8\r\n%s\r\n0\r\n\r\n" % (P.encode(), b"z" * 200))
            return big, chunked, eg
    big, chunked, eg = asyncio.run(go())
    assert big.startswith(b"HTTP/1.1 403") and chunked.startswith(b"HTTP/1.1 403") and upstream["seen"] == []
    assert eg.refused == ["POST /api body", "POST /api body"]


def test_a_zstd_body_is_checked_after_decompressing(tmp_path, upstream):
    import subprocess
    ok = subprocess.run(["/usr/bin/zstd", "-q", "-c"], input=json.dumps({"model": "gpt-6-luna"}).encode(),
                        capture_output=True).stdout
    bad = subprocess.run(["/usr/bin/zstd", "-q", "-c"], input=json.dumps({"model": "gpt-6-astra"}).encode(),
                         capture_output=True).stdout

    def raw(body):
        return b"POST %s HTTP/1.1\r\ncontent-encoding: zstd\r\ncontent-length: %d\r\n\r\n%s" % (P.encode(), len(body),
                                                                                              body)

    async def go(decode):
        async with sandbox.EgressProxy(tmp_path / f"z{decode}.sock", upstream=upstream["url"], allow_paths=(P,),
                                       model="gpt-6-luna", decode_zstd=decode) as eg:
            return [await _raw(eg.sock_path, raw(b)) for b in (ok, bad)], eg
    (a, b), eg = asyncio.run(go(True))
    assert a.startswith(b"HTTP/1.1 200") and b.startswith(b"HTTP/1.1 403") and eg.refused == ["POST /api model"]
    (c, _d), eg2 = asyncio.run(go(False))
    assert c.startswith(b"HTTP/1.1 403") and eg2.refused[0] == "POST /api body"  # not asked to decode: refused


def test_the_golden_set_and_its_folder_are_never_in_a_sandbox(tmp_path, live_env):
    a = run._args(_base(tmp_path) + ["--shell", "with-tools", "--sandbox-bind", "/x"])
    bundle = Path(a.bundle).resolve()
    assert run.private_paths(a) == [str(bundle), str(bundle.parent)]
    user_tmp = tmp_path / "vt"
    lane = user_tmp / "work-a"
    gold = lane / "gold"
    (gold / "corpus").mkdir(parents=True)
    with pytest.raises(SystemExit, match="secret of this run"):
        sandbox.check_corpus(sandbox.SandboxConfig(corpus=str(gold / "corpus"), lane_root=str(lane)),
                             [str(gold / "bundle.zip"), str(gold)], user_tmp=user_tmp)


# ---- the judge loop -----------------------------------------------------------------------------------------------


def test_the_judge_loop_stops_the_run_on_a_provider_stop(tmp_path):
    """A judge whose provider refuses in a way that would repeat stops the run, never an evaluation_failed record."""
    class Judge:
        async def chat(self, *a, **kw):
            raise llm.ProviderStop("synthetic: http 401, the key was refused")
    q = {"id": "q1", "question": QUESTION, "reference_answer": "frob",
         "atoms": [{"id": "a1", "text": "frob is synthetic", "required": True}]}
    ans = {"answer": "frob is synthetic", "failure": None, "stopped": "answered"}
    ledger = llm.Ledger(tmp_path / "l.jsonl", 1.0, 0.0, "t")
    with pytest.raises(llm.ProviderStop, match="key was refused"):
        asyncio.run(run.attempt_record(Judge(), q, ans, 1, ledger, judge={"model": "openai/gpt-6-luna"}))
