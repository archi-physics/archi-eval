"""backends.py: each agent backend against a fake agent program written by the test.

No network beyond loopback, no model and no real agent: each fake is a small Python script that records its
command line, environment and input files to a log, then prints a canned event stream chosen by a scenario
file. The MCP servers are the harness's own fixture server on loopback. All text is synthetic.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import socket
import stat
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

import answer
import backends
import eval_config
import fixtures
import llm
import run
import serve

TOOLS = [
    {"name": "search", "description": "find", "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}}},
    {"name": "inspect", "description": "read", "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}}},
]
SERVED = "Served instructions for the synthetic server."
BASE = "You answer synthetic questions."
Q = {"id": "q1", "question": "What does the synthetic flag frob do?", "reference_answer": "", "category": "c",
     "atoms": [{"id": "a1", "text": "it frobs", "required": True, "answer_source": "doc"}]}
OR_KEY = "test-key-not-real-or"
LONG = "synthetic result line. " * 40  # longer than result_head's 300 characters


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def mcp_server(tmp_path_factory):
    d = tmp_path_factory.mktemp("mcp")
    (d / "tools.json").write_text(json.dumps(TOOLS))
    (d / "fx.json").write_text(json.dumps({}))
    (d / "instr.md").write_text(SERVED)
    port = _free_port()
    proc, token = fixtures.start(tools=d / "tools.json", fixtures=d / "fx.json", port=port, log=d / "serve.log",
                                 call_log=d / "calls.jsonl", instructions_file=d / "instr.md")
    try:
        yield {"url": f"http://127.0.0.1:{port}/mcp", "token": token, "calls": d / "calls.jsonl"}
    finally:
        serve.stop(proc)


def endpoints(srv, allow=("search", "inspect")):
    """The okg endpoint (allow-list, served instructions) and the fixture endpoint (per-question header)."""
    return [answer.Endpoint(name="okg", url=srv["url"], token=srv["token"], allow=list(allow)),
            answer.Endpoint(name="fixtures", url=srv["url"], token=srv["token"],
                            headers={fixtures.CASE_HEADER: "q1"}, instructions=False)]


OFFERED = ["mcp__fixtures__inspect", "mcp__fixtures__search", "mcp__okg__inspect", "mcp__okg__search"]

COMMON = r'''#!__PY__
import json, os, sys, time
LOG, SCEN = "__LOG__", "__SCEN__"
def log(x):
    with open(LOG, "a") as f:
        f.write(json.dumps(x) + "\n")
def out(m):
    sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
a = sys.argv[1:]
def opt(name):
    return a[a.index(name) + 1] if name in a else None
if a == ["--version"]:
    print("__VERSION__"); sys.exit(0)
scen = json.load(open(SCEN)) if os.path.exists(SCEN) else {}
def post(url, body):
    """A model request to the tool-list check's stand-in (it answers every request with an error)."""
    import urllib.error, urllib.request
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=10).read()
    except urllib.error.HTTPError as e:
        log({"model_status": e.code})
def server_tools(url, headers):
    """The tool definitions an MCP server lists (as a real agent reads them)."""
    import asyncio, httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    async def go():
        async with httpx.AsyncClient(headers=headers) as http:
            async with streamable_http_client(url, http_client=http) as (r, w, _):
                async with ClientSession(r, w) as ses:
                    await ses.initialize()
                    return [t.model_dump(mode="json") for t in (await ses.list_tools()).tools]
    return asyncio.run(go())
'''


FAKE_PI = COMMON + r'''
agent_dir = os.environ["PI_CODING_AGENT_DIR"]
STDIN = sys.stdin.read()
log({"argv": a, "env": dict(os.environ), "pid": os.getpid(), "agent_dir_files": sorted(os.listdir(agent_dir)),
     "stdin": STDIN,
     "mcp": json.load(open(os.path.join(agent_dir, "mcp.json"))), "system": open(opt("--system-prompt")).read()})
models = os.path.join(agent_dir, "models.json")
if os.path.exists(models):  # a tool-list check: the openrouter provider's baseUrl is the stand-in
    log({"models": json.load(open(models))})
    # like Pi: --tools names the tools; a scenario may add one Pi would add on its own
    sent = [t for t in opt("--tools").split(",") if t] + scen.get("request_extra", [])
    post(json.load(open(models))["providers"]["openrouter"]["baseUrl"] + "/chat/completions", {
        "model": opt("--model"), "messages": [{"role": "user", "content": STDIN}],
        "tools": [{"type": "function", "function": {"name": t, "parameters": {}}} for t in sent]})
    time.sleep(30)
cost = scen.get("cost", 0.01)
def usage(tokens=True):
    u = {"input": 200, "output": 10, "cacheRead": scen.get("cache_read", 0), "cacheWrite": 0} if tokens else {
        "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
    if cost is not None:
        u["cost"] = {"total": cost if tokens else 0}
    return u
n = [0]
def assistant(content, reason, tokens=True):
    """One model response as Pi 1.0.4 reports it: turn_start, message_start, then message_end carrying the
    OpenRouter response id (`responseId`, from the stream's chunk id)."""
    i = n[0]
    n[0] += 1
    out({"type": "turn_start"})
    out({"type": "message_start", "message": {"role": "assistant", "content": []}})
    ids = scen.get("ids")
    gid = ids[i] if ids is not None and i < len(ids) else "gen-synthetic-%d" % i
    m = {"role": "assistant", "content": content, "usage": usage(tokens), "stopReason": reason}
    if reason == "error":
        m["errorMessage"] = "synthetic provider error"
    if gid is not None:
        m["responseId"] = gid
    out({"type": "message_end", "message": m})
for i, step in enumerate(scen.get("calls", [])):
    assistant([], "toolUse")
    out({"type": "tool_execution_start", "toolCallId": "c%d" % i, "toolName": step["name"], "args": step["input"]})
    if "result" in step:
        out({"type": "tool_execution_end", "toolCallId": "c%d" % i, "toolName": step["name"],
             "result": {"content": [{"type": "text", "text": step["result"]}]}, "isError": step.get("is_error", False)})
if scen.get("hang_in_request"):  # stopped while it waits on the model: the request is sent, no response yet
    out({"type": "turn_start"})
    out({"type": "message_start", "message": {"role": "assistant", "content": []}})
    time.sleep(60)
time.sleep(scen.get("sleep", 0))
if "final_error" in scen:  # Pi's own refusal (no model ran): no response id, no tokens
    assistant([], "error", tokens=False)
    out({"type": "agent_end"})
if "final" in scen:
    assistant([{"type": "text", "text": scen["final"]}], "stop")
    out({"type": "agent_end"})
'''


FAKE_ARCHI = COMMON + r'''
log({"argv": a, "env": dict(os.environ), "pid": os.getpid()})
if a[:3] == ["eval", "qa", "prepare"]:
    ds = json.load(open(a[3]))
    outdir = opt("--output-dir")
    os.makedirs(outdir)
    json.dump(ds, open(os.path.join(outdir, "dataset.json"), "w"))
    log({"dataset": ds})
    sys.exit(0)
if a[:3] == ["eval", "qa", "run"]:
    rd = a[3]
    log({"config": json.loads(open(opt("--agent-config")).read()), "spec": open(opt("--agent-spec")).read(),
         "config_mode": oct(os.stat(opt("--agent-config")).st_mode & 0o777),
         "tmp_mode": oct(os.stat(os.path.dirname(opt("--agent-config"))).st_mode & 0o777)})
    ds = json.load(open(os.path.join(rd, "dataset.json")))
    cfg = json.loads(open(opt("--agent-config")).read())
    prov = cfg["services"]["chat_app"].get("providers")
    if prov and not scen.get("no_request"):  # a tool-list check: like Archi, every tool each (proxy) server lists
        sent = [t["name"] for srv in cfg["mcp_servers"].values() for t in server_tools(srv["url"], srv["headers"])]
        sent += scen.get("request_extra", [])
        post(prov["openrouter"]["base_url"] + "/chat/completions", {
            "model": cfg["services"]["chat_app"]["default_model"],
            "messages": [{"role": "user", "content": ds["items"][0]["question"]}],
            "tools": [{"type": "function", "function": {"name": t, "parameters": {}}} for t in sent]})
        time.sleep(30)
    if scen.get("probe_mcp"):
        import asyncio, httpx
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
        async def probe(cfg):
            res = {}
            for name, srv in cfg["mcp_servers"].items():
                async with httpx.AsyncClient(headers=srv["headers"]) as http:
                    async with streamable_http_client(srv["url"], http_client=http) as (r, w, _):
                        async with ClientSession(r, w) as ses:
                            await ses.initialize()
                            tools = [t.name for t in (await ses.list_tools()).tools]
                            ok = await ses.call_tool(tools[0], {"query": "x"})
                            bad = await ses.call_tool("expand", {})
                            res[name] = {"tools": tools, "ok": [ok.isError, ok.content[0].text],
                                         "bad": [bad.isError, bad.content[0].text]}
            return res
        log({"mcp_probe": asyncio.run(probe(json.loads(open(opt("--agent-config")).read())))})
    print(scen.get("stdout", "run done"), flush=True)
    time.sleep(scen.get("sleep", 0))
    assert ds["schema_version"] == "qa-dataset-v2" and ds["items"][0]["answer"], "archi rejects this dataset"
    assert opt("--evaluator-profile") is None or True
    rec = {"item_id": ds["items"][0]["id"], "attempt_id": "x1", "ordinal": 1, "agent_config_sha256": "c",
           "agent_spec_sha256": "s", "duration_ms": 5, **scen["attempt"]}
    open(os.path.join(rd, "answers.jsonl"), "w").write(json.dumps(rec) + "\n")
    sys.exit(0)
sys.exit(2)
'''


class Fake:
    """One fake agent program, its scenario file and its log."""

    def __init__(self, tmp: Path, name: str, template: str, version: str):
        self.dir = tmp / f"fake-{name}"
        self.dir.mkdir()
        self.log, self.scen = self.dir / "log.jsonl", self.dir / "scenario.json"
        self.bin = self.dir / name
        self.bin.write_text(template.replace("__PY__", sys.executable).replace("__LOG__", str(self.log))
                            .replace("__SCEN__", str(self.scen)).replace("__VERSION__", version))
        self.bin.chmod(self.bin.stat().st_mode | stat.S_IXUSR)

    def scenario(self, **s) -> None:
        self.scen.write_text(json.dumps(s))
        self.log.unlink(missing_ok=True)

    def entries(self) -> list[dict]:
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []

    def first(self) -> dict:
        return self.entries()[0]

    def dead(self) -> bool:
        for e in self.entries():
            if "pid" in e:
                try:
                    os.kill(e["pid"], 0)
                except ProcessLookupError:
                    continue
                return False
        return True


@pytest.fixture
def secrets(tmp_path, monkeypatch):
    key = tmp_path / "or-key"
    key.write_text(OR_KEY + "\n")
    key.chmod(0o600)
    monkeypatch.setenv("OPENROUTER_KEY_FILE", str(key))
    monkeypatch.setenv("OKG_DSN", "postgresql://synthetic:pw@127.0.0.1:9/none")  # must never reach an agent
    monkeypatch.setenv("SOME_OTHER_KEY", "synthetic-other-secret")
    return {"key": key}


def ctx_for(tmp_path, name, fake: Fake, *, model="openai/gpt-6-luna", home=None, cap=10.0):
    ledger = llm.Ledger(tmp_path / "ledger.jsonl", cap, 0.0, "r1")
    c = backends.make_context(name, model=model, effort="medium", ledger=ledger, run_id="r1",
                              log_dir=tmp_path / "logs", bin_path=str(fake.bin), home=home)
    c.kill_grace_s, c.tmp_root = 2.0, str(tmp_path / "agent-tmp")
    c.generation_wait_s, c.generation_poll_s = 5.0, 0.01
    (tmp_path / "agent-tmp").mkdir(exist_ok=True)
    return c


def go(ctx, eps, *, max_calls=3, answer_timeout=20.0, setup_retries=0):
    return asyncio.run(backends.answer(ctx, None, eps, Q, max_calls=max_calls, base_prompt=BASE, tool_timeout=7.0,
                                       answer_timeout=answer_timeout, setup_retries=setup_retries))


def no_leftovers(tmp_path):
    assert list((tmp_path / "agent-tmp").iterdir()) == []  # every per-try folder is deleted


def assert_minimal_env(env: dict):
    assert "OKG_DSN" not in env and "SOME_OTHER_KEY" not in env and "OPENROUTER_KEY_FILE" not in env
    assert env["HOME"] != str(Path.home())


# ---- registry and context ----------------------------------------------------------------------------------------

def test_registry_and_models():
    assert backends.names() == ["archi", "harness", "pi"]
    assert backends.agent_model("pi", "openai/gpt-6-luna") == "openrouter/openai/gpt-6-luna"
    assert backends.agent_model("archi", "openai/gpt-6-luna") == "openai/gpt-6-luna"


def test_context_needs_a_binary_and_secrets(tmp_path, monkeypatch, secrets):
    monkeypatch.delenv("PI_BIN", raising=False)
    with pytest.raises(SystemExit, match="no PATH lookup"):
        backends.make_context("pi", model="openai/gpt-6-luna", effort=None, ledger=None, run_id="r",
                              log_dir=tmp_path)
    fake = Fake(tmp_path, "pi", FAKE_PI, "9.9.9")
    monkeypatch.setenv("PI_BIN", str(fake.bin))
    c = backends.make_context("pi", model="openai/gpt-6-luna", effort=None, ledger=None, run_id="r",
                              log_dir=tmp_path)
    assert c.version == "9.9.9" and c.agent_model == "openrouter/openai/gpt-6-luna"
    secrets["key"].chmod(0o644)  # readable by others: refused
    with pytest.raises(SystemExit, match="chmod 600"):
        backends.make_context("pi", model="openai/gpt-6-luna", effort=None, ledger=None, run_id="r",
                              log_dir=tmp_path)
    secrets["key"].chmod(0o600)
    with pytest.raises(SystemExit, match="takes no --backend-home"):
        backends.make_context("pi", model="openai/gpt-6-luna", effort=None, ledger=None, run_id="r",
                              log_dir=tmp_path, bin_path=str(fake.bin), home=str(tmp_path))


# ---- every agent backend ----------------------------------------------------------------------------------------


def test_missing_allowed_tool_stops_before_the_agent_starts(tmp_path, mcp_server, pi):
    pi.scenario(final="x")
    with pytest.raises(answer.RouteError, match=r"does not offer allowed tools \['expand'\]"):
        go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server, allow=("search", "expand")))
    assert pi.entries() == []


def test_unreachable_server_is_retried_then_fails_as_other(tmp_path, pi):
    eps = [answer.Endpoint(name="okg", url=f"http://127.0.0.1:{_free_port()}/mcp", token="t", allow=["search"])]
    pi.scenario(final="x")
    ans = go(ctx_for(tmp_path, "pi", pi), eps, setup_retries=1)
    assert (ans["failure"], ans["setup_tries"]) == ("other", 2) and pi.entries() == []


def test_no_tools_arm_gives_the_agent_no_tools(tmp_path, pi):
    pi.scenario(final="From memory.")
    ans = go(ctx_for(tmp_path, "pi", pi), [])
    e = pi.first()
    assert ans["answer"] == "From memory." and ans["tools_offered"] == []
    assert e["mcp"] == {"mcpServers": {}} and e["system"] == BASE


def test_agent_backends_refuse_in_process_tools(tmp_path, pi):
    lt = answer.LocalTool("grep", "g", {"type": "object"}, lambda a: "")
    with pytest.raises(answer.RouteError, match="in-process"):
        asyncio.run(backends.answer(ctx_for(tmp_path, "pi", pi), None, [], Q, max_calls=3, base_prompt=BASE,
                                    tool_timeout=5, answer_timeout=5, local_tools=[lt], setup_retries=0))


def test_only_the_harness_can_be_asked_for_a_final_answer(tmp_path, pi, secrets):
    ctx = ctx_for(tmp_path, "pi", pi)
    assert ctx.record()["forced_final_supported"] is False
    for name in ("pi", "archi"):
        assert backends.resolve(name).forced_final is False
    assert {n for n in backends.names() if backends.resolve(n).forced_final} == {"harness"}


# ---- pi ----------------------------------------------------------------------------------------------------------


# ---- OpenRouter generation costs (Pi) ----------------------------------------------------------------------------

@pytest.fixture
def openrouter(monkeypatch):
    """A loopback stand-in for OpenRouter's generation stats (GET /api/v1/generation?id=...).

    `costs` maps a generation id to its total_cost (default `default`); `script` maps an id to the replies it gets
    in order, each (status, total_cost or a raw body), the last one repeating. Every request is kept."""
    state = {"requests": [], "costs": {}, "script": {}, "default": 0.125}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            u = urlparse(self.path)
            gid = parse_qs(u.query).get("id", [None])[0]
            state["requests"].append({"path": u.path, "id": gid, "auth": self.headers.get("authorization")})
            seq = state["script"].get(gid)
            status, val = (seq.pop(0) if len(seq) > 1 else seq[0]) if seq else (
                200, state["costs"].get(gid, state["default"]))
            body = val if isinstance(val, dict) else (
                {"data": {"id": gid, "total_cost": val}} if status == 200 else {"error": {"code": status}})
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(backends, "OPENROUTER_GENERATION_URL",
                        f"http://127.0.0.1:{srv.server_address[1]}/api/v1/generation")
    try:
        yield state
    finally:
        srv.shutdown()
        srv.server_close()


def ledger_costs(tmp_path):
    return [json.loads(x)["cost"] for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]


def ledger_rows(tmp_path):
    return [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]


def _cost(gid, *, allow_zero=False, wait_s=2.0):
    async def one():
        async with httpx.AsyncClient() as http:
            return await backends.generation_cost(http, OR_KEY, gid, allow_zero=allow_zero, wait_s=wait_s,
                                                  poll_s=0.01)
    return asyncio.run(one())


def test_generation_cost_waits_while_openrouter_has_not_served_it(openrouter):
    """The smoke's failure, at the source: OpenRouter's figures lag the response. The cost is read again until it is
    there, never taken as 0 while it is not."""
    openrouter["script"]["gen-late"] = [(404, None), (404, None), (200, 0), (200, 0.0375)]
    assert _cost("gen-late") == 0.0375
    assert [r["id"] for r in openrouter["requests"]] == ["gen-late"] * 4
    assert {r["auth"] for r in openrouter["requests"]} == {f"Bearer {OR_KEY}"}
    assert {r["path"] for r in openrouter["requests"]} == {"/api/v1/generation"}


@pytest.mark.parametrize("script, match", [
    ([(404, None)], r"no cost after .*http 404"),
    ([(200, 0)], r"no cost after .*total_cost 0"),
    ([(503, None)], r"no cost after .*http 503"),
    ([(401, None)], r"stats refused \(http 401\)"),
    ([(200, {"data": {"id": "g"}})], "no total_cost"),
    ([(200, {"data": {"total_cost": "0.1"}})], "is not a cost"),
    ([(200, {"data": {"total_cost": -1}})], "is not a cost"),
])
def test_generation_cost_fails_closed(openrouter, script, match):
    openrouter["script"]["g"] = script
    with pytest.raises(llm.SpendUnknown, match=match):
        _cost("g", wait_s=0.2)
    assert OR_KEY not in str(openrouter["requests"][0]["path"])  # the key goes in a header only


def test_generation_cost_takes_zero_only_when_allowed(openrouter):
    openrouter["script"]["g0"] = [(200, 0)]
    assert _cost("g0", allow_zero=True) == 0.0 and len(openrouter["requests"]) == 1


# ---- pi ----------------------------------------------------------------------------------------------------------

@pytest.fixture
def pi(tmp_path, secrets, openrouter):
    f = Fake(tmp_path, "pi", FAKE_PI, "0.9.0")
    f.openrouter = openrouter
    return f


def test_pi_command_line_config_cost_and_calls(tmp_path, mcp_server, pi):
    big = "x" * (backends.PI_MODEL_RESULT_LIMIT_BYTES + 10)
    pi.scenario(calls=[{"name": "mcp__okg__search", "input": {"query": "frob"}, "result": LONG},
                       {"name": "mcp__okg__inspect", "input": {"target": "n"}, "result": big}],
                final="It frobs.", cost=0.02)
    pi.openrouter["costs"] = {"gen-synthetic-0": 0.25, "gen-synthetic-1": 0.125, "gen-synthetic-2": 0.0625}
    ans = go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server))
    assert ans["answer"] == "It frobs." and ans["stopped"] == "answered"
    e = pi.first()
    argv = e["argv"]
    assert argv[argv.index("--tools") + 1].split(",") == OFFERED
    assert argv[argv.index("--model") + 1] == "openrouter/openai/gpt-6-luna"
    assert argv[argv.index("-e") + 1] == "builtin:mcp" and {"-na", "-ne", "-ns", "-np", "-nc", "--no-session"} <= set(argv)
    # the question goes on stdin: never on the command line, never read as an @file or a flag
    assert e["stdin"] == Q["question"] and Q["question"] not in argv and argv[-2] == "--system-prompt"
    assert e["system"] == BASE + "\n\n" + SERVED and e["agent_dir_files"] == ["mcp.json"]
    okg = e["mcp"]["mcpServers"]["okg"]
    assert okg == {"url": mcp_server["url"], "headers": {"Authorization": "Bearer ${OKG_TOKEN_OKG}"},
                   "exposure": "direct"}
    assert e["mcp"]["mcpServers"]["fixtures"]["headers"][fixtures.CASE_HEADER] == "q1"
    env = e["env"]
    assert env["OPENROUTER_API_KEY"] == OR_KEY and env["OKG_TOKEN_OKG"] == mcp_server["token"]
    assert (env["PI_OFFLINE"], env["PI_SKIP_VERSION_CHECK"], env["PI_TELEMETRY"]) == ("1", "1", "0")
    assert OR_KEY not in json.dumps(argv) and mcp_server["token"] not in json.dumps(argv)
    assert_minimal_env(env)
    c1, c2 = ans["calls"]
    assert c1["response"] == LONG and c1["model_saw_truncated"] is False and c2["model_saw_truncated"] is True
    # charged: OpenRouter's own total_cost for each of the three responses Pi made, read with the try's key
    assert [r["id"] for r in pi.openrouter["requests"]] == ["gen-synthetic-0", "gen-synthetic-1", "gen-synthetic-2"]
    assert {r["auth"] for r in pi.openrouter["requests"]} == {f"Bearer {OR_KEY}"}
    (row,) = ledger_rows(tmp_path)
    assert (row["cost"], row["prompt_tokens"], row["completion_tokens"]) == (0.4375, 600, 30)
    b = ans["backend"]
    assert b["cost_source"] == "openrouter generation total_cost" and b["pi_estimate_usd"] == pytest.approx(0.06)
    assert (b["cost_usd"], b["generations"], b["requests_cost_unknown"], b["requests_without_generation"]) == (
        0.4375, 3, 0, 0)
    assert [(t["generation_id"], t["cost"]) for t in ans["llm_turns"]] == [
        ("gen-synthetic-0", 0.25), ("gen-synthetic-1", 0.125), ("gen-synthetic-2", 0.0625)]
    assert [t["function"]["name"] for t in ans["model_input"]["tools"]] == [
        "mcp__okg__search", "mcp__okg__inspect", "mcp__fixtures__search", "mcp__fixtures__inspect"]
    no_leftovers(tmp_path)


def test_unknown_cached_counts_stay_unknown():
    """Sums count only known values: an unknown cached count stays None, never 0."""
    assert backends.known_sum([None, None]) is None and backends.known_sum([None, 3, 2]) == 5


def test_pi_keeps_cached_input_apart(tmp_path, mcp_server, pi):
    """Cached input (Pi's cacheRead) stays in prompt_tokens as before and is also kept as cached_tokens, per turn
    and on the ledger row, so a run's cached share can be reported."""
    pi.scenario(calls=[{"name": "mcp__okg__search", "input": {}, "result": "r"}], final="x", cost=0.001,
                cache_read=150)  # a usage block without cacheRead would record cached_tokens None, not 0
    ans = go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server))
    assert ans["stopped"] == "answered"
    assert [(t["prompt_tokens"], t["cached_tokens"], t["completion_tokens"]) for t in ans["llm_turns"]] == [
        (350, 150, 10), (350, 150, 10)]
    (row,) = ledger_rows(tmp_path)
    assert (row["prompt_tokens"], row["cached_tokens"], row["completion_tokens"]) == (700, 300, 20)
    no_leftovers(tmp_path)


def test_pi_smoke_try_is_charged_although_openrouter_lags(tmp_path, mcp_server, pi):
    """8 gpt-6-luna responses whose stats OpenRouter serves late (the key's total would not have moved yet): each
    response's stats are read until OpenRouter serves them; the try is charged their sum."""
    pi.scenario(calls=[{"name": "mcp__okg__search", "input": {}, "result": "r"}] * 7, final="x", cost=0.0003)
    for i in range(8):
        pi.openrouter["script"][f"gen-synthetic-{i}"] = [(404, None), (200, 0), (200, 0.001)]
    ans = go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server), max_calls=8)
    assert ans["stopped"] == "answered" and len(ans["llm_turns"]) == 8
    assert ledger_costs(tmp_path) == [0.008] and ans["backend"]["cost_usd"] == 0.008
    assert all(t["cost"] == 0.001 for t in ans["llm_turns"])


def test_pi_without_its_own_cost_is_still_charged(tmp_path, mcp_server, pi):
    pi.scenario(final="x", cost=None)
    ans = go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server))
    assert ans["answer"] == "x" and ans["backend"]["pi_estimate_usd"] is None and ledger_costs(tmp_path) == [0.125]


def test_pi_is_charged_openrouter_cost_not_its_own_figure(tmp_path, mcp_server, pi):
    """Pi 1.0.4's per-call cost is its price-table estimate, not OpenRouter's reported cost: the ledger takes
    OpenRouter's total_cost; Pi's figure stays in the record only."""
    pi.scenario(final="x", cost=0.000105)
    ans = go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server))
    assert ledger_costs(tmp_path) == [0.125] and ans["backend"]["pi_estimate_usd"] == pytest.approx(0.000105)
    assert [t["cost"] for t in ans["llm_turns"]] == [0.125]


def test_pi_cost_not_served_in_time_stops_the_run_after_charging_what_was_found(tmp_path, mcp_server, pi):
    pi.scenario(calls=[{"name": "mcp__okg__search", "input": {}, "result": "r"}], final="x")
    pi.openrouter["script"]["gen-synthetic-1"] = [(404, None)]
    ctx = ctx_for(tmp_path, "pi", pi)
    ctx.generation_wait_s = 0.3
    with pytest.raises(llm.SpendUnknown, match=r"cost unknown, charged \$0.125000.*gen-synthetic-1: no cost after"):
        go(ctx, endpoints(mcp_server))
    assert ledger_costs(tmp_path) == [0.125] and pi.dead()


def test_pi_response_with_tokens_but_no_id_stops_the_run(tmp_path, mcp_server, pi):
    pi.scenario(calls=[{"name": "mcp__okg__search", "input": {}, "result": "r"}], final="x",
                ids=["gen-synthetic-0", None])
    with pytest.raises(llm.SpendUnknown, match="1 model request.* with no OpenRouter generation id"):
        go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server))
    assert ledger_costs(tmp_path) == [0.125]


def test_pi_stopped_while_waiting_on_the_model_stops_the_run(tmp_path, mcp_server, pi):
    """A request still open when the try ends (answer time limit) may cost money no id names: fail closed."""
    pi.scenario(calls=[{"name": "mcp__okg__search", "input": {}, "result": "r"}], hang_in_request=True)
    with pytest.raises(llm.SpendUnknown, match="1 model request"):
        go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server), answer_timeout=4.0)
    assert ledger_costs(tmp_path) == [0.125] and pi.dead()
    no_leftovers(tmp_path)


def test_pi_refused_before_any_model_is_not_charged(tmp_path, mcp_server, pi):
    """Pi's own error with no response id and no tokens: no model ran; counted, charged 0, the try fails."""
    pi.scenario(final_error=True, ids=[None])
    ans = go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server))
    assert ans["failure"] == "api_error" and pi.openrouter["requests"] == []
    assert ledger_costs(tmp_path) == [0.0] and ans["backend"]["requests_without_generation"] == 1
    # an error that did reach OpenRouter (it has an id) is read; a cost of 0 is taken only for it
    pi.scenario(final_error=True, ids=["gen-err"])
    pi.openrouter["script"]["gen-err"] = [(200, 0)]
    ans = go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server))
    assert ans["failure"] == "api_error" and ans["backend"]["generations"] == 1


def test_pi_own_figure_past_the_cap_stops_the_run(tmp_path, mcp_server, pi):
    pi.scenario(calls=[{"name": "mcp__okg__search", "input": {}, "result": "r"}] * 3, final="x", cost=0.6)
    with pytest.raises(llm.BudgetExceeded):
        go(ctx_for(tmp_path, "pi", pi, cap=1.0), endpoints(mcp_server))
    assert pi.dead() and ledger_costs(tmp_path) == [0.25]  # what was spent (two responses) is still charged


def test_pi_call_cap_and_unknown_tools(tmp_path, mcp_server, pi):
    pi.scenario(calls=[{"name": "mcp__okg__search", "input": {}, "result": "r"}] * 4, sleep=30, final="x")
    ans = go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server), max_calls=2)
    assert ans["failure"] == "step_limit" and len(ans["calls"]) == 2 and pi.dead()
    assert ledger_costs(tmp_path) == [0.375]  # the three responses before the stop
    pi.scenario(calls=[{"name": "bash", "input": {}, "result": "Tool bash not found", "is_error": True}], final="x")
    ans = go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server))
    assert ans["answer"] == "x" and [(c["tool"], c["endpoint"], c["error"]) for c in ans["calls"]] == [
        ("bash", None, True)]
    pi.scenario(calls=[{"name": "bash", "input": {}, "result": "ran"}], final="x")
    with pytest.raises(answer.RouteError, match="ran tool bash"):
        go(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server))


# ---- archi -------------------------------------------------------------------------------------------------------

@pytest.fixture
def archi(tmp_path, secrets, monkeypatch):
    """Archi's real tries are refused (no cost source, test_archi_real_try_is_refused_before_it_starts); these tests
    of its files, proxy and answers charge a fixed 0.25 through a stand-in for `archi_charge`."""
    f = Fake(tmp_path, "archi", FAKE_ARCHI, "archi 2.0.0")
    f.charges = []

    @contextlib.asynccontextmanager
    async def charge(ctx, q, key, st):
        try:
            yield
        finally:
            f.charges.append(key)
            ctx.ledger.add(0.25, "answer", q["id"], {})

    monkeypatch.setattr(backends, "archi_charge", charge)
    return f


def test_archi_real_try_is_refused_before_it_starts(tmp_path, mcp_server, secrets):
    f = Fake(tmp_path, "archi", FAKE_ARCHI, "archi 2.0.0")
    f.scenario(attempt=_attempt())
    with pytest.raises(llm.SpendUnknown, match="no per-try cost source"):
        go(ctx_for(tmp_path, "archi", f), endpoints(mcp_server, allow=("search",))[:1])
    assert f.entries() == [] and not (tmp_path / "ledger.jsonl").exists()  # Archi never ran; nothing charged
    assert backends.resolve("archi").cost_source.startswith("none")


def _attempt(status="answer_ready", calls=1, answer_text="It frobs.", **kw):
    tc = [{"ordinal": i + 1, "name": "search", "status": "success", "query": json.dumps({"query": str(i)}),
           "response": LONG, "duration_ms": 3} for i in range(calls)]
    a = {"status": status, "tool_calls": tc}
    a.update({"answer": answer_text} if status == "answer_ready" else {})
    a.update(kw)
    return a


def test_archi_files_proxy_answer_and_cost(tmp_path, mcp_server, archi):
    archi.scenario(attempt=_attempt(), probe_mcp=True)
    eps = [answer.Endpoint(name="okg", url=mcp_server["url"], token=mcp_server["token"], allow=["search"],
                           headers={fixtures.CASE_HEADER: "q1"})]
    ans = go(ctx_for(tmp_path, "archi", archi), eps, max_calls=3)
    assert ans["answer"] == "It frobs." and ans["stopped"] == "answered"
    entries = archi.entries()
    prep = next(x for x in entries if "argv" in x and x["argv"][2] == "prepare")["argv"]
    runa = next(x for x in entries if "argv" in x and x["argv"][2] == "run")["argv"]
    assert runa[runa.index("--attempts") + 1] == "1"
    ds = next(x for x in entries if "dataset" in x)["dataset"]
    assert ds == {"schema_version": "qa-dataset-v2", "items": [{
        "id": "q1", "question": Q["question"], "answer": Q.get("reference_answer") or "(unused)",
        "time_sensitive": False, "expected_atoms": [{"id": "a1", "text": "it frobs", "required": True}]}]}
    assert prep[prep.index("--evaluator-profile") + 1].endswith("evaluator.yaml")
    cfg = next(x for x in entries if "config" in x)
    chat = cfg["config"]["services"]["chat_app"]
    # recursion limit 2N+3: call N+1 can run, so a run past the cap is seen as such
    assert (chat["agent_class"], chat["default_provider"], chat["default_model"], chat["recursion_limit"]) == (
        "BaseReActAgent", "openrouter", "openai/gpt-6-luna", 9)
    srv = cfg["config"]["mcp_servers"]["okg"]
    # Archi is pointed at our proxy, not the server, with the proxy's own token
    assert srv["transport"] == "streamable_http" and srv["url"].startswith("http://127.0.0.1:")
    assert srv["url"] != mcp_server["url"] and mcp_server["token"] not in json.dumps(srv)
    # through the proxy Archi sees only the allowed tool; the call is forwarded with the case header;
    # any other name gets an error result
    probe = next(x for x in entries if "mcp_probe" in x)["mcp_probe"]["okg"]
    assert probe["tools"] == ["search"]
    assert probe["bad"] == [True, "unknown tool: expand"]
    forwarded = [json.loads(x) for x in mcp_server["calls"].read_text().splitlines()]
    assert {"case": "q1", "tool": "search"}.items() <= forwarded[-1].items()
    assert ans["backend"]["tools_exposed"] == ["search"]
    assert [t["function"]["name"] for t in ans["model_input"]["tools"]] == ["search"]
    assert cfg["spec"].startswith("---\nname: okg-eval\ntools: [mcp]\n---\n\n" + BASE)
    assert (cfg["config_mode"], cfg["tmp_mode"]) == ("0o600", "0o700")
    assert_minimal_env(entries[0]["env"]) and entries[0]["env"]["OPENROUTER_API_KEY"] == OR_KEY
    assert mcp_server["token"] not in json.dumps(prep + runa)
    (c,) = ans["calls"]
    assert (c["tool"], c["endpoint"], c["target"], c["args"], c["response"]) == (
        "mcp__okg__search", "okg", "search", {"query": "0"}, LONG)
    assert archi.charges == [OR_KEY] and ledger_costs(tmp_path) == [0.25]
    no_leftovers(tmp_path)


@pytest.mark.parametrize("attempt", [
    _attempt(calls=4),  # call N+1 ran: Archi's later wrap-up answer is not kept
    _attempt(status="execution_failed", calls=2, error={"type": "GraphRecursionError", "message": "limit"}),
    _attempt(calls=2, answer_text="Recursion limit of 9 reached. Here is what I found so far: ..."),
])
def test_archi_limit_is_step_limit_without_an_answer(tmp_path, mcp_server, archi, attempt):
    archi.scenario(attempt=attempt)
    ans = go(ctx_for(tmp_path, "archi", archi), endpoints(mcp_server, allow=("search",))[:1], max_calls=3)
    assert (ans["failure"], ans["answer"]) == ("step_limit", "")
    assert len(ans["calls"]) <= 3


def test_archi_wrap_up_seen_in_its_log_is_step_limit(tmp_path, mcp_server, archi):
    archi.scenario(attempt=_attempt(calls=2), stdout="GraphRecursionError caught; asking for a final answer")
    ans = go(ctx_for(tmp_path, "archi", archi), endpoints(mcp_server, allow=("search",))[:1], max_calls=3)
    assert (ans["failure"], ans["answer"]) == ("step_limit", "")


def test_archi_failed_mcp_servers_stop_the_run(tmp_path, mcp_server, archi):
    archi.scenario(attempt=_attempt(), stdout="Failed MCP servers: ['okg']")
    with pytest.raises(answer.RouteError, match="could not connect"):
        go(ctx_for(tmp_path, "archi", archi), endpoints(mcp_server, allow=("search",))[:1])
    archi.scenario(attempt=_attempt(), stdout="Failed MCP servers: []")
    assert go(ctx_for(tmp_path, "archi", archi), endpoints(mcp_server, allow=("search",))[:1])["answer"] == "It frobs."


def test_archi_timeout_kills_it_and_still_charges(tmp_path, mcp_server, archi):
    archi.scenario(attempt=_attempt(), sleep=30)
    ans = go(ctx_for(tmp_path, "archi", archi), endpoints(mcp_server, allow=("search",))[:1], answer_timeout=4.0)
    assert ans["failure"] == "answer_timeout" and archi.dead()
    assert ledger_costs(tmp_path) == [0.25]


def test_archi_unknown_tools(tmp_path, mcp_server, archi):
    att = _attempt()
    att["tool_calls"][0]["name"] = "search_vectorstore_hybrid"
    archi.scenario(attempt=att)
    with pytest.raises(answer.RouteError, match="search_vectorstore_hybrid"):
        go(ctx_for(tmp_path, "archi", archi), endpoints(mcp_server, allow=("search",))[:1])
    att["tool_calls"][0].update(status="error", error="unknown tool: search_vectorstore_hybrid", response=None)
    archi.scenario(attempt=att)
    ans = go(ctx_for(tmp_path, "archi", archi), endpoints(mcp_server, allow=("search",))[:1])
    assert ans["answer"] == "It frobs." and ans["calls"][0]["endpoint"] is None and ans["calls"][0]["error"]


# ---- the tool-list check ---------------------------------------------------------------------------------------
# Each fake agent, in a check, sends its first model request to the harness's loopback stand-in (FakeModel) the
# way the real agent does, so these tests check what the model would get.

def check(ctx, eps, **kw):
    return asyncio.run(backends.check_tool_list(ctx, eps, base_prompt=BASE, max_calls=3, tool_timeout=7.0,
                                                setup_retries=0, timeout_s=kw.pop("timeout_s", 30.0), **kw))


def test_request_tools_reads_every_request_format():
    anthropic = {"tools": [{"name": "mcp__okg__search", "input_schema": {}}]}
    chat = {"tools": [{"type": "function", "function": {"name": "search"}}]}
    responses = {"tools": [{"type": "function", "name": "top"}], "input": [
        {"type": "message", "role": "user"},
        {"type": "additional_tools", "tools": [
            {"type": "namespace", "name": "functions", "tools": [{"type": "custom", "name": "exec"}]},
            {"type": "namespace", "name": "mcp__okg", "tools": [{"type": "function", "name": "search"}]},
            {"type": "tool_search"}]}]}
    assert backends.request_tools(anthropic) == ["mcp__okg__search"]
    assert backends.request_tools(chat) == ["search"]
    assert backends.request_tools(responses) == ["top", "exec", "mcp__okg__search", "tool_search"]


def test_fake_model_keeps_the_request_with_the_question_and_refuses_it():
    with backends.FakeModel("n0nce") as fake:
        r1 = httpx.post(fake.url + "/v1/messages", json={"messages": [{"content": "helper"}]})
        r2 = httpx.post(fake.url + "/v1/messages", json={"messages": [{"content": "check n0nce"}], "tools": []})
    assert (r1.status_code, r2.status_code) == (400, 400)  # never a model reply
    assert fake.request == {"messages": [{"content": "check n0nce"}], "tools": []} and fake.others == ["/v1/messages"]


def test_pi_check_through_its_tool_filter_spends_nothing(tmp_path, mcp_server, pi):
    pi.scenario(final="x")
    ctx = ctx_for(tmp_path, "pi", pi)
    assert check(ctx, endpoints(mcp_server))["tools_in_request"] == 4
    e = pi.first()
    assert e["env"]["OPENROUTER_API_KEY"] == "tool-list-check" and OR_KEY not in json.dumps(e)
    models = next(x for x in pi.entries() if "models" in x)["models"]
    assert models["providers"]["openrouter"]["baseUrl"].startswith("http://127.0.0.1:")
    assert pi.openrouter["requests"] == [] and not (tmp_path / "ledger.jsonl").exists()  # nothing read or charged
    assert pi.dead()
    pi.scenario(final="x", request_extra=["read_mcp_resource"])
    with pytest.raises(answer.RouteError, match=r"not ours \['read_mcp_resource'\]"):
        check(ctx_for(tmp_path, "pi", pi), endpoints(mcp_server))
    no_leftovers(tmp_path)


def test_archi_check_through_its_proxy_spends_nothing(tmp_path, mcp_server, archi):
    archi.scenario(attempt=_attempt())
    eps = endpoints(mcp_server, allow=("search",))[:1]
    assert check(ctx_for(tmp_path, "archi", archi), eps)["tools_in_request"] == 1
    cfg = next(x for x in archi.entries() if "config" in x)["config"]
    assert cfg["services"]["chat_app"]["providers"]["openrouter"]["base_url"].startswith("http://127.0.0.1:")
    run_env = next(x for x in archi.entries() if "argv" in x and x["argv"][2] == "run")["env"]
    assert run_env["OPENROUTER_API_KEY"] == "tool-list-check"
    assert archi.charges == [] and not (tmp_path / "ledger.jsonl").exists()
    assert archi.dead()
    archi.scenario(attempt=_attempt(), request_extra=["search_vectorstore_hybrid"])
    with pytest.raises(answer.RouteError, match="search_vectorstore_hybrid"):
        check(ctx_for(tmp_path, "archi", archi), eps)
    # an Archi attempt that failed before any model request: the check says why
    archi.scenario(no_request=True, attempt=_attempt(status="execution_failed", calls=0, error={
        "type": "RuntimeError", "message": "agent spec selected 'mcp', but no MCP tools were loaded"}))
    with pytest.raises(answer.RouteError, match="did not reach its model: archi: RuntimeError: agent spec"):
        check(ctx_for(tmp_path, "archi", archi), eps)
    no_leftovers(tmp_path)


def test_run_stops_before_any_question_when_the_check_fails(tmp_path, monkeypatch, pi):
    pi.scenario(request_extra=["mcp__okg__query"], final="x")
    with pytest.raises(SystemExit, match=r"tool-list check: .* not ours \['mcp__okg__query'\]"):
        _run(tmp_path, monkeypatch, "--backend", "pi", "--backend-bin", str(pi.bin))
    assert not (tmp_path / "priv" / "j1" / "records.jsonl").exists() or not (
        tmp_path / "priv" / "j1" / "records.jsonl").read_text()


# ---- orphans -----------------------------------------------------------------------------------------------------

def test_stale_temp_folders_of_this_user_are_removed(tmp_path):
    old, new, other = tmp_path / "okg-agent-archi-old", tmp_path / "okg-agent-pi-new", tmp_path / "not-ours-old"
    for d in (old, new, other):
        d.mkdir()
    for d in (old, other):
        os.utime(d, (1, 1))
    assert backends.clean_stale_tmp(3600, str(tmp_path)) == 1
    assert not old.exists() and new.exists() and other.exists()


def test_parent_death_signal_on_linux_only():
    assert (backends.PREEXEC is not None) == sys.platform.startswith("linux")


def test_sigterm_stops_the_run_and_its_agent(tmp_path, monkeypatch, pi):
    pi.scenario(sleep=60, final="late")
    _patch_run(monkeypatch, _Judge())
    a = run._args(_run_argv(tmp_path, "--backend", "pi", "--backend-bin", str(pi.bin)))

    async def go_():
        asyncio.get_running_loop().call_later(3.0, os.kill, os.getpid(), signal.SIGTERM)
        await run.main_with_signals(a)

    with pytest.raises(SystemExit, match="SIGTERM"):
        asyncio.run(go_())
    assert pi.entries() and pi.dead()


# ---- run.py and eval.toml ----------------------------------------------------------------------------------------

def _jq(qid):
    return {**Q, "id": qid}


class _Judge:
    def __init__(self):
        self.calls = []

    async def chat(self, messages, *, purpose, qid, **_):
        self.calls.append((purpose, qid))
        if purpose != "judge":
            raise AssertionError("the harness answerer was called although an agent backend answers")
        ids = [a["id"] for a in json.loads(messages[1]["content"])["gold_atoms"]]
        return {"role": "assistant", "content": json.dumps({"judgments": [
            {"atom_id": i, "outcome": "entailed", "rationale": "r"} for i in ids]})}, {"cost": 0.0}

    async def aclose(self):
        pass


def _patch_run(monkeypatch, fake):
    monkeypatch.setattr(run.cases, "load_adapter", lambda _s: types.SimpleNamespace(load=lambda _p: [_jq("q1")]))
    monkeypatch.setattr(run.llm, "key_file_from_env", lambda: "unused")
    monkeypatch.setattr(run.llm, "Client", lambda *a, **k: fake)


def _run_argv(tmp_path, *extra):
    return ["--bundle", "b", "--run-id", "j1", "--code-rev", "c", "--private-dir", str(tmp_path / "priv"),
            "--out", str(tmp_path / "out.json"), "--ledger", str(tmp_path / "ledger.jsonl"), "--arm", "none", *extra]


def _run(tmp_path, monkeypatch, *extra):
    fake = _Judge()
    _patch_run(monkeypatch, fake)
    asyncio.run(run._main(run._args(_run_argv(tmp_path, *extra))))
    return json.loads((tmp_path / "out.json").read_text()), fake


def test_run_with_pi_stops_before_the_next_try_when_a_cost_is_unknown(tmp_path, monkeypatch, pi):
    """Fail closed: a Pi try whose cost OpenRouter never serves stops the run; the second try never starts."""
    pi.scenario(final="x")
    pi.openrouter["script"]["gen-synthetic-0"] = [(404, None)]
    real = backends.make_context

    def quick(*a, **kw):  # wait 0.3 s for OpenRouter's figure, not the default 120 s
        c = real(*a, **kw)
        c.generation_wait_s, c.generation_poll_s = 0.3, 0.01
        return c
    monkeypatch.setattr(backends, "make_context", quick)
    with contextlib.suppress(SystemExit):
        _run(tmp_path, monkeypatch, "--backend", "pi", "--backend-bin", str(pi.bin), "--attempts", "2")
    runs = [e for e in pi.entries() if "argv" in e]
    assert len(runs) == 2 and sum("models" in e for e in pi.entries()) == 1  # the check, one try; no second try
    # nothing was found to charge, so no row: the run stopped instead of charging 0 and going on
    assert not (tmp_path / "ledger.jsonl").exists()
    recs = tmp_path / "priv" / "j1" / "records.jsonl"
    assert not recs.exists() or not recs.read_text().strip()


def test_run_harness_records_harness(tmp_path, monkeypatch):
    class Answering(_Judge):
        async def chat(self, messages, *, purpose, qid, **kw):
            if purpose == "answer":
                return {"role": "assistant", "content": "a"}, {"cost": 0.0}
            return await super().chat(messages, purpose=purpose, qid=qid, **kw)
    monkeypatch.setattr(run.cases, "load_adapter", lambda _s: types.SimpleNamespace(load=lambda _p: [_jq("q1")]))
    monkeypatch.setattr(run.llm, "key_file_from_env", lambda: "unused")
    monkeypatch.setattr(run.llm, "Client", lambda *a, **k: Answering())
    out = tmp_path / "o.json"
    asyncio.run(run._main(run._args(["--bundle", "b", "--run-id", "j1", "--code-rev", "c", "--private-dir",
                                     str(tmp_path / "p"), "--out", str(out), "--ledger", str(tmp_path / "l.jsonl"),
                                     "--arm", "none"])))
    res = json.loads(out.read_text())
    assert res["run_record"]["backend"] == {"name": "harness", "version": None, "model": "openai/gpt-6-luna",
                                            "paid_by": "openrouter", "cost_source": "provider usage.cost",
                                            "prompt_added": None, "forced_final_supported": True}
    assert res["features"]["backend"] == "harness"


@pytest.mark.parametrize("extra, match", [
    (["--backend", "nope"], "unknown backend"),
    (["--backend-bin", "/bin/true"], "not harness"),
])
def test_run_refuses_bad_backend_flags(tmp_path, extra, match, capsys):
    with pytest.raises(SystemExit):
        run._args(["--bundle", "b", "--run-id", "j", "--code-rev", "c", "--private-dir", str(tmp_path),
                   "--out", "o", "--ledger", "l", "--arm", "none", *extra])
    assert match in capsys.readouterr().err


# eval.toml ---------------------------------------------------------------------------------------------------------

TOML = '''schema = "okg-eval/1"
eval = "t-eval"
deployment = "cms"
owner = "test team"
changes_log = "CHANGES.md"

[golden_set]
loader = "golden"
path = "gold.zip"

[answer]
system_prompt = "prompt.md"
okg_mode = "off"
leakage_guard = false

[spend]
ledger = "ledger.jsonl"
run_cap_usd = 5.0
run_reserve_usd = 0.5
score_budget_usd = 3.0
'''


@pytest.fixture
def cfgdir(tmp_path):
    (tmp_path / "CHANGES.md").write_text("| B1 | backend |\n")
    (tmp_path / "prompt.md").write_text("You answer.\n")
    return tmp_path


def _write(d, extra=""):
    (d / "eval.toml").write_text(TOML + extra)
    return d / "eval.toml"


def test_standard_backend_is_harness_and_emitted(cfgdir):
    assert eval_config.STANDARD["backend"] == "harness" and "--backend" in eval_config.MANAGED["run"]
    cfg = eval_config.load(_write(cfgdir))
    argv = eval_config.run_argv(cfg, "none", False, False)
    assert argv[argv.index("--backend") + 1] == "harness"
    with pytest.raises(SystemExit, match="--backend is set by the config"):
        eval_config.expand(["--config", str(_write(cfgdir)), "--backend", "pi"], "run",
                           arm_info=lambda n: ("none", False, False))


def test_deviation_may_change_the_backend(cfgdir):
    cfg = eval_config.load(_write(cfgdir, '\n[standard]\nbackend = "pi"\n\n[[deviations]]\nid = "B1"\n'
                                          'setting = "backend"\nreason = "this team runs Pi in production"\n'))
    assert cfg.settings["backend"] == "pi"
    with pytest.raises(SystemExit, match="not one of"):
        eval_config.load(_write(cfgdir, '\n[standard]\nbackend = "gemini"\n\n[[deviations]]\nid = "B1"\n'
                                        'setting = "backend"\nreason = "an agent that does not exist"\n'))
