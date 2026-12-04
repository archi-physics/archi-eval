"""sandbox.py, okgq.py and the shell parts of backends.py.

Platform-independent: the first-request text guard, the egress proxy (a loopback stand-in for the provider), the
bind and login checks, and the output cut. Linux with bubblewrap only (skipped elsewhere, as the sandbox cannot
exist there): routes out of the sandbox, secrets inside it, the harness shell's limits, okgq, a whole harness
shell try, and that nothing is left after a try. All text is synthetic; no model is called.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import pytest

import answer
import backends
import fixtures
import sandbox
import serve

BWRAP = shutil.which("bwrap") or "/usr/bin/bwrap"


@pytest.fixture
def bwrap_ready():
    """The sandbox tests need what the runs need (Linux, bubblewrap, /usr/bin/python3). Elsewhere they fail rather
    than skip, so a run that cannot check the sandbox is never read as a pass."""
    if not (sys.platform.startswith("linux") and Path(BWRAP).exists() and Path("/usr/bin/python3").exists()):
        pytest.fail("the sandbox tests need Linux with bubblewrap and /usr/bin/python3")


linux_bwrap = pytest.mark.usefixtures("bwrap_ready")
SECRET = "test-secret-not-real-0123456789"
SYSTEM = "You answer synthetic questions."
QUESTION = "What does the synthetic flag frob do?"
TOOLS = [{"name": "search", "description": "Find synthetic nodes.",
          "inputSchema": {"type": "object", "properties": {"query": {"type": "string", "description": "Text."}}}},
         {"name": "inspect", "description": "Read one node.",
          "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}}}]


def _spec(name, t):
    return {"type": "function", "function": {"name": name, "description": t["description"],
                                             "parameters": t["inputSchema"]}}


OURS = [_spec("mcp__okg__search", TOOLS[0]), _spec("mcp__okg__inspect", TOOLS[1])]


def _anthropic(system_blocks, user, tools=None):
    return {"system": [{"type": "text", "text": s} for s in system_blocks],
            "messages": [{"role": "user", "content": [{"type": "text", "text": user}]}],
            "tools": tools if tools is not None else [
                {"name": t["function"]["name"], "description": t["function"]["description"],
                 "input_schema": t["function"]["parameters"]} for t in OURS]}


# ---- the first-request text guard ---------------------------------------------------------------------------

def guard(body, **kw):
    args = dict(system=SYSTEM, question=QUESTION, tools=OURS, native=set(), leftovers=())
    args.update(kw)
    return sandbox.guard_request(body, **args)


def test_guard_passes_exactly_our_text_in_every_request_format():
    assert guard(_anthropic([SYSTEM], QUESTION))["passed"]
    chat = {"messages": [{"role": "developer", "content": SYSTEM}, {"role": "user", "content": [
        {"type": "text", "text": QUESTION}]}], "tools": OURS}
    assert guard(chat)["text_parts"] == 2
    responses = {"instructions": SYSTEM, "input": [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": QUESTION}]},
        {"type": "additional_tools", "tools": [{"type": "namespace", "name": "mcp__okg", "tools": [
            {"type": "function", "name": "search", "description": "Find synthetic nodes.",
             "parameters": TOOLS[0]["inputSchema"]},
            {"type": "function", "name": "inspect", "description": "Read one node.",
             "parameters": TOOLS[1]["inputSchema"]}]}]}]}
    assert guard(responses)["passed"]


@pytest.mark.parametrize("body, match", [
    (_anthropic(["You are an agent harness.", SYSTEM], QUESTION), "You are an agent harness"),
    (_anthropic([SYSTEM + "\n\n<cwd>\n/work\n</cwd>"], QUESTION), "our system text is not in the request"),
    (_anthropic([SYSTEM], QUESTION + " Be brief."), "the question is not in the request"),
    (_anthropic([SYSTEM], QUESTION, tools=[{"name": "mcp__okg__search", "description": "Find synthetic nodes. "
                                            "Prefer this tool.", "input_schema": TOOLS[0]["inputSchema"]},
                                           {"name": "mcp__okg__inspect", "description": "Read one node.",
                                            "input_schema": TOOLS[1]["inputSchema"]}]), "description differs"),
    (_anthropic([SYSTEM], QUESTION, tools=[{"name": "mcp__okg__search", "description": "Find synthetic nodes.",
                                            "input_schema": {"type": "object", "properties": {"query": {
                                                "type": "string", "description": "Text. Always quote it."}}}},
                                           {"name": "mcp__okg__inspect", "description": "Read one node.",
                                            "input_schema": TOOLS[1]["inputSchema"]}]), "schema text not ours"),
    (_anthropic([SYSTEM], QUESTION, tools=[{"name": "Bash", "description": "Run a command.", "input_schema": {}}]
                + [{"name": t["function"]["name"], "description": t["function"]["description"],
                    "input_schema": t["function"]["parameters"]} for t in OURS]), "tool Bash is not ours"),
])
def test_guard_refuses_any_other_text(body, match):
    with pytest.raises(sandbox.SandboxError, match=match):
        guard(body)


def test_guard_takes_an_accepted_leftover_and_stops_on_one_not_accepted():
    lo = sandbox.Leftover("role", r"<role>.*</role>", "test decision")
    out = guard(_anthropic(["<role>You lead a team.</role>", SYSTEM], QUESTION), leftovers=(lo,))
    assert out["leftovers"] == ["role"]
    pending = sandbox.Leftover("role", r"<role>.*</role>", "pending: no decision", accepted=False)
    with pytest.raises(sandbox.SandboxError, match="known leftover 'role' is not accepted"):
        guard(_anthropic(["<role>You lead a team.</role>", SYSTEM], QUESTION), leftovers=(pending,))


def test_guard_allows_the_native_shell_only_when_it_is_on():
    tools = [{"name": "Bash", "description": "Run a command.", "input_schema": {"type": "object"}}] + [
        {"name": t["function"]["name"], "description": t["function"]["description"],
         "input_schema": t["function"]["parameters"]} for t in OURS]
    out = guard(_anthropic([SYSTEM], QUESTION, tools=tools), native={"Bash"})
    assert out["native_tools"] == ["Bash"] and out["native_tool_chars"] > 0


def _responses(namespace_desc="", schema=None):
    return {"instructions": SYSTEM, "input": [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": QUESTION}]},
        {"type": "additional_tools", "tools": [{"type": "namespace", "name": "mcp__okg", "description": namespace_desc,
                                                "tools": [
            {"type": "function", "name": "search", "description": "Find synthetic nodes.",
             "parameters": schema or TOOLS[0]["inputSchema"]},
            {"type": "function", "name": "inspect", "description": "Read one node.",
             "parameters": TOOLS[1]["inputSchema"]}]}]}]}


@pytest.mark.parametrize("body, match", [
    (_responses(namespace_desc="Tools of the okg server. Use them first."), "namespace mcp__okg: description"),
    (_responses(schema={"type": "object", "title": "Search the graph well", "properties": {
        "query": {"type": "string", "description": "Text."}}}), "schema text not ours"),
    (_responses(schema={"type": "object", "properties": {"query": {"type": "string", "description": "Text.",
                                                                   "examples": ["frob the flag"]}}}),
     "schema text not ours"),
    (_responses(schema={"type": "object", "x-hint": 1, "properties": {
        "query": {"type": "string", "description": "Text."}}}), "key 'x-hint'"),
    (_responses(schema={"type": "object", "properties": {"query": {"type": "string", "description": "Text."},
                                                         "mode": {"type": "string"}}}), "key 'mode'"),
])
def test_guard_checks_namespace_text_and_every_schema_key_and_value(body, match):
    """A Responses request's namespace descriptions and schema keys other than `description` carry text too."""
    with pytest.raises(sandbox.SandboxError, match=match):
        guard(body)


def test_guard_takes_a_schema_an_agent_only_tightened():
    tightened = {"type": "object", "additionalProperties": False, "required": ["query"],
                 "properties": {"query": {"type": "string", "description": "Text."}}}
    assert guard(_responses(schema=tightened))["passed"]


def test_a_leftover_not_accepted_still_stops_the_check():
    pending = sandbox.Leftover("label", r"Tools in the mcp__[a-z]+ namespace\.", "pending", accepted=False)
    with pytest.raises(sandbox.SandboxError, match="'label' is not accepted"):
        guard(_responses(namespace_desc="Tools in the mcp__okg namespace."), leftovers=(pending,))


def test_no_backend_declares_a_leftover():
    assert all(backends.resolve(n).leftovers == () for n in backends.names())


def test_the_run_record_names_each_accepted_leftover_with_its_text(tmp_path):
    """Readers of a result see each leftover the run accepted: its name, its text and the decision."""
    import scan_private

    async def fake_run(ctx, endpoints, q, **kw):
        return ""
    lo = sandbox.Leftover("agent identity line", r"You are a synthetic agent\.", "accepted by the eval's owners",
                          shown_text="You are a synthetic agent.")
    b = backends.Backend("fake-agent", fake_run, leftovers=(lo,))
    ctx = backends.BackendContext(backend=b, model="m", agent_model="m", effort=None, ledger=None, run_id="r",
                                  log_dir=Path("/nonexistent"))
    ctx.agent_prompt = "exact"
    rec = ctx.record()
    assert rec["leftovers_accepted"] == [{"name": "agent identity line", "shown_text": "You are a synthetic agent.",
                                          "decision": "accepted by the eval's owners"}]
    held = {"run_record": {"backend": {"leftovers_accepted": rec["leftovers_accepted"]}}}
    assert scan_private.check_result(held) == []  # a committed result may hold them
    ctx.agent_prompt = "as-is"
    assert "leftovers_accepted" not in ctx.record()


# ---- configuration checks -----------------------------------------------------------------------------------

def test_binds_holding_a_secret_or_the_home_folder_are_refused(tmp_path, monkeypatch):
    tools = tmp_path / "tools"
    (tools / "node").mkdir(parents=True)
    key = tools / "secret.key"
    key.write_text(SECRET)
    fake_bwrap = tmp_path / "bwrap"
    fake_bwrap.write_text("#!/bin/sh\n")
    fake_bwrap.chmod(0o700)
    cfg = sandbox.SandboxConfig(binds=(str(tools),), python=sys.executable, bwrap=str(fake_bwrap))
    with pytest.raises(SystemExit, match="looks like a key, token or login"):
        sandbox.check_binds(cfg, [str(key)], [])
    plain = tools / "lib"
    plain.mkdir()
    hidden = plain / "data.bin"  # a secret whose name looks like nothing: refused because the run names it
    hidden.write_text(SECRET)
    with pytest.raises(SystemExit, match="holds a secret"):
        sandbox.check_binds(sandbox.SandboxConfig(binds=(str(plain),), python=sys.executable,
                                                  bwrap=str(fake_bwrap)), [str(hidden)], [])
    ok = sandbox.SandboxConfig(binds=(str(tools / "node"),), python=sys.executable, bwrap=str(fake_bwrap))
    sandbox.check_binds(ok, [str(key)], [str(tools / "node" / "agent")])
    with pytest.raises(SystemExit, match="outside every --sandbox-bind"):
        sandbox.check_binds(ok, [], [str(tmp_path / "elsewhere" / "agent")])
    for top in ("/", "/tmp", "/var/tmp"):
        with pytest.raises(SystemExit, match="shared folder"):
            sandbox.check_binds(sandbox.SandboxConfig(binds=(top,), python=sys.executable, bwrap=str(fake_bwrap)),
                                [], [])
    monkeypatch.setenv("HOME", str(tmp_path))
    for inside_home in (tmp_path, tools / "node"):  # the home folder itself, and a folder inside it (~/.config)
        with pytest.raises(SystemExit, match="home folder"):
            sandbox.check_binds(sandbox.SandboxConfig(binds=(str(inside_home),), python=sys.executable,
                                                      bwrap=str(fake_bwrap)), [], [])


def test_the_users_shared_var_tmp_folder_cannot_be_bound(tmp_path, monkeypatch):
    user = os.environ.get("USER") or Path.home().name
    shared = Path("/var/tmp") / user
    if not shared.is_dir():
        pytest.fail(f"this check needs {shared} (the user's shared folder in /var/tmp)")
    fake_bwrap = tmp_path / "bwrap"
    fake_bwrap.write_text("#!/bin/sh\n")
    fake_bwrap.chmod(0o700)
    with pytest.raises(SystemExit, match="other runs share|shared folder"):
        sandbox.check_binds(sandbox.SandboxConfig(binds=(str(shared),), python=sys.executable,
                                                  bwrap=str(fake_bwrap)), [], [])


def test_output_is_cut_at_the_limit_without_splitting_a_character():
    text, cut = sandbox.cut_output(("é" * 20).encode(), limit=11)
    assert cut and text == "é" * 5
    assert sandbox.cut_output(b"short", limit=11) == ("short", False)


def test_the_bash_tool_refuses_to_run_outside_a_try():
    tool = sandbox.shell_tool(sandbox.SandboxConfig())
    with pytest.raises(sandbox.SandboxError, match="outside a try"):
        tool.call({"command": "true"})


# ---- the egress proxy ---------------------------------------------------------------------------------------

@pytest.fixture
def upstream():
    """A stand-in provider: records each request's path and credential headers, answers with a generation id."""
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(n)
            seen.append({"path": self.path, "authorization": self.headers.get("authorization"),
                         "x-api-key": self.headers.get("x-api-key"), "body": body.decode()})
            out = b'data: {"id":"gen-synthetic-77","choices":[]}\n\n'
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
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


def test_egress_proxy_swaps_the_credential_and_keeps_to_its_paths(tmp_path, upstream):
    async def go():
        async with sandbox.EgressProxy(tmp_path / "m.sock", upstream=upstream["url"],
                                       allow_paths=("/api/v1/chat/completions",),
                                       add_headers={"authorization": f"Bearer {SECRET}"}, track_generations=True) as eg:
            body = b'{"q": 1}'
            ok = await _raw(eg.sock_path, b"POST /api/v1/chat/completions HTTP/1.1\r\nhost: x\r\n"
                            b"authorization: Bearer dummy\r\nx-api-key: dummy2\r\n"
                            b"content-length: %d\r\n\r\n%s" % (len(body), body))
            other = await _raw(eg.sock_path, b"POST /api/v1/credits HTTP/1.1\r\ncontent-length: 0\r\n\r\n")
            tunnel = await _raw(eg.sock_path, b"CONNECT example.org:443 HTTP/1.1\r\n\r\n")
            return ok, other, tunnel, eg
    ok, other, tunnel, eg = asyncio.run(go())
    assert ok.startswith(b"HTTP/1.1 200") and b"gen-synthetic-77" in ok
    assert other.startswith(b"HTTP/1.1 403") and tunnel.startswith(b"HTTP/1.1 403")
    (req,) = upstream["seen"]
    assert req["path"] == "/api/v1/chat/completions" and req["body"] == '{"q": 1}'
    assert req["authorization"] == f"Bearer {SECRET}" and req["x-api-key"] is None  # the dummies never pass
    assert eg.generations == ["gen-synthetic-77"]
    assert eg.refused == ["POST /api path", "CONNECT connect"]  # the method and first segment only
    assert eg.ok_responses == 1 and eg.unexpected() == ["POST /api path"]
    assert not (tmp_path / "m.sock").exists()


P = "/api/v1/chat/completions"
MODEL = "openai/gpt-6-luna"


def _post(target: str, body: dict | None = None) -> bytes:
    b = json.dumps(body if body is not None else {"model": MODEL}).encode()
    return b"POST %s HTTP/1.1\r\nhost: x\r\ncontent-length: %d\r\n\r\n%s" % (target.encode(), len(b), b)


@pytest.mark.parametrize("target", [
    P + "/../../key", P + "/%2e%2e/%2e%2e/key", "/" + P, P + "//", P + "/", P + "/x", P + "?x=1", P + "#f",
    "/api/v1/chat\\completions", "/api/v1/key", "http://openrouter.ai" + P,
])
def test_egress_proxy_refuses_any_path_but_the_exact_one(tmp_path, upstream, target):
    """A target the upstream could normalize to another path (dot segments, escapes, empty segments) or
    any path but the exact API path never reaches the provider with the real key."""
    async def go():
        async with sandbox.EgressProxy(tmp_path / "m.sock", upstream=upstream["url"], allow_paths=(P,),
                                       add_headers={"authorization": f"Bearer {SECRET}"}, model=MODEL) as eg:
            return await _raw(eg.sock_path, _post(target)), eg
    out, eg = asyncio.run(go())
    assert out.startswith(b"HTTP/1.1 403") and upstream["seen"] == []
    assert len(eg.refused) == 1 and eg.refused[0].endswith(" path") and "key" not in eg.refused[0]


@pytest.mark.parametrize("body, reason", [
    ({"model": "openai/gpt-6-astra"}, "model"),
    ({"model": MODEL, "max_completion_tokens": 128001}, "max_tokens"),
    ({"model": MODEL, "max_tokens": "lots"}, "max_tokens"),
    ({"model": MODEL, "n": 3}, "n"),
    ([1, 2], "body"),
])
def test_egress_proxy_refuses_a_body_the_agent_does_not_send(tmp_path, upstream, body, reason):
    """Another model, a longer answer than the agent's own limit, several answers, or no JSON object."""
    async def go():
        async with sandbox.EgressProxy(tmp_path / "m.sock", upstream=upstream["url"], allow_paths=(P,),
                                       model=MODEL, max_tokens_cap=128000) as eg:
            return await _raw(eg.sock_path, _post(P, body)), eg
    out, eg = asyncio.run(go())
    assert out.startswith(b"HTTP/1.1 403") and upstream["seen"] == [] and eg.refused == [f"POST /api {reason}"]


def test_egress_proxy_caps_requests_and_asks_before_each(tmp_path, upstream):
    """At most `max_requests` per try, and `admit` (the spending check) before every request."""
    budget = {"left": 2}

    def admit(n):
        return None if n < budget["left"] else "budget"

    async def go(**kw):
        async with sandbox.EgressProxy(tmp_path / "m.sock", upstream=upstream["url"], allow_paths=(P,),
                                       model=MODEL, **kw) as eg:
            codes = [(await _raw(eg.sock_path, _post(P)))[:12] for _ in range(4)]
            return codes, eg
    codes, eg = asyncio.run(go(max_requests=3))
    assert codes == [b"HTTP/1.1 200"] * 3 + [b"HTTP/1.1 403"] and eg.refused == ["POST /api request_cap"]
    upstream["seen"].clear()
    codes, eg = asyncio.run(go(admit=admit))
    assert codes == [b"HTTP/1.1 200"] * 2 + [b"HTTP/1.1 403"] * 2 and eg.budget_refused()
    assert len(upstream["seen"]) == 2


def test_egress_proxy_waits_for_an_async_admit(tmp_path, upstream):
    """`admit` may be an async function; the request is forwarded only after it returns, and refused when it names a
    problem."""
    seen_at_admit = []

    async def admit(n):
        await asyncio.sleep(0.05)
        seen_at_admit.append(len(upstream["seen"]))
        return None if n < 1 else "budget"

    async def go():
        async with sandbox.EgressProxy(tmp_path / "m.sock", upstream=upstream["url"], allow_paths=(P,),
                                       model=MODEL, admit=admit) as eg:
            return [(await _raw(eg.sock_path, _post(P)))[:12] for _ in range(2)], eg
    codes, eg = asyncio.run(go())
    assert codes == [b"HTTP/1.1 200", b"HTTP/1.1 403"] and eg.refused == ["POST /api budget"]
    assert seen_at_admit == [0, 1] and len(upstream["seen"]) == 1


def test_a_pi_answer_without_a_generation_id_is_an_unknown_cost(tmp_path):
    """An answered request whose generation id the proxy never saw stops the run (SpendUnknown) after
    what was found is charged."""
    import llm
    ctx = backends.BackendContext(backend=backends.resolve("pi"), model="m", agent_model="openrouter/m",
                                  effort=None, ledger=llm.Ledger(tmp_path / "l.jsonl", 10.0, 0.0, "r"), run_id="r",
                                  log_dir=tmp_path)
    st = {"spend": backends.pi_spend(), "llm_turns": [], "info": {}}
    st["spend"]["unknown"] += 1  # what run_pi adds for egress.ok_responses - len(generations) == 1
    with pytest.raises(llm.SpendUnknown, match="cost unknown"):
        asyncio.run(backends.charge_generations(ctx, {"id": "q1"}, "k", st))


def test_a_refused_request_on_the_agents_own_route_stops_the_run(tmp_path):
    import llm
    eg = sandbox.EgressProxy(tmp_path / "x.sock")
    eg.refused = ["CONNECT connect"]
    backends._check_egress(eg, {"info": {}})  # a tunnel to another host: recorded only
    eg.refused = ["POST /api model"]
    with pytest.raises(answer.RouteError, match="refused requests the agent does not send"):
        backends._check_egress(eg, {"info": {}})
    eg.refused = ["POST /api budget"]
    with pytest.raises(llm.BudgetExceeded):
        backends._check_egress(eg, {"info": {}})


def test_egress_proxy_tunnels_only_allowed_hosts(tmp_path):
    lst = socket.socket()
    lst.bind(("127.0.0.1", 0))
    lst.listen(1)
    port = lst.getsockname()[1]

    def echo():
        c, _ = lst.accept()
        c.sendall(c.recv(100).upper())
        c.close()
    threading.Thread(target=echo, daemon=True).start()

    async def go():
        async with sandbox.EgressProxy(tmp_path / "e.sock", allow_connect=(f"127.0.0.1:{port}",)) as eg:
            r, w = await asyncio.open_unix_connection(str(eg.sock_path))
            w.write(f"CONNECT 127.0.0.1:{port} HTTP/1.1\r\n\r\n".encode())
            await w.drain()
            head = await r.readuntil(b"\r\n\r\n")
            w.write(b"hello")
            await w.drain()
            data = await r.read(5)
            w.close()
            return head, data
    head, data = asyncio.run(go())
    lst.close()
    assert head.startswith(b"HTTP/1.1 200") and data == b"HELLO"


# ---- the sandbox itself (Linux, bubblewrap) -----------------------------------------------------------------

@pytest.fixture(scope="module")
def mcp_server(tmp_path_factory):
    d = tmp_path_factory.mktemp("mcp")
    (d / "tools.json").write_text(json.dumps(TOOLS))
    (d / "fx.json").write_text(json.dumps({"q1": [{"tool": "search", "match": {"query": "frob"},
                                                    "returns": "frob: synthetic answer text"}]}))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc, token = fixtures.start(tools=d / "tools.json", fixtures=d / "fx.json", port=port, log=d / "serve.log",
                                 call_log=d / "calls.jsonl")
    try:
        yield {"url": f"http://127.0.0.1:{port}/mcp", "token": token, "port": port}
    finally:
        serve.stop(proc)


@pytest.fixture
def short_tmp():
    """A short temp root: unix socket paths are limited to about 100 characters (pytest's own are longer)."""
    import tempfile
    d = Path(tempfile.mkdtemp(prefix="okgt-", dir="/tmp"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _ctx(tmp_path, shell="with-tools"):
    ctx = backends.make_context("harness", model="openai/gpt-6-luna", effort="medium", ledger=None, run_id="t",
                                log_dir=tmp_path / "logs")
    ctx.shell, ctx.sandbox, ctx.tmp_root = shell, sandbox.SandboxConfig(bwrap=BWRAP), str(tmp_path / "agent-tmp")
    (tmp_path / "agent-tmp").mkdir(exist_ok=True)
    return ctx


def test_a_socket_folder_too_long_for_unix_sockets_stops_the_try(tmp_path, monkeypatch):
    import contextlib
    long_dir = tmp_path / ("x" * 100)
    async def go():
        async with contextlib.AsyncExitStack() as stack:
            await backends.start_proxies(stack, [], {}, {"model_input": {"system": None, "tools": None}}, 5.0,
                                         uds_dir=long_dir)
    with pytest.raises(sandbox.SandboxError, match="too long for a unix socket"):
        asyncio.run(go())


def _eps(srv):
    return [answer.Endpoint(name="okg", url=srv["url"], token=srv["token"], allow=["search", "inspect"],
                            headers={fixtures.CASE_HEADER: "q1"}, instructions=False)]


@linux_bwrap
def test_shell_check_no_route_out_no_secret_nothing_left(short_tmp, mcp_server):
    tmp_path = short_tmp
    secret_file = tmp_path / "or.key"
    secret_file.write_text(SECRET)
    os.environ["SOME_SECRET_FOR_TEST"] = SECRET  # in the harness's own environment: must not reach the sandbox
    try:
        out = asyncio.run(backends.shell_check(_ctx(tmp_path), _eps(mcp_server), base_prompt=SYSTEM,
                                               tool_timeout=30, setup_retries=0, secret_values=[SECRET],
                                               secret_paths=[str(secret_file)]))
    finally:
        del os.environ["SOME_SECRET_FOR_TEST"]
    assert out == {"passed": True, "okgq_tools": 2, "outside_routes_closed": 3, "secrets_checked": 2,
                   "model_route_refusals": 0, "login_read_only": False, "nothing_left": True, "mcp_servers": ["okg"]}
    assert list((tmp_path / "agent-tmp").iterdir()) == []


@linux_bwrap
def test_shell_check_stops_when_a_secret_path_is_inside(short_tmp, mcp_server):
    tmp_path = short_tmp
    ctx = _ctx(tmp_path)
    visible = tmp_path / "agent-tmp"  # the try folders live here, so this path exists inside every sandbox
    with pytest.raises(sandbox.SandboxError, match="a secret is visible"):
        asyncio.run(backends.shell_check(ctx, _eps(mcp_server), base_prompt=SYSTEM, tool_timeout=30,
                                         setup_retries=0, secret_values=[], secret_paths=[str(visible)]))


def _session(tmp_path, routes=None):
    d = tmp_path / "try"
    d.mkdir()
    (d / "work").mkdir()
    sandbox.prepare_dir(d, okgq_servers=None, python="/usr/bin/python3")
    env = backends.minimal_env(d / "work")
    return sandbox.ShellSession(cfg=sandbox.SandboxConfig(bwrap=BWRAP), try_dir=d, routes=routes or {}, env=env)


@linux_bwrap
def test_harness_shell_limits_exit_code_cut_and_time(short_tmp):
    tmp_path = short_tmp
    sess = _session(tmp_path)
    out = sandbox.run_shell(sess, "echo out; echo err >&2; exit 3")
    assert "out\n" in out and "err\n" in out and out.endswith("[exit code: 3]")
    big = sandbox.run_shell(sess, "head -c 30000 /dev/zero | tr '\\0' a")
    assert "[output cut at 20 KB of 30000 bytes]" in big and big.split("\n[output")[0] == "a" * 20 * 1024
    t0 = time.monotonic()
    slow = sandbox.run_shell(sess, "sleep 20; echo late", timeout_s=2)
    assert time.monotonic() - t0 < 10 and "late" not in slow and "[exit code: none: stopped after 2 s]" in slow
    assert sandbox.leftover_processes(sess.try_dir) == []
    assert sandbox.SHELL_TIMEOUT_S == 30.0 and sandbox.SHELL_OUTPUT_BYTES == 20 * 1024


@linux_bwrap
def test_sandbox_sees_no_host_files_and_cannot_write_the_system(short_tmp):
    tmp_path = short_tmp
    sess = _session(tmp_path)
    home = Path.home()
    out = sandbox.run_shell(sess, f"ls {home} 2>&1; touch /usr/x 2>&1; touch /etc/x 2>&1; "
                                  f"ls /var/tmp 2>&1 | wc -l; echo ok > file && cat file")
    assert "No such file or directory" in out and out.count("Read-only file system") == 2
    assert "ok\n" in out  # the try's own working folder is writable


@linux_bwrap
def test_a_whole_harness_shell_try_reaches_the_tools_through_okgq(short_tmp, mcp_server):
    """Our agent with shell "only": the model is offered `bash` alone; okgq reaches the routed MCP tool."""
    class FakeClient:
        def __init__(self):
            self.n = 0
            self.tools = None

        async def chat(self, messages, **kw):
            self.n += 1
            self.tools = kw.get("tools")
            if self.n == 1:
                return {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "c1", "type": "function", "function": {"name": "bash", "arguments": json.dumps(
                        {"command": "okgq call okg search '{\"query\": \"frob\"}'; okgq call okg query '{}'"})}}]}, {}
            return {"role": "assistant", "content": "It frobs."}, {}

    tmp_path = short_tmp
    ctx = _ctx(tmp_path, shell="only")
    client = FakeClient()
    q = {"id": "q1", "question": QUESTION}
    ans = asyncio.run(backends.answer(ctx, client, _eps(mcp_server), q, max_calls=5, base_prompt=SYSTEM,
                                      tool_timeout=60, answer_timeout=120, setup_retries=0))
    assert ans["answer"] == "It frobs." and ans["stopped"] == "answered"
    assert [t["function"]["name"] for t in client.tools] == ["bash"]
    (call,) = ans["calls"]
    assert call["tool"] == "bash" and "frob: synthetic answer text" in call["response"]
    assert "unknown tool: query" in call["response"]  # okg's query is not routed: the proxy refuses it
    assert ans["backend"]["proxy_calls"] == {"okg": 1}
    assert ans["backend"]["native_shell"]["time_limit"] == "30 s per command"
    assert list((tmp_path / "agent-tmp").iterdir()) == []


@linux_bwrap
def test_a_harness_shell_try_applies_a_non_default_tool_reply_cap(short_tmp, mcp_server):
    """Our agent with shell "with-tools": the cap given to backends.answer reaches the
    shell try's loop and cuts both an MCP reply and the shell's output."""
    class FakeClient:
        def __init__(self):
            self.n = 0

        async def chat(self, messages, **kw):
            self.n += 1
            if self.n == 1:
                return {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "search",
                                                                  "arguments": json.dumps({"query": "frob"})}},
                    {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": json.dumps(
                        {"command": "head -c 100 /dev/zero | tr '\\0' a"})}}]}, {}
            return {"role": "assistant", "content": "It frobs."}, {}

    tmp_path = short_tmp
    ctx = _ctx(tmp_path, shell="with-tools")
    q = {"id": "q1", "question": QUESTION}
    ans = asyncio.run(backends.answer(ctx, FakeClient(), _eps(mcp_server), q, max_calls=5, base_prompt=SYSTEM,
                                      tool_timeout=60, answer_timeout=120, setup_retries=0, tool_reply_cap=12))
    assert ans["stopped"] == "answered" and ans["limits"]["tool_reply_cap_bytes"] == 12
    search, bash = ans["calls"]
    assert search["tool"] == "search" and search["cut_from_bytes"] > 12
    assert search["response"].split("\n\n[tool reply cut", 1)[0] == '"frob: synth'
    assert bash["tool"] == "bash" and bash["cut_from_bytes"] > 100 and bash["response"].startswith("a" * 12 + "\n\n")
    assert list((tmp_path / "agent-tmp").iterdir()) == []


# ---- what a sandboxed agent is given (its process is recorded, not run) --------------------------------------

class _Recorder:
    """Stands in for backends.AgentProcess: records the command line, environment and every file of the try folder
    at start, and ends at once with no events."""
    seen: list[dict] = []

    def __init__(self, argv, *, env, cwd, log, stdin_text=None, grace_s=5.0, echo_stdout=False):
        self.argv, self.env, self.cwd = argv, env, cwd
        self.returncode = 0

    async def start(self):
        try_dir = Path(self.cwd).parent
        files = {str(p): p.read_bytes() for p in try_dir.rglob("*") if p.is_file()}
        _Recorder.seen.append({"argv": self.argv, "env": self.env, "files": files, "try_dir": try_dir})

    async def events(self):
        return
        yield

    async def stop(self, *_a):
        return None


def test_a_sandboxed_agent_holds_no_real_credential(short_tmp, monkeypatch, mcp_server):
    key = short_tmp / "secret.key"
    key.write_text(SECRET)
    key.chmod(0o600)
    monkeypatch.setenv("OPENROUTER_KEY_FILE", str(key))
    fake_bin = short_tmp / "agent"
    fake_bin.write_text("#!/bin/sh\necho 1.0.0\n")
    fake_bin.chmod(0o700)
    ctx = backends.make_context("pi", model="openai/gpt-6-luna", effort="medium", ledger=None, run_id="t",
                                log_dir=short_tmp / "logs", bin_path=str(fake_bin))
    ctx.sandbox, ctx.shell, ctx.agent_prompt = sandbox.SandboxConfig(bwrap="/usr/bin/bwrap"), "with-tools", "exact"
    ctx.tmp_root = str(short_tmp)
    monkeypatch.setattr(backends, "AgentProcess", _Recorder)
    _Recorder.seen = []
    q = {"id": "q1", "question": QUESTION}
    ans = asyncio.run(backends.answer(ctx, None, _eps(mcp_server), q, max_calls=5, base_prompt=SYSTEM,
                                      tool_timeout=30, answer_timeout=60, setup_retries=0))
    assert ans["stopped"] == "failed"  # the recorder answers nothing; what matters is what it was given
    (seen,) = _Recorder.seen
    assert seen["argv"][0] == "/usr/bin/bwrap" and "--unshare-all" in seen["argv"]
    assert SECRET not in json.dumps(seen["argv"]) and SECRET not in json.dumps(seen["env"])
    assert not any(SECRET.encode() in data for data in seen["files"].values())
    assert str(key) not in json.dumps(seen["env"])
    assert seen["env"]["PATH"].startswith(str(seen["try_dir"] / "okg-sandbox" / "bin"))  # okgq on PATH
    base = json.loads(seen["files"][str(seen["try_dir"] / "agent" / "models.json")])["providers"]["openrouter"]["baseUrl"]
    assert base.startswith(f"http://127.0.0.1:{sandbox.MODEL_PORT}")
    assert not seen["try_dir"].exists()


# ---- eval.toml ----------------------------------------------------------------------------------------------


def test_a_shell_run_needs_the_sandbox_and_a_backend_with_a_shell(tmp_path):
    import run
    base = ["--bundle", str(tmp_path / "b.zip"), "--arm", "none", "--run-id", "t", "--code-rev", "r",
            "--private-dir", str(tmp_path), "--out", str(tmp_path / "o.json"), "--ledger", str(tmp_path / "l")]
    with pytest.raises(SystemExit):
        run._args(base + ["--shell", "with-tools"])  # the none arm has no tools for okgq to reach


@pytest.mark.parametrize("effort, level", [("medium", "medium"), ("high", "high"), ("none", "off"), (None, "medium")])
def test_pi_gets_the_runs_effort_as_its_thinking_level(effort, level):
    """Before, Pi got no level and ran at its default (medium) whatever the run's effort."""
    ctx = backends.BackendContext(backend=backends.resolve("pi"), model="openai/gpt-6-luna",
                                  agent_model="openrouter/openai/gpt-6-luna", effort=effort, ledger=None,
                                  run_id="r", log_dir=Path("/nonexistent"), bin="/bin/pi")
    for routes in ({"mcp__okg__search": ("okg", "search")}, {"bash": ("shell", "bash")}):  # normal and shell modes
        argv = backends.pi_argv(ctx, routes=routes, prompt_file=Path("/p"))
        assert argv[argv.index("--thinking") + 1] == level and argv[-2] == "--system-prompt"
    with pytest.raises(SystemExit, match="not a Pi thinking level"):
        backends.pi_thinking("extreme")


# ---- the shell check in each agent's own sandbox ---------------------------------------------------------------


def _agent_ctx(short_tmp, name, shell="with-tools"):
    fake_bin = short_tmp / f"fake-{name}"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o700)
    ctx = backends.BackendContext(backend=backends.resolve(name), model="openai/gpt-6-luna",
                                  agent_model="openrouter/openai/gpt-6-luna", effort="medium", ledger=None, run_id="t",
                                  log_dir=short_tmp / "logs", bin=str(fake_bin))
    ctx.shell, ctx.agent_prompt, ctx.sandbox = shell, "exact", sandbox.SandboxConfig(bwrap=BWRAP)
    ctx.tmp_root = str(short_tmp / "agent-tmp")
    (short_tmp / "agent-tmp").mkdir(exist_ok=True)
    return ctx


@linux_bwrap
@pytest.mark.parametrize("shell", ["with-tools", "only"])
def test_pis_own_sandbox_passes_the_shell_check(short_tmp, mcp_server, shell):
    ctx = _agent_ctx(short_tmp, "pi", shell)
    out = asyncio.run(backends.shell_check(ctx, _eps(mcp_server), base_prompt=SYSTEM, tool_timeout=30,
                                           setup_retries=0, secret_values=[SECRET], secret_paths=["/etc/shadow-x"]))
    # 16 forbidden requests to Pi's model route (dot segments, escapes, other paths, model, length, n, fallback
    # models, plugins, routing, web search, reasoning budget, other keys, no length) all refused
    assert out["passed"] and out["okgq_tools"] == 2 and out["model_route_refusals"] == 16
    assert out["nothing_left"] and list((short_tmp / "agent-tmp").iterdir()) == []


@linux_bwrap
def test_the_shell_check_stops_when_the_model_route_lets_a_forbidden_request_through(short_tmp, mcp_server,
                                                                                    monkeypatch):
    ctx = _agent_ctx(short_tmp, "pi")
    own = {"model": "openai/gpt-6-luna", "messages": [], "max_completion_tokens": 16, "reasoning": {"effort": "medium"}}
    monkeypatch.setattr(backends, "_model_checks", lambda name, model: [("POST", "/api/v1/chat/completions", own)])
    with pytest.raises(sandbox.SandboxError, match="did not refuse"):
        asyncio.run(backends.shell_check(ctx, _eps(mcp_server), base_prompt=SYSTEM, tool_timeout=30,
                                         setup_retries=0, secret_values=[], secret_paths=[]))


# ---- the agent's own request shape, reserves per request, work folders -----------------------------------------

PI_OWN = {"model": MODEL, "messages": [{"role": "user", "content": "q"}], "stream": True,
          "stream_options": {"include_usage": True}, "store": False, "max_completion_tokens": 128000,
          "tools": [{"type": "function", "function": {"name": "bash", "description": "d", "parameters": {},
                                                      "strict": True}}],
          "reasoning": {"effort": "medium"}}


def _pi_rules():
    ctx = backends.BackendContext(backend=backends.resolve("pi"), model=MODEL, agent_model="openrouter/" + MODEL,
                                  effort="medium", ledger=None, run_id="r", log_dir=Path("/nonexistent"))
    return backends._body_rules(ctx)


@pytest.mark.parametrize("change, reason", [
    ({"models": [MODEL, "openai/gpt-6-astra"]}, "forbidden"),   # a fallback list switches model on an error
    ({"plugins": [{"id": "web"}]}, "forbidden"),                # paid web search
    ({"provider": {"order": ["x"]}}, "forbidden"),
    ({"route": "fallback"}, "forbidden"),
    ({"web_search_options": {"search_context_size": "high"}}, "forbidden"),
    ({"reasoning": {"effort": "medium", "max_tokens": 100000}}, "key"),
    ({"reasoning": {"effort": "xhigh"}}, "reasoning"),
    ({"temperature": 0.2}, "key"),
    ({"stream_options": {"include_usage": True, "x": 1}}, "key"),
    ({"tools": [{"type": "web_search"}]}, "tool"),
    ({"tools": [{"type": "function", "function": {"name": "f", "x": 1}}]}, "tool"),
    ({"max_completion_tokens": None}, "missing"),
])
def test_pi_route_takes_only_pis_own_request_shape(tmp_path, upstream, change, reason):
    """Only the keys Pi itself sends (and Pi always sends max_completion_tokens)."""
    body = {**PI_OWN, **change}
    if change.get("max_completion_tokens", 1) is None:
        body.pop("max_completion_tokens")

    async def go():
        async with sandbox.EgressProxy(tmp_path / "m.sock", upstream=upstream["url"], allow_paths=(P,), model=MODEL,
                                       max_tokens_cap=128000, rules=_pi_rules()) as eg:
            own = await _raw(eg.sock_path, _post(P, PI_OWN))
            return own, await _raw(eg.sock_path, _post(P, body)), eg
    own, out, eg = asyncio.run(go())
    assert own.startswith(b"HTTP/1.1 200")  # Pi's own shape goes through
    assert out.startswith(b"HTTP/1.1 403") and len(upstream["seen"]) == 1 and eg.refused == [f"POST /api {reason}"]


def test_a_body_with_a_key_twice_is_refused(tmp_path, upstream):
    """{"model": ours, "model": another} could reach the provider as the other one."""
    raw = ('{"model": "%s", "messages": [], "max_completion_tokens": 10, "model": "openai/gpt-6-astra"}' % MODEL)

    async def go():
        async with sandbox.EgressProxy(tmp_path / "m.sock", upstream=upstream["url"], allow_paths=(P,), model=MODEL,
                                       rules=_pi_rules()) as eg:
            req = b"POST %s HTTP/1.1\r\ncontent-length: %d\r\n\r\n%s" % (P.encode(), len(raw), raw.encode())
            return await _raw(eg.sock_path, req), eg
    out, eg = asyncio.run(go())
    assert out.startswith(b"HTTP/1.1 403") and upstream["seen"] == [] and eg.refused == ["POST /api body"]


def test_a_url_httpx_cannot_build_is_refused_and_recorded(tmp_path, upstream):
    """httpx's InvalidURL becomes a recorded refusal, not a dropped connection."""
    async def go():
        async with sandbox.EgressProxy(tmp_path / "m.sock", upstream=upstream["url"], allow_paths=("/a\x7fb",)) as eg:
            return await _raw(eg.sock_path, b"POST /a\x7fb HTTP/1.1\r\ncontent-length: 0\r\n\r\n"), eg
    out, eg = asyncio.run(go())
    assert out.startswith(b"HTTP/1.1 403") and eg.refused == ["POST /a\x7fb path"] and eg.unexpected()


def test_each_admitted_request_holds_one_reserve_until_the_try_is_charged(tmp_path):
    """The ledger is charged after the try, so request n+1 is admitted only while
    spend + (n+1) x reserve stays within the cap."""
    import llm
    lg = llm.Ledger(tmp_path / "l.jsonl", 3.0, 1.0, "r")
    admit = backends._ledger_admit(lg)
    assert [admit(n) for n in range(4)] == [None, None, None, "budget"]
    lg.add(1.5, "answer", "q0", {})
    assert [admit(n) for n in range(2)] == [None, "budget"]


def test_namespace_names_must_be_our_servers_or_the_default_one(monkeypatch):
    """A tool namespace must be one of our servers' (mcp__<server>) or the default one."""
    body = _responses()
    body["input"][1]["tools"][0]["name"] = "mcp__elsewhere"
    with pytest.raises(sandbox.SandboxError, match="namespace 'mcp__elsewhere' is not one of ours"):
        guard(body)
    body = _responses()
    body["input"][1]["tools"].append({"type": "namespace", "name": "functions", "description": "", "tools": []})
    assert guard(body)["passed"]


def test_binds_inside_the_shared_var_tmp_must_be_in_this_lanes_folder(tmp_path):
    """Another work folder in /var/tmp/<user> may hold other runs' keys: a bind there must lie in this run's own."""
    shared = tmp_path / "var-tmp-user"
    mine, other = shared / "work-a", shared / "work-b"
    for d in (mine / "tools" / "node", other / "tools" / "node"):
        d.mkdir(parents=True)
    fake_bwrap = tmp_path / "bwrap"
    fake_bwrap.write_text("#!/bin/sh\n")
    fake_bwrap.chmod(0o700)

    def cfg(bind, lane):
        return sandbox.SandboxConfig(binds=(str(bind),), python=sys.executable, bwrap=str(fake_bwrap), lane_root=lane)
    sandbox.check_binds(cfg(mine / "tools" / "node", str(mine)), [], [], user_tmp=shared)
    for bind, lane in ((other / "tools" / "node", str(mine)), (mine / "tools" / "node", None),
                       (mine, str(mine)), (mine / "tools" / "node", str(shared))):
        with pytest.raises(SystemExit, match="outside this run's own folder"):
            sandbox.check_binds(cfg(bind, lane), [], [], user_tmp=shared)
    assert sandbox.lane_root_of(mine / "private" / "run1", user_tmp=shared) == str(mine.resolve())
    assert sandbox.lane_root_of(tmp_path / "elsewhere", user_tmp=shared) is None
