"""Fixture MCP server: serves a fixed tool list and answers only from recorded responses.

A golden case may carry frozen responses for external tools ("fixtures"): a
tool name, a `match` dict and a `returns` value. This server offers every tool
in a tool-definitions file (name, description, inputSchema, annotations; the
`outputSchema` is left out because recorded responses are free-form, and an
MCP client would reject a result that does not fit it). A call is answered only
when the current case has a fixture for that tool whose `match` is a subset of
the call's arguments (each matched key present with an equal JSON value). Any
other call returns an MCP error with the text `NO_RECORD`. Nothing is ever
invented or fetched live.

Per-case scope: the client names the case in the `X-Fixture-Case` header of
its MCP session. A session without the header, or naming a case the fixture
file does not hold, gets an error on every call.

The server requires a bearer token read from an environment variable named on
the command line (never the token itself on argv). Every call is appended to a
JSONL log: case, tool, arguments, and the fixture index or `miss`. The log and
the fixture file hold private case data; keep both on the host.

Usage (normally started by run.py through `start()`):
  FIXTURE_TOKEN=... python fixtures.py --tools TOOLS.json --fixtures FIXTURES.json \
     --port 5871 --auth-token-env FIXTURE_TOKEN --log CALLS.jsonl
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

NO_RECORD = "no recorded response for this call"
NO_CASE = "no fixture case selected for this session"
CASE_HEADER = "X-Fixture-Case"
TOKEN_ENV = "OKG_FIXTURE_TOKEN"
ENV_PASSTHROUGH = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "VIRTUAL_ENV")


def _canon(v: Any) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def match(fixtures: list[dict], tool: str, args: dict | None) -> tuple[int, Any] | None:
    """Return (index, returns) of the first fixture for `tool` whose match is a subset of args."""
    args = args or {}
    for i, fx in enumerate(fixtures):
        if fx["tool"] != tool:
            continue
        if all(k in args and _canon(args[k]) == _canon(v) for k, v in (fx.get("match") or {}).items()):
            return i, fx["returns"]
    return None


def load_tools(path: str | Path) -> list[dict]:
    tools = json.loads(Path(path).read_text())
    if isinstance(tools, dict):
        tools = tools["tools"]
    names = [t["name"] for t in tools]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate tool names in {path}")
    return tools


def load_fixtures(path: str | Path, tool_names: set[str]) -> dict[str, list[dict]]:
    """Fixture file: {case_id: [{tool, match, returns}, ...]}. Refuses a fixture for an unknown tool."""
    data = json.loads(Path(path).read_text())
    for case, fxs in data.items():
        for fx in fxs:
            if fx["tool"] not in tool_names:
                raise SystemExit(f"case {case}: fixture tool {fx['tool']} is not in the tool list")
            if not isinstance(fx.get("match") or {}, dict):
                raise SystemExit(f"case {case}: fixture match must be an object")
    return data


def build_server(tools: list[dict], fixtures: dict[str, list[dict]], log_path: Path,
                 instructions: str | None = None):
    from mcp import types
    from mcp.server.lowlevel import Server

    server = Server("okg-golden-fixtures", instructions=instructions)
    defs = [types.Tool(name=t["name"], description=t.get("description") or "",
                       inputSchema=t.get("inputSchema") or {"type": "object", "properties": {}},
                       annotations=t.get("annotations")) for t in tools]
    known = {t.name for t in defs}

    @server.list_tools()
    async def _list() -> list[types.Tool]:
        return defs

    def _err(text: str) -> types.CallToolResult:
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)], isError=True)

    @server.call_tool()
    async def _call(name: str, arguments: dict) -> types.CallToolResult:
        req = server.request_context.request
        case = req.headers.get(CASE_HEADER) if req is not None else None
        row: dict[str, Any] = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "case": case,
                               "tool": name, "args": arguments}
        if name not in known:
            row["outcome"] = "unknown_tool"
            result = _err(f"unknown tool: {name}")
        elif case is None or case not in fixtures:
            row["outcome"] = "no_case"
            result = _err(NO_CASE)
        else:
            hit = match(fixtures[case], name, arguments)
            if hit is None:
                row["outcome"] = "miss"
                result = _err(NO_RECORD)
            else:
                row["outcome"] = "hit"
                row["fixture"] = hit[0]
                result = types.CallToolResult(
                    content=[types.TextContent(type="text", text=json.dumps(hit[1], ensure_ascii=False, indent=1))],
                    isError=False)
        with log_path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return result

    return server


def build_app(server, token: str):
    from contextlib import asynccontextmanager

    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route

    manager = StreamableHTTPSessionManager(app=server)
    want = f"Bearer {token}".encode()

    class _Endpoint:
        async def __call__(self, scope, receive, send):
            got = dict(scope.get("headers") or []).get(b"authorization", b"")
            if not hmac.compare_digest(got, want):
                await PlainTextResponse("unauthorized", status_code=401)(scope, receive, send)
                return
            await manager.handle_request(scope, receive, send)

    @asynccontextmanager
    async def lifespan(_app):
        async with manager.run():
            yield

    return Starlette(routes=[Route("/mcp", endpoint=_Endpoint(), methods=["GET", "POST", "DELETE"])],
                     lifespan=lifespan)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tools", required=True)
    p.add_argument("--fixtures", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--auth-token-env", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--instructions-file", help="MCP instructions to serve (default: none)")
    a = p.parse_args()
    token = os.environ.get(a.auth_token_env)
    if not token:
        raise SystemExit(f"set {a.auth_token_env}")
    tools = load_tools(a.tools)
    fixtures = load_fixtures(a.fixtures, {t["name"] for t in tools})
    import uvicorn

    instructions = Path(a.instructions_file).read_text() if a.instructions_file else None
    app = build_app(build_server(tools, fixtures, Path(a.log), instructions), token)
    uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port, log_level="warning")).run()


def start(*, tools: str | Path, fixtures: str | Path, port: int, log: Path, call_log: Path,
          instructions_file: str | Path | None = None,
          python: str = sys.executable, wait_s: float = 60.0) -> tuple[subprocess.Popen, str]:
    """Start the fixture server; return it and the bearer token it requires."""
    import serve

    if not port:
        raise SystemExit("the fixture server needs a port")
    if serve._port_open(port):
        raise SystemExit(f"port {port} is already in use")
    token = secrets.token_hex(32)
    # A minimal environment: the fixture server needs no database DSN and no
    # model key, so it gets neither.
    env = {k: os.environ[k] for k in ENV_PASSTHROUGH if k in os.environ}
    env[TOKEN_ENV] = token
    log.parent.mkdir(parents=True, exist_ok=True)
    out = log.open("ab")
    proc = subprocess.Popen(
        [python, str(Path(__file__).resolve()), "--tools", str(tools), "--fixtures", str(fixtures),
         "--port", str(port), "--auth-token-env", TOKEN_ENV, "--log", str(call_log),
         *(["--instructions-file", str(instructions_file)] if instructions_file else [])],
        env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"fixture server exited rc={proc.returncode}; see {log}")
        if serve._port_open(port):
            return proc, token
        time.sleep(0.5)
    serve.stop(proc)
    raise SystemExit(f"fixture server did not listen on {port} within {wait_s}s; see {log}")


if __name__ == "__main__":
    main()
