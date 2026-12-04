"""Start and stop a private `okg mcp-serve` for one benchmark run.

The server runs with an explicit Nomos mode (`OKG_NOMOS_RUNTIME_ENFORCEMENT`
= `off` or `audit`) and `OKG_MCP_SESSION_ID=<run id>`, so its rows in
`okg.mcp_call_log` belong to this run alone. Its log goes to a file.

It requires a bearer token (`--auth-token-env`): a random token per run, passed
to the server and the client through the environment, never argv. On a shared
host an unauthenticated MCP endpoint serves the whole graph to every account.
"""
from __future__ import annotations

import os
import secrets
import socket
import subprocess
import time
from pathlib import Path

MODES = ("off", "audit")
TOKEN_ENV = "OKG_MCP_TOKEN"


def _port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start(*, okg_bin: str, deployment: str, port: int, mode: str, run_id: str, log: Path,
          env: dict[str, str] | None = None, wait_s: float = 180.0) -> tuple[subprocess.Popen, str]:
    """Start the server; return it and the bearer token it requires."""
    if mode not in MODES:
        raise SystemExit(f"mode must be one of {MODES}")
    if _port_open(port):
        raise SystemExit(f"port {port} is already in use")
    full_env = dict(os.environ, **(env or {}))
    full_env["OKG_NOMOS_RUNTIME_ENFORCEMENT"] = mode
    full_env["OKG_MCP_SESSION_ID"] = run_id
    full_env["OKG_MCP_TRACE_ENABLED"] = "1"
    token = secrets.token_hex(32)
    full_env[TOKEN_ENV] = token
    log.parent.mkdir(parents=True, exist_ok=True)
    out = log.open("ab")
    proc = subprocess.Popen(
        [okg_bin, "mcp-serve", "--deployment", deployment, "--transport", "streamable-http",
         "--host", "127.0.0.1", "--port", str(port), "--allowed-host", "127.0.0.1:*",
         "--auth-token-env", TOKEN_ENV],
        env=full_env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"mcp-serve exited rc={proc.returncode}; see {log}")
        if _port_open(port):
            return proc, token
        time.sleep(1.0)
    stop(proc)
    raise SystemExit(f"mcp-serve did not listen on {port} within {wait_s}s; see {log}")


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
