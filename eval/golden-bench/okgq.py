#!/usr/bin/env python3
# Runs INSIDE the per-try sandbox (sandbox.py) as the `okgq` command, with the system Python (3.9 or later,
# standard library only).
"""okgq: call the session's MCP tools from the shell.

    okgq servers                         the servers this session can reach
    okgq tools [SERVER]                  each tool's name and the first line of its description
    okgq describe SERVER TOOL            a tool's full description and its JSON input schema
    okgq call SERVER TOOL [JSON|-]       call a tool with a JSON object of arguments (- reads it from stdin)

The servers and tools are exactly the ones this session offers (the graph server `okg` and any live services),
reached over the session's own loopback routes. A call prints the tool's text result; it exits 1 when the tool
reports an error and 2 on a usage or connection problem.
"""
import json
import os
import sys
import urllib.error
import urllib.request

CONFIG = os.environ.get("OKGQ_CONFIG", "")
PROTOCOL = "2025-06-18"
TIMEOUT_S = float(os.environ.get("OKGQ_TIMEOUT_S", "120"))


def _die(msg, code=2):
    sys.stderr.write("okgq: " + msg + "\n")
    sys.exit(code)


def _servers():
    try:
        with open(CONFIG) as f:
            return json.load(f)["servers"]
    except (OSError, ValueError, KeyError):
        _die("no session configuration (OKGQ_CONFIG)")


def _messages(resp):
    """The JSON-RPC messages of one response: a JSON body or a server-sent event stream."""
    body = resp.read().decode("utf-8", "replace")
    if "text/event-stream" in (resp.headers.get("content-type") or ""):
        out = []
        for line in body.splitlines():
            if line.startswith("data:"):
                try:
                    out.append(json.loads(line[5:].strip()))
                except ValueError:
                    pass
        return out
    return [json.loads(body)] if body.strip() else []


class Session:
    def __init__(self, server):
        self.url, self.token, self.sid, self.n = server["url"], server["token"], None, 0

    def _post(self, msg):
        headers = {"content-type": "application/json", "accept": "application/json, text/event-stream",
                   "authorization": "Bearer " + self.token, "mcp-protocol-version": PROTOCOL}
        if self.sid:
            headers["mcp-session-id"] = self.sid
        req = urllib.request.Request(self.url, data=json.dumps(msg).encode(), headers=headers, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=TIMEOUT_S)
        except urllib.error.HTTPError as e:
            _die("server answered HTTP %d" % e.code)
        except (urllib.error.URLError, OSError) as e:
            _die("cannot reach the server: %s" % e)
        self.sid = resp.headers.get("mcp-session-id") or self.sid
        return _messages(resp)

    def request(self, method, params):
        self.n += 1
        rid = self.n
        for m in self._post({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}):
            if m.get("id") == rid:
                if "error" in m:
                    _die("%s failed: %s" % (method, json.dumps(m["error"])[:500]))
                return m.get("result") or {}
        _die("no reply to " + method)

    def open(self):
        self.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                    "clientInfo": {"name": "okgq", "version": "1"}})
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return self

    def tools(self):
        return self.request("tools/list", {}).get("tools") or []


def _text(result):
    parts = []
    for block in result.get("content") or []:
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
        else:
            parts.append(json.dumps(block, ensure_ascii=False))
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    return "\n".join(parts)


def _server(servers, name):
    if name not in servers:
        _die("no server %r; servers: %s" % (name, ", ".join(sorted(servers))))
    return Session(servers[name]).open()


def main(argv):
    if not argv or argv[0] in ("-h", "--help", "help"):
        sys.stdout.write(__doc__.strip() + "\n")
        return 0
    servers = _servers()
    cmd, rest = argv[0], argv[1:]
    if cmd == "servers":
        for name in servers:
            print(name)
        return 0
    if cmd == "tools":
        for name in ([rest[0]] if rest else list(servers)):
            for t in _server(servers, name).tools():
                first = (t.get("description") or "").strip().splitlines()
                print("%s %s: %s" % (name, t["name"], first[0] if first else ""))
        return 0
    if cmd == "describe":
        if len(rest) != 2:
            _die("usage: okgq describe SERVER TOOL")
        for t in _server(servers, rest[0]).tools():
            if t["name"] == rest[1]:
                print(t.get("description") or "")
                print(json.dumps(t.get("inputSchema") or {}, indent=1, ensure_ascii=False))
                return 0
        _die("server %s has no tool %r" % (rest[0], rest[1]))
    if cmd == "call":
        if len(rest) not in (2, 3):
            _die("usage: okgq call SERVER TOOL [JSON|-]")
        raw = rest[2] if len(rest) == 3 else "{}"
        if raw == "-":
            raw = sys.stdin.read()
        try:
            args = json.loads(raw)
        except ValueError as e:
            _die("arguments are not JSON: %s" % e)
        if not isinstance(args, dict):
            _die("arguments must be a JSON object")
        result = _server(servers, rest[0]).request("tools/call", {"name": rest[1], "arguments": args})
        sys.stdout.write(_text(result) + "\n")
        return 1 if result.get("isError") else 0
    _die("unknown command %r (try okgq --help)" % cmd)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
