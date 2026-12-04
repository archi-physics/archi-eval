"""The `okg-live` setup: a running okg server plus the eval's live MCP servers.

The setup answers with okg's read tools plus live production services (for
CMS: Rucio, DBS and others), each a running MCP server:

- **okg**: an okg server that is already running (`--okg-url`; its bearer
  token in the mode-600 file `--okg-token-file`), offered through the
  standard allow-list (`--okg-tools`). Before any question the setup
  calls okg `inspect(target={"kind": "graph"})` once and refuses the run
  unless the reply names `--generation`, so the record never names a graph
  the server does not serve.
- **live servers**: every `[[endpoints]]` entry of the live-tools file
  (`--live-tools`, normally `answer.live_tools` of a `[variants.*]` table in
  eval.toml). Each is offered with all its tools or an allow-list. Their
  served instructions are never appended to the system text; okg's are
  appended only when the file says `okg_instructions = true`.

The servers are started and stopped outside the harness.

The live-tools file (TOML; every key below, an unknown key stops the load):

    schema = "okg-live-tools/1"
    method = "live"                       # "live": production services, called at run time
    okg_instructions = false              # append okg's served instructions to the system text
    [[endpoints]]                         # in the order the model sees their tools
    name = "rucio"                        # the endpoint name in the records (calls_by_endpoint)
    url = "${CMS_LIVE_RUCIO_URL}"         # ${VAR} from the environment; an unset variable stops the load
    token_file = "${CMS_LIVE_TOKEN_FILE}" # mode-600 file holding the bearer token
    tools = "all"                         # "all", or a list of the server's tool names
    server = "rucio-mcp 0.1.1, live CMS Rucio"   # a short label, recorded (under 8 words)

Tokens are read from files at build time and live only in the endpoints;
the record holds names, URLs, tool names and digests, never a token or a
token file's path.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import re
import stat
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import answer as answer_mod

SCHEMA = "okg-live-tools/1"
#: The only method today: production services called at run time. Replay is
#: fixtures.py (`answer.fixture_tools`), never this file.
METHODS = ("live",)
KEYS = {"schema", "method", "okg_instructions", "endpoints"}
ENDPOINT_KEYS = {"name", "url", "token_file", "tools", "server"}
#: Endpoint names the harness uses itself.
RESERVED = {"okg", "fixtures", answer_mod.LOCAL}
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")


@dataclass(frozen=True)
class LiveEndpoint:
    name: str
    url: str
    token_file: str
    tools: tuple[str, ...] | None  # None: every tool the server lists
    server: str


@dataclass(frozen=True)
class LiveTools:
    path: Path
    sha256: str
    method: str
    okg_instructions: bool
    endpoints: tuple[LiveEndpoint, ...]

    def record(self) -> dict[str, Any]:
        """What a result says about the file: its name and hash, the method, and each endpoint (no secret)."""
        return {"live_tools_file": {"path_name": self.path.name, "sha256": self.sha256},
                "live_method": self.method,
                "live_endpoints": {e.name: {"mcp_url": e.url, "tools": "all" if e.tools is None else list(e.tools),
                                            "server_label": e.server} for e in self.endpoints}}


def _stop(path: Path | str, why: str) -> SystemExit:
    return SystemExit(f"live tools {Path(path).name}: {why}")


def _env(path: Path, value: str) -> str:
    def sub(m):
        v = os.environ.get(m.group(1))
        if not v:
            raise _stop(path, f"${{{m.group(1)}}} is not set in the environment")
        return v
    return _VAR.sub(sub, value)


def load(path: str | Path) -> LiveTools:
    """Read and check a live-tools file. Token files are checked to exist; they are read at build time."""
    path = Path(path).resolve()
    if not path.is_file():
        raise SystemExit(f"live tools: no file at {path}")
    raw_bytes = path.read_bytes()
    try:
        raw = tomllib.loads(raw_bytes.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise _stop(path, f"not TOML ({e})") from None
    extra = sorted(set(raw) - KEYS)
    if extra:
        raise _stop(path, f"unknown key(s) {extra} (known: {sorted(KEYS)})")
    if raw.get("schema") != SCHEMA:
        raise _stop(path, f"schema must be {SCHEMA!r}")
    if raw.get("method") not in METHODS:
        raise _stop(path, f"method must be one of {METHODS}")
    if not isinstance(raw.get("okg_instructions"), bool):
        raise _stop(path, "okg_instructions must be true or false")
    eps = raw.get("endpoints")
    if not isinstance(eps, list) or not eps:
        raise _stop(path, "needs at least one [[endpoints]] table")
    out, seen = [], set()
    for e in eps:
        if not isinstance(e, dict):
            raise _stop(path, "each endpoint is a [[endpoints]] table")
        bad = sorted(set(e) - ENDPOINT_KEYS) or sorted(ENDPOINT_KEYS - set(e))
        if bad:
            raise _stop(path, f"an endpoint needs exactly {sorted(ENDPOINT_KEYS)}; check {bad}")
        name = e["name"]
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name in RESERVED:
            raise _stop(path, f"endpoint name {name!r} must be a short lowercase label, not one of {sorted(RESERVED)}")
        if name in seen:
            raise _stop(path, f"endpoint {name} occurs twice")
        seen.add(name)
        if not all(isinstance(e[k], str) and e[k] for k in ("url", "token_file", "server")):
            raise _stop(path, f"endpoint {name}: url, token_file and server are non-empty strings")
        url = _env(path, e["url"])
        if not re.fullmatch(r"https?://[^\s/]+(/\S*)?", url):
            raise _stop(path, f"endpoint {name}: url {url!r} is not an http(s) URL")
        token_file = _env(path, e["token_file"])
        if not Path(token_file).is_absolute():
            raise _stop(path, f"endpoint {name}: token_file must be an absolute path (from the environment)")
        if not Path(token_file).is_file():
            raise _stop(path, f"endpoint {name}: no token file at {token_file}")
        tools = e["tools"]
        if tools == "all":
            tools = None
        elif isinstance(tools, list) and tools and all(isinstance(t, str) and t for t in tools) \
                and len(set(tools)) == len(tools):
            tools = tuple(tools)
        else:
            raise _stop(path, f'endpoint {name}: tools must be "all" or a list of distinct tool names')
        if len(e["server"].split()) >= 8 or len(e["server"]) > 120:
            raise _stop(path, f"endpoint {name}: server is a short label (under 8 words)")
        out.append(LiveEndpoint(name=name, url=url, token_file=token_file, tools=tools, server=e["server"]))
    return LiveTools(path=path, sha256=hashlib.sha256(raw_bytes).hexdigest(), method=raw["method"],
                     okg_instructions=raw["okg_instructions"], endpoints=tuple(out))


def read_token(path: str, what: str) -> str:
    """A bearer token from a file only its owner can read; SystemExit otherwise."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"{what}: no token file at {p}")
    if stat.S_IMODE(p.stat().st_mode) & 0o077:
        raise SystemExit(f"{what}: token file {p} must be readable by its owner only (chmod 600)")
    tok = p.read_text().strip()
    if not tok:
        raise SystemExit(f"{what}: token file {p} is empty")
    return tok


async def _session(url: str, token: str, call: tuple[str, dict] | None = None) -> dict[str, Any]:
    """Open one MCP session: served instructions, tool names and, with `call`, one tool call's text."""
    http = httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=httpx.Timeout(120.0, connect=20.0))
    async with contextlib.AsyncExitStack() as stack:
        await stack.enter_async_context(http)
        read, write, _sid = await stack.enter_async_context(streamable_http_client(url, http_client=http))
        session = await stack.enter_async_context(ClientSession(read, write))
        init = await session.initialize()
        listed = (await session.list_tools()).tools
        out = {"instructions": answer_mod.instructions_digest(init.instructions),
               "tools": sorted(t.name for t in listed), "specs": {t.name: answer_mod._tool_spec(t) for t in listed}}
        if call is not None:
            res = await session.call_tool(*call)
            out["call_text"] = answer_mod._result_text(res)
            out["call_error"] = bool(res.isError)
        return out


#: The okg call that names the served generation.
GRAPH_INSPECT = ("inspect", {"target": {"kind": "graph"}})
_GEN = re.compile(r"okg:[a-z0-9_-]+:branch:[a-z0-9_-]+:gen:[0-9TZ]+:[0-9a-f]+")


def check_generation(text: str, is_error: bool, generation: str) -> list[str]:
    """Refuse unless okg's graph inspect names `generation`; returns the generation ids it names."""
    seen = sorted(set(_GEN.findall(text)))
    if is_error or generation not in text:
        raise SystemExit(f"okg-live: the okg server does not serve generation {generation} "
                         f"(inspect graph {'failed' if is_error else 'names ' + str(seen)}); run refused")
    return seen


def live_endpoints(spec: LiveTools) -> tuple[list[answer_mod.Endpoint], dict[str, str]]:
    """The live-tools file's endpoints (file order, served instructions never appended) and their tokens."""
    toks = {e.name: read_token(e.token_file, f"live endpoint {e.name}") for e in spec.endpoints}
    eps = [answer_mod.Endpoint(name=e.name, url=e.url, token=toks[e.name],
                               allow=None if e.tools is None else list(e.tools), instructions=False)
           for e in spec.endpoints]
    return eps, toks


async def check_live(spec: LiveTools, toks: dict[str, str], what: str = "okg-live") -> dict[str, Any]:
    """Before any question: every live server answers and offers its allowed tools. Returns the record's
    `live_endpoints` (with each server's tools and instructions digest) and `setup.live_tool_list_sha256`."""
    infos = await asyncio.gather(*(_session(e.url, toks[e.name]) for e in spec.endpoints))
    rec = spec.record()["live_endpoints"]
    out: dict[str, Any] = {}
    live_list = []  # the live tools offered, in the order the model sees them (as answer.build_routes)
    for e, info in zip(spec.endpoints, infos):
        missing = sorted(set(e.tools or ()) - set(info["tools"]))
        if missing:
            raise SystemExit(f"{what}: live endpoint {e.name} does not offer allowed tools {missing}")
        out.setdefault("live_endpoints", {})[e.name] = {**rec[e.name], "server_tools": info["tools"],
                                                       "served_instructions": info["instructions"]}
        names = list(e.tools) if e.tools is not None else [t for t in info["specs"]]
        live_list += [{"endpoint": e.name, **info["specs"][n]} for n in names]
    # every record's setup names it, so a resume never mixes live tool lists (a server that changed its tools)
    out["setup"] = {"live_tool_list_sha256": answer_mod.prompt_sha256(None, live_list)["tools_sha256"]}
    return out


def build(ctx) -> Any:
    """The `okg-live` builder (arms.py): okg (running, allow-listed) first, then the live endpoints in file order.

    Also the `okg-url` builder: with no live-tools file (run.py lets only that arm come without one) the toolset is
    the okg server alone, its served instructions are not appended, and the record holds no live key."""
    import arms  # here: arms imports this module to register the setup

    a = ctx.args
    spec = load(a.live_tools) if getattr(a, "live_tools", None) else None
    okg_tok = read_token(a.okg_token_file, "--okg-token-file")
    live_eps, live_toks = live_endpoints(spec) if spec is not None else ([], {})
    okg_instructions = spec.okg_instructions if spec is not None else False
    okg_ep = answer_mod.Endpoint(name="okg", url=a.okg_url, token=okg_tok, allow=arms.okg_allow(a),
                                 expose_prefix=a.okg_tool_prefix, instructions=okg_instructions)
    endpoints = [okg_ep] + live_eps
    record = {"okg_tools": arms.okg_allow(a), "okg_tool_prefix": a.okg_tool_prefix or None,
              "okg_server": "running", "okg_url": a.okg_url, "okg_instructions_appended": okg_instructions,
              **(spec.record() if spec is not None else {})}

    async def prepare() -> dict[str, Any]:
        """Before any question: okg serves --generation; every server answers and lists its tools."""
        okg = await _session(a.okg_url, okg_tok, GRAPH_INSPECT)
        check_generation(okg["call_text"], okg["call_error"], a.generation)
        # the generation itself is the arm's corpus pointer; true here says the server was seen serving it
        out = {"generation_checked": True, "served_instructions": okg["instructions"], "server_tools": okg["tools"]}
        if spec is not None:
            out.update(await check_live(spec, live_toks))
        return out

    return arms.Toolset(endpoints=endpoints, record=record, prepare=prepare)


def build_live_only(ctx) -> Any:
    """The `live` builder (arms.py, paper setup live-only): the live-tools file's live MCP servers and
    nothing else, no okg and no corpus, so a run measures what the live services alone give."""
    import arms  # here: arms imports this module to register the setup

    a = ctx.args
    spec = load(a.live_tools)
    live_eps, live_toks = live_endpoints(spec)
    if any(ep.name == "okg" for ep in live_eps):
        raise SystemExit("live: the live-tools file names an okg server; this setup has none")
    record = {"okg_server": None, "corpus": None, **spec.record()}

    async def prepare() -> dict[str, Any]:
        """Before any question: every live server answers and lists its tools."""
        return await check_live(spec, live_toks)

    return arms.Toolset(endpoints=live_eps, record=record, prepare=prepare)
