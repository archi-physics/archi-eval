"""The arm registry: `--arm NAME` resolves to (name, toolset, corpus pointer).

An arm is one way of answering. Each registered `Arm` says whether the run
starts the deployment's okg MCP server, what its corpus pointer is, and how
to build its toolset. run.py resolves `--arm`, builds the toolset once per
run, and records `Arm.record(...)` as the result's `arm`.

Built in:

- `okg`: the okg MCP server with the standard's allow-list (inspect, search,
  expand, filter, map, aggregate; `query` only with --okg-allow-query).
  Corpus: the run's okg generation (--generation).
- `none` (alias `no-tools`): the no-tools control. No server, no tools, the base
  prompt only. No corpus.
- `okg-live`: the knowledge graph plus live services. A running okg server (--okg-url,
  --okg-token-file) with the standard's allow-list, plus the live MCP servers
  of a live-tools file (--live-tools; live_tools.py). Corpus: --generation,
  which the server must serve.
- `corpus-live`: no okg. The raw-source corpus folder (--corpus) read-only at
  /corpus in the sandbox, for the agent's shell, plus the live-tools file's
  servers; with --corpus-search also a vector `search` tool (corpus_arm.py).
- `okg-url`: `okg-live` without live servers. A running okg server
  (--okg-url, --okg-token-file) with the standard's allow-list and nothing
  else; --live-tools is refused. okg's served instructions are not appended.
- `corpus`: `corpus-live` without live servers. The corpus folder at /corpus
  for the agent's shell (and `search` with --corpus-search); --live-tools is
  refused.
- `okg-cli`: okg as shell commands. No okg MCP server, no okg MCP tool and no
  corpus: the sandbox's shell has an `okg` program whose six read commands
  (search, inspect, expand, filter, aggregate, map) are run outside the
  sandbox by the run's runner (okg_cli.py; --okg-cli-*), against one okg
  build, deployment and read-only database role. With --live-tools the live
  servers are offered as in `okg-live`; without, there are none. okg's own
  help for the six commands is appended to the system text.

To add an arm, write a module with a builder and add ONE line at the bottom
of this file, for example:

    register(Arm("standard-agent", corpus_kind="directory", build=standard_agent.build,
                 description="list_dir, read_file, grep and python_exec over the snapshot"))

A builder is `build(ctx: ArmContext) -> Toolset`. `ctx.corpus` is the
corpus pointer (--corpus for an arm with corpus_kind "directory"),
`ctx.okg` the run's okg endpoint (only when `starts_okg_server`), and
`ctx.args` the run's parsed arguments. Return a `Toolset` with MCP
`endpoints` and/or in-process `local_tools` (answer.LocalTool: name,
description, input_schema, call(args) -> text), a JSON-safe `record`
of what the result should say about the toolset (names, versions; never
private text), optionally `close()`, called once when the run ends, and
optionally `prepare()`, a coroutine function run.py awaits once before any
question (in a dry run too): it checks the servers, may refuse the run with
SystemExit, and returns a dict merged into `record`; its `setup` entry, if any,
is also added to every record's setup and checked on resume.
The fixture server (--fixture-tools) is added per question by run.py to
every arm that has tools.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import answer as answer_mod

#: Corpus pointer kinds: what `ctx.corpus` holds.
CORPUS_KINDS = ("okg-generation", "directory", "none")


@dataclass
class ArmContext:
    args: argparse.Namespace
    corpus: str | None
    okg: answer_mod.Endpoint | None = None


@dataclass
class Toolset:
    endpoints: list[answer_mod.Endpoint] = field(default_factory=list)
    local_tools: list[answer_mod.LocalTool] = field(default_factory=list)
    record: dict[str, Any] = field(default_factory=dict)
    close: Callable[[], None] | None = None
    prepare: Callable[[], Awaitable[dict[str, Any]]] | None = None
    #: the run's okg command runner (okg_cli.Runner; the okg-cli arm), which run.py gives to the sandbox
    okg_cli: Any = None
    #: text run.py appends to the system prompt of every try (set by `prepare`; the okg-cli arm's help text)
    system_append: str | None = None

    @property
    def has_tools(self) -> bool:
        return bool(self.endpoints or self.local_tools)


@dataclass(frozen=True)
class Arm:
    name: str
    build: Callable[[ArmContext], Toolset]
    corpus_kind: str = "none"
    starts_okg_server: bool = False
    #: reads an okg server that is already running (--okg-url, --okg-token-file); never starts one
    external_okg: bool = False
    #: takes the live MCP servers of a live-tools file (--live-tools)
    takes_live_tools: bool = False
    #: with takes_live_tools: the arm also runs with no live-tools file
    live_tools_optional: bool = False
    #: reads an okg graph through the okg command line in the sandbox's shell (okg_cli.py); no okg MCP server
    okg_cli: bool = False
    has_tools: bool = True
    #: okgq on the sandbox's PATH (an arm with no okg puts none there)
    okgq: bool = True
    description: str = ""
    aliases: tuple[str, ...] = ()

    def __post_init__(self):
        if self.corpus_kind not in CORPUS_KINDS:
            raise ValueError(f"arm {self.name}: corpus_kind {self.corpus_kind!r} not in {CORPUS_KINDS}")
        if (self.starts_okg_server or self.external_okg) and self.corpus_kind != "okg-generation":
            raise ValueError(f"arm {self.name}: an arm that uses an okg server reads an okg generation")
        if self.starts_okg_server and self.external_okg:
            raise ValueError(f"arm {self.name}: starts an okg server or reads a running one, not both")

    @property
    def uses_okg(self) -> bool:
        """The arm offers okg's tools (a server it starts, or one already running)."""
        return self.starts_okg_server or self.external_okg

    def corpus(self, args: argparse.Namespace) -> str | None:
        if self.corpus_kind == "okg-generation":
            return args.generation
        if self.corpus_kind == "directory":
            return args.corpus
        return None

    def record(self, args: argparse.Namespace, toolset: Toolset | None, label: str | None) -> dict[str, Any]:
        """The result's `arm`: name, label, toolset, corpus pointer."""
        corpus = self.corpus(args)
        if self.corpus_kind == "okg-generation":
            pointer = {"kind": self.corpus_kind, "deployment": args.deployment, "generation": corpus,
                       "code_rev": args.code_rev}
        elif self.corpus_kind == "directory":
            pointer = {"kind": self.corpus_kind, "path_name": Path(corpus).name if corpus else None}
        else:
            pointer = None
        return {"name": self.name, "label": label or None,
                "toolset": (toolset.record if toolset is not None else None) if self.has_tools else {"none": True},
                "corpus": pointer}


REGISTRY: dict[str, Arm] = {}


def register(arm: Arm) -> Arm:
    for key in (arm.name, *arm.aliases):
        if key in REGISTRY:
            raise ValueError(f"arm name {key} is registered twice")
        REGISTRY[key] = arm
    return arm


def resolve(name: str) -> Arm:
    try:
        return REGISTRY[name]
    except KeyError:
        raise SystemExit(f"unknown arm {name!r}; registered: {', '.join(sorted(REGISTRY))}") from None


def names() -> list[str]:
    return sorted(REGISTRY)


# --- built-in arms -------------------------------------------------------------------------------------------

#: The okg arm's tools (the eval standard's allow-list).
DEFAULT_OKG_TOOLS = ("inspect", "search", "expand", "filter", "map", "aggregate")


def okg_allow(args: argparse.Namespace) -> list[str] | None:
    """The okg tools offered: the standard's six by default, `query` only when asked for."""
    tools = args.okg_tools.split(",") if args.okg_tools else list(DEFAULT_OKG_TOOLS)
    if args.okg_allow_query and "query" not in tools:
        tools.append("query")
    return tools


def _build_okg(ctx: ArmContext) -> Toolset:
    a = ctx.args
    return Toolset(endpoints=[ctx.okg], record={
        "okg_tools": okg_allow(a),
        "okg_tool_prefix": a.okg_tool_prefix or None,
        "fixture_tools": Path(a.fixture_tools).name if a.fixture_tools else None})


def _build_none(_ctx: ArmContext) -> Toolset:
    return Toolset(record={"none": True})


register(Arm("okg", _build_okg, corpus_kind="okg-generation", starts_okg_server=True,
             description="the okg MCP server, standard allow-list"))
register(Arm("none", _build_none, has_tools=False, aliases=("no-tools",),
             description="D control: no tools, base prompt only"))

import live_tools  # noqa: E402 - the okg-live builder; it imports this module back at build time

register(Arm("okg-live", live_tools.build, corpus_kind="okg-generation", external_okg=True, takes_live_tools=True,
             description="a running okg server (standard allow-list) plus the live-tools file's live MCP servers"))

import corpus_arm  # noqa: E402 - the corpus-live builder; it imports this module back at build time

register(Arm("corpus-live", corpus_arm.build, corpus_kind="directory", takes_live_tools=True, okgq=False,
             description="no okg: the raw-source corpus read-only at /corpus in the sandbox, plus the live-tools "
                         "file's live MCP servers (and the vector search tool with --corpus-search)"))

# The same two builders with no live-tools file: `takes_live_tools` stays False,
# so run.py refuses --live-tools for them and the builders see none.
register(Arm("okg-url", live_tools.build, corpus_kind="okg-generation", external_okg=True,
             description="a running okg server (standard allow-list) and nothing else: okg-live with no live servers"))
register(Arm("corpus", corpus_arm.build, corpus_kind="directory", okgq=False,
             description="no okg and no live servers: the raw-source corpus read-only at /corpus in the sandbox "
                         "(and the vector search tool with --corpus-search)"))

# The live MCP servers alone (paper setup live-only): no okg, no corpus.
register(Arm("live", live_tools.build_live_only, takes_live_tools=True, okgq=False,
             description="no okg and no corpus: the live-tools file's live MCP servers alone"))

import okg_cli  # noqa: E402 - the okg-cli builder; it imports this module back at build time

# okg's read commands as shell commands. It reads an okg generation, but through the okg
# command line: `uses_okg` (an okg MCP server) stays False, so the okg MCP flags are refused for it.
register(Arm("okg-cli", okg_cli.build, corpus_kind="okg-generation", takes_live_tools=True, live_tools_optional=True,
             okg_cli=True,
             description="no okg MCP server and no corpus: okg search, inspect, expand, filter, aggregate and map as "
                         "shell commands, run outside the sandbox by the run's runner; plus the live-tools file's "
                         "live MCP servers when one is given"))
