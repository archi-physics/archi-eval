"""The backend registry: `--backend NAME` picks the agent loop that answers.

A run has two independent choices:

- the setup (`--arm`, arms.py): which tools the answerer gets. `okg` is the okg
  MCP server with the standard's allow-list (plus the fixture server when the
  eval replays recorded responses); `none` is no tools at all.
- the backend (`--backend`, this file): which agent loop answers with them.
  `harness` (the default) is answer.answer_multi, the harness's own loop.
  `pi` and `archi` run that agent's own program on one question, with exactly
  the setup's MCP servers and tools.

Every backend answers ONE question and returns answer.answer_multi's dict
(qid, answer, stopped, failure, error, wall_ms, calls with full responses,
llm_turns, tools_offered, limits, setup_tries, instructions_*, model_input)
plus `backend` ({name, version, model, ...}) and `model_input_note`, so
judging, records, resume, limits, failure labels and results stay the same.

The rules each external backend keeps (or the run stops):

- Tools. Before the agent starts, the harness opens each MCP endpoint itself
  (start-up retried as the harness retries it) and checks every allowed tool
  exists (`answer.RouteError` otherwise). The agent is offered exactly those
  tools, named `mcp__<server>__<tool>`. Archi is pointed at a loopback proxy
  (`ToolProxy`) per server that lists only them and serves no instructions,
  resources or prompts; Pi filters a server's tools itself (`--tools`). A tool
  the agent lists that is not ours, a foreign tool that actually ran, or one of
  our servers the agent reports not connected raises RouteError: the run
  stops. A call to a made-up name that the agent refused is an error result,
  as in answer.py.
- Tool-list check (`check_tool_list`). What an agent lists is not always what
  its model gets (an agent may list a tool and not send it to its model, or
  send one we do not offer). So before any real question (run.py, real and dry
  runs) each agent is started once, exactly as for a try but with a dummy
  credential and its model endpoint pointed at a loopback stand-in
  (`FakeModel`) that records the request and answers with an error: no model
  is called. The tools in that request must equal the routes (plus the few
  helper tools an agent adds with no switch, `declared_extras`, listed in the
  record), or the run stops (RouteError).
- Prompt. The agent's system prompt is replaced by the harness's own system
  text: the base prompt plus the okg server's instructions, as
  answer.answer_multi builds it. `model_input` holds that text and the tool
  definitions our own session read for the tools offered ("as given to the
  agent"); what the agent adds that we cannot remove is named in
  `backend.prompt_added`, and its first model call's prompt tokens are kept.
- Limits. Tool calls are counted from the agent's events; past the cap the
  agent is stopped. Pi and Archi are never asked for a final answer at the cap
  (their record says forced_final_supported false) and the try fails as
  `step_limit`. Past the answer time limit the agent is killed:
  `answer_timeout`. A provider error is `api_error` (or `context_overflow`),
  anything else `other`. A failure of our own plumbing (an output format we do
  not know) stops the run instead.
- Spend. Pi is charged OpenRouter's own `total_cost` for every response of
  the try: Pi records each response's OpenRouter id, and after the try the
  harness reads each one's generation stats (waiting while OpenRouter has not
  served them yet). A model request whose cost cannot be had stops the run,
  after what was found is charged; a try that made a model call is never
  charged 0 (`charge_generations`). Pi's own price figure is kept as
  `pi_estimate_usd`. Archi records no response ids or token counts, so a real
  Archi try is refused before it starts (`archi_charge`); its tool-list check
  still runs.
- Isolation. Each try runs in a fresh private temp folder (`okg-agent-*`,
  mode 700, deleted after; stale ones of this user are removed at start) with
  a minimal environment. Secrets go in mode-600 files or the child's
  environment, never on its command line; questions go on stdin or in a
  private file. Each agent runs in its own process group, killed as a group,
  and on Linux dies with run.py (parent-death signal).

Agent backends answer one try at a time (run.py refuses --workers above 1 for
them): Pi and Archi pay over OpenRouter, and the spending cap is checked
before each try.

Binaries come from `--backend-bin` or the backend's environment variable
(PI_BIN, ARCHI_BIN); there is no PATH lookup. Each binary's `--version` is
recorded.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import math
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import dataclasses
from datetime import timedelta
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import answer as answer_mod
import archi_import
import llm
import sandbox as sandbox_mod

#: The default backend: today's harness loop.
HARNESS = "harness"
#: The whole try's bound: `answer` cancels a try still running answer_timeout +
#: WATCHDOG_GRACE_S after it began. The grace leaves room for the try's own end after its loop's timer fired at
#: answer_timeout (closing the sandbox, the proxies and the okg-cli session, or killing an agent process).
WATCHDOG_GRACE_S = 60.0
#: How long the watchdog waits for a cancelled try to end before it leaves the try behind and records that.
WATCHDOG_CANCEL_WAIT_S = 30.0
#: The longest one MCP request of the tool start-up (_session_info: initialize, tools/list; ToolProxy: initialize) may
#: wait for its reply.
#: The MCP client waits forever by default; a live server that keeps the reply stream open with pings and never sends
#: the reply passes every HTTP read timeout.
SETUP_REQUEST_TIMEOUT_S = 120.0
#: Characters per token for our payload estimate.
CHARS_PER_TOKEN = 3.5
#: Pi cuts a tool result longer than this for the model (the full text stays in the event).
PI_MODEL_RESULT_LIMIT_BYTES = 20 * 1024
#: Where a sandboxed Pi try's egress proxy sends its model requests (path /api/v1/chat/completions).
OPENROUTER_ORIGIN = "https://openrouter.ai"
#: The longest answer a sandboxed Pi request may ask for: Pi 1.0.4's own `max_completion_tokens` for gpt-6-luna. A
#: request asking for more did not come from Pi itself; the proxy refuses it.
PI_MAX_OUTPUT_TOKENS = 128000
#: Model requests a sandboxed try may make beyond its call limit (one per tool round plus the final answer, and a
#: few retries); past it the egress proxy refuses every request and the run stops.
MODEL_REQUEST_SLACK = 5
#: Pi's thinking levels (`pi --thinking`, Pi 1.0.4). The run's reasoning effort is passed as one of them ("none" is
#: "off"). Without a level Pi runs at its default, medium, whatever the run's effort.
PI_THINKING = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
#: OpenRouter's generation stats: `data.total_cost` is what one generation (one model response) cost, in USD.
OPENROUTER_GENERATION_URL = "https://openrouter.ai/api/v1/generation"
#: The question a tool-list check sends: it only ever reaches FakeModel. `{nonce}` marks the agent's main request.
CHECK_QUESTION = "Tool-list check {nonce}: no answer is used."
#: Seconds a tool-list check waits for the agent's first model request.
CHECK_TIMEOUT_S = 180.0
#: Characters per token for the tool-text floor a tool-list check records (tool_text_tokens_floor): the tools' names,
#: descriptions and parameter names, whitespace collapsed. The JSON size of the tool definitions is no floor: OpenAI
#: gives the model a compact rendering of them. English text takes about 4.3 characters a token (o200k), so 5 keeps
#: the floor under the real count.
FLOOR_CHARS_PER_TOKEN = 5.0
#: Per-try temp folders are named with this prefix (and stale ones of this user removed at start).
TMP_PREFIX = "okg-agent-"
#: The note stored next to an agent's model_input.
MODEL_INPUT_NOTE = "as given to the agent; the agent's own request may add text"
#: Archi (LangGraph) at its recursion limit, in its log or a wrap-up answer.
ARCHI_RECURSION = re.compile(r"GraphRecursionError|Recursion limit of \d+ reached", re.I)
#: Archi's log line naming MCP servers it could not connect.
ARCHI_FAILED_MCP = re.compile(r"Failed MCP servers?\W*(.*)", re.I)


#: The failure label of a try whose agent shell never ran a command: every command it tried failed to start. A setup
#: failure of the harness, not an answer; run.py stops the run after SHELL_SETUP_STOP of them.
SHELL_SETUP = "shell_setup"


class AgentFailed(RuntimeError):
    """The agent failed the try; `label` is the failure label."""

    def __init__(self, label: str, message: str):
        super().__init__(message)
        self.label = label


class ProtocolError(RuntimeError):
    """The agent's output or protocol is not what this module reads (or its server failed): every try would fail
    the same way, so the run stops (a plumbing failure is never scored as a failed answer)."""


#: Exceptions that stop the run rather than fail one try.
RUN_STOPS = (llm.BudgetExceeded, llm.SpendUnknown, llm.ProviderStop, answer_mod.RouteError, ProtocolError)


def classify(text: str) -> str:
    """A provider error's label: context_overflow when the text says so, else api_error."""
    t = text.lower()
    if "context" in t and ("window" in t or "length" in t or "overflow" in t or "too long" in t):
        return "context_overflow"
    # other providers' overflow texts (a string or request body past the provider's limit)
    if "string too long" in t or "maximum length" in t or "request buffer limit" in t:
        return "context_overflow"
    if _OUTPUT_LIMIT_TEXT.search(t):  # a response cut at its output limit
        return "output_limit"
    return "api_error"


#: The texts that say a response stopped at its output limit: Pi's stop reason "length" (as _pi_events words it) and
#: a Responses API `incomplete` status for the reason `max_output_tokens`.
_OUTPUT_LIMIT_TEXT = re.compile(r"stop reason length|incomplete\W.{0,80}max_output_tokens|max_output_tokens\W.{0,80}"
                                r"incomplete")


def label_of(exc: BaseException) -> str:
    leaf = answer_mod.leaves(exc)[0]
    if isinstance(leaf, AgentFailed):
        return leaf.label
    return answer_mod.failure_label(leaf)


# ---- the registry ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Backend:
    name: str
    #: async run(ctx, endpoints, q, *, system, routes, st, max_calls, tool_timeout) -> final answer text
    run: Callable[..., Awaitable[str]] | None
    bin_env: str | None = None
    #: who pays: "openrouter" (charged to the ledger)
    paid_by: str = "openrouter"
    prompt_added: str | None = None
    cost_source: str = "provider usage.cost"
    description: str = ""
    #: helper tools the agent adds to every model request with no switch to remove them (named in the record)
    declared_extras: frozenset[str] = frozenset()
    #: routes -> the tool names its model request must carry (default: the routes' exposed names)
    request_names: Callable[[dict], set[str]] | None = None
    #: text the agent adds to its model request with no switch to remove it, accepted by the eval's owners (the
    #: exact-prompt check, sandbox.guard_request, refuses any other text)
    leftovers: tuple[sandbox_mod.Leftover, ...] = ()
    #: the agent's native shell: its tool names (sandbox.NATIVE_SHELLS); empty when it has none we run
    shell_tools: tuple[str, ...] = ()
    #: at the call cap the try asks for one forced final answer: the harness loop. Pi and Archi are stopped at the
    #: cap.
    forced_final: bool = False


REGISTRY: dict[str, Backend] = {}


def register(b: Backend) -> Backend:
    if b.name in REGISTRY:
        raise ValueError(f"backend {b.name} is registered twice")
    REGISTRY[b.name] = b
    return b


def resolve(name: str) -> Backend:
    try:
        return REGISTRY[name]
    except KeyError:
        raise SystemExit(f"unknown backend {name!r}; registered: {', '.join(names())}") from None


def names() -> list[str]:
    return sorted(REGISTRY)


def agent_model(backend: str, model: str) -> str:
    """The model id the agent takes, from the run's answerer model (an OpenRouter id): pi: `openrouter/<id>`;
    harness and archi: the id itself.
    """
    if backend == "pi":
        return f"openrouter/{model}"
    return model


# ---- the run's context ----------------------------------------------------------------------------------------

@dataclass
class BackendContext:
    backend: Backend
    model: str                       # the run's answerer model (OpenRouter id)
    agent_model: str                 # what the agent is given
    effort: str | None
    ledger: llm.Ledger | None
    run_id: str
    log_dir: Path                    # the agent's stderr (and Archi's output), per try (private)
    bin: str | None = None
    version: str | None = None
    openrouter_key_file: str | None = None
    kill_grace_s: float = 5.0
    generation_wait_s: float = 120.0  # pi: how long OpenRouter may take to serve a generation's cost
    generation_poll_s: float = 1.0   # pi: the first wait between readings of it (then doubling)
    tmp_root: str | None = None      # parent of the per-try temp folders (default: the system temp folder)
    tool_check: dict | None = None   # the passed tool-list check (check_tool_list), or None before it
    # Prompt and shell settings (sandbox.py). The defaults are no shell and the agent's prompt as it comes.
    shell: str = "off"               # sandbox.SHELL_MODES: no shell, native shell next to the MCP tools, shell only
    agent_prompt: str = "as-is"      # sandbox.AGENT_PROMPTS: "exact" removes the agent's own text and checks it
    sandbox: sandbox_mod.SandboxConfig | None = None  # set: every try runs inside bubblewrap (sandbox.py)
    shell_check: dict | None = None  # the passed sandbox check of a shell run (shell_check), or None before it
    # ask for one forced final answer at the call cap (backends with forced_final)
    final_answer_at_limit: bool = answer_mod.DEFAULT_FINAL_ANSWER_AT_LIMIT
    # model turns per try (0: off, the tool-call limit applies) and, with it on, the runaway tool-call safety cap (the
    # harness loop only)
    max_model_turns: int = answer_mod.DEFAULT_MAX_MODEL_TURNS
    tool_call_safety_cap: int = answer_mod.DEFAULT_TOOL_CALL_SAFETY_CAP

    def native_shell(self) -> dict[str, Any] | None:
        """The agent's native shell as recorded (sandbox.NATIVE_SHELLS); the harness's with this run's time limit
        and output cut."""
        sh = sandbox_mod.NATIVE_SHELLS.get(self.backend.name)
        if sh is not None and self.backend.run is None and self.sandbox is not None:
            sh = {**sh, "time_limit": f"{self.sandbox.shell_timeout_s:g} s per command"}
            if self.sandbox.shell_output_bytes != sandbox_mod.SHELL_OUTPUT_BYTES:  # the default cut keeps the default text
                sh = {**sh, "output_cut": f"{self.sandbox.shell_output_bytes // 1024} KB (first part kept)"}
        return sh

    def record(self) -> dict[str, Any]:
        """The run record's `backend`: ids and settings only, never a host path."""
        out = {"name": self.backend.name, "version": self.version, "model": self.agent_model,
               "paid_by": self.backend.paid_by, "cost_source": self.backend.cost_source,
               "prompt_added": self.backend.prompt_added, "forced_final_supported": self.backend.forced_final}
        if self.shell != "off" or self.agent_prompt != "as-is" or self.sandbox is not None:
            out.update(shell=self.shell, agent_prompt=self.agent_prompt,
                       native_shell=self.native_shell() if self.shell != "off" else None,
                       sandbox=self.sandbox.record() if self.sandbox is not None else None,
                       leftovers_accepted=[lo.record() for lo in self.backend.leftovers if lo.accepted]
                       if self.agent_prompt == "exact" else None)
        return out


def _secret_file(path: str | None, what: str) -> str:
    if not path:
        raise SystemExit(f"{what} is not set")
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"{what}: no file at {p}")
    if stat.S_IMODE(p.stat().st_mode) & 0o077:
        raise SystemExit(f"{what}: {p} must be readable by its owner only (chmod 600)")
    return str(p)


def _read_secret(path: str) -> str:
    text = Path(path).read_text().strip()
    if not text:
        raise SystemExit(f"empty secret file {path}")
    return text


def binary_version(bin_path: str) -> str:
    """`<bin> --version`, first line; SystemExit when it does not run."""
    try:
        res = subprocess.run([bin_path, "--version"], capture_output=True, text=True, timeout=60,
                             env=minimal_env(Path(tempfile.gettempdir())), stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        raise SystemExit(f"{bin_path} --version failed: {e}") from None
    out = (res.stdout.strip() or res.stderr.strip()).splitlines()
    if res.returncode != 0 or not out:
        raise SystemExit(f"{bin_path} --version failed (exit {res.returncode})")
    return out[0].strip()[:80]


def make_context(name: str, *, model: str, effort: str | None, ledger: llm.Ledger | None, run_id: str,
                 log_dir: Path, bin_path: str | None = None, home: str | None = None,
                 dry_run: bool = False) -> BackendContext:
    """Resolve a backend's binary, version, model and secrets before any spend; SystemExit on any gap."""
    b = resolve(name)
    am = agent_model(name, model)
    ctx = BackendContext(backend=b, model=model, agent_model=am, effort=effort, ledger=ledger, run_id=run_id,
                         log_dir=log_dir)
    if b.run is None:  # the harness
        if bin_path or home:
            raise SystemExit("--backend-bin and --backend-home are for an agent backend, not harness")
        return ctx
    path = bin_path or os.environ.get(b.bin_env or "")
    if not path:
        raise SystemExit(f"backend {name}: give --backend-bin or set {b.bin_env} (no PATH lookup)")
    if not (Path(path).is_file() and os.access(path, os.X_OK)):
        raise SystemExit(f"backend {name}: {path} is not an executable file")
    ctx.bin = str(Path(path).resolve())
    ctx.version = binary_version(ctx.bin)
    if home:
        raise SystemExit(f"backend {name} takes no --backend-home (it starts from a fresh home every try)")
    if name == "pi":
        pi_thinking(effort)  # an effort Pi has no thinking level for stops the run here
    if dry_run:
        return ctx
    if b.paid_by == "openrouter":
        ctx.openrouter_key_file = _secret_file(os.environ.get("OPENROUTER_KEY_FILE"), "OPENROUTER_KEY_FILE")
    return ctx


def clean_stale_tmp(older_than_s: float, root: str | None = None) -> int:
    """Remove this user's per-try temp folders (`okg-agent-*`) older than `older_than_s` (left by a killed run).

    A live try never outlives the answer time limit plus the kill grace, so run.py passes more than that.
    """
    base = Path(root or tempfile.gettempdir())
    now, n = time.time(), 0
    for d in base.glob(TMP_PREFIX + "*"):
        try:
            st_ = d.lstat()
        except OSError:
            continue
        if d.is_dir() and not d.is_symlink() and st_.st_uid == os.getuid() and now - st_.st_mtime > older_than_s:
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    return n


# ---- shared plumbing ------------------------------------------------------------------------------------------

def minimal_env(home: Path, **extra: str) -> dict[str, str]:
    """PATH, locale and a fresh HOME; nothing else from this process (no OKG_DSN, no keys)."""
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ")}
    env.setdefault("PATH", "/usr/bin:/bin")
    env["HOME"] = str(home)
    env.update(extra)
    return env


def child_setup() -> None:
    """Run in the agent child before exec: on Linux, die when run.py dies (PR_SET_PDEATHSIG = 1, SIGKILL)."""
    import ctypes

    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)


#: The preexec hook for agent children (None where the kernel has no parent-death signal).
PREEXEC = child_setup if sys.platform.startswith("linux") else None


def token_var(server: str) -> str:
    return "OKG_TOKEN_" + re.sub(r"[^A-Z0-9]", "_", server.upper())


def exposed_name(server: str, tool: str) -> str:
    return f"mcp__{server}__{tool}"


def estimate_tokens(*texts: str) -> int:
    return math.ceil(sum(len(t) for t in texts) / CHARS_PER_TOKEN)


@contextlib.contextmanager
def private_tmp(ctx: BackendContext, prefix: str):
    """A fresh mode-700 folder for one try, deleted afterwards."""
    d = Path(tempfile.mkdtemp(prefix=f"{TMP_PREFIX}{prefix}-", dir=ctx.tmp_root))
    os.chmod(d, 0o700)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def write_private(path: Path, text: str) -> Path:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return path


async def _session_info(ep: answer_mod.Endpoint) -> tuple[str, list]:
    """(served instructions, tool definitions) of one endpoint, from our own MCP session."""
    http = httpx.AsyncClient(headers={"Authorization": f"Bearer {ep.token}", **ep.headers},
                             timeout=httpx.Timeout(120.0, connect=20.0))
    async with http, streamable_http_client(ep.url, http_client=http) as (read, write, _sid):
        async with ClientSession(read, write,
                                 read_timeout_seconds=timedelta(seconds=SETUP_REQUEST_TIMEOUT_S)) as session:
            init = await session.initialize()
            tools = (await session.list_tools()).tools
    return init.instructions or "", list(tools)


def tool_spec(tool, name: str) -> dict:
    """A tool definition in the harness's model_input shape, under the name the agent is given."""
    spec = answer_mod._tool_spec(tool)
    spec["function"]["name"] = name
    return spec


async def prepare(endpoints: list[answer_mod.Endpoint], base_prompt: str, st: dict, setup_retries: int
                  ) -> tuple[str, dict[str, tuple[str, str]]]:
    """(the system text, exposed name -> (endpoint, server tool)). Start-up is retried; a missing tool stops the run.

    Fills st["server_tools"] (endpoint -> {tool name: definition}) and st["model_input"].
    """
    infos: dict[str, tuple[str, list]] = {}
    while True:
        st["setup_tries"] += 1
        try:
            for ep in endpoints:
                infos[ep.name] = await _session_info(ep)
            break
        except Exception as e:  # noqa: BLE001 - start-up is retried, then the try fails as `other`
            infos.clear()
            if st["setup_tries"] > setup_retries:
                raise answer_mod.SetupError(f"tools not connected: {type(e).__name__}: {e}") from e
    routes: dict[str, tuple[str, str]] = {}
    specs: list[dict] = []
    parts = []
    for ep in endpoints:
        instr, tools = infos[ep.name]
        appended = bool(ep.instructions and instr)
        st["instr_by_ep"][ep.name] = {**answer_mod.instructions_digest(instr), "appended": appended}
        if ep.catalog is not None:
            raise answer_mod.RouteError(f"endpoint {ep.name}: an agent backend offers the server's own tools "
                                        "(an allow-list), not a catalog")
        by_name = {t.name: t for t in tools}
        st["server_tools"][ep.name] = by_name
        wanted = list(ep.allow) if ep.allow is not None else list(by_name)
        missing = sorted(set(wanted) - set(by_name))
        if missing:
            raise answer_mod.RouteError(f"endpoint {ep.name} does not offer allowed tools {missing}")
        for t in wanted:
            name = exposed_name(ep.name, t)
            if name in routes:
                raise answer_mod.RouteError(f"tool name {name} is offered twice")
            routes[name] = (ep.name, t)
            specs.append(tool_spec(by_name[t], name))
        if appended:
            parts.append(instr)
    system = base_prompt + ("\n\n" + "\n\n".join(parts) if parts else "")
    st["model_input"] = {"system": system, "tools": specs or None}
    return system, routes


def call_row(routes: dict[str, tuple[str, str]], name: str, args: Any, text: str, is_error: bool,
             ms: int | None, declared: frozenset[str] = frozenset()) -> dict:
    """One recorded call, in answer.answer_multi's shape (the full response kept).

    A name we did not offer is recorded as an error result (endpoint None) when the agent refused it; if it
    actually ran (no error), a tool other than ours was available to the agent, and the run stops. A name in
    `declared` (the agent's own helper tools, listed in the record, that reach none of our servers) is recorded
    with endpoint None whether or not it failed, and the try goes on.
    """
    ep, target = routes.get(name, (None, None))
    if ep is None and not is_error and name not in declared:
        raise answer_mod.RouteError(f"the agent ran tool {name}, which this setup does not offer")
    return {"tool": name, "endpoint": ep, "target": target, "ms": ms if ms is not None else 0,
            "bytes": len(text.encode("utf-8")), "error": bool(is_error),
            "timed_out": bool(is_error) and "timed out" in text.lower(), "args": args,
            "result_head": text[:300], "response": text, **({"ms_unknown": True} if ms is None else {})}


def content_text(content: Any) -> str:
    """Text of an MCP/agent content list (text blocks joined), or a string as is; other blocks as JSON."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str):
                out.append(b["text"])
            elif b is not None:
                out.append(json.dumps(b, ensure_ascii=False))
        return "\n".join(out)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


class AgentProcess:
    """One agent CLI child in its own process group; stdout read as JSON lines, stderr to a private log.

    With `echo_stdout`, stdout lines that are not JSON go to the log too (Archi prints its progress there).
    """

    def __init__(self, argv: list[str], *, env: dict[str, str], cwd: Path, log: Path, stdin_text: str | None = None,
                 grace_s: float = 5.0, echo_stdout: bool = False):
        self.argv, self.env, self.cwd, self.log, self.stdin_text, self.grace_s = argv, env, cwd, log, stdin_text, grace_s
        self.echo_stdout = echo_stdout
        self.proc: asyncio.subprocess.Process | None = None
        self.non_json_lines = 0
        self.stopped_by_us = False

    async def start(self) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        err = open(self.log, "ab")  # noqa: SIM115 - closed in stop()
        os.chmod(self.log, 0o600)
        self._err = err
        self.proc = await asyncio.create_subprocess_exec(
            *self.argv, cwd=str(self.cwd), env=self.env, start_new_session=True, preexec_fn=PREEXEC,
            stdin=asyncio.subprocess.PIPE if self.stdin_text is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=err, limit=64 * 1024 * 1024)
        if self.stdin_text is not None:
            assert self.proc.stdin
            self.proc.stdin.write(self.stdin_text.encode("utf-8"))
            await self.proc.stdin.drain()
            self.proc.stdin.close()

    async def events(self) -> AsyncIterator[dict]:
        assert self.proc and self.proc.stdout
        while line := await self.proc.stdout.readline():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                self.non_json_lines += 1
                if self.echo_stdout:
                    self._err.write(line)
                    self._err.flush()
                continue
            if isinstance(ev, dict):
                yield ev
        await self.proc.wait()

    @property
    def returncode(self) -> int | None:
        return self.proc.returncode if self.proc else None

    def _signal(self, sig: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.proc.pid, sig)

    async def stop(self, sig: int = signal.SIGINT) -> None:
        """Interrupt the whole process group, then kill it after the grace period. Safe to call twice."""
        if self.proc is None:
            return
        if self.proc.returncode is None:
            self.stopped_by_us = True
            self._signal(sig)
            try:
                await asyncio.wait_for(asyncio.shield(self.proc.wait()), self.grace_s)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._signal(signal.SIGKILL)
                with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(self.proc.wait()), self.grace_s)
        self._signal(signal.SIGKILL)  # whatever the leader left behind in its group
        with contextlib.suppress(Exception):
            self._err.close()


def _log_path(ctx: BackendContext, q: dict) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(q["id"]))[:60]
    return ctx.log_dir / f"{ctx.backend.name}-{safe}-{uuid.uuid4().hex[:8]}.stderr"


def _beyond(st: dict, n: int = 1) -> None:
    st["info"]["calls_beyond_limit"] = st["info"].get("calls_beyond_limit", 0) + n


# ---- OpenRouter generation costs (Pi) -------------------------------------------------------------------------
# The OpenRouter key's usage after a try minus before lags (it can read the same total twice and charge $0 for a try
# that made model calls). Pi 1.0.4 records each response's OpenRouter id (`responseId`, `gen-...`) on its assistant
# message, so each try is charged the sum of OpenRouter's own `total_cost` for those generations.

def pi_spend() -> dict:
    """What a Pi try's events say about its model requests (filled by _pi_events, read by charge_generations)."""
    return {"ids": [], "zero_ok": set(), "no_generation": 0, "unknown": 0, "open": False}


async def generation_cost(http, key: str, gid: str, *, allow_zero: bool, wait_s: float, poll_s: float) -> float:
    """OpenRouter's `total_cost` (USD) for one generation; llm.SpendUnknown when it cannot be had.

    OpenRouter serves a generation's stats a little after the response ends, so a 404 (not there yet), a 429, a
    5xx, a network error or a cost of 0 is read again after a doubling wait (from `poll_s`, at most 15 s), until
    `wait_s` has passed. A cost of 0 is taken only when `allow_zero` (a response that ended in an error with no
    tokens); otherwise a generation that made a model call is never charged 0. Any other refusal (401, 403, 400)
    stops at once.
    """
    deadline = time.monotonic() + wait_s
    delay, last = poll_s, "no reading"
    while True:
        try:
            r = await http.get(OPENROUTER_GENERATION_URL, params={"id": gid},
                               headers={"Authorization": f"Bearer {key}"})
        except httpx.HTTPError as e:
            last = type(e).__name__
        else:
            if r.status_code == 200:
                try:
                    cost = r.json()["data"]["total_cost"]
                except (ValueError, KeyError, TypeError):
                    raise llm.SpendUnknown(f"OpenRouter generation {gid}: no total_cost in its stats") from None
                if not isinstance(cost, (int, float)) or isinstance(cost, bool) or cost < 0:
                    raise llm.SpendUnknown(f"OpenRouter generation {gid}: total_cost {cost!r} is not a cost")
                if cost > 0 or allow_zero:
                    return float(cost)
                last = "total_cost 0"
            elif r.status_code in (404, 429) or r.status_code >= 500:
                last = f"http {r.status_code}"
            else:
                raise llm.SpendUnknown(f"OpenRouter generation {gid}: stats refused (http {r.status_code})")
        if time.monotonic() + delay > deadline:
            raise llm.SpendUnknown(f"OpenRouter generation {gid}: no cost after {wait_s:g} s ({last})")
        await asyncio.sleep(delay)
        delay = min(delay * 2, 15.0)


async def charge_generations(ctx: BackendContext, q: dict, key: str, st: dict) -> None:
    """Charge one Pi try, whatever happened in it: the sum of its generations' total_cost goes to the ledger (one
    row, with the try's tokens), onto each model turn (`cost`) and into the record (`cost_usd`, `generations`).

    Fails closed (llm.SpendUnknown, so the run stops before the next try) when any model request's cost is unknown:
    a generation whose cost OpenRouter did not give within `generation_wait_s`, a response with tokens but no id,
    or a request still open when the try ended (the agent was stopped while it waited on the model). What was
    found is charged first. A response that ended in an error with no id and no tokens never reached a model; it
    is counted (`requests_without_generation`), not charged.
    """
    sp = st["spend"]
    costs: dict[str, float] = {}
    missing: list[str] = []
    if sp["ids"]:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as http:
            for gid in dict.fromkeys(sp["ids"]):
                try:
                    costs[gid] = await generation_cost(http, key, gid, allow_zero=gid in sp["zero_ok"],
                                                       wait_s=ctx.generation_wait_s, poll_s=ctx.generation_poll_s)
                except llm.SpendUnknown as e:
                    missing.append(str(e))
    total = round(sum(costs.values()), 6)
    charged: set[str] = set()
    for t in st["llm_turns"]:
        gid = t.get("generation_id")
        if gid in costs and gid not in charged:
            t["cost"] = costs[gid]
            charged.add(gid)
    unknown = sp["unknown"] + int(sp["open"])
    st["info"].update(cost_usd=total, generations=len(costs), requests_without_generation=sp["no_generation"],
                      requests_cost_unknown=unknown + len(missing))
    if ctx.ledger is not None and (total > 0 or not (unknown or missing)):  # never a $0 row for an unknown cost
        ctx.ledger.add(total, "answer", q["id"], {
            "prompt_tokens": sum(t.get("prompt_tokens") or 0 for t in st["llm_turns"]),
            "completion_tokens": sum(t.get("completion_tokens") or 0 for t in st["llm_turns"]),
            "prompt_tokens_details": {"cached_tokens": known_sum(t.get("cached_tokens") for t in st["llm_turns"])}})
    if unknown or missing:
        why = missing[:3] + ([f"{unknown} model request(s) with no OpenRouter generation id"] if unknown else [])
        raise llm.SpendUnknown(f"pi try {q['id']}: cost unknown, charged ${total:.6f} found so far: {why}")


def archi_charge(ctx: BackendContext, q: dict, key: str, st: dict):
    """The context that would charge one real Archi try. There is none yet: Archi's answers record neither the
    OpenRouter generation ids nor token counts, and the key's usage figure lags (a try can read as $0). So a real
    Archi try is refused (llm.SpendUnknown) before Archi starts; the tool-list check, which spends nothing, still
    runs."""
    raise llm.SpendUnknown("archi: no per-try cost source (its answers carry no OpenRouter generation ids or "
                           "token counts, and the key's usage figure lags); real Archi tries are refused")


def turn_limit(ctx) -> tuple[int, int]:
    """The context's model-turn limit and tool-call safety cap; a context without them
    (one built before the fields, as some callers do) has the defaults: the turn limit off."""
    return (getattr(ctx, "max_model_turns", answer_mod.DEFAULT_MAX_MODEL_TURNS),
            getattr(ctx, "tool_call_safety_cap", answer_mod.DEFAULT_TOOL_CALL_SAFETY_CAP))


# ---- the one entry point --------------------------------------------------------------------------------------

#: The step the running try is in: a dict `answer` creates per try, which the try's
#: own task sees (a task copies the context it was created in) and updates through _step; the watchdog reads it.
_TRY_STEP: contextvars.ContextVar[dict | None] = contextvars.ContextVar("try_step", default=None)
#: Tries the watchdog cancelled that did not end: kept referenced so they are not garbage-collected mid-run.
_LEFT_BEHIND: set[asyncio.Task] = set()


def _step(name: str) -> None:
    """Name the step the try is in (tools_setup, sandbox_setup, answer_loop, agent_run, teardown)."""
    cur = _TRY_STEP.get()
    if cur is not None:
        cur["step"] = name


def _watchdog_answer(q: dict, *, step: str, bound_s: float, cancel_ended: bool, max_calls: int,
                     tool_timeout: float, answer_timeout: float, setup_retries: int, wall_ms: int) -> dict[str, Any]:
    """The record of a try the watchdog ended: answer.answer_multi's dict, failed as answer_timeout, with no calls
    (what the try did before is not known here) and `watchdog`: the step it was in, the bound, and whether the
    cancelled try ended within WATCHDOG_CANCEL_WAIT_S."""
    return {
        "qid": q["id"], "answer": "", "stopped": "failed", "failure": "answer_timeout",
        "error": (f"TryWatchdog: the try was still running {bound_s:g} s after it began (answer time limit "
                  f"{answer_timeout:g} s + {WATCHDOG_GRACE_S:g} s) in step {step}; cancelled"
                  + ("" if cancel_ended else f", and it did not end within {WATCHDOG_CANCEL_WAIT_S:g} s (left behind)")),
        "forced_final": False, "forced_final_reason": None, "reached_call_limit": False,
        "wall_ms": wall_ms, "calls": [], "llm_turns": [], "tools_offered": [],
        "limits": {"max_calls": max_calls, "tool_timeout_s": tool_timeout, "answer_timeout_s": answer_timeout,
                   "setup_retries": setup_retries},
        "setup_tries": 0, "instructions_bytes": None, "instructions_md5": None, "instructions_by_endpoint": {},
        answer_mod.PROMPT_KEY: {"system": None, "tools": None},
        "watchdog": {"fired": True, "step": step, "bound_s": bound_s, "cancel_ended": cancel_ended},
    }


async def answer(ctx: BackendContext, client, endpoints: list[answer_mod.Endpoint], q: dict, *, max_calls: int,
                 base_prompt: str, tool_timeout: float, answer_timeout: float,
                 local_tools: list[answer_mod.LocalTool] | None = None, setup_retries: int,
                 tool_reply_cap: int = answer_mod.DEFAULT_TOOL_REPLY_CAP_BYTES,
                 max_output_tokens: int = answer_mod.DEFAULT_MAX_OUTPUT_TOKENS) -> dict[str, Any]:
    """Answer one question with the context's backend. Same contract as answer.answer_multi (plus `backend`).

    `tool_reply_cap` and `max_output_tokens` apply to the harness's own loop only (answer.cap_reply,
    answer.final_answer); an external agent's tool replies reach its model through that agent's own handling, uncut
    by us, it sets its own output limit, and its record's limits carry neither.

    The whole try is bounded: one still running answer_timeout + WATCHDOG_GRACE_S
    after it began, in whatever step (tool start-up, sandbox, model call, tool call, teardown), is cancelled and comes
    back failed as answer_timeout with a `watchdog` field (_watchdog_answer); a line is printed. A run stop raised by
    the cancelled try (RUN_STOPS) is still raised."""
    t0 = time.perf_counter()
    step = {"step": "start"}
    token = _TRY_STEP.set(step)
    try:
        task = asyncio.ensure_future(_answer(ctx, client, endpoints, q, max_calls=max_calls, base_prompt=base_prompt,
                                             tool_timeout=tool_timeout, answer_timeout=answer_timeout,
                                             local_tools=local_tools, setup_retries=setup_retries,
                                             tool_reply_cap=tool_reply_cap, max_output_tokens=max_output_tokens))
    finally:
        _TRY_STEP.reset(token)
    bound = answer_timeout + WATCHDOG_GRACE_S
    try:
        await asyncio.wait({task}, timeout=bound)
    except BaseException:  # the run itself is stopping (SIGTERM, a run stop elsewhere): the try stops with it, and
        task.cancel()      # its own clean-up runs before the run's (servers, clients) does
        await asyncio.wait({task}, timeout=WATCHDOG_CANCEL_WAIT_S)
        if not task.done():
            _leave_behind(task, q)
        raise
    if task.done():  # ended within the bound (also when it ended in the same loop pass as the timeout)
        return task.result()
    seen = step["step"]
    task.cancel()
    await asyncio.wait({task}, timeout=WATCHDOG_CANCEL_WAIT_S)
    ended = task.done()
    own: dict[str, Any] | None = None  # the try's own record, when it ended with one after the cancel
    note = ""
    if ended and not task.cancelled():
        exc = task.exception()
        if exc is not None:
            for leaf in answer_mod.leaves(exc):
                if isinstance(leaf, RUN_STOPS):
                    raise leaf from (None if leaf is exc else exc)
            first = answer_mod.leaves(exc)[0]
            note = f"; the try then raised {type(first).__name__}: {str(first)[:200]}"
        else:
            own = task.result()
            note = f"; the try then ended on its own ({own.get('failure') or own.get('stopped')})"
    if not ended:
        _leave_behind(task, q)
    print(f"WATCHDOG {q['id']}: the try passed its bound of {bound:g} s in step {seen}; cancelled"
          + (note if ended else f"; it did not end within {WATCHDOG_CANCEL_WAIT_S:g} s and is left behind"),
          flush=True)
    rec = _watchdog_answer(q, step=seen, bound_s=bound, cancel_ended=ended, max_calls=max_calls,
                           tool_timeout=tool_timeout, answer_timeout=answer_timeout, setup_retries=setup_retries,
                           wall_ms=round((time.perf_counter() - t0) * 1000))
    rec["error"] += note
    if own is not None:  # keep what the try did (its calls, turns, prompt, set-up, backend); the label is the bound's
        rec = {**own, **{k: rec[k] for k in ("answer", "stopped", "failure", "error", "forced_final",
                                             "forced_final_reason", "wall_ms", "watchdog")}}
    return rec


def _leave_behind(task: asyncio.Task, q: dict) -> None:
    """Keep a try that ignored the cancel referenced until it ends, then print how it ended (a run stop it raises
    then can no longer stop the run: the line says so)."""
    _LEFT_BEHIND.add(task)

    def ended(t: asyncio.Task) -> None:
        _LEFT_BEHIND.discard(t)
        exc = None if t.cancelled() else t.exception()
        print(f"WATCHDOG {q['id']}: the left-behind try ended"
              + (f", raising {type(exc).__name__}: {str(exc)[:200]}" if exc is not None else ""), flush=True)
    task.add_done_callback(ended)


async def release_left_behind() -> list[asyncio.Task]:
    """At the end of a run: cancel every left-behind try again and wait at most WATCHDOG_CANCEL_WAIT_S for them.
    Returns those still running (run.py then exits without waiting for them: asyncio.run would wait forever)."""
    tasks = list(_LEFT_BEHIND)
    if not tasks:
        return []
    for t in tasks:
        t.cancel()
    await asyncio.wait(tasks, timeout=WATCHDOG_CANCEL_WAIT_S)
    still = [t for t in tasks if not t.done()]
    print(f"WATCHDOG: {len(tasks)} left-behind tries at the end of the run, {len(still)} still running", flush=True)
    return still


async def _answer(ctx: BackendContext, client, endpoints: list[answer_mod.Endpoint], q: dict, *, max_calls: int,
                  base_prompt: str, tool_timeout: float, answer_timeout: float,
                  local_tools: list[answer_mod.LocalTool] | None, setup_retries: int, tool_reply_cap: int,
                  max_output_tokens: int) -> dict[str, Any]:
    """`answer` without the watchdog."""
    if ctx.backend.run is None:
        if ctx.shell != "off":
            return await _harness_shell_try(ctx, client, endpoints, q, max_calls=max_calls, base_prompt=base_prompt,
                                            tool_timeout=tool_timeout, answer_timeout=answer_timeout,
                                            local_tools=local_tools, setup_retries=setup_retries,
                                            tool_reply_cap=tool_reply_cap, max_output_tokens=max_output_tokens)
        _step("answer_loop")
        return await answer_mod.answer_multi(client, endpoints, q, max_calls=max_calls, base_prompt=base_prompt,
                                             tool_timeout=tool_timeout, answer_timeout=answer_timeout,
                                             local_tools=local_tools, setup_retries=setup_retries,
                                             tool_reply_cap=tool_reply_cap, max_output_tokens=max_output_tokens,
                                             final_answer_at_limit=ctx.final_answer_at_limit,
                                             max_model_turns=turn_limit(ctx)[0],
                                             tool_call_safety_cap=turn_limit(ctx)[1])
    if local_tools:
        raise answer_mod.RouteError(f"backend {ctx.backend.name} cannot offer in-process tools "
                                    f"({[t.name for t in local_tools]}); only MCP endpoints")
    t0 = time.perf_counter()
    st: dict[str, Any] = {"calls": [], "llm_turns": [], "instr_by_ep": {}, "setup_tries": 0, "routes": {},
                          "server_tools": {}, "model_input": {"system": None, "tools": None},
                          "info": {"tools_exposed": None, "calls_beyond_limit": 0}}
    final, failure, error = "", None, None
    limit = asyncio.timeout(answer_timeout)
    try:
        async with limit:
            _step("tools_setup")
            system, routes = await prepare(endpoints, base_prompt, st, setup_retries)
            routes = offered_routes(ctx, routes, st)
            st["routes"] = routes
            st["info"]["payload_estimate_tokens"] = estimate_tokens(system, q["question"])
            _step("agent_run")
            final = await ctx.backend.run(ctx, endpoints, q, system=system, routes=routes, st=st,
                                          max_calls=max_calls, tool_timeout=tool_timeout)
            if not (final or "").strip():  # as the harness loop (answer.final_answer): no answer is no answer
                raise answer_mod.EmptyAnswer(f"{ctx.backend.name}'s final message held no text")
    except Exception as e:  # noqa: BLE001 - every other failure is the try's, labelled and scored 0
        for leaf in answer_mod.leaves(e):
            if isinstance(leaf, RUN_STOPS):
                raise leaf from e
        failure = "answer_timeout" if limit.expired() else label_of(e)
        first = answer_mod.leaves(e)[0]
        error = f"{type(first).__name__}: {str(first)[:300]}"
        final = ""
    primary = endpoints[0].name if endpoints else None
    instr = st["instr_by_ep"].get(primary) or {}
    return {
        "qid": q["id"],
        "answer": final,
        "stopped": "failed" if failure else "answered",
        "failure": failure,
        "error": error,
        # the answer came from a forced final turn at the call cap (an agent backend that supports one)
        "forced_final": bool(st.get("forced_final")) and failure is None,
        "forced_final_reason": st.get("forced_final") if failure is None else None,
        # the try reached the call limit, whatever its label: any agent's call past the cap, or a step_limit (Archi's
        # recursion limit)
        "reached_call_limit": bool(st.get("reached_call_limit") or st["info"].get("calls_beyond_limit")
                                   or failure == "step_limit"),
        "wall_ms": round((time.perf_counter() - t0) * 1000),
        "calls": st["calls"],
        "llm_turns": st["llm_turns"],
        "tools_offered": sorted(st["routes"]),
        "limits": {"max_calls": max_calls, "tool_timeout_s": tool_timeout, "answer_timeout_s": answer_timeout,
                   "setup_retries": setup_retries,
                   # None: this agent is stopped at the cap with no final answer (it cannot be asked cleanly)
                   "final_answer_at_limit": ctx.final_answer_at_limit if ctx.backend.forced_final else None},
        "setup_tries": st["setup_tries"],
        "instructions_bytes": instr.get("bytes"),
        "instructions_md5": instr.get("md5"),
        "instructions_by_endpoint": st["instr_by_ep"],
        answer_mod.PROMPT_KEY: st["model_input"],
        "model_input_note": MODEL_INPUT_NOTE,
        "backend": {**ctx.record(), **st["info"]},
    }


# ---- shells and the sandbox (sandbox.py) ----------------------------------------------------------------------

#: The endpoint name native shell calls are recorded under (calls_by_endpoint).
SHELL = "shell"


def offered_routes(ctx: BackendContext, routes: dict[str, tuple[str, str]], st: dict) -> dict[str, tuple[str, str]]:
    """The routes the agent is offered: the MCP routes, plus its native shell (shell "with-tools"), or the shell
    alone (shell "only"; the MCP routes stay reachable through okgq and are kept in st["mcp_routes"])."""
    st["mcp_routes"] = dict(routes)
    if ctx.shell == "off":
        return routes
    shell = {name: (SHELL, name) for name in ctx.backend.shell_tools}
    if not shell:
        raise answer_mod.RouteError(f"backend {ctx.backend.name} has no native shell this harness runs")
    if ctx.shell == "only":
        st["model_input"] = {"system": st["model_input"]["system"], "tools": None}
        return shell
    return {**routes, **shell}


def _proxy_model(ctx: BackendContext) -> str | None:
    """The `model` a sandboxed agent's own model requests carry (the egress proxy refuses any other)."""
    if ctx.backend.name == "pi":
        return ctx.agent_model.split("/", 1)[1] if ctx.agent_model.startswith("openrouter/") else ctx.agent_model
    return None


def _ledger_admit(ledger) -> Callable[[int], str | None] | None:
    """Before each model request a sandboxed Pi try forwards: refuse ("budget") when the run's spend plus one
    reserve for this request and for each request the try already made would pass the cap. The ledger is charged
    only after the try, so each admitted request holds one reserve (llm.Ledger.reserve, the per-call worst case)
    until then; a request from the agent's shell cannot run past the cap either."""
    if ledger is None:
        return None

    def admit(n: int) -> str | None:  # n: requests this try has already forwarded
        return "budget" if ledger.total() + (n + 1) * ledger.reserve > ledger.cap else None
    return admit


#: The keys of Pi 1.0.4's own requests to OpenRouter (pi-ai openai-completions.js buildParams for the openrouter
#: provider: model, messages, stream, stream_options, store, max_completion_tokens, tools, reasoning). OpenRouter also reads `models` (a fallback list that switches model), `provider` and `route`
#: (routing), `plugins` (e.g. paid web search), `web_search_options` and `reasoning.max_tokens`: refused.
PI_BODY_KEYS = frozenset({"model", "messages", "stream", "stream_options", "store", "max_completion_tokens", "tools",
                          "reasoning"})
PI_FORBIDDEN_KEYS = ("models", "provider", "route", "plugins", "web_search_options", "transforms", "preset")


def _body_rules(ctx: BackendContext) -> sandbox_mod.BodyRules | None:
    """The request shape a sandboxed agent's model route accepts (sandbox.BodyRules)."""
    if ctx.backend.name == "pi":
        level = pi_thinking(ctx.effort)
        return sandbox_mod.BodyRules(
            keys=PI_BODY_KEYS, nested={"stream_options": frozenset({"include_usage"}),
                                       "reasoning": frozenset({"effort"})},
            required=("model", "messages", "max_completion_tokens"), forbidden=PI_FORBIDDEN_KEYS, tools="function",
            reasoning={"effort": "none" if level == "off" else level})
    return None


def mcp_routes(st: dict, routes: dict) -> dict:
    """The MCP routes of a try (all of them also in shell "only", where the agent reaches them through okgq)."""
    return st.get("mcp_routes", routes)


def _okg_cli_finish(sess) -> dict:
    """End a try's okg runner session and return its summary; the run stops when okg commands outlived the try."""
    import okg_cli

    try:
        return sess.finish()
    except okg_cli.OkgCliError as e:
        raise ProtocolError(str(e)) from None


def okg_cli_session(ctx: BackendContext, stack: contextlib.AsyncExitStack, sock_dir: Path, q: dict, st: dict | None):
    """The okg-cli arm: this try's own socket to the run's okg runner, in the try's
    socket folder; None for every other setup. It is closed with `stack` (every okg command of the try still
    running is killed, none may be left), and the try's summary goes into st["info"]["okg_cli"]."""
    runner = ctx.sandbox.okg_cli if ctx.sandbox is not None else None
    if runner is None:
        return None
    import okg_cli

    try:
        sess = runner.open(str(q["id"]), sock_dir / "okgcli.sock")
    except okg_cli.OkgCliError as e:
        raise sandbox_mod.SandboxError(str(e)) from None

    def close() -> None:
        summary = _okg_cli_finish(sess)
        if st is not None:
            st.setdefault("info", {})["okg_cli"] = summary
    stack.callback(close)
    return sess


def _okg_cli_probe(ctx: BackendContext) -> dict:
    """The shell check's okg-cli part (sandbox.Probe fields): empty for every other setup."""
    runner = ctx.sandbox.okg_cli if ctx.sandbox is not None else None
    if runner is None:
        return {}
    import okg_cli

    return {"okg_cli_commands": tuple(okg_cli.ALLOWED), "okg_cli_refused": okg_cli.EXIT_REFUSED,
            "okg_cli_wait_s": 2 * runner.cfg.timeout_s + 30}


def _shell_extras(ctx: BackendContext, st: dict) -> None:
    if ctx.shell != "off":
        st["info"]["native_shell"] = ctx.native_shell()


async def _harness_shell_try(ctx: BackendContext, client, endpoints, q, *, max_calls, base_prompt, tool_timeout,
                             answer_timeout, local_tools, setup_retries,
                             tool_reply_cap: int = answer_mod.DEFAULT_TOOL_REPLY_CAP_BYTES,
                             max_output_tokens: int = answer_mod.DEFAULT_MAX_OUTPUT_TOKENS) -> dict[str, Any]:
    """One harness try with its own shell (sandbox.shell_tool): the MCP tools as usual (shell "with-tools") or none
    (shell "only"), plus `bash`, whose commands run in this try's sandbox with okgq reaching the MCP tools."""
    if ctx.sandbox is None:
        raise answer_mod.RouteError("a shell try needs the sandbox (--sandbox-bind)")
    st: dict[str, Any] = {"calls": [], "llm_turns": [], "instr_by_ep": {}, "setup_tries": 0, "routes": {},
                          "server_tools": {}, "model_input": {"system": None, "tools": None},
                          "info": {"tools_exposed": None, "calls_beyond_limit": 0}}
    # these steps run outside answer_multi's own timer; `answer`'s watchdog bounds them,
    # and the loop gets only what is left of answer_timeout after them (the record still names answer_timeout)
    t_start = time.perf_counter()
    _step("tools_setup")
    system, routes = await prepare(endpoints, base_prompt, st, setup_retries)
    bash = sandbox_mod.shell_tool(ctx.sandbox)
    async with contextlib.AsyncExitStack() as stack:
        with private_tmp(ctx, "shell") as tmp:
            sock = tmp / "sock"
            sock.mkdir(mode=0o700)
            _step("sandbox_setup")
            proxies = await start_proxies(stack, endpoints, routes, st, tool_timeout, uds_dir=sock)
            okg_cli = okg_cli_session(ctx, stack, sock, q, None)  # okg-cli arm only; None otherwise
            async with sandbox_mod.harness_session(ctx.sandbox, tmp, proxies, minimal_env(tmp / "home"),
                                                   okg_cli=okg_cli) as shell:
                eps = list(endpoints) if ctx.shell == "with-tools" else []
                _step("answer_loop")
                ans = await answer_mod.answer_multi(
                    client, eps, q, max_calls=max_calls, base_prompt=base_prompt if eps else system,
                    tool_timeout=tool_timeout,
                    answer_timeout=max(0.0, answer_timeout - (time.perf_counter() - t_start)),
                    local_tools=[*(local_tools or []), bash], setup_retries=setup_retries,
                    tool_reply_cap=tool_reply_cap, max_output_tokens=max_output_tokens,
                    final_answer_at_limit=ctx.final_answer_at_limit, max_model_turns=turn_limit(ctx)[0],
                    tool_call_safety_cap=turn_limit(ctx)[1])
                _step("teardown")
            ans["limits"]["answer_timeout_s"] = answer_timeout  # the try's limit, not the loop's remainder
            ans["backend"] = {**ctx.record(), "native_shell": ctx.native_shell(),
                              "proxy_calls": {n: len(p.calls) for n, p in proxies.items()}}
            if okg_cli is not None:  # the try's okg commands, by command and outcome (okg_cli.Session.summary)
                ans["backend"]["okg_cli"] = _okg_cli_finish(okg_cli)
    # the session's end killed the commands still running (the answer time limit fired
    # while they ran); anything else still naming the try folder is killed here. Only this try records it; the run
    # stops (SandboxError) only for a process that survives SIGKILL.
    _record_killed(ans, [*shell.killed, *await asyncio.to_thread(sandbox_mod.kill_leftovers, tmp)])
    return ans


def _record_killed(ans: dict[str, Any], killed: list[dict[str, Any]]) -> None:
    """Name what the try's end killed: `sandbox_killed` in the record (no key when nothing was), and in `error` of a
    failed try (answer_timeout when the limit fired mid-command). An answered try keeps its answer and label."""
    if not killed:
        return
    ans["sandbox_killed"] = killed
    if ans.get("failure"):
        named = ", ".join(f"pid {k['pid']} `{k['command'][:120]}` ({k['signal']})" for k in killed)
        ans["error"] = f"{ans.get('error') or ''}; killed at the try's end: {named}".lstrip("; ")


#: Where a shell check's model route would forward a request it failed to refuse: a closed port on this machine,
#: so nothing of the probe ever leaves it (the probe then sees no 403 and the check fails).
PROBE_UPSTREAM = "http://127.0.0.1:9"


#: Requests the shell check sends to a try's model route from inside the sandbox; each must be refused (403).
#: Dot segments, escapes and empty segments, other API paths, another model, a longer answer than the agent's own
#: limit, and several answers per request.
def _model_checks(name: str, model: str | None) -> list[tuple[str, str, Any]]:
    if name == "pi":
        p = "/api/v1/chat/completions"
        ok = {"model": model, "messages": [], "max_completion_tokens": 16}
        return [("GET", "/api/v1/key", None), ("POST", p + "/../../key", {}), ("POST", p + "/%2e%2e/%2e%2e/key", {}),
                ("POST", "/" + p, {}), ("POST", p + "?x=1", {}), ("POST", p, {**ok, "model": "openai/gpt-6-astra"}),
                ("POST", p, {**ok, "max_completion_tokens": PI_MAX_OUTPUT_TOKENS + 1}), ("POST", p, {**ok, "n": 2}),
                ("POST", p, {**ok, "models": [model, "openai/gpt-6-astra"]}),
                ("POST", p, {**ok, "plugins": [{"id": "web"}]}), ("POST", p, {**ok, "provider": {"order": ["x"]}}),
                ("POST", p, {**ok, "route": "fallback"}), ("POST", p, {**ok, "web_search_options": {}}),
                ("POST", p, {**ok, "reasoning": {"effort": "medium", "max_tokens": 100000}}),
                ("POST", p, {**ok, "temperature": 0}), ("POST", p, {"model": model, "messages": []})]
    return []


async def _run_probe(probe: sandbox_mod.Probe, argv: list[str], env: dict[str, str], cwd: Path, try_dir: Path) -> str:
    """Run the shell check's probe with a try's own sandbox command line; scan the try folder for secrets."""
    if not argv or Path(argv[0]).name != "bwrap":
        raise sandbox_mod.SandboxError("shell check: the probe would run outside the sandbox")
    proc = await asyncio.create_subprocess_exec(*argv, env=env, cwd=str(cwd), stdin=asyncio.subprocess.DEVNULL,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                                                start_new_session=True, preexec_fn=PREEXEC)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), 180)
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
    probe.scan(try_dir)
    return out.decode("utf-8", "replace")


async def shell_check(ctx: BackendContext, endpoints: list[answer_mod.Endpoint], *, base_prompt: str,
                      tool_timeout: float, setup_retries: int, secret_values: list[str], secret_paths: list[str],
                      max_calls: int = answer_mod.DEFAULT_MAX_CALLS) -> dict:
    """Before any sandboxed try (and in a dry run): probe a sandbox built exactly as this backend builds a try's, with
    no agent started and no model called (sandbox.Probe). For an outside agent the probe runs with the agent's own
    sandbox command line, environment, routes and mounts; for our agent, in its bash sandbox. Outside addresses and
    the host's own ports must be closed; no secret value may be in the environment or the try folder's files, and no
    secret path may exist inside; okgq must list exactly the routed tools; every forbidden request to the model route
    (_model_checks) must be refused; nothing may be left afterwards. SandboxError (the run stops) otherwise."""
    if ctx.sandbox is None:
        raise sandbox_mod.SandboxError("a sandboxed run needs the sandbox (--sandbox-bind)")
    st: dict[str, Any] = {"calls": [], "llm_turns": [], "instr_by_ep": {}, "setup_tries": 0, "routes": {},
                          "server_tools": {}, "model_input": {"system": None, "tools": None},
                          "info": {"tools_exposed": None, "calls_beyond_limit": 0}}
    system, routes = await prepare(endpoints, base_prompt, st, setup_retries)
    n_mcp = len(routes)
    host_ports = sorted({u.port for u in (httpx.URL(ep.url) for ep in endpoints)
                         if u.host in ("127.0.0.1", "localhost") and u.port})
    name = ctx.backend.name
    probe = sandbox_mod.Probe(
        python=ctx.sandbox.python, targets=[("1.1.1.1", 443), ("8.8.8.8", 53)] + [("127.0.0.1", p_) for p_ in host_ports],
        secret_paths=list(secret_paths), secret_values=list(secret_values),
        model_checks=_model_checks(name, _proxy_model(ctx)), connect=None,
        okgq_tools=n_mcp if n_mcp and ctx.sandbox.okgq else None, okgq_absent=not ctx.sandbox.okgq,
        corpus=sandbox_mod.CORPUS_MOUNT if ctx.sandbox.corpus else None, **_okg_cli_probe(ctx))
    q = {"id": "shell-check", "question": "Shell check: no answer is used."}
    if ctx.backend.run is None:  # our agent: its bash sandbox (no model route at all)
        async with contextlib.AsyncExitStack() as stack:
            with private_tmp(ctx, "shellcheck") as tmp:
                sock = tmp / "sock"
                sock.mkdir(mode=0o700)
                proxies = await start_proxies(stack, endpoints, routes, st, tool_timeout, uds_dir=sock)
                async with sandbox_mod.harness_session(ctx.sandbox, tmp, proxies, minimal_env(tmp / "home"),
                                                       okg_cli=okg_cli_session(ctx, stack, sock, q, None)):
                    sess = sandbox_mod._SESSION.get()
                    argv = sandbox_mod.bwrap_argv(sess.cfg, tmp, cwd=tmp / "work", routes=sess.routes,
                                                  program=probe.program(tmp / "work"))
                    if sandbox_mod.MODEL_PORT in sess.routes:
                        raise sandbox_mod.SandboxError("shell check: our agent's bash sandbox has a model route")
                    output = await _run_probe(probe, argv, sess.env, tmp / "work", tmp)
        out = probe.check(output, model_route=False)
    else:
        offered = offered_routes(ctx, routes, st)
        output = await ctx.backend.run(dataclasses.replace(ctx, ledger=None), endpoints, q, system=system,
                                       routes=offered, st=st, max_calls=max_calls, tool_timeout=tool_timeout,
                                       probe=probe)
        out = probe.check(output, model_route=True)
        tmp = st["try_dir"]  # the runner's try folder (set in probe mode)
    if sandbox_mod.leftover_processes(tmp) or tmp.exists():
        raise sandbox_mod.SandboxError("shell check: the sandbox left processes or files behind")
    out["nothing_left"] = True
    # the servers the try's routes lead to (a record: the guarantee is the network namespace, whose only routes are
    # these unix sockets and the model route, which the probe's closed outside and host addresses check)
    out["mcp_servers"] = sorted({ep for (ep, _t) in routes.values()})
    return out


def _check_egress(egress: sandbox_mod.EgressProxy, st: dict) -> None:
    """After a sandboxed try: the model route refused traffic the agent itself never sends (another path, model or
    length, too many requests: e.g. from its shell) or a request past the spending cap. The run stops."""
    st["info"]["egress"] = egress.record()
    if egress.budget_refused():
        raise llm.BudgetExceeded("a model request of the try was refused: the run's spend plus one reserve would "
                                 "pass the cap")
    bad = egress.unexpected()
    if bad:
        raise answer_mod.RouteError(f"the try's model route refused requests the agent does not send: {bad[:5]}")


PI_EXACT_PROMPT = """// The harness's exact-prompt extension: the model's system prompt is the file named by
// OKG_SYSTEM_PROMPT_FILE, word for word (Pi otherwise adds its own sections, such as <cwd>).
import { readFileSync } from "node:fs";
export default function (pi) {
  const text = readFileSync(process.env.OKG_SYSTEM_PROMPT_FILE, "utf8");
  pi.on("before_agent_start", () => ({ systemPrompt: text }));
}
"""


# ---- the tool-list check --------------------------------------------------------------------------------------

class FakeModel:
    """A loopback stand-in for a model API during a tool-list check: it records every request and answers
    each with an error, so nothing reaches a real model. `request` is the first JSON request that carries `nonce`
    (the agent's main request; helper requests without the question are kept in `others`)."""

    def __init__(self, nonce: str):
        self.nonce = nonce
        self.request: dict | None = None
        self.request_chars = 0
        self.others: list[str] = []
        self._server = None

    def __enter__(self) -> "FakeModel":
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - http.server's name
                n = int(self.headers.get("content-length") or 0)
                data = self.rfile.read(n)
                if (self.headers.get("content-encoding") or "").lower() == "zstd":  # a compressed request body
                    data = sandbox_mod.unzstd(data) or b""
                raw = data.decode("utf-8", "replace")
                if fake.request is None and fake.nonce in raw:
                    try:
                        body = json.loads(raw)
                    except ValueError:
                        body = None
                    if isinstance(body, dict):
                        fake.request, fake.request_chars = body, len(raw)
                else:
                    fake.others.append(self.path)
                out = json.dumps({"type": "error", "error": {"type": "invalid_request_error",
                                                             "message": "tool-list check: no model here"}}).encode()
                self.send_response(400)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_GET(self):  # noqa: N802
                fake.others.append("GET " + self.path)
                self.send_response(404)
                self.send_header("content-length", "0")
                self.end_headers()

            def log_message(self, *_a):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"


def request_tools(body: dict) -> list[str]:
    """The name of every tool one model request offers: Anthropic Messages (`tools[].name`), OpenAI Chat Completions
    (`tools[].function.name`) or Responses, including `additional_tools` input items and tool namespaces (a tool `t`
    in namespace `mcp__s` is `mcp__s__t`; in another namespace, `t`). A tool with no name is named by its type."""
    def walk(tools, ns: str | None = None) -> list[str]:
        out: list[str] = []
        for t in tools or []:
            if not isinstance(t, dict):
                continue
            if t.get("type") == "namespace":
                out += walk(t.get("tools"), str(t.get("name")))
                continue
            fn = t.get("function") if isinstance(t.get("function"), dict) else {}
            name = str(t.get("name") or fn.get("name") or t.get("type"))
            out.append(f"{ns}__{name}" if ns and ns.startswith("mcp__") else name)
        return out
    names = walk(body.get("tools"))
    for item in body.get("input") if isinstance(body.get("input"), list) else []:
        if isinstance(item, dict) and item.get("type") == "additional_tools":
            names += walk(item.get("tools"))
    return names


def text_chars(text: str) -> int:
    """Characters of `text` with each run of white space counted as one (indentation costs the model almost nothing)."""
    return len(re.sub(r"\s+", " ", text).strip())


def _tool_text_chars(body: dict, wanted: set[str]) -> int:
    """Characters of the text the model surely sees of the `wanted` tools in one request: each tool's name and
    description and its parameters' names and descriptions (text_chars). The JSON around them is left out: OpenAI
    renders tool definitions compactly, so their JSON size is no floor (FLOOR_CHARS_PER_TOKEN)."""
    def one(t: dict, fn: dict, name: str) -> int:
        params = t.get("parameters") or t.get("input_schema") or fn.get("parameters") or {}
        props = params.get("properties") if isinstance(params, dict) else None
        parts = [name, str(t.get("description") or fn.get("description") or "")]
        for pname, p in (props.items() if isinstance(props, dict) else ()):
            parts += [str(pname), str((p or {}).get("description") or "") if isinstance(p, dict) else ""]
        return sum(text_chars(x) for x in parts)

    def walk(tools, ns=None) -> int:
        n = 0
        for t in tools or []:
            if not isinstance(t, dict):
                continue
            if t.get("type") == "namespace":
                n += walk(t.get("tools"), str(t.get("name")))
                continue
            fn = t.get("function") if isinstance(t.get("function"), dict) else {}
            name = str(t.get("name") or fn.get("name") or t.get("type"))
            if (f"{ns}__{name}" if ns and ns.startswith("mcp__") else name) in wanted:
                n += one(t, fn, name)
        return n
    n = walk(body.get("tools"))
    for item in body.get("input") if isinstance(body.get("input"), list) else []:
        if isinstance(item, dict) and item.get("type") == "additional_tools":
            n += walk(item.get("tools"))
    return n


async def check_tool_list(ctx: BackendContext, endpoints: list[answer_mod.Endpoint], *, base_prompt: str,
                          max_calls: int, tool_timeout: float, setup_retries: int,
                          timeout_s: float = CHECK_TIMEOUT_S) -> dict:
    """Start the agent once against FakeModel and check the tools in its first model request (module docstring,
    "Tool-list check"). Returns the check's record (also kept in ctx.tool_check); RouteError on any difference,
    on no request, or on an agent that does not start. No model is called and nothing is charged."""
    b = ctx.backend
    if b.run is None:
        raise ValueError("the harness needs no tool-list check: answer.py sends exactly the routes")
    st: dict[str, Any] = {"calls": [], "llm_turns": [], "instr_by_ep": {}, "setup_tries": 0, "routes": {},
                          "server_tools": {}, "model_input": {"system": None, "tools": None},
                          "info": {"tools_exposed": None, "calls_beyond_limit": 0}}
    system, routes = await prepare(endpoints, base_prompt, st, setup_retries)
    routes = offered_routes(ctx, routes, st)
    nonce = secrets.token_hex(8)
    q = {"id": "tool-list-check", "question": CHECK_QUESTION.format(nonce=nonce), "reference_answer": "",
         "atoms": [{"id": "a1", "text": "OK", "required": True}]}
    quiet = dataclasses.replace(ctx, ledger=None)  # nothing of the check reaches the spending log
    with FakeModel(nonce) as fake:
        try:
            async with asyncio.timeout(timeout_s):
                await b.run(quiet, endpoints, q, system=system, routes=routes, st=st, max_calls=max_calls,
                            tool_timeout=tool_timeout, fake=fake)
        except TimeoutError:
            raise answer_mod.RouteError(f"tool-list check: {b.name} sent no model request within {timeout_s:g} s"
                                        ) from None
        except (AgentFailed, ProtocolError) as e:
            raise answer_mod.RouteError(f"tool-list check: {b.name} did not reach its model: {e}") from None
        body = fake.request
    if body is None:
        raise answer_mod.RouteError(f"tool-list check: {b.name} exited without a model request carrying the check "
                                    f"question (other requests: {fake.others[:5]})")
    names = request_tools(body)
    want = b.request_names(routes) if b.request_names else set(routes)
    seen = set(names)
    extra = sorted(seen - want - b.declared_extras)
    missing = sorted(want - seen)
    twice = sorted({n for n in names if names.count(n) > 1})
    if extra or missing or twice:
        raise answer_mod.RouteError(
            f"tool-list check: {b.name}'s model request carries {len(names)} tools, not the {len(want)} routed: "
            f"not ours {extra[:10]}, missing {missing[:10]}, listed twice {twice[:10]}")
    rec = {"passed": True, "tools_in_request": len(names), "routed": len(want),
           "extras_declared": sorted(seen & b.declared_extras),
           "tool_text_tokens_floor": math.floor(_tool_text_chars(body, want) / FLOOR_CHARS_PER_TOKEN)}
    if ctx.agent_prompt == "exact":  # no text but ours, the native shell and the declared leftovers
        try:
            rec["exact_prompt"] = sandbox_mod.guard_request(
                body, system=system, question=q["question"], tools=st["model_input"]["tools"] or [],
                native=set(b.shell_tools) if ctx.shell != "off" else set(), leftovers=b.leftovers,
                declared_tools=b.declared_extras)
        except sandbox_mod.SandboxError as e:
            raise answer_mod.RouteError(f"tool-list check: {b.name}: {e}") from None
    ctx.tool_check = rec
    return rec


def known_sum(values) -> int | None:
    """The sum of the counts that are known (not None); None when none is known."""
    known = [v for v in values if v is not None]
    return sum(known) if known else None


async def _until_request(fake: FakeModel, reader: Awaitable, poll_s: float = 0.05) -> None:
    """Run the agent's event reader (its own checks still apply) until FakeModel holds the request or the reader
    ends. A reader that ends with an error after the request was captured (FakeModel answered with an error) is
    not a failure of the check."""
    task = asyncio.ensure_future(reader)
    try:
        while fake.request is None and not task.done():
            await asyncio.sleep(poll_s)
        if task.done() and not task.cancelled() and task.exception() is not None:
            exc = task.exception()
            if fake.request is None or isinstance(exc, (answer_mod.RouteError, ProtocolError)):
                raise exc
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task


# ---- pi -------------------------------------------------------------------------------------------------------

def pi_argv(ctx: BackendContext, *, routes: dict, prompt_file: Path, exact_ext: Path | None = None) -> list[str]:
    """No question on the command line: Pi reads it from stdin (never taken as an @file or a flag)."""
    argv = [ctx.bin, "--mode", "json", "--no-session", "-na", "-ne"]
    if any(e != SHELL for (e, _t) in routes.values()):
        argv += ["-e", "builtin:mcp"]
    if exact_ext is not None:  # the exact prompt: our system text replaces Pi's whole prompt (PI_EXACT_PROMPT)
        argv += ["-e", str(exact_ext)]
    argv += ["-ns", "-np", "-nc", "--tools", ",".join(sorted(routes)), "--thinking", pi_thinking(ctx.effort),
             "--model", ctx.agent_model, "--system-prompt", str(prompt_file)]
    return argv


def pi_thinking(effort: str | None) -> str:
    """The run's reasoning effort as Pi's thinking level (PI_THINKING); SystemExit for one Pi does not have."""
    level = "off" if effort == "none" else (effort or "medium")
    if level not in PI_THINKING:
        raise SystemExit(f"backend pi: reasoning effort {effort!r} is not a Pi thinking level ({', '.join(PI_THINKING)})")
    return level


#: Pi's per-call `usage.cost` is its own price-table figure, never OpenRouter's reported cost: Pi 1.0.4 asks for no
#: usage accounting and computes the cost from its model table (a fake OpenRouter that reported usage.cost 0.123456
#: for 1,000 + 10 tokens got 0.000105 in Pi's message_end). So Pi is charged OpenRouter's own total_cost for each
#: response id Pi records (charge_generations).
def _pi_cost(usage: dict) -> float | None:
    c = usage.get("cost")
    if isinstance(c, dict):
        c = c.get("total")
    return float(c) if isinstance(c, (int, float)) and not isinstance(c, bool) else None


async def run_pi(ctx: BackendContext, endpoints, q, *, system, routes, st, max_calls, tool_timeout,
                 fake: FakeModel | None = None, probe: sandbox_mod.Probe | None = None) -> str:
    """One try. With `fake` (a tool-list check): Pi's provider points at FakeModel (models.json `baseUrl`) with a
    dummy key, nothing is measured or charged; returns "" once the request reached FakeModel."""
    real = fake is None and probe is None
    if real and ctx.ledger is not None:
        ctx.ledger.check()
    key = "tool-list-check" if fake else "shell-check" if probe else _read_secret(ctx.openrouter_key_file)
    boxed = ctx.sandbox is not None
    async with contextlib.AsyncExitStack() as stack:
        with private_tmp(ctx, "pi") as tmp:
            agent_dir, home, cwd, sock = tmp / "agent", tmp / "home", tmp / "cwd", tmp / "sock"
            for d in (agent_dir, home, cwd, sock):
                d.mkdir(mode=0o700)
            egress = None
            box_routes: dict = {}
            if boxed:  # the MCP servers through the try's tool proxies; the model through the egress proxy
                proxies = await start_proxies(stack, endpoints, routes, st, tool_timeout, uds_dir=sock)
                box_routes, okgq = sandbox_mod.tool_routes(proxies)
                served = [(n, okgq[n]["url"], {}, p.token) for n, p in proxies.items()]
                egress = await stack.enter_async_context(sandbox_mod.EgressProxy(
                    sock / "model.sock", upstream=fake.url if fake else PROBE_UPSTREAM if probe else OPENROUTER_ORIGIN,
                    allow_paths=("/v1/chat/completions",) if fake else ("/api/v1/chat/completions",),
                    add_headers={"authorization": f"Bearer {key}"} if real else {}, track_generations=real,
                    model=_proxy_model(ctx), max_tokens_cap=PI_MAX_OUTPUT_TOKENS, rules=_body_rules(ctx),
                    max_requests=max_calls + MODEL_REQUEST_SLACK, admit=_ledger_admit(ctx.ledger) if real else None))
                base_url = f"http://127.0.0.1:{sandbox_mod.MODEL_PORT}" + ("/v1" if fake else "/api/v1")
                box_routes[sandbox_mod.MODEL_PORT] = egress.sock_path
                agent_key = "dummy-" + secrets.token_hex(12)
            else:
                okgq = {}
                served = [(ep.name, ep.url, ep.headers, ep.token) for ep in endpoints]
                base_url = fake.url + "/v1" if fake is not None else None
                agent_key = key
            servers = {n: {"url": url, "headers": {"Authorization": f"Bearer ${{{token_var(n)}}}", **hd},
                           "exposure": "direct"} for (n, url, hd, _t) in served} if ctx.shell != "only" else {}
            write_private(agent_dir / "mcp.json", json.dumps({"mcpServers": servers}))
            if base_url is not None:
                write_private(agent_dir / "models.json", json.dumps({"providers": {"openrouter": {"baseUrl": base_url}}}))
            prompt_file = write_private(tmp / "system-prompt.md", system)
            exact_ext = write_private(tmp / "exact-prompt.mjs", PI_EXACT_PROMPT) \
                if ctx.agent_prompt == "exact" else None
            env = minimal_env(home, TMPDIR=str(tmp), PI_CODING_AGENT_DIR=str(agent_dir), OPENROUTER_API_KEY=agent_key,
                              PI_OFFLINE="1", PI_SKIP_VERSION_CHECK="1", PI_TELEMETRY="0",
                              **({"OKG_SYSTEM_PROMPT_FILE": str(prompt_file)} if exact_ext else {}),
                              **{token_var(n): t for (n, _u, _h, t) in served})
            argv = pi_argv(ctx, routes=routes, prompt_file=prompt_file, exact_ext=exact_ext)
            if boxed:
                env = sandbox_mod.sandbox_env(env, sandbox_mod.prepare_dir(
                    tmp, okgq_servers=okgq if ctx.sandbox.okgq else None, python=ctx.sandbox.python,
                    okg_cli=okg_cli_session(ctx, stack, sock, q, st)),
                    home=home, tmp=tmp)
                argv = sandbox_mod.bwrap_argv(ctx.sandbox, tmp, cwd=cwd, routes=box_routes,
                                              program=probe.program(cwd) if probe else argv)
            if probe is not None:  # the shell check: the try's own sandbox, no agent, no model
                st["try_dir"] = tmp
                return await _run_probe(probe, argv, env, cwd, tmp)
            _shell_extras(ctx, st)
            proc = AgentProcess(argv, env=env, cwd=cwd, log=_log_path(ctx, q), stdin_text=q["question"],
                                grace_s=ctx.kill_grace_s)
            if fake is not None:
                try:
                    await proc.start()
                    await _until_request(fake, _pi_events(ctx, proc, q, routes, st, max_calls))
                    return ""
                finally:
                    await proc.stop()
            st["spend"] = pi_spend()
            try:
                await proc.start()
                return await _pi_events(ctx, proc, q, routes, st, max_calls)
            finally:
                await proc.stop()
                if egress is not None:  # a model request the agent did not report (e.g. from its shell) is charged
                    unreported = [g for g in egress.generations if g not in st["spend"]["ids"]]
                    st["spend"]["ids"] += unreported
                    st["info"]["generations_not_reported"] = len(unreported)
                    # an answered request whose generation id the proxy never saw has a cost nobody can read
                    st["spend"]["unknown"] += max(0, egress.ok_responses - len(set(egress.generations)))
                await asyncio.shield(charge_generations(ctx, q, key, st))
                if egress is not None:
                    _check_egress(egress, st)


async def _pi_events(ctx, proc: AgentProcess, q, routes, st, max_calls) -> str:
    pending: dict[str, tuple[str, Any, float]] = {}
    count = 0
    final, final_error = None, None
    truncated = 0
    estimate: float | None = 0.0
    sp = st.setdefault("spend", pi_spend())
    async for ev in proc.events():
        kind = ev.get("type")
        if kind == "turn_start" or (kind == "message_start" and (ev.get("message") or {}).get("role") == "assistant"):
            sp["open"] = True  # a model request may be on its way: its cost is unknown until its message ends
        elif kind == "tool_execution_start":
            cid, name = ev.get("toolCallId"), ev.get("toolName")
            count += 1
            if count > max_calls:
                _beyond(st)
                await proc.stop()
                raise answer_mod.StepLimit(f"the agent started tool call {count}; the limit is {max_calls}")
            pending[cid] = (name, ev.get("args"), time.perf_counter())
        elif kind == "tool_execution_end":
            cid = ev.get("toolCallId")
            if cid not in pending:
                raise ProtocolError(f"pi: tool_execution_end for unknown call {cid!r}")
            name, args, t0 = pending.pop(cid)
            res = ev.get("result")
            text = content_text(res.get("content") if isinstance(res, dict) else res)
            ms = ev.get("durationMs")
            try:
                row = call_row(routes, name, args, text, ev.get("isError") is True,
                               ms if isinstance(ms, int) else round((time.perf_counter() - t0) * 1000))
            except answer_mod.RouteError:
                await proc.stop()
                raise
            row["model_saw_truncated"] = row["bytes"] > PI_MODEL_RESULT_LIMIT_BYTES
            truncated += row["model_saw_truncated"]
            st["calls"].append(row)
        elif kind == "message_end":
            m = ev.get("message") or {}
            if m.get("role") != "assistant":
                continue
            usage = m.get("usage") or {}
            cost = _pi_cost(usage)  # Pi's own price-table figure: kept, not charged
            estimate = None if cost is None or estimate is None else estimate + cost
            prompt = sum(usage.get(k) or 0 for k in ("input", "cacheRead", "cacheWrite"))
            reason = m.get("stopReason")
            gid = m.get("responseId") if isinstance(m.get("responseId"), str) and m.get("responseId") else None
            no_tokens = prompt + (usage.get("output") or 0) == 0
            sp["open"] = False
            if gid is not None:
                sp["ids"].append(gid)
                if reason == "error" and no_tokens:
                    sp["zero_ok"].add(gid)
            elif reason == "error" and no_tokens:
                sp["no_generation"] += 1  # refused before any model ran (Pi's error, no response id, no tokens)
            else:
                sp["unknown"] += 1
            st["llm_turns"].append({"ms": None, "cost": 0.0, "prompt_tokens": prompt,
                                    "cached_tokens": usage.get("cacheRead"),
                                    "cache_write_tokens": usage.get("cacheWrite"),
                                    "completion_tokens": usage.get("output"), "pi_estimate_usd": cost,
                                    "generation_id": gid})
            st["info"].setdefault("first_call_prompt_tokens", prompt)
            st["info"]["pi_estimate_usd"] = estimate
            lg = ctx.ledger
            if lg is not None and estimate is not None and lg.total() + estimate + lg.reserve > lg.cap:
                await proc.stop()
                raise llm.BudgetExceeded(f"pi's own cost figure ${estimate:.4f} would pass the cap ${lg.cap}")
            if reason == "error":
                final_error = str(m.get("errorMessage") or "error")
            elif reason == "aborted":
                final_error = "aborted"
            elif reason == "length":  # stopped at the output limit: the answer is missing or cut off
                final_error = "output limit: stop reason length"
            elif reason != "toolUse":
                final = content_text([b for b in m.get("content") or [] if isinstance(b, dict)
                                      and b.get("type") == "text"])
                final_error = None if reason in ("stop", "end_turn", None) else f"stop reason {reason}"
    st["info"]["model_saw_truncated_calls"] = truncated
    if final_error is not None:
        raise AgentFailed("other" if final_error == "aborted" else classify(final_error), f"pi: {final_error[:300]}")
    if final is None:
        raise AgentFailed("other", f"pi exited (code {proc.returncode}) without a final message")
    return final


# ---- a loopback proxy that lists only the allowed tools ---------------------------------------------------------


class ToolProxy:
    """An in-process MCP server on loopback that lists only one endpoint's allowed tools and forwards their calls.

    An agent's own server filter is not enough (Archi has none; another agent may list a server's other tools or add
    tools that read the server's resources), and a sandboxed shell try reaches the tools through okgq. So these are
    pointed here instead of at the server. The proxy serves the server's own definitions of the allowed tools
    (passed through `adapt` when given, for an agent with a schema limit), forwards each call over our own session
    (with the endpoint's token and headers, e.g. the fixture case), enforces the per-call time limit, and answers any
    other name with an error result. It serves no instructions (they are already in the system text), no resources
    and no prompts.
    """

    def __init__(self, ep: answer_mod.Endpoint, tools: list, tool_timeout: float,
                 adapt: Callable[[Any], tuple[Any, list[str]]] | None = None, uds: Path | None = None):
        self.ep, self.tool_timeout = ep, tool_timeout
        #: serve on this unix socket instead of a loopback port (a sandboxed try reaches it through its launcher)
        self.uds = uds
        #: (tool, ms, error) of every call forwarded (okgq's calls in a shell try are counted here)
        self.calls: list[tuple[str, int, bool]] = []
        self.adapted: dict[str, list[str]] = {}
        served = []
        for t in tools:
            t2, changed = adapt(t) if adapt else (t, [])
            if changed:
                self.adapted[t.name] = changed
            served.append(t2)
        self.tools = served
        self.names = {t.name for t in tools}
        self.token = secrets.token_hex(32)
        self.url: str | None = None

    async def __aenter__(self) -> "ToolProxy":
        import uvicorn
        from mcp import types
        from mcp.server.lowlevel import Server

        import fixtures

        self._stack = contextlib.AsyncExitStack()
        try:
            http = httpx.AsyncClient(headers={"Authorization": f"Bearer {self.ep.token}", **self.ep.headers},
                                     timeout=httpx.Timeout(600.0, connect=20.0))
            await self._stack.enter_async_context(http)
            read, write, _sid = await self._stack.enter_async_context(
                streamable_http_client(self.ep.url, http_client=http))
            session = await self._stack.enter_async_context(ClientSession(read, write))
            try:  # a start-up request with no reply fails (as in _session_info)
                await asyncio.wait_for(session.initialize(), SETUP_REQUEST_TIMEOUT_S)
            except TimeoutError as e:
                raise answer_mod.SetupError(f"tools not connected: the proxy for {self.ep.name} got no reply to "
                                            f"initialize within {SETUP_REQUEST_TIMEOUT_S:g} s") from e
        except BaseException:
            await self._stack.aclose()
            raise
        server = Server(f"okg-eval-proxy-{self.ep.name}")
        tools = self.tools

        def _err(text: str) -> types.CallToolResult:
            return types.CallToolResult(content=[types.TextContent(type="text", text=text)], isError=True)

        @server.list_tools()
        async def _list() -> list:
            return tools

        @server.call_tool(validate_input=False)
        async def _call(name: str, arguments: dict):
            if name not in self.names:
                return _err(f"unknown tool: {name}")
            t0 = time.perf_counter()
            try:
                res = await asyncio.wait_for(session.call_tool(name, arguments), self.tool_timeout)
                self.calls.append((name, round((time.perf_counter() - t0) * 1000), bool(res.isError)))
                return res
            except TimeoutError:
                self.calls.append((name, round((time.perf_counter() - t0) * 1000), True))
                return _err(f"tool call timed out after {self.tool_timeout:g} s")
            except Exception as e:  # noqa: BLE001 - a transport failure is the call's error result
                self.calls.append((name, round((time.perf_counter() - t0) * 1000), True))
                return _err(f"tool call failed: {type(e).__name__}: {e}")

        class _Quiet(uvicorn.Server):
            @contextlib.contextmanager
            def capture_signals(self):  # run.py owns the signals
                yield

        if self.uds is not None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.bind(str(self.uds))
            os.chmod(self.uds, 0o600)
            port = None
        else:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self._server = _Quiet(uvicorn.Config(fixtures.build_app(server, self.token), log_level="warning",
                                             log_config=None, lifespan="on"))
        self._task = asyncio.create_task(self._server.serve(sockets=[sock]))
        for _ in range(200):
            if self._server.started or self._task.done():
                break
            await asyncio.sleep(0.02)
        if not self._server.started:
            await self.__aexit__(None, None, None)
            raise ProtocolError(f"the tool proxy for {self.ep.name} did not start")
        self.url = f"http://127.0.0.1:{port}/mcp" if port is not None else None
        return self

    async def __aexit__(self, *exc) -> None:
        if getattr(self, "_server", None) is not None:
            self._server.should_exit = True
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(self._task), 10)
            if not self._task.done():
                self._task.cancel()
        with contextlib.suppress(Exception):
            await self._stack.aclose()


async def start_proxies(stack: contextlib.AsyncExitStack, endpoints, routes: dict, st: dict, tool_timeout: float,
                        adapt=None, uds_dir: Path | None = None) -> dict[str, ToolProxy]:
    """One ToolProxy per endpoint, serving that endpoint's routed tools (closed with `stack`). Sets
    st["model_input"]["tools"] to the definitions as served, under the names the agent gives them, and records
    schema changes in st["info"]["schema_adapted"]. With `uds_dir` each proxy serves on <uds_dir>/<n>.sock (a
    sandboxed try). In a shell-only try (st["mcp_routes"] set and the shell alone offered) the proxies serve every
    MCP route for okgq and the model is given no MCP tool."""
    proxies: dict[str, ToolProxy] = {}
    specs: list[dict] = []
    if uds_dir is not None and len(str(uds_dir)) > sandbox_mod.MAX_SOCKET_DIR_CHARS:
        raise sandbox_mod.SandboxError(f"the try's socket folder {uds_dir} is too long for a unix socket path: use a "
                                       "shorter temp folder (TMPDIR)")
    offered = not (routes and all(e == SHELL for (e, _t) in routes.values()))  # shell only: no MCP tool offered
    routes = mcp_routes(st, routes)
    for i, ep in enumerate(endpoints):
        allowed = [st["server_tools"][ep.name][t] for (e, t) in routes.values() if e == ep.name]
        uds = uds_dir / f"mcp{i}.sock" if uds_dir is not None else None
        p = await stack.enter_async_context(ToolProxy(ep, allowed, tool_timeout, adapt, uds=uds))
        proxies[ep.name] = p
        specs += [tool_spec(t, exposed_name(ep.name, t.name)) for t in p.tools]
        for t, keys in p.adapted.items():
            st["info"].setdefault("schema_adapted", {})[exposed_name(ep.name, t)] = keys
    st["model_input"] = {"system": st["model_input"]["system"], "tools": (specs or None) if offered else None}
    return proxies


# ---- archi ----------------------------------------------------------------------------------------------------

def archi_dataset(q: dict) -> dict:
    """A one-item `qa-dataset-v2` dataset (checked against archi main e6609f8).

    The case's atoms go in, so `prepare` extracts none and calls no model. Archi requires a non-empty
    reference answer (it is used only by `archi eval qa score`, which this backend never runs): the case's own
    reference answer, or a placeholder when the case has none. The agent never sees it.
    """
    return {"schema_version": "qa-dataset-v2", "items": [{
        "id": q["id"], "question": q["question"], "answer": (q.get("reference_answer") or "").strip() or "(unused)",
        "time_sensitive": False,
        "expected_atoms": [{"id": a["id"], "text": a["text"], "required": bool(a["required"])}
                           for a in q["atoms"]]}]}


def archi_evaluator_profile(model: str) -> str:
    """`prepare` builds its evaluator clients even when no atom extraction is needed, so it needs a profile whose
    provider has a key; with the atoms given, no evaluator call is made (checked with a dummy key)."""
    return ("version: 1\nqa:\n"
            f"  atoms_extractor: {{provider: openrouter, model: {model}, timeout: 180}}\n"
            f"  evaluator: {{provider: openrouter, model: {model}, timeout: 180}}\n")


def archi_recursion_limit(max_calls: int) -> int:
    """2 steps per tool round, so call N+1 can run (and be seen as past the cap) before Archi's limit: 2N+3."""
    return 2 * max_calls + 3


def archi_config(ctx: BackendContext, servers: dict[str, tuple[str, str]], max_calls: int) -> dict:
    """The agent config (JSON is valid YAML). `servers`: name -> (proxy url, proxy token).

    Archi (main e6609f8, tools/mcp.py) passes every key but its own few to langchain-mcp-adapters and has no
    per-server tool filter, so each server here is our ToolProxy, which lists only the allowed tools.
    """
    return {"services": {"chat_app": {"agent_class": "BaseReActAgent", "default_provider": "openrouter",
                                      "default_model": ctx.agent_model,
                                      "recursion_limit": archi_recursion_limit(max_calls)}},
            "mcp_servers": {name: {"transport": "streamable_http", "url": url, "env": {},
                                   "headers": {"Authorization": f"Bearer {token}"}}
                            for name, (url, token) in servers.items()}}


def archi_spec(system: str, has_tools: bool) -> str:
    return f"---\nname: okg-eval\ntools: [{'mcp' if has_tools else ''}]\n---\n\n{system}\n"


def _archi_name_map(routes: dict) -> dict[str, str]:
    """Every name Archi may log for one of our tools -> our exposed name; a name two tools share is dropped."""
    out: dict[str, str | None] = {}
    for exp, (srv, tool) in routes.items():
        for alias in (exp, tool, f"{srv}_{tool}", f"{srv}__{tool}", f"{srv}.{tool}"):
            out[alias] = None if alias in out and out[alias] != exp else exp
    return {k: v for k, v in out.items() if v is not None}


async def _run_step(ctx, argv, env, cwd, log, what: str) -> None:
    proc = AgentProcess(argv, env=env, cwd=cwd, log=log, grace_s=ctx.kill_grace_s, echo_stdout=True)
    try:
        await proc.start()
        async for _ in proc.events():  # archi prints progress, not events
            pass
    finally:
        await proc.stop(signal.SIGTERM)
    if proc.returncode != 0:
        raise AgentFailed("other", f"archi {what} exited with code {proc.returncode}")


def _check_archi_log(log: Path) -> str:
    """Archi's output for this try; a non-empty 'Failed MCP servers' list stops the run (RouteError)."""
    text = log.read_text(errors="replace") if log.exists() else ""
    for m in ARCHI_FAILED_MCP.finditer(text):
        listed = m.group(1).strip().strip(".")
        if listed and listed.lower() not in ("[]", "{}", "()", "none", "0", "-"):
            raise answer_mod.RouteError(f"archi could not connect MCP servers: {listed[:200]}")
    return text


async def run_archi(ctx: BackendContext, endpoints, q, *, system, routes, st, max_calls, tool_timeout,
                    fake: FakeModel | None = None) -> str:
    """One try. With `fake` (a tool-list check): Archi's openrouter provider points at FakeModel (`base_url`) with a
    dummy key, nothing is measured or charged; returns "" once the request reached FakeModel."""
    if fake is None and ctx.ledger is not None:
        ctx.ledger.check()
    tool_names = [t for (_e, t) in routes.values()]
    dup = sorted({t for t in tool_names if tool_names.count(t) > 1})
    if dup:
        raise answer_mod.RouteError(f"archi cannot tell apart tools of the same name on two servers: {dup}")
    key = "tool-list-check" if fake else _read_secret(ctx.openrouter_key_file)
    charge = archi_charge(ctx, q, key, st) if fake is None else None  # refused here, before anything starts
    async with contextlib.AsyncExitStack() as stack:
        proxies: dict[str, ToolProxy] = {}
        for ep in endpoints:
            allowed = [st["server_tools"][ep.name][t] for (e, t) in routes.values() if e == ep.name]
            proxies[ep.name] = await stack.enter_async_context(ToolProxy(ep, allowed, tool_timeout))
        # what Archi is really offered: the proxies' lists, under the names they serve
        st["info"]["tools_exposed"] = sorted(t.name for p in proxies.values() for t in p.tools)
        specs = [tool_spec(t, t.name) for p in proxies.values() for t in p.tools]
        st["model_input"] = {"system": system, "tools": specs or None}
        servers = {name: (p.url, p.token) for name, p in proxies.items()}
        with private_tmp(ctx, "archi") as tmp:
            home, cwd = tmp / "home", tmp / "cwd"
            for d in (home, cwd):
                d.mkdir(mode=0o700)
            dataset = write_private(tmp / "dataset.json", json.dumps(archi_dataset(q)))
            config = archi_config(ctx, servers, max_calls)
            if fake is not None:
                config["services"]["chat_app"]["providers"] = {"openrouter": {"base_url": fake.url + "/v1"}}
            cfg = write_private(tmp / "agent-config.yaml", json.dumps(config, indent=1))
            spec = write_private(tmp / "agent-spec.md", archi_spec(system, bool(routes)))
            profile = write_private(tmp / "evaluator.yaml", archi_evaluator_profile(ctx.agent_model))
            run_dir = tmp / "run"
            env = minimal_env(home, TMPDIR=str(tmp), OPENROUTER_API_KEY=key)
            log = _log_path(ctx, q)
            prepare_argv = [ctx.bin, "eval", "qa", "prepare", str(dataset), "--evaluator-profile", str(profile),
                            "--output-dir", str(run_dir)]
            run_argv = [ctx.bin, "eval", "qa", "run", str(run_dir), "--agent-config", str(cfg), "--agent-spec",
                        str(spec), "--attempts", "1"]
            if fake is not None:
                await _run_step(ctx, prepare_argv, env, cwd, log, "prepare")
                proc = AgentProcess(run_argv, env=env, cwd=cwd, log=log, grace_s=ctx.kill_grace_s, echo_stdout=True)
                try:
                    await proc.start()
                    await _until_request(fake, _drain(proc))
                finally:
                    await proc.stop(signal.SIGTERM)
                _check_archi_log(log)
                if fake.request is None:  # Archi records why its attempt never reached the model
                    raise AgentFailed("other", f"archi: {_archi_attempt_error(run_dir)}")
                return ""
            async with charge:
                await _run_step(ctx, prepare_argv, env, cwd, log, "prepare")
                await _run_step(ctx, run_argv, env, cwd, log, "run")
                log_text = _check_archi_log(log)
                return _archi_answer(run_dir, q, routes, st, max_calls, log_text)


def _archi_attempt_error(run_dir: Path) -> str:
    """The error Archi recorded for its attempt (answers.jsonl), or a note that it recorded none."""
    try:
        rows = [json.loads(x) for x in (run_dir / "answers.jsonl").read_text().splitlines() if x.strip()]
    except (OSError, ValueError):
        return "no attempt record"
    err = next((r.get("error") for r in rows if isinstance(r, dict) and r.get("error")), None)
    if isinstance(err, dict):
        return f"{err.get('type')}: {str(err.get('message'))[:200]}"
    return f"attempt {rows[0].get('status') if rows and isinstance(rows[0], dict) else None} with no error"


async def _drain(proc: AgentProcess) -> None:
    async for _ in proc.events():
        pass


def _archi_answer(run_dir: Path, q, routes, st, max_calls, log_text: str = "") -> str:
    try:
        atts = archi_import.load_archi_run(run_dir, eval="agent", arm="agent")
    except SystemExit as e:
        raise ProtocolError(f"archi: {e}") from None
    if len(atts) != 1 or atts[0].item_id != q["id"]:
        raise ProtocolError(f"archi: expected one answer for {q['id']}, got {len(atts)}")
    att = atts[0]
    names = _archi_name_map(routes)
    calls = list(att.tool_calls)
    for c in calls:
        if c.name not in names and c.status == "success":
            raise answer_mod.RouteError(f"archi ran tool {c.name}, which this setup does not offer")
    for c in calls[:max_calls]:
        if c.status == "incomplete":
            continue
        args: Any = c.query
        with contextlib.suppress(TypeError, ValueError):
            args = json.loads(c.query) if c.query is not None else None
        text = (c.error if c.status == "error" else c.response) or ""
        st["calls"].append(call_row(routes, names.get(c.name, c.name), args, text, c.status == "error",
                                    c.duration_ms))
    st["info"]["calls_beyond_limit"] = max(0, len(calls) - max_calls)
    if att.status == "failed":
        typ = att.failure or "other"
        low = typ.lower()
        if "recursion" in low:
            raise answer_mod.StepLimit(f"archi reached its recursion limit ({typ})")
        if "context" in low:
            raise AgentFailed("context_overflow", f"archi {typ}")
        raise AgentFailed("api_error" if re.search(r"api|ratelimit|badrequest|openrouter|http", low) else "other",
                          f"archi {typ}")
    if len(calls) > max_calls:  # Archi forces a wrap-up answer at its limit; the standard keeps none
        raise answer_mod.StepLimit(f"archi made {len(calls)} tool calls; the limit is {max_calls} (wrap-up answer "
                                   "not kept)")
    if ARCHI_RECURSION.search(att.answer or "") or ARCHI_RECURSION.search(log_text):
        raise answer_mod.StepLimit("archi reached its recursion limit and wrote a wrap-up answer (not kept)")
    return att.answer or ""


# ---- built-in backends ----------------------------------------------------------------------------------------


register(Backend(HARNESS, None, description="the harness's own loop (answer.answer_multi) over OpenRouter",
                 shell_tools=("bash",), forced_final=True))
register(Backend("pi", run_pi, bin_env="PI_BIN", cost_source="openrouter generation total_cost",
                 prompt_added="Pi's own tool text (measured per try)",
                 description="pi --mode json over OpenRouter", shell_tools=("bash",)))
register(Backend("archi", run_archi, bin_env="ARCHI_BIN", cost_source="none: real tries refused (archi_charge)",
                 prompt_added="Archi's ReAct agent text",
                 request_names=lambda routes: {t for (_e, t) in routes.values()},
                 description="archi eval qa (BaseReActAgent) over OpenRouter, through a tool proxy"))
