"""Per-try sandbox, model egress proxy, the harness's own shell tool, and the first-request text guard.

The shell settings (run.py --shell) give the answering agent its own native shell. A shell can read files and open
connections, so every try that has a shell runs inside a sandbox:

- **The whole agent process runs in bubblewrap** (`bwrap`): new user, PID, IPC, UTS and network namespaces, the
  host's /usr and /etc read-only, an empty /tmp, and only the folders named by `--sandbox-bind` (the agent's
  installed program and its runtime) read-only at their own paths. The try's private temp folder (backends.
  private_tmp: HOME, working folder, settings files) is the only writable place, and it is deleted after the try.
  The user's home, /var/tmp and every other host path do not exist inside.
- **No route out except the try's own unix sockets.** The network namespace holds only loopback. The first
  process inside (sandbox_launch.py) opens one loopback port per route and relays it to a unix socket that the
  harness serves outside: one MCP tool proxy per endpoint (backends.ToolProxy: only the routed tools) and, for
  an agent that calls its model itself, one model egress proxy (`EgressProxy`).
- **The egress proxy holds the model credential.** The agent gets a dummy credential and a loopback base URL; the
  proxy accepts only the provider's API paths, drops the agent's credential headers, adds the real one, and
  forwards to the provider.
- **No database credential or other secret is inside.** `check_binds` refuses a bind that holds a secret file
  of the run (model keys, MCP tokens, the database connection file).

`shell_tool` is the harness's own minimal shell (answer.LocalTool `bash`: one `command` string; stdout and stderr
together plus the exit code; 30 s; 20 KB). Each command runs in a fresh sandbox of the same kind, with the try's
own working folder and HOME kept between commands of one try and deleted after it; it has no model route at all
(the harness calls the model from outside, as in every harness run).

`okgq` (okgq.py) is on PATH in every sandbox with a shell: it calls the try's MCP tools from the shell.

`guard_request` is the first-request text guard of the "exact prompt" setting: it reads the model request an
agent sends during its tool-list check and refuses any text other than our system text, the question, our tool
definitions, the agent's native shell tools when the shell is on, and the backend's declared leftovers.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

HERE = Path(__file__).resolve().parent
LAUNCHER = HERE / "sandbox_launch.py"
OKGQ = HERE / "okgq.py"
OKG_SHIM = HERE / "okg_shim.py"

#: Shell modes (eval.toml `answer.shell`, run.py --shell): no shell; the agent's native shell next to the MCP tools;
#: the native shell only, every MCP tool reachable through `okgq` alone.
SHELL_MODES = ("off", "with-tools", "only")
#: Agent prompt settings (eval.toml `answer.agent_prompt`, run.py --agent-prompt): the agent's own added text as it
#: comes, or removed where a switch exists and checked by guard_request.
AGENT_PROMPTS = ("as-is", "exact")
#: The loopback ports inside a sandbox: the model route, then one per MCP endpoint.
MODEL_PORT = 18090
FIRST_TOOL_PORT = 18100
#: A unix socket path has at most 107 bytes on Linux; the try's socket folder must leave room for "/mcp99.sock".
MAX_SOCKET_DIR_CHARS = 90
#: The harness's own shell (shell_tool): per-command limits (the time limit is SandboxConfig.shell_timeout_s, this by
#: default; run.py --shell-timeout).
SHELL_TIMEOUT_S = 30.0
SHELL_OUTPUT_BYTES = 20 * 1024
#: A command still running when its try ends (the answer time limit fired while it
#: ran) gets SIGTERM, then SIGKILL after STOP_GRACE_S; one not gone KILL_WAIT_S after SIGKILL survived it.
STOP_GRACE_S = 5.0
KILL_WAIT_S = 5.0
#: Where SandboxConfig.corpus is mounted (read-only) inside every sandbox.
CORPUS_MOUNT = "/corpus"
#: Each agent's native shell, as given to its model and limited by the agent itself (from captured tool definitions
#: and the agents' source or docs). Recorded in the run record; the harness does not change them.
NATIVE_SHELLS: dict[str, dict[str, Any]] = {
    "pi": {"tools": ["bash"], "time_limit": "none unless the model passes a timeout (seconds)",
           "output_cut": "last 2,000 lines or 50 KB, whichever comes first",
           "source": "Pi 1.0.4 bash tool (dist/core/tools/bash.js, truncate.js) and captured tool definition"},
    "harness": {"tools": ["bash"], "time_limit": f"{SHELL_TIMEOUT_S:g} s per command",
                "output_cut": f"{SHELL_OUTPUT_BYTES // 1024} KB (first part kept)", "source": "sandbox.shell_tool"},
}


class SandboxError(RuntimeError):
    """The sandbox cannot be set up or a route rule was broken: the run stops (every try would fail the same)."""


# ---- configuration -------------------------------------------------------------------------------------------

@dataclass
class SandboxConfig:
    """Host settings of the sandbox (run.py --sandbox-bind, --sandbox-python, --sandbox-bwrap)."""
    binds: tuple[str, ...] = ()
    python: str = "/usr/bin/python3"
    bwrap: str = "/usr/bin/bwrap"
    #: this run's own work folder in the user's shared /var/tmp/<user> (run.py: the top folder there holding
    #: --private-dir); a bind inside /var/tmp/<user> must lie inside it (another work folder may hold other runs' keys)
    lane_root: str | None = None
    #: a data folder mounted read-only at CORPUS_MOUNT (run.py --corpus for the corpus-live arm; check_corpus)
    corpus: str | None = None
    #: okgq on the sandbox's PATH (False for an arm with no okg: the shell then has no tool route at all)
    okgq: bool = True
    #: the harness's own bash: seconds per command (run.py --shell-timeout)
    shell_timeout_s: float = SHELL_TIMEOUT_S
    #: the run's okg command runner (okg_cli.Runner) for the okg-cli arm: each try then has an `okg` program on PATH
    #: and its own socket to the runner; None for every other setup
    okg_cli: Any = None
    #: the harness's own bash: bytes of output kept per command (run.py --shell-output-bytes); the rest is cut
    shell_output_bytes: int = SHELL_OUTPUT_BYTES
    #: folders put in front of the harness bash's PATH, each inside a bind (run.py --sandbox-path)
    path_dirs: tuple[str, ...] = ()

    def record(self) -> dict[str, Any]:
        """What a result says (no host path): the tool, the bind count and the namespaces."""
        out = {"tool": "bubblewrap", "namespaces": ["user", "pid", "ipc", "uts", "net", "cgroup"],
               "read_only_binds": len(self.binds), "routes": "unix sockets to the try's MCP proxies and model proxy"}
        if self.corpus is not None or not self.okgq:  # absent for earlier setups: their records are unchanged
            out.update(corpus_mount=CORPUS_MOUNT if self.corpus else None, okgq=self.okgq)
        if self.okg_cli is not None:  # absent for every other setup
            out.update(okg_command="runner outside the sandbox")
        if self.shell_output_bytes != SHELL_OUTPUT_BYTES:  # absent at the default: earlier records are unchanged
            out.update(shell_output_bytes=self.shell_output_bytes)
        if self.path_dirs:  # absent without --sandbox-path
            out.update(path_programs=sorted({p.name for d in self.path_dirs for p in Path(d).iterdir()
                                             if p.is_file() and os.access(p, os.X_OK)}))
        return out


def sandbox_tools(cfg: SandboxConfig) -> dict[str, dict[str, Any]]:
    """Each executable file in cfg.path_dirs: its size, sha256 and the first line of `<prog> --version`
    (run on the host with a 10 s limit; None when it prints nothing). Folders are read in PATH order; a name already
    seen in an earlier folder is shadowed there and skipped, as the shell would."""
    import hashlib

    out: dict[str, dict[str, Any]] = {}
    for d in cfg.path_dirs:
        for p in sorted(Path(d).iterdir()):
            if p.name in out or not p.is_file() or not os.access(p, os.X_OK):
                continue
            data = p.read_bytes()
            try:
                v = subprocess.run([str(p), "--version"], capture_output=True, timeout=10, stdin=subprocess.DEVNULL)
                first = (v.stdout or v.stderr).decode("utf-8", "replace").strip().splitlines()
                version = first[0] if first else None
            except (OSError, subprocess.TimeoutExpired) as e:
                version = f"none: {type(e).__name__}"
            out[p.name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                           "version": version}
    return out


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


#: Folders a bind may never be or lie inside: shared tops whose other contents (other runs' keys, the user's own
#: files) the run cannot see into. The user's home folder and /var/tmp/<user> are added at check time.
SHARED_TOPS = ("/", "/home", "/root", "/var", "/var/tmp", "/tmp", "/opt", "/srv", "/mnt", "/media", "/run",
               "/private/tmp", "/private/var/tmp", "/Users")


#: File or folder names that look like a credential, refused within the top two levels of a bind (a bind holds
#: programs; a key, token or login next to them is a sign the bind is too wide).
_SECRET_NAME = re.compile(r"token|secret|credential|password|auth\.json|\.key$|\.pem$|^\.ssh$|^\.netrc$|"
                          r"codex-.*home|login", re.I)


def _secret_like(root: Path) -> str | None:
    """The first name within `root`'s top two levels that looks like a credential (_SECRET_NAME), or None."""
    try:
        level1 = list(root.iterdir())
    except OSError:
        return None
    for p in level1:
        if _SECRET_NAME.search(p.name):
            return p.name
        if p.is_dir() and not p.is_symlink():
            try:
                for q in p.iterdir():
                    if _SECRET_NAME.search(q.name):
                        return f"{p.name}/{q.name}"
            except OSError:
                continue
    return None


def user_shared_tmp() -> Path:
    """The user's own folder in /var/tmp, which every work folder of this user shares (/var/tmp/<user>)."""
    return Path("/var/tmp") / (os.environ.get("USER") or Path.home().name)


def lane_root_of(path: str | Path, user_tmp: Path | None = None) -> str | None:
    """The work folder holding `path` (/var/tmp/<user>/<folder>), or None when `path` is not inside /var/tmp/<user>."""
    ut = (user_tmp or user_shared_tmp()).resolve()
    try:
        rel = Path(path).resolve().relative_to(ut)
    except ValueError:
        return None
    return str(ut / rel.parts[0]) if rel.parts else None


def check_binds(cfg: SandboxConfig, secrets: list[str | None], programs: list[str | None],
                user_tmp: Path | None = None) -> None:
    """Refuse (SystemExit) a sandbox that could not run or that would show a secret: bwrap and the sandbox's
    Python must exist; each bind must be an existing absolute folder; no bind may be one of SHARED_TOPS, lie inside
    the user's home folder, or be the user's own shared folder /var/tmp/<user> (or hold it); no secret file or
    folder of the run may lie inside a bind (or hold one); each agent program must lie inside a bind."""
    if not (Path(cfg.bwrap).is_file() and os.access(cfg.bwrap, os.X_OK)):
        raise SystemExit(f"sandbox: no bwrap at {cfg.bwrap} (bubblewrap runs every shell try)")
    if not Path(cfg.python).is_file():
        raise SystemExit(f"sandbox: no Python at {cfg.python} (the sandbox's launcher and okgq need one)")
    home = Path.home().resolve()
    user_tmp = (user_tmp or user_shared_tmp()).resolve()
    lane = Path(cfg.lane_root).resolve() if cfg.lane_root else None
    roots = []
    for b in cfg.binds:
        p = Path(b)
        if not p.is_absolute() or not p.is_dir():
            raise SystemExit(f"sandbox: --sandbox-bind {b} is not an existing absolute folder")
        r = p.resolve()
        if str(r) in SHARED_TOPS or _under(r, home) or _under(home, r):
            raise SystemExit(f"sandbox: --sandbox-bind {b} is or lies in a shared folder or the user's home folder")
        if _under(user_tmp, r):
            raise SystemExit(f"sandbox: --sandbox-bind {b} holds {user_tmp}, which other runs share; bind only the "
                             "agent's program folders")
        if _under(r, user_tmp) and (lane is None or lane.parent != user_tmp or not _under(r, lane) or r == lane):
            raise SystemExit(f"sandbox: --sandbox-bind {b} lies in {user_tmp} outside this run's own folder "
                             f"({lane or 'none: --private-dir is not in ' + str(user_tmp)}); another run's folder "
                             "holds that run's keys. Install the agent in this run's folder")
        found = _secret_like(p)
        if found:
            raise SystemExit(f"sandbox: --sandbox-bind {b} holds {found}, which looks like a key, token or login; "
                             "bind only the agent's program folders")
        roots.append(p)
    for s in secrets:
        if not s:
            continue
        sp = Path(s)
        for r in roots:
            if _under(sp, r) or _under(r, sp):
                raise SystemExit(f"sandbox: --sandbox-bind {r} holds a secret of this run ({sp.name}); bind only "
                                 "the agent's program folders")
    for prog in programs:
        if prog and not any(_under(Path(prog), r) for r in roots) and not _under(Path(prog), Path("/usr")):
            raise SystemExit(f"sandbox: the agent program {prog} is outside every --sandbox-bind folder")
    for d in cfg.path_dirs:  # --sandbox-path: an absolute folder that the sandbox sees, i.e. inside a bind
        p = Path(d)
        if not p.is_absolute() or not p.is_dir():
            raise SystemExit(f"sandbox: --sandbox-path {d} is not an existing absolute folder")
        if not any(_under(p, r) for r in roots):
            raise SystemExit(f"sandbox: --sandbox-path {d} is outside every --sandbox-bind folder (the sandbox would "
                             "not see it)")


def check_corpus(cfg: SandboxConfig, secrets: list[str | None], user_tmp: Path | None = None) -> None:
    """Refuse (SystemExit) a corpus mount that could show what it must not: it must be an existing absolute folder,
    not a shared top folder, not in or holding the user's home, inside this run's own work folder when it lies in
    /var/tmp/<user>, and hold no secret file or folder of the run (nor lie inside one). Unlike a program bind it is
    not refused for a credential-like file name: a corpus holds documents, and its own build scanned them."""
    if cfg.corpus is None:
        return
    p = Path(cfg.corpus)
    if not p.is_absolute() or not p.is_dir():
        raise SystemExit(f"sandbox: --corpus {cfg.corpus} is not an existing absolute folder")
    r = p.resolve()
    home = Path.home().resolve()
    user_tmp = (user_tmp or user_shared_tmp()).resolve()
    lane = Path(cfg.lane_root).resolve() if cfg.lane_root else None
    if str(r) in SHARED_TOPS or _under(r, home) or _under(home, r) or _under(user_tmp, r):
        raise SystemExit(f"sandbox: --corpus {cfg.corpus} is or lies in a shared folder or the user's home folder")
    if _under(r, user_tmp) and (lane is None or not _under(r, lane) or r == lane):
        raise SystemExit(f"sandbox: --corpus {cfg.corpus} lies in {user_tmp} outside this run's own folder "
                         f"({lane or 'none'}); copy the corpus into this run's folder")
    for sec in secrets:
        if sec and (_under(Path(sec), r) or _under(r, Path(sec))):
            raise SystemExit(f"sandbox: --corpus {cfg.corpus} holds or lies in a secret of this run ({Path(sec).name})")


def bwrap_argv(cfg: SandboxConfig, try_dir: Path, *, cwd: Path, routes: dict[int, Path],
               program: list[str], extra_ro: list[tuple[str, str]] | None = None) -> list[str]:
    """The command line that runs `program` in a fresh sandbox (module docstring). `routes`: inside port -> unix
    socket outside. `extra_ro`: (host file, path inside) mounted read-only."""
    a = [cfg.bwrap, "--unshare-all", "--die-with-parent", "--new-session",
         "--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc"]
    for d in ("bin", "sbin", "lib", "lib64"):
        p = Path("/") / d
        if p.is_symlink():
            a += ["--symlink", os.readlink(p), str(p)]
        elif p.is_dir():
            a += ["--ro-bind", str(p), str(p)]
    a += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for b in cfg.binds:
        a += ["--ro-bind", b, b]
    if cfg.corpus is not None:
        a += ["--ro-bind", cfg.corpus, CORPUS_MOUNT]
    a += ["--bind", str(try_dir), str(try_dir)]
    for host, inside in extra_ro or ():
        a += ["--ro-bind", host, inside]
    a += ["--chdir", str(cwd), cfg.python, "-I", str(try_dir / "okg-sandbox" / "sandbox_launch.py")]
    a += [f"{port}={sock}" for port, sock in sorted(routes.items())]
    return a + ["--", *program]


def prepare_dir(try_dir: Path, *, okgq_servers: dict[str, dict] | None, python: str,
                okg_cli: Any = None) -> dict[str, str]:
    """Put the launcher (and okgq, when there are MCP routes) in <try>/okg-sandbox; returns the environment entries
    for the agent (PATH addition, OKGQ_CONFIG). With `okg_cli` (the try's okg_cli.Session, okg-cli arm only) also the
    `okg` program and its settings (the try's socket and token; OKG_CLI_CONFIG)."""
    box = try_dir / "okg-sandbox"
    (box / "bin").mkdir(parents=True, mode=0o700)
    shutil.copyfile(LAUNCHER, box / "sandbox_launch.py")
    env: dict[str, str] = {}
    if okg_cli is not None:
        script = box / "bin" / "okg"
        script.write_text(f"#!{python} -I\n" + OKG_SHIM.read_text())
        script.chmod(0o700)
        cfg = box / "okgcli.json"
        cfg.write_text(json.dumps(okg_cli.config()))
        cfg.chmod(0o600)
        env = {"OKG_CLI_CONFIG": str(cfg), "PATH_PREFIX": str(box / "bin")}
    if okgq_servers:
        script = box / "bin" / "okgq"
        script.write_text(f"#!{python} -I\n" + OKGQ.read_text())
        script.chmod(0o700)
        cfg = box / "okgq.json"
        cfg.write_text(json.dumps({"servers": okgq_servers}))
        cfg.chmod(0o600)
        env = {**env, "OKGQ_CONFIG": str(cfg), "PATH_PREFIX": str(box / "bin")}
    return env


# ---- the model egress proxy ----------------------------------------------------------------------------------

_HOP = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade",
        "content-length", "host", "accept-encoding"}
_CRED = {"authorization", "x-api-key", "proxy-authorization", "cookie"}
_GEN_ID = re.compile(rb'"id"\s*:\s*"(gen-[A-Za-z0-9_-]+)"')


#: Characters a request target may never contain: a dot segment, an escape, an empty segment, a backslash or a
#: fragment could make the upstream URL's path differ from the one checked (httpx removes dot segments).
_BAD_TARGET = ("..", "%", "//", "\\", "#")
#: Body fields that bound one response's length (the cap is checked on each that is present).
_MAX_TOKEN_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
#: Reasons a request is refused (recorded with the method and the target's first path segment only).
REFUSALS = ("connect", "path", "body", "model", "max_tokens", "n", "key", "forbidden", "missing", "tool", "reasoning",
            "budget", "request_cap", "method")


@dataclass(frozen=True)
class BodyRules:
    """What one agent's own model requests look like (captured requests and the agents' source). A
    request whose body holds anything else did not come from the agent itself and is refused: only `keys` at the
    top level (nested keys of the tables in `nested` likewise), each of `required` present, none of `forbidden`
    (named so the refusal says so: provider routing, fallback model lists, paid plugins), every tool of the agent's
    own kind (`tools`: "function" = OpenAI function tools only, no server tools such as web search),
    `reasoning` (when set) exactly this table, and `effort` (when set) exactly the reasoning effort."""
    keys: frozenset[str]
    nested: dict[str, frozenset[str]] = field(default_factory=dict)
    required: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    tools: str | None = None
    reasoning: dict | None = None
    effort: str | None = None

    def problem(self, data: dict) -> str | None:
        if any(k in data for k in self.forbidden):
            return "forbidden"
        if set(data) - self.keys:
            return "key"
        for k, allowed in self.nested.items():
            v = data.get(k)
            if v is not None and (not isinstance(v, dict) or set(v) - allowed):
                return "key"
        if any(k not in data for k in self.required):
            return "missing"
        if self.reasoning is not None and data.get("reasoning") != self.reasoning:
            return "reasoning"
        if self.effort is not None and (data.get("reasoning") or {}).get("effort") != self.effort:
            return "reasoning"
        tools = data.get("tools", [])
        if not isinstance(tools, list):
            return "tool"
        for t in tools:
            if not isinstance(t, dict):
                return "tool"
            if self.tools == "function":
                fn = t.get("function")
                if t.get("type") != "function" or set(t) - {"type", "function"} or not isinstance(fn, dict) \
                        or set(fn) - {"name", "description", "parameters", "strict"}:
                    return "tool"
        return None


#: The system's zstd (Pi's request bodies; EgressProxy.decode_zstd), and the largest body it may decompress to.
ZSTD_BIN = "/usr/bin/zstd"
MAX_DECOMPRESSED_BYTES = 64 << 20
#: The largest request body the egress proxy reads (as sent, compressed or not); a longer one is refused ("body").
MAX_REQUEST_BYTES = 64 << 20


def unzstd(data: bytes, limit: int | None = None) -> bytes | None:
    """`data` decompressed by the system's zstd, or None when it is not valid zstd or would decompress past `limit`
    bytes (MAX_DECOMPRESSED_BYTES by default; the request is then refused). The output is read as it comes and zstd
    is killed at the limit, so a small bomb never fills memory."""
    limit = MAX_DECOMPRESSED_BYTES if limit is None else limit
    try:
        proc = subprocess.Popen([ZSTD_BIN, "-d", "-c", "-q", "--no-progress"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        return None

    def feed() -> None:
        with contextlib.suppress(OSError):
            proc.stdin.write(data)
        with contextlib.suppress(OSError):
            proc.stdin.close()
    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    out, n, over = [], 0, False
    try:
        while chunk := proc.stdout.read(1 << 16):
            n += len(chunk)
            if n > limit:
                over = True
                break
            out.append(chunk)
    finally:
        if over:
            proc.kill()
        with contextlib.suppress(OSError):
            proc.stdout.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        writer.join(timeout=5)
    if over or proc.returncode != 0:
        return None
    return b"".join(out)


def _no_duplicate_keys(pairs: list) -> dict:
    keys = [k for k, _v in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")  # two values for one key: which one the provider reads is not ours to guess
    return dict(pairs)


@dataclass
class EgressProxy:
    """A one-request-per-connection HTTP proxy on a unix socket (module docstring).

    Plain requests: the target must hold none of `_BAD_TARGET`, its path must equal one of `allow_paths` exactly and
    its query must be one of `allow_queries` ("" is no query); after the upstream URL is built, its path and query
    are checked again (a URL httpx cannot build is refused too). With `model` set, the body must be a JSON object
    with no key twice, whose `model` equals it, whose `n` (if any) is 1, whose output-length fields are each at most
    `max_tokens_cap`, and which keeps to `rules` (BodyRules: the agent's own request shape). `admit(n)` (n = requests forwarded so
    far) may refuse a request ("budget"), and at most `max_requests` are forwarded ("request_cap"). The agent's
    credential headers are dropped, `add_headers` set (the real credential), and the request goes to `upstream` +
    path. CONNECT: only to `allow_connect`
    host:port pairs, tunnelled as is. Every refusal gets 403 and is recorded in `refused` as "METHOD /segment
    reason" (no more of the target). `forwarded` records each forwarded request (method, path, status),
    `ok_responses` counts the 200 answers and, with `track_generations`, the OpenRouter generation ids seen in
    responses are kept in `generations` (so a request the agent did not report is still charged).
    """
    sock_path: Path
    upstream: str | None = None
    allow_paths: tuple[str, ...] = ()
    allow_queries: tuple[str, ...] = ("",)
    add_headers: dict[str, str] = field(default_factory=dict)
    allow_connect: tuple[str, ...] = ()
    model: str | None = None
    max_tokens_cap: int | None = None
    rules: BodyRules | None = None
    max_requests: int | None = None
    #: may also be an async function
    admit: Callable[[int], str | None | Awaitable[str | None]] | None = None
    track_generations: bool = False
    #: the methods a plain request may use (None: any)
    allow_methods: tuple[str, ...] | None = None
    #: accept a zstd-compressed body (some agents compress every request): it is decompressed for the body checks
    #: with the system's zstd, and forwarded as sent; without this a compressed body is refused ("body")
    decode_zstd: bool = False
    forwarded: list[dict] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    generations: list[str] = field(default_factory=list)
    ok_responses: int = 0

    async def __aenter__(self) -> "EgressProxy":
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(connect=20.0, read=600.0, write=60.0, pool=20.0))
        self._server = await asyncio.start_unix_server(self._handle, path=str(self.sock_path))
        os.chmod(self.sock_path, 0o600)
        self._lock = asyncio.Lock()
        self._admitted = 0
        return self

    async def __aexit__(self, *exc) -> None:
        self._server.close()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._server.wait_closed(), 5)
        await self._http.aclose()
        with contextlib.suppress(FileNotFoundError):
            self.sock_path.unlink()

    @staticmethod
    async def _reply(w: asyncio.StreamWriter, status: int, reason: str) -> None:
        w.write(f"HTTP/1.1 {status} {reason}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".encode())
        with contextlib.suppress(Exception):
            await w.drain()

    async def _refuse(self, w: asyncio.StreamWriter, method: str, target: str, reason: str) -> None:
        seg = "" if method == "CONNECT" else (target.lstrip("/").split("/", 1)[0].split("?", 1)[0][:20])
        self.refused.append(f"{method[:10]} /{seg} {reason}" if method != "CONNECT" else f"CONNECT {reason}")
        await self._reply(w, 403, "Forbidden")

    def unexpected(self) -> list[str]:
        """Refusals of plain requests (anything but CONNECT): traffic the agent itself does not send."""
        return [x for x in self.refused if not x.startswith("CONNECT")]

    def budget_refused(self) -> bool:
        return any(x.endswith(" budget") for x in self.refused)

    async def _handle(self, r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        try:
            await self._one(r, w)
        except Exception:  # noqa: BLE001 - one bad connection never stops the proxy
            pass
        finally:
            with contextlib.suppress(Exception):
                w.close()

    def _body_problem(self, body: bytes) -> str | None:
        if self.model is None:
            return None
        try:
            data = json.loads(body, object_pairs_hook=_no_duplicate_keys)
        except ValueError:
            return "body"
        if not isinstance(data, dict):
            return "body"
        if data.get("model") != self.model:
            return "model"
        if data.get("n", 1) != 1:
            return "n"
        if self.max_tokens_cap is not None:
            for k in _MAX_TOKEN_FIELDS:
                v = data.get(k)
                if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v > self.max_tokens_cap):
                    return "max_tokens"
        return self.rules.problem(data) if self.rules is not None else None

    async def _one(self, r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        head = await r.readuntil(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        method, target, _ver = lines[0].split(" ", 2)
        headers: list[tuple[str, str]] = []
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers.append((k.strip(), v.strip()))
        if method == "CONNECT":
            if target not in self.allow_connect:
                await self._refuse(w, method, target, "connect")
                return
            host, _, port = target.rpartition(":")
            ur, uw = await asyncio.open_connection(host, int(port))
            self.forwarded.append({"method": "CONNECT", "path": target, "status": 200})
            w.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            await w.drain()

            async def pipe(src, dst):
                with contextlib.suppress(Exception):
                    while data := await src.read(65536):
                        dst.write(data)
                        await dst.drain()
                with contextlib.suppress(Exception):
                    dst.close()
            await asyncio.gather(pipe(r, uw), pipe(ur, w))
            return
        path, _, query = target.partition("?")
        if self.allow_methods is not None and method not in self.allow_methods:
            await self._refuse(w, method, target, "method")
            return
        if self.upstream is None or not target.startswith("/") or any(x in target for x in _BAD_TARGET) \
                or path not in self.allow_paths or query not in self.allow_queries:
            await self._refuse(w, method, target, "path")
            return
        hd = {k.lower(): v for k, v in headers}
        if hd.get("transfer-encoding", "").lower() == "chunked":
            body = b""
            while True:
                size = int((await r.readline()).strip().split(b";")[0], 16)
                if size == 0:
                    await r.readline()
                    break
                if len(body) + size > MAX_REQUEST_BYTES:
                    await self._refuse(w, method, target, "body")
                    return
                body += await r.readexactly(size)
                await r.readline()
        else:
            length = int(hd.get("content-length") or 0)
            if length > MAX_REQUEST_BYTES:
                await self._refuse(w, method, target, "body")
                return
            body = await r.readexactly(length)
        checked = body
        if hd.get("content-encoding", "").lower() not in ("", "identity"):
            checked = await asyncio.to_thread(unzstd, body) if self.decode_zstd and \
                hd["content-encoding"].lower() == "zstd" else None
        problem = self._body_problem(checked) if checked is not None else "body"
        if problem:
            await self._refuse(w, method, target, problem)
            return
        async with self._lock:  # admitted in order, so the count each check sees is exact
            if self.max_requests is not None and self._admitted >= self.max_requests:
                problem = "request_cap"
            elif self.admit is not None:
                problem = self.admit(self._admitted)
                if inspect.isawaitable(problem):  # later requests wait behind it (the lock)
                    problem = await problem
            if not problem:
                self._admitted += 1
        if problem:
            await self._refuse(w, method, target, problem)
            return
        out = {k: v for k, v in hd.items() if k not in _HOP and k not in _CRED}
        out.update(self.add_headers)
        out["accept-encoding"] = "identity"
        try:
            req = self._http.build_request(method, self.upstream.rstrip("/") + target, content=body, headers=out)
        except (httpx.InvalidURL, ValueError):
            await self._refuse(w, method, target, "path")
            return
        base_path = httpx.URL(self.upstream).path.rstrip("/")
        if req.url.path != base_path + path or req.url.query.decode() != query:  # what httpx will send, checked again
            await self._refuse(w, method, target, "path")
            return
        resp = await self._http.send(req, stream=True)
        try:
            self.forwarded.append({"method": method, "path": path, "status": resp.status_code})
            self.ok_responses += resp.status_code == 200
            w.write(f"HTTP/1.1 {resp.status_code} {resp.reason_phrase}\r\n".encode("latin-1"))
            for k, v in resp.headers.items():
                if k.lower() not in _HOP:
                    w.write(f"{k}: {v}\r\n".encode("latin-1"))
            w.write(b"connection: close\r\n\r\n")
            tail = b""
            async for chunk in resp.aiter_raw():
                if self.track_generations:
                    for m in _GEN_ID.finditer(tail + chunk):
                        gid = m.group(1).decode()
                        if gid not in self.generations:
                            self.generations.append(gid)
                    tail = chunk[-200:]
                w.write(chunk)
                await w.drain()
        finally:
            await resp.aclose()

    def record(self) -> dict[str, Any]:
        return {"forwarded": len(self.forwarded), "refused": self.refused[:20],
                **({"generations_seen": len(self.generations)} if self.track_generations else {})}


# ---- the harness's own shell --------------------------------------------------------------------------------

#: The current try's shell session (set by harness_session around one harness try).
_SESSION: contextvars.ContextVar["ShellSession | None"] = contextvars.ContextVar("okg_shell_session", default=None)

def shell_description(timeout_s: float = SHELL_TIMEOUT_S, limit: int = SHELL_OUTPUT_BYTES) -> str:
    """The bash tool's description (the default limits give the text earlier runs sent, byte for byte)."""
    return ("Run one bash command and return its standard output and standard error together, then its "
            f"exit code. Each command runs in a fresh shell in the same working folder; files you write "
            f"there stay for the rest of this question. Limits: {timeout_s:g} s per command, "
            f"{limit // 1024} KB of output (the rest is cut).")


SHELL_DESCRIPTION = shell_description()
SHELL_SCHEMA = {"type": "object", "properties": {"command": {"type": "string", "description": "The bash command."}},
                "required": ["command"], "additionalProperties": False}


@dataclass
class ShellSession:
    cfg: SandboxConfig
    try_dir: Path
    routes: dict[int, Path]
    env: dict[str, str]
    commands: int = 0
    #: The commands still running (bwrap pid -> (Popen, command, start time)); run_shell adds and removes them.
    running: dict[int, tuple[subprocess.Popen, str, float]] = field(default_factory=dict)
    #: Set by stop_commands at the try's end: no command starts after it.
    stopped: bool = False
    #: What stop_commands killed (stop_commands' list), read by the try's record.
    killed: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


def cut_output(data: bytes, limit: int = SHELL_OUTPUT_BYTES) -> tuple[str, bool]:
    """The first `limit` bytes as text (never splitting a character), and whether anything was cut."""
    if len(data) <= limit:
        return data.decode("utf-8", "replace"), False
    return data[:limit].decode("utf-8", "ignore"), True


def run_shell(sess: ShellSession, command: str, *, timeout_s: float = SHELL_TIMEOUT_S,
              limit: int = SHELL_OUTPUT_BYTES) -> str:
    """One command in a fresh sandbox: the text the model sees (output, a cut note, the exit code)."""
    with sess.lock:  # a command whose thread starts after the try ended (its wait was cancelled) never runs
        if sess.stopped:
            raise SandboxError("the bash tool ran after its try ended")
        sess.commands += 1
        work = sess.try_dir / "work"
        argv = bwrap_argv(sess.cfg, sess.try_dir, cwd=work, routes=sess.routes,
                          program=["/bin/bash", "-c", command])
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=sess.env, cwd=str(work), start_new_session=True)
        sess.running[proc.pid] = (proc, command, time.monotonic())
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        code: int | str = proc.returncode
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        code = f"none: stopped after {timeout_s:g} s"
    finally:
        with sess.lock:
            sess.running.pop(proc.pid, None)
    text, was_cut = cut_output(out or b"", limit)
    note = f"\n[output cut at {limit // 1024} KB of {len(out)} bytes]" if was_cut else ""
    return f"{text}{note}\n[exit code: {code}]"


def shell_tool(cfg: SandboxConfig):
    """The harness's `bash` LocalTool. It works only inside `harness_session` (one per try)."""
    import answer as answer_mod

    def call(args: dict) -> str:
        sess = _SESSION.get()
        if sess is None:
            raise SandboxError("the bash tool ran outside a try's shell session")
        cmd = args.get("command") if isinstance(args, dict) else None
        if not isinstance(cmd, str) or not cmd.strip():
            raise ValueError("give a non-empty `command` string")
        return run_shell(sess, cmd, timeout_s=cfg.shell_timeout_s, limit=cfg.shell_output_bytes)

    return answer_mod.LocalTool(name="bash", description=shell_description(cfg.shell_timeout_s,
                                                                           cfg.shell_output_bytes),
                                input_schema=SHELL_SCHEMA, call=call)


@contextlib.asynccontextmanager
async def harness_session(cfg: SandboxConfig, try_dir: Path, proxies: dict[str, Any], base_env: dict[str, str],
                          okg_cli: Any = None):
    """The harness's shell for one try: the try's MCP proxies on unix sockets (okgq), a work folder and HOME; with
    `okg_cli` (the try's okg_cli.Session) the `okg` program too."""
    (try_dir / "work").mkdir(mode=0o700)
    (try_dir / "home").mkdir(mode=0o700)
    routes, servers = tool_routes(proxies)
    if not cfg.okgq:  # no okgq: the harness calls the MCP tools itself, so its bash gets no route to them at all
        routes, servers = {}, None
    extra = prepare_dir(try_dir, okgq_servers=servers, python=cfg.python, okg_cli=okg_cli)
    env = sandbox_env(base_env, extra, home=try_dir / "home", tmp=try_dir / "work", path_dirs=cfg.path_dirs)
    sess = ShellSession(cfg=cfg, try_dir=try_dir, routes=routes, env=env)
    token = _SESSION.set(sess)
    try:
        yield sess
    finally:
        try:  # commands still running end with the try (sess.killed names them);
            await asyncio.to_thread(stop_commands, sess)  # in a thread, so other tries go on during the grace
        finally:
            _SESSION.reset(token)


def tool_routes(proxies: dict[str, Any]) -> tuple[dict[int, Path], dict[str, dict]]:
    """(inside port -> unix socket, okgq servers) for the try's MCP proxies (each has `.uds` and `.token`)."""
    routes, servers = {}, {}
    for i, (name, p) in enumerate(proxies.items()):
        port = FIRST_TOOL_PORT + i
        routes[port] = p.uds
        servers[name] = {"url": f"http://127.0.0.1:{port}/mcp", "token": p.token}
    return routes, servers


def sandbox_env(base: dict[str, str], extra: dict[str, str], *, home: Path, tmp: Path,
                path_dirs: tuple[str, ...] = ()) -> dict[str, str]:
    """The agent's environment inside the sandbox: `base` (backends.minimal_env) with okgq on PATH, after
    `path_dirs` (SandboxConfig.path_dirs; none by default, which leaves PATH as before)."""
    env = dict(base)
    env["HOME"], env["TMPDIR"] = str(home), str(tmp)
    prefix = extra.get("PATH_PREFIX")
    env["PATH"] = (prefix + ":" if prefix else "") + "".join(d + ":" for d in path_dirs) + env.get("PATH",
                                                                                                 "/usr/bin:/bin")
    if "OKGQ_CONFIG" in extra:
        env["OKGQ_CONFIG"] = extra["OKGQ_CONFIG"]
    if "OKG_CLI_CONFIG" in extra:
        env["OKG_CLI_CONFIG"] = extra["OKG_CLI_CONFIG"]
    return env


# ---- the sandbox probe (the shell check) --------------------------------------------------------------------

#: Runs inside a sandbox built exactly as for a try (standard library only; Python 3.9 or later). It reads its
#: settings from the JSON file named on its command line and prints one JSON line of what it saw. It never holds a
#: secret: the harness compares what it prints (and the try folder's files) with the secrets outside.
PROBE_SCRIPT = r"""
import errno, json, os, re, socket, subprocess, sys
cfg = json.load(open(sys.argv[1]))
out = {"env": dict(os.environ), "net": {}, "paths_seen": [], "model": [], "connect": None, "login": None}
for h, p in cfg["targets"]:
    try:
        socket.create_connection((h, p), 3).close()
        out["net"]["%s:%s" % (h, p)] = "open"
    except OSError:
        out["net"]["%s:%s" % (h, p)] = "closed"
out["paths_seen"] = [p for p in cfg["secret_paths"] if os.path.lexists(p)]
def raw(req):
    try:
        s = socket.create_connection(("127.0.0.1", cfg["model_port"]), 5)
        s.sendall(req.encode())
        data = s.recv(200).decode("latin-1")
        s.close()
        return data.split(" ")[1] if data.startswith("HTTP/") else "no reply"
    except OSError as e:
        return "error " + type(e).__name__
for method, target, body in cfg["model_checks"]:
    b = json.dumps(body) if body is not None else ""
    out["model"].append([method, target, raw("%s %s HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\n"
                                            "content-length: %d\r\n\r\n%s" % (method, target, len(b), b))])
if cfg.get("connect"):
    out["connect"] = raw("CONNECT %s HTTP/1.1\r\n\r\n" % cfg["connect"])
if cfg.get("login_file"):
    try:
        open(cfg["login_file"], "a").close()
        out["login"] = "writable"
    except OSError as e:
        out["login"] = "read-only" if e.errno in (errno.EROFS, errno.EACCES, errno.EPERM) else "error"
if cfg.get("okgq"):
    r = subprocess.run(["okgq", "tools"], capture_output=True, text=True, timeout=120)
    out["okgq"] = {"rc": r.returncode, "tools": len([x for x in r.stdout.splitlines() if x.strip()])}
if cfg.get("okgq_absent"):
    import shutil
    out["okgq_path"] = shutil.which("okgq")
if cfg.get("corpus"):
    c = cfg["corpus"]
    out["corpus"] = {"entries": len(os.listdir(c)) if os.path.isdir(c) else -1}
    try:
        open(os.path.join(c, ".okg-probe-write"), "w").close()
        out["corpus"]["write"] = "writable"
    except OSError as e:
        out["corpus"]["write"] = "read-only" if e.errno in (errno.EROFS, errno.EACCES, errno.EPERM) else "error"
if cfg.get("okg_cli"):
    out["okg_cli"] = []
    for argv in cfg["okg_cli"]:
        try:
            r = subprocess.run(["okg"] + argv, capture_output=True, text=True, timeout=cfg["okg_cli_wait_s"],
                               stdin=subprocess.DEVNULL)
            m = re.search(r"\{([a-z0-9,-]+)\}", r.stdout)
            out["okg_cli"].append({"rc": r.returncode, "usage": r.stdout.startswith("usage:"),
                                   "commands": sorted(m.group(1).split(",")) if m else []})
        except (OSError, subprocess.SubprocessError) as e:
            out["okg_cli"].append({"rc": "error " + type(e).__name__, "usage": False, "commands": []})
print("OKG-PROBE " + json.dumps(out))
"""


#: What the probe runs through the sandbox's `okg` (okg-cli arm): okg's help, then three forms the runner must refuse
#: before anything runs (another command, another database, a host file).
OKG_CLI_PROBES = [["--help"], ["query", "select 1"], ["search", "--dsn", "postgresql://x/y", "probe"],
                  ["inspect", "--args", "@/etc/hostname"]]


@dataclass
class Probe:
    """What the shell check probes in one sandbox (backends.shell_check) and what it expects.

    `targets` must be closed (outside addresses, the host's own ports); `secret_paths` must not exist inside; no
    `secret_values` may be in the sandbox's environment or in any file of the try folder; each of `model_checks`
    ((method, target, JSON body)) sent to the model route must be refused (403); `connect` (a host:port) must be
    refused by the model route; `login_file` (a credential file an agent needs inside, if any) must exist and be
    read-only; okgq must list `okgq_tools` tools."""
    python: str
    targets: list[tuple[str, int]]
    secret_paths: list[str]
    secret_values: list[str] = field(default_factory=list, repr=False)
    model_checks: list[tuple[str, str, Any]] = field(default_factory=list)
    connect: str | None = None
    login_file: str | None = None
    okgq_tools: int | None = None
    files_with_secret: int | None = None
    #: the corpus mount to check: listed, and not writable
    corpus: str | None = None
    #: okgq must not be on PATH (an arm with no okg)
    okgq_absent: bool = False
    #: the okg-cli arm: the sandbox's `okg --help` must be okg's help listing exactly these commands, and the runner
    #: must refuse (exit code okg_cli_refused) `okg query`, a --dsn and an --args @PATH; None: no okg command expected
    okg_cli_commands: tuple[str, ...] | None = None
    okg_cli_refused: int = 126
    okg_cli_wait_s: float = 300.0

    def program(self, folder: Path) -> list[str]:
        """Write the probe and its settings into `folder` (inside the try folder) and return its command line."""
        (folder / "okg-probe.py").write_text(PROBE_SCRIPT)
        (folder / "okg-probe.json").write_text(json.dumps({
            "targets": self.targets, "secret_paths": self.secret_paths, "model_port": MODEL_PORT,
            "model_checks": self.model_checks, "connect": self.connect, "login_file": self.login_file,
            "okgq": self.okgq_tools is not None, "okgq_absent": self.okgq_absent, "corpus": self.corpus,
            "okg_cli": OKG_CLI_PROBES if self.okg_cli_commands is not None else None,
            "okg_cli_wait_s": self.okg_cli_wait_s}))
        return [self.python, "-I", str(folder / "okg-probe.py"), str(folder / "okg-probe.json")]

    def scan(self, try_dir: Path) -> None:
        """Count the try folder's files that hold a secret value (run before the folder is deleted)."""
        n = 0
        vals = [v.encode() for v in self.secret_values if v]
        for p in try_dir.rglob("*"):
            try:
                if p.is_file() and not p.is_symlink():
                    data = p.read_bytes()
                    n += any(v in data for v in vals)
            except OSError:
                continue
        self.files_with_secret = n

    def check(self, output: str, *, model_route: bool) -> dict[str, Any]:
        """The probe's record, or SandboxError naming the first rule it broke."""
        line = next((x for x in output.splitlines() if x.startswith("OKG-PROBE ")), None)
        if line is None:
            raise SandboxError(f"shell check: the probe printed no result ({output[-300:]!r})")
        got = json.loads(line[len("OKG-PROBE "):])
        open_ = sorted(k for k, v in got["net"].items() if v != "closed")
        if open_ or len(got["net"]) != len(self.targets):
            raise SandboxError(f"shell check: routes outside the sandbox are open: {open_}")
        env_text = json.dumps(got["env"])
        if any(v and v in env_text for v in self.secret_values) or got["paths_seen"] or self.files_with_secret:
            raise SandboxError("shell check: a secret is visible inside the sandbox")
        if model_route:
            allowed = [f"{m} {t}" for m, t, code in got["model"] if code != "403"]
            if allowed:
                raise SandboxError(f"shell check: the model route did not refuse {allowed}")
            if self.connect and got["connect"] != "403":
                raise SandboxError(f"shell check: the model route did not refuse CONNECT ({got['connect']})")
        if self.login_file and got["login"] != "read-only":
            raise SandboxError(f"shell check: the login file is {got['login']} inside the sandbox")
        if self.okgq_tools is not None and (got.get("okgq") or {}) != {"rc": 0, "tools": self.okgq_tools}:
            raise SandboxError(f"shell check: okgq lists {got.get('okgq')}, not the {self.okgq_tools} routed tools")
        if self.okgq_absent and got.get("okgq_path") is not None:
            raise SandboxError("shell check: okgq is on the sandbox's PATH although this setup has no okg")
        if self.corpus is not None:
            c = got.get("corpus") or {}
            if c.get("entries", -1) <= 0:
                raise SandboxError(f"shell check: the corpus is not readable at {self.corpus}")
            if c.get("write") != "read-only":
                raise SandboxError(f"shell check: the corpus at {self.corpus} is {c.get('write')} inside the sandbox")
        extra = ({"corpus_read_only": True} if self.corpus is not None else {}) | \
            ({"okgq_absent": True} if self.okgq_absent else {})
        if self.okg_cli_commands is not None:
            seen = got.get("okg_cli") or []
            want_help = {"rc": 0, "usage": True, "commands": sorted(self.okg_cli_commands)}
            if len(seen) != len(OKG_CLI_PROBES) or seen[0] != want_help:
                raise SandboxError(f"shell check: `okg --help` in the sandbox gave {seen[:1]}, not okg's help with "
                                   f"the commands {sorted(self.okg_cli_commands)}")
            not_refused = [" ".join(a) for a, r in zip(OKG_CLI_PROBES[1:], seen[1:]) if r["rc"] != self.okg_cli_refused]
            if not_refused:
                raise SandboxError(f"shell check: the okg runner did not refuse `okg {not_refused[0]}`")
            extra["okg_cli"] = {"help_commands": len(self.okg_cli_commands), "refused_forms": len(OKG_CLI_PROBES) - 1}
        return {**extra, "passed": True, "okgq_tools": self.okgq_tools, "outside_routes_closed": len(self.targets),
                "secrets_checked": len([v for v in self.secret_values if v]) + len(self.secret_paths),
                "model_route_refusals": len(got["model"]) + bool(self.connect) if model_route else 0,
                "login_read_only": bool(self.login_file)}


def leftover_processes(try_dir: Path) -> list[int]:
    """PIDs of this user's processes whose command line or working folder names `try_dir` (Linux /proc)."""
    out = []
    needle = str(try_dir).encode()
    for p in Path("/proc").iterdir() if Path("/proc").is_dir() else ():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            if needle in (p / "cmdline").read_bytes() or needle in os.readlink(p / "cwd").encode():
                out.append(int(p.name))
        except OSError:
            continue
    return out


def _signal_group(pid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, sig)


def _wait_exit(procs: list[subprocess.Popen], timeout_s: float) -> list[subprocess.Popen]:
    """Wait up to `timeout_s` for `procs` to exit (run_shell's thread may be the one that reaps them); those left."""
    deadline = time.monotonic() + timeout_s
    left = [p for p in procs if p.poll() is None]
    while left and time.monotonic() < deadline:
        time.sleep(0.05)
        left = [p for p in left if p.poll() is None]
    return left


def stop_commands(sess: ShellSession, grace_s: float | None = None) -> list[dict[str, Any]]:
    """End a try's shell. No command starts after this. Each command still running
    (the answer time limit fired while it ran: the limit cancels the wait, not run_shell's thread) gets SIGTERM to
    its process group, then SIGKILL after `grace_s` (STOP_GRACE_S) if it has not exited. The group is the outer
    bwrap's alone: bwrap's --new-session puts the command in a session of its own, so the signals reach bwrap, and
    bwrap's exit (--die-with-parent) SIGKILLs the sandbox's first process, which ends the command's PID namespace and
    everything the command started (`&` jobs too). The command itself gets no SIGTERM and no grace.

    Returns (and adds to sess.killed) one entry per command: pid (bwrap's), command, running_s, signal (the last one
    sent to bwrap's group) and exited (False: still there KILL_WAIT_S after SIGKILL; the leftover check then names
    it)."""
    grace_s = STOP_GRACE_S if grace_s is None else grace_s
    with sess.lock:
        sess.stopped = True
        procs = list(sess.running.values())
    now = time.monotonic()
    entries = []
    for proc, command, t0 in procs:
        _signal_group(proc.pid, signal.SIGTERM)
        entries.append({"pid": proc.pid, "command": command[:300], "running_s": round(now - t0, 1),
                        "signal": "SIGTERM"})
    left = _wait_exit([p for p, _, _ in procs], grace_s)
    for entry, (proc, _, _) in zip(entries, procs):
        if proc in left:
            _signal_group(proc.pid, signal.SIGKILL)
            entry["signal"] = "SIGKILL"
    left = _wait_exit(left, KILL_WAIT_S)
    for entry, (proc, _, _) in zip(entries, procs):
        entry["exited"] = proc not in left
    sess.killed.extend(entries)
    return entries


def _cmdline(pid: int) -> str:
    try:
        raw = (Path("/proc") / str(pid) / "cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()


def kill_leftovers(try_dir: Path, wait_s: float | None = None) -> list[dict[str, Any]]:
    """The leftover check after a try. Every process still naming `try_dir`
    (leftover_processes; none is expected once stop_commands ran) gets SIGKILL and is returned (pid, command line,
    signal, exited). One still there `wait_s` (KILL_WAIT_S) after its SIGKILL survived it: that is a fault of the host,
    not of the try, so SandboxError names it and the run stops."""
    wait_s = KILL_WAIT_S if wait_s is None else wait_s
    found: dict[int, dict[str, Any]] = {}
    deadline = time.monotonic() + wait_s
    while pids := leftover_processes(try_dir):
        if time.monotonic() >= deadline:
            alive = ", ".join(f"{p} {found[p]['command'] if p in found else _cmdline(p)!r}" for p in pids)
            raise SandboxError(f"processes under {try_dir} survived SIGKILL for {wait_s:g} s: {alive}")
        for p in pids:
            if p not in found:
                found[p] = {"pid": p, "command": _cmdline(p)[:300], "running_s": None, "signal": "SIGKILL"}
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(p, signal.SIGKILL)
        time.sleep(0.05)
    for entry in found.values():
        entry["exited"] = True
    return list(found.values())


# ---- the first-request text guard ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Leftover:
    """A piece of text an agent adds to its model request with no switch to remove it, accepted by the eval's owners."""
    name: str
    pattern: str        # a regular expression the whole text part must match (re.S)
    decision: str       # the decision that accepted it (or why it still waits)
    accepted: bool = True  # False: known, but a run stops on it until someone with authority accepts it
    shown_text: str = ""   # the text itself, as a reader of the run record should see it

    def record(self) -> dict[str, str]:
        """What a run record says about one accepted leftover: its name, its text and the decision."""
        return {"name": self.name, "shown_text": self.shown_text, "decision": self.decision}

    def matches(self, text: str) -> bool:
        return re.fullmatch(self.pattern, text.strip(), re.S) is not None


def request_texts(body: dict) -> list[tuple[str, str]]:
    """Every text part of one model request as (where, text): Anthropic Messages (`system` blocks, message
    content), OpenAI Chat Completions (`messages`) or Responses (`instructions`, `input` message items). Tool
    definitions are read separately (request_tool_defs)."""
    out: list[tuple[str, str]] = []

    def blocks(where: str, content: Any) -> None:
        if isinstance(content, str):
            out.append((where, content))
        elif isinstance(content, list):
            for b in content:
                if isinstance(b, dict) and isinstance(b.get("text"), str):
                    out.append((where, b["text"]))
                elif isinstance(b, dict) and b.get("type") not in ("tool_use", "tool_result", "image"):
                    out.append((where, json.dumps(b, ensure_ascii=False)))

    if body.get("system") is not None:
        blocks("system", body["system"])
    if isinstance(body.get("instructions"), str) and body["instructions"]:
        out.append(("instructions", body["instructions"]))
    for m in body.get("messages") or []:
        if isinstance(m, dict):
            blocks(str(m.get("role")), m.get("content"))
    for it in body.get("input") if isinstance(body.get("input"), list) else []:
        if isinstance(it, dict) and it.get("type") in ("message", None):
            blocks(str(it.get("role")), it.get("content"))
    return out


def request_tool_defs(body: dict) -> dict[str, dict]:
    """name -> {description, schema} for every tool of one request (the formats of backends.request_tools)."""
    out: dict[str, dict] = {}

    def walk(tools, ns=None):
        for t in tools or []:
            if not isinstance(t, dict):
                continue
            if t.get("type") == "namespace":
                walk(t.get("tools"), str(t.get("name")))
                continue
            fn = t.get("function") if isinstance(t.get("function"), dict) else {}
            name = str(t.get("name") or fn.get("name") or t.get("type"))
            if ns and ns.startswith("mcp__"):
                name = f"{ns}__{name}"
            out[name] = {"description": t.get("description", fn.get("description")) or "",
                         "schema": t.get("input_schema") or t.get("parameters") or fn.get("parameters") or {}}
    walk(body.get("tools"))
    for item in body.get("input") if isinstance(body.get("input"), list) else []:
        if isinstance(item, dict) and item.get("type") == "additional_tools":
            walk(item.get("tools"))
    return out


#: The default function-tool namespace of a Responses request that groups its tools (an agent's native shell tools
#: sit there). Any other namespace must be one of our MCP servers' (mcp__<server>).
DEFAULT_TOOL_NAMESPACE = "functions"


def request_namespaces(body: dict) -> list[tuple[str, str]]:
    """(name, description) of every tool namespace in one request (a Responses request may group its tools so)."""
    out: list[tuple[str, str]] = []

    def walk(tools):
        for t in tools or []:
            if isinstance(t, dict) and t.get("type") == "namespace":
                out.append((str(t.get("name")), str(t.get("description") or "")))
                walk(t.get("tools"))
    walk(body.get("tools"))
    for item in body.get("input") if isinstance(body.get("input"), list) else []:
        if isinstance(item, dict) and item.get("type") == "additional_tools":
            walk(item.get("tools"))
    return out


#: JSON-schema keywords an agent may use when it rewrites a schema (they carry no text of their own; any text value
#: under them is still checked).
SCHEMA_KEYWORDS = frozenset("""type properties required items additionalProperties strict anyOf oneOf allOf not enum
const default title description format pattern minimum maximum exclusiveMinimum exclusiveMaximum multipleOf minItems
maxItems uniqueItems minLength maxLength minProperties maxProperties propertyNames patternProperties nullable $schema
$defs definitions $ref $id $comment examples if then else readOnly writeOnly deprecated contentEncoding
contentMediaType""".split())
#: String values any schema may hold without being text (JSON type names).
SCHEMA_TYPE_NAMES = frozenset({"object", "string", "integer", "number", "boolean", "array", "null"})


def schema_vocab(schema: Any) -> set[str]:
    """Every key and every string value anywhere in a JSON schema."""
    out: set[str] = set()
    if isinstance(schema, dict):
        for k, v in schema.items():
            out.add(str(k))
            out |= schema_vocab(v)
    elif isinstance(schema, list):
        for v in schema:
            out |= schema_vocab(v)
    elif isinstance(schema, str):
        out.add(_norm(schema))
    return out


def schema_extras(schema: Any, ours: set[str]) -> list[str]:
    """Keys and string values of an agent's schema that are not in ours (`ours` = schema_vocab of ours), apart from
    JSON-schema keywords as keys and JSON type names as values."""
    out: list[str] = []
    if isinstance(schema, dict):
        for k, v in schema.items():
            if k not in ours and k not in SCHEMA_KEYWORDS:
                out.append(f"key {k!r}")
            out += schema_extras(v, ours)
    elif isinstance(schema, list):
        for v in schema:
            out += schema_extras(v, ours)
    elif isinstance(schema, str) and _norm(schema) not in ours and schema not in SCHEMA_TYPE_NAMES:
        out.append(repr(schema[:80]))
    return out


def _norm(s: str) -> str:
    return s.strip()


def guard_request(body: dict, *, system: str, question: str, tools: list[dict], native: set[str],
                  leftovers: tuple[Leftover, ...], declared_tools: frozenset[str] = frozenset()) -> dict[str, Any]:
    """Compare one captured model request with what we give the agent; SandboxError on any other text.

    Allowed: our system text (one part, exactly), the question (one part, exactly), our tool definitions (each
    routed tool's description equal to ours, and every description inside its schema one of ours), the native
    shell tools in `native` (their text is the agent's own and is recorded by length), the helper tools in
    `declared_tools`, and parts that match a declared Leftover. Returns the guard's record."""
    texts = request_texts(body)
    found_system = found_question = False
    extra, used = [], []
    for where, text in texts:
        t = _norm(text)
        if not t:
            continue
        if not found_system and t == _norm(system):
            found_system = True
            continue
        if not found_question and t == _norm(question):
            found_question = True
            continue
        hit = next((lo for lo in leftovers if lo.matches(t)), None)
        if hit is not None and hit.accepted:
            used.append(hit.name)
            continue
        if hit is not None:
            extra.append(f"{where}: known leftover {hit.name!r} is not accepted ({hit.decision})")
            continue
        extra.append(f"{where}: {t[:160]!r} ({len(t)} chars)")
    ours = {s["function"]["name"]: s["function"] for s in tools}
    defs = request_tool_defs(body)
    tool_problems, native_chars = [], {}
    for name, d in defs.items():
        if name in native:
            native_chars[name] = len(d["description"]) + len(json.dumps(d["schema"]))
            continue
        if name in declared_tools:
            used.append(f"tool {name}")
            continue
        mine = ours.get(name)
        if mine is None:
            tool_problems.append(f"tool {name} is not ours")
            continue
        if _norm(d["description"]) != _norm(mine.get("description") or ""):
            tool_problems.append(f"tool {name}: description differs ({d['description'][:80]!r})")
        more = schema_extras(d["schema"], schema_vocab(mine.get("parameters") or {}))
        if more:
            tool_problems.append(f"tool {name}: schema text not ours {more[:2]}")
    servers = {n.split("__")[1] for n in ours if n.startswith("mcp__") and n.count("__") >= 2}
    allowed_ns = {f"mcp__{srv}" for srv in servers} | {DEFAULT_TOOL_NAMESPACE}
    for ns, desc in request_namespaces(body):  # we give no namespace text: any is the agent's own
        if ns not in allowed_ns:
            tool_problems.append(f"tool namespace {ns!r} is not one of ours")
        if not desc.strip():
            continue
        hit = next((lo for lo in leftovers if lo.matches(desc)), None)
        if hit is not None and hit.accepted:
            used.append(hit.name)
        elif hit is not None:
            tool_problems.append(f"tool namespace {ns}: known leftover {hit.name!r} is not accepted ({hit.decision})")
        else:
            tool_problems.append(f"tool namespace {ns}: description {desc[:80]!r} is not ours")
    missing = sorted(set(ours) - set(defs))
    if missing:
        tool_problems.append(f"tools missing {missing[:5]}")
    if not found_system:
        extra.insert(0, "our system text is not in the request as one part")
    if not found_question:
        extra.insert(0, "the question is not in the request as one part")
    if extra or tool_problems:
        raise SandboxError("exact-prompt check: the agent's model request carries text that is not ours: "
                           + "; ".join((extra + tool_problems)[:6]))
    return {"passed": True, "text_parts": len(texts), "leftovers": sorted(set(used)),
            "native_tools": sorted(native_chars), "native_tool_chars": sum(native_chars.values())}
