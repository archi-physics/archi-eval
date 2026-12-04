"""The `okg-cli` arm: okg's read commands as real shell commands, run outside the sandbox by a runner.

The answering agent has a sandboxed shell (sandbox.py) whose PATH holds an `okg` program (okg_shim.py). That
program holds no okg code: it sends its argument list over the try's own unix socket to the try's `Session` here,
on the host. The session's `Runner` checks the list, runs the real okg command-line program of one okg build
against one deployment and one database, and sends back standard output, standard error and the exit code. The
agent sees okg's real argument grammar, output and start-up time; no credential is ever inside the sandbox.

Safeguards (each has a test in tests/test_okg_cli.py):

1. **No shell.** The arguments travel as a JSON list of strings and become an argument vector after a fixed
   interpreter and entry point (`RunnerConfig.python`, `.entry`). Nothing is joined or quoted.
2. **Six commands.** The first argument must be one of `ALLOWED` (leading `--json` aside); `okg`, `okg -h` and
   `okg --help` alone print okg's own help cut down to those six (`restrict_top_help`). Everything else is refused
   before anything runs. When the okg build serves it (asked once at setup), one more command runs with no
   argument of its own but `--json`: `okg guide` (`GUIDE`), which prints the instructions okg's server gives a
   client when it connects.
3. **The runner chooses the deployment, the database and the embedder.** It inserts `--deployment NAME` itself and
   refuses, among the options of a command (the arguments before a bare `--`), any option whose name is, or is a
   prefix of, one of `FORBIDDEN_OPTIONS` (okg's `search` parser accepts unambiguous prefixes), with or without
   `=value`. `--args` (and its prefixes) must be followed by an inline JSON object: okg would read `@PATH` as a
   file on the host and `-` as standard input. okg's six parsers have no other option that reads or writes a file.
4. **Limits.** `timeout_s` per command, then the command's process group is killed and the exit code is
   `EXIT_TIMEOUT`; `output_bytes` per output stream, with a note in the stream that was cut. At most `parallel`
   okg processes run at once for the whole run (half of them, at least one, for one try); others wait their turn.
5. **A fresh environment.** `child_env` builds the child's environment from the configuration alone: PATH,
   locale, HOME and TMPDIR in the run's private folder, PYTHONPATH for the okg source tree, and the read-only
   role's connection string. Nothing from the sandbox or from the harness's own environment is passed.
6. **A log.** One JSON line per command in `<private dir>/<run id>/okg-cli/commands.jsonl`, with its exit code, its
   standard error as the caller got it (cut at `LOGGED_STDERR_BYTES`, connection strings blanked) and one refusal
   code: `runner_<reason>` when the runner refused it, else okg's own code (from a JSON error okg printed, else from
   its text) when it ended with an error; and a summary per try in the try's record (`Session.finish`).
7. **One socket and one token per try.** The socket lies in the try's own folder, which only that try's sandbox
   mounts; a request without the try's token is refused. No TCP port is opened. When the try ends, every command
   still running is killed and the session checks that none is left.
"""
from __future__ import annotations

import asyncio
import base64
import errno
import hashlib
import hmac
import json
import os
import re
import secrets
import signal
import socket
import stat
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
SHIM = HERE / "okg_shim.py"

#: The okg commands the runner runs. `query` (read-only SQL) and every other okg command are refused.
ALLOWED = ("search", "inspect", "expand", "filter", "aggregate", "map")
#: okg's `guide`, run only when the okg build serves it (Runner.probe_guide) and with no argument of its own but
#: `--json` (before or after it); the runner adds --deployment.
GUIDE = "guide"
#: Every command the runner runs when the build serves guide (the runner record's `commands`).
OFFERED = ALLOWED + (GUIDE,)
#: Options the caller may not give, with the reason shown. Read from okg's parsers (src/okg/substrate/cli/
#: _read_side.py and _read_operators.py at okg dev ac8fe521d6d): the runner sets the first three itself; the fourth
#: is a command-line-only way to claim an access identity (the MCP tools' own `authority` argument stays).
FORBIDDEN_OPTIONS = {
    "--deployment": "the deployment is set for this session",
    "--dsn": "the database is set for this session",
    "--embedder": "the embedder is the deployment's own",
    "--nomos-access-context-json": "an access context is not taken on the command line here; the tools' own "
                                   "--authority argument is unchanged",
}
ARGS_OPTION = "--args"
#: Options with no value that are always fine.
PLAIN_OPTIONS = ("-h", "--help", "--json")
#: Exit codes of the runner itself (okg's own are 0, 1 and 2).
EXIT_TIMEOUT = 124
EXIT_RUNNER = 125
EXIT_REFUSED = 126
#: Request limits: the whole request line, the number of arguments, one argument (Linux allows 128 KiB each).
MAX_REQUEST_BYTES = 512 * 1024
MAX_ARGS = 256
MAX_ARG_BYTES = 120 * 1024
#: Seconds a connection may take to send its request.
REQUEST_WAIT_S = 10.0
#: Connections one try may hold at once; one more is answered "busy" at once.
MAX_CONNECTIONS = 8
#: Handler threads one try may have at all (the busy answers included); a connection past it is closed unanswered.
MAX_HANDLERS = 3 * MAX_CONNECTIONS
#: Requests one try may make; past it each is refused and counted, not logged one by one.
MAX_COMMANDS_PER_TRY = 2000
#: Seconds and bytes the runner reads on after its reply, so a caller still sending gets the reply.
REPLY_LINGER_S = 2.0
REPLY_LINGER_BYTES = 1 << 20
#: The longest argument list written to the log as is; a longer one is logged by its size and sha256.
MAX_LOGGED_ARGV_BYTES = 8192
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_OUTPUT_BYTES = 1 << 19
#: okg commands at once for the whole run. Each okg read command opens 2 database connections, so 8 commands hold at
#: most 16. With fewer slots, many commands are answered "busy" while waiting.
DEFAULT_PARALLEL = 8
#: Bytes of a command's standard error kept in its log line (the caller still gets up to `output_bytes`).
LOGGED_STDERR_BYTES = 16 * 1024
#: The prefix of a refusal code the runner itself gave (`runner_busy`, `runner_command`, ...): never one of okg's.
RUNNER_CODE_PREFIX = "runner_"
#: The variables that carry the connection string of the read-only role (okg reads the deployment's base address
#: from the first and the MCP read role's from the second; both get the same read-only string).
DSN_VARS = ("OKG_DSN", "OKG_MCP_RO_DSN")
#: Names a host-side `--okg-cli-env` entry may never set.
_ENV_FIXED = frozenset({"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "PYTHONPATH", "OKG_LOCAL_ENV", *DSN_VARS})
_ENV_REFUSED = re.compile(r"ALLOW_WRITES|RW_DSN|WRITE|KEY|TOKEN|SECRET|PASSW|CREDENTIAL|^LD_|^PYTHON|^OKG_AGENT$|"
                          r"^OKG_DEPLOYMENT$|^OKG_ENVIRONMENT_DESCRIPTOR$|^OKG_MCP_EMBEDDER$|^OKG_TEST_|DSN", re.I)
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: The Python the child runs when no entry file is configured: okg's console entry point.
ENTRY_CODE = ("import sys; from okg.substrate.cli.main import console_main; sys.argv[0] = 'okg'; "
              "sys.exit(console_main())")
#: The `command` logged for a command the runner runs for itself at setup (never one a caller sent).
INTERNAL = "runner:"
#: The runner's own question at setup: which role okg logs in to the database as.
ROLE_QUERY = "select session_user::text as login_role"
#: The fixed heading of the text appended to the system prompt.
HELP_HEADING = (
    "## okg shell commands\n\n"
    "In this session `okg` is a command in your shell, not a tool of its own: run it with your shell tool. Only "
    "these six commands are offered: " + ", ".join(ALLOWED) + ". The deployment and the database are already set: "
    "leave out --deployment, --dsn and --embedder (a command that gives one is refused). --args takes a JSON object "
    "written in the command itself. What follows is the help this okg build prints, first for `okg --help` (cut "
    "down to the six commands), then for each command.")
#: The heading when the okg build serves `okg guide`; HELP_HEADING otherwise.
HELP_HEADING_GUIDE = HELP_HEADING.replace(
    "Only these six commands are offered: " + ", ".join(ALLOWED) + ". ",
    "Only these commands are offered: " + ", ".join(ALLOWED) + ", and `okg guide` (`okg guide --json` for JSON) "
    "with no other arguments, which prints the instructions okg's server gives a client when it connects. ", 1)
assert HELP_HEADING_GUIDE != HELP_HEADING
#: The refusal of another command (the text the caller is shown), with and without guide.
_NOT_OFFERED = "is not offered here; the commands are " + ", ".join(ALLOWED) + " (okg <command> --help)"
_GEN = re.compile(r"okg:[a-z0-9_-]+:branch:[a-z0-9_-]+:gen:[0-9TZ]+:[0-9a-f]+")
_REFUSED_TEXT = re.compile(r"^[a-z_]+ refused ([a-z0-9_]+)", re.M)
_REFUSED_JSON = re.compile(r'"status"\s*:\s*"refused".{0,400}?"code"\s*:\s*"([a-z0-9_]+)"', re.S)
_ERROR_TEXT = re.compile(r"^ERROR \[([a-z0-9_]+)\]", re.M)
_CODE = re.compile(r"[A-Za-z0-9_.-]{1,80}")
#: A connection string with a password, and a `password=` setting, in any text that is logged.
_URL_PASSWORD = re.compile(rb"(://[^/\s:@]+:)[^\s@/]+@")
_KV_PASSWORD = re.compile(rb"(password\s*=\s*)\S+", re.I)


class OkgCliError(RuntimeError):
    """The runner cannot be set up, or commands of a try outlived it: the run stops."""


# ---- the argument check ---------------------------------------------------------------------------------------

def _option_name(tok: str) -> str:
    return tok.split("=", 1)[0]


def check_argv(argv: Any, guide: bool = False) -> tuple[str | None, str | None, str | None]:
    """(command, refusal key, refusal text). The command is one of ALLOWED, or "--help" for okg's own top-level
    help, or GUIDE when `guide` (the build serves it); a refusal key says why nothing may run (the text is what
    the caller is shown)."""
    if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
        return None, "request", "the arguments must be a list of strings"
    if len(argv) > MAX_ARGS:
        return None, "size", f"more than {MAX_ARGS} arguments"
    for x in argv:
        try:
            raw = x.encode("utf-8")
        except UnicodeEncodeError:
            return None, "text", "an argument is not valid text"
        if b"\0" in raw:
            return None, "text", "an argument holds a NUL character"
        if len(raw) > MAX_ARG_BYTES:
            return None, "size", f"an argument is longer than {MAX_ARG_BYTES} bytes"
    if argv in ([], ["-h"], ["--help"]):
        return "--help", None, None
    i = 0
    while i < len(argv) and argv[i] == "--json":
        i += 1
    cmd = argv[i] if i < len(argv) else None
    rest = argv[i + 1:]
    if guide and cmd == GUIDE:
        if rest not in ([], ["--json"]):
            return None, "guide-arguments", ("okg guide takes no arguments here but --json: run `okg guide` or "
                                             "`okg guide --json`")
        return cmd, None, None
    if cmd not in ALLOWED:
        return None, "command", (f"{'no command' if cmd is None else repr(cmd[:60])} {_NOT_OFFERED}"
                                 + (", and okg guide (okg guide --json for JSON)" if guide else ""))
    for j, tok in enumerate(rest):
        if tok == "--":  # okg's parser takes everything after it as plain text, never as an option
            break
        if not tok.startswith("--") or tok in PLAIN_OPTIONS:
            continue
        name = _option_name(tok)
        if len(name) < 3:
            continue
        for option, why in FORBIDDEN_OPTIONS.items():
            if option.startswith(name):
                return None, option.lstrip("-"), f"{option} is not taken here: {why}"
        if ARGS_OPTION.startswith(name):
            value = tok.split("=", 1)[1] if "=" in tok else (rest[j + 1] if j + 1 < len(rest) else None)
            if value is None or not value.lstrip().startswith("{"):
                return None, "args-file", ("--args takes a JSON object written in the command itself, for example "
                                           "--args '{\"limit\": 10}'; a file (@PATH) and standard input (-) are "
                                           "not read here")
    return cmd, None, None


def child_argv(cfg: "RunnerConfig", argv: list[str], cmd: str) -> list[str]:
    """The argument vector of the child: the fixed interpreter and entry point, then the caller's arguments with
    `--deployment NAME` put right after the command."""
    head = [cfg.python, *cfg.python_flags, cfg.entry] if cfg.entry else \
        [cfg.python, *cfg.python_flags, "-c", ENTRY_CODE]
    if cmd == "--help" or cmd.startswith(INTERNAL):
        return head + list(argv)
    i = argv.index(cmd)
    return head + argv[:i + 1] + ["--deployment", cfg.deployment] + argv[i + 1:]


# ---- okg's top-level help, cut down to the six commands ---------------------------------------------------------

_BRACES = re.compile(r"\{[a-z0-9,-]+\}")
_ENTRY = re.compile(r"^ {4}([a-z][a-z0-9-]*)(?: {2,}.*)?$")
_NAMED = re.compile(r"`okg ([a-z][a-z0-9-]*)")


def restrict_top_help(text: str, guide: bool = False) -> str:
    """`okg --help` with every command but the six removed: the command lists in braces, the lines of the other
    commands, and description lines that point at another command. OkgCliError when the text does not look like
    okg's help (the six commands must each have a line). With `guide` (the build serves it) the last line names
    `okg guide` too; guide's own line is dropped either way."""
    six = "{" + ",".join(ALLOWED) + "}"
    out, seen, keep, in_list, described, options = [], set(), True, False, False, False
    for line in text.split("\n"):
        if options and line and not line.startswith(" "):
            break  # the text after the options (it names okg commands this session does not offer)
        if line.rstrip() in ("options:", "optional arguments:"):
            options = True
        if _BRACES.search(line) and all(c in _BRACES.search(line).group(0).strip("{}").split(",") for c in ALLOWED):
            line = _BRACES.sub(six, line)
            in_list = line.startswith("  {")
            out.append(line)
            continue
        m = _ENTRY.match(line) if in_list else None
        if m:
            keep = m.group(1) in ALLOWED
            if keep:
                seen.add(m.group(1))
        elif in_list and line.startswith("     "):
            pass  # a continuation line: kept or dropped with its command
        else:
            if in_list:
                in_list = False
            keep = True
            if not described and any(n not in ALLOWED for n in _NAMED.findall(line)):
                continue  # the description's pointer to a command that is not offered
            if line.rstrip().endswith("arguments:"):
                described = True
        if keep:
            out.append(line)
    if seen != set(ALLOWED):
        raise OkgCliError(f"okg --help does not list the six commands as expected (found {sorted(seen)})")
    also = f", and `okg {GUIDE}` (`okg {GUIDE} --json` for JSON) with no other arguments" if guide else ""
    return "\n".join(out).rstrip("\n") + f"\n\nThis session offers only: {', '.join(ALLOWED)}{also}.\n"


# ---- configuration ----------------------------------------------------------------------------------------------

def read_dsn(path: str) -> tuple[str, dict[str, str]]:
    """The read-only role's connection string from a file only its owner can read, and what a record may say of it
    (the role and the database name; never the host or the password)."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"--okg-cli-dsn-file: no file at {p}")
    if stat.S_IMODE(p.stat().st_mode) & 0o077:
        raise SystemExit(f"--okg-cli-dsn-file: {p} must be readable by its owner only (chmod 600)")
    dsn = p.read_text().strip()
    try:
        u = urlsplit(dsn)
        ok = u.scheme in ("postgresql", "postgres") and bool(u.username) and bool(u.hostname) and len(u.path) > 1
    except ValueError:
        ok = False
    if not ok or "\n" in dsn or " " in dsn:
        raise SystemExit("--okg-cli-dsn-file: the file must hold one connection string of the form "
                         "postgresql://role:password@host:port/database")
    return dsn, {"role": u.username, "database": u.path.lstrip("/")}


def parse_env(entries: list[str]) -> dict[str, str]:
    """Host-side `--okg-cli-env KEY=VALUE` entries (a deployment's own placeholders, e.g. a folder it names).
    A name the runner sets itself, or one that looks like a credential, a write switch or an interpreter hook, is
    refused, and so is a value that holds a URL with a password."""
    out: dict[str, str] = {}
    for e in entries:
        k, sep, v = e.partition("=")
        if not sep or not _ENV_NAME.fullmatch(k):
            raise SystemExit(f"--okg-cli-env {e.split('=')[0]!r}: give KEY=VALUE")
        if k in _ENV_FIXED or _ENV_REFUSED.search(k):
            raise SystemExit(f"--okg-cli-env {k}: the runner sets this itself, or the name looks like a credential, "
                             "a write switch or an interpreter setting; it is not passed to okg")
        if re.search(r"://[^/\s:@]+:[^/\s@]+@", v) or "\0" in v:
            raise SystemExit(f"--okg-cli-env {k}: the value looks like an address with a password")
        out[k] = v
    return out


@dataclass(frozen=True)
class RunnerConfig:
    """Host-side settings of the runner (run.py --okg-cli-*). Nothing here comes from the sandbox."""
    python: str                   # the interpreter of the okg build (its venv's python)
    src: str                      # the okg source tree's import root (the folder holding the `okg` package)
    deployment: str               # the deployment name (run.py --deployment)
    deployment_dir: str           # the deployment folder: the child's working folder
    dsn: str = field(repr=False)  # the read-only role's connection string
    entry: str | None = None      # a launcher file run instead of okg's console entry point (host file)
    pythonpath: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    timeout_s: float = DEFAULT_TIMEOUT_S
    output_bytes: int = DEFAULT_OUTPUT_BYTES
    parallel: int = DEFAULT_PARALLEL
    dsn_info: tuple[tuple[str, str], ...] = ()
    #: interpreter flags before the entry point (config_from_args: -P where the interpreter has it, so the working
    #: folder is not an import folder)
    python_flags: tuple[str, ...] = ()

    def check(self) -> None:
        for what, p, kind in (("--okg-cli-python", self.python, "file"), ("--okg-cli-src", self.src, "dir"),
                              ("--okg-cli-deployment-dir", self.deployment_dir, "dir"),
                              *((("--okg-cli-entry", self.entry, "file"),) if self.entry else ()),
                              *(("--okg-cli-pythonpath", x, "dir") for x in self.pythonpath)):
            path = Path(p)
            if not path.is_absolute() or not (path.is_file() if kind == "file" else path.is_dir()):
                raise SystemExit(f"{what} {p} is not an existing absolute {'file' if kind == 'file' else 'folder'}")
        if not (Path(self.src) / "okg").is_dir():
            raise SystemExit(f"--okg-cli-src {self.src} holds no `okg` package (give the folder that holds it, "
                             "usually <tree>/src)")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", self.deployment):
            raise SystemExit(f"--deployment {self.deployment!r} is not a deployment name")
        if not 0 < self.timeout_s <= 3600 or self.output_bytes < 1024 or not 1 <= self.parallel <= 32:
            raise SystemExit("--okg-cli-timeout must be above 0 (at most 3600 s), --okg-cli-output-cap at least "
                             "1024 bytes, --okg-cli-parallel between 1 and 32")


def child_env(cfg: RunnerConfig, home: Path, tmp: Path, empty_env: Path) -> dict[str, str]:
    """The child's whole environment, built from the configuration alone (never from os.environ)."""
    env = {"OKG_DEPLOYMENTS_DIR": str(Path(cfg.deployment_dir).parent), **dict(cfg.env),
           "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "HOME": str(home), "TMPDIR": str(tmp),
           "PYTHONPATH": os.pathsep.join([cfg.src, *cfg.pythonpath]),
           # okg loads <folder>/.okg/local.env into its environment unless this names another file: an empty one
           "OKG_LOCAL_ENV": str(empty_env),
           **{name: cfg.dsn for name in DSN_VARS}}
    bad = [k for k in env if k not in _ENV_FIXED and k != "OKG_DEPLOYMENTS_DIR" and _ENV_REFUSED.search(k)]
    if bad:
        raise OkgCliError(f"the okg child's environment would hold {sorted(bad)}")
    return env


def config_from_args(a: Any) -> RunnerConfig:
    """The runner's configuration from run.py's flags (SystemExit on a missing or wrong one)."""
    missing = [f for f, v in (("--okg-cli-python", a.okg_cli_python), ("--okg-cli-src", a.okg_cli_src),
                              ("--okg-cli-deployment-dir", a.okg_cli_deployment_dir),
                              ("--okg-cli-dsn-file", a.okg_cli_dsn_file)) if not v]
    if missing:
        raise SystemExit(f"--arm okg-cli needs {', '.join(missing)}")
    dsn, info = read_dsn(a.okg_cli_dsn_file)
    flags: tuple[str, ...] = ()
    try:  # -P (Python 3.11 or later): do not put the working folder (the deployment folder) on the import path
        if subprocess.run([a.okg_cli_python, "-P", "-c", "pass"], capture_output=True, timeout=60, env={},
                          stdin=subprocess.DEVNULL).returncode == 0:
            flags = ("-P",)
    except (OSError, subprocess.SubprocessError):
        pass
    cfg = RunnerConfig(python_flags=flags, python=a.okg_cli_python, src=a.okg_cli_src, deployment=a.deployment,
                       deployment_dir=a.okg_cli_deployment_dir, dsn=dsn, entry=a.okg_cli_entry or None,
                       pythonpath=tuple(a.okg_cli_pythonpath or ()),
                       env=tuple(sorted(parse_env(a.okg_cli_env or []).items())),
                       timeout_s=a.okg_cli_timeout, output_bytes=a.okg_cli_output_cap, parallel=a.okg_cli_parallel,
                       dsn_info=tuple(sorted(info.items())))
    cfg.check()
    return cfg


# ---- running one command ----------------------------------------------------------------------------------------

@dataclass
class Result:
    rc: int
    stdout: bytes = b""
    stderr: bytes = b""
    row: dict = field(default_factory=dict)


def _group_members(pgid: int, leader: int) -> list[int]:
    """PIDs in process group `pgid` other than its leader (Linux /proc; none where /proc is absent)."""
    out = []
    proc = Path("/proc")
    if not proc.is_dir():
        return out
    for p in proc.iterdir():
        if not p.name.isdigit() or int(p.name) == leader:
            continue
        try:
            fields = (p / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[2]) == pgid and fields[0] != "Z":
                out.append(int(p.name))
        except (OSError, IndexError, ValueError):
            continue
    return out


def _exited(pid: int) -> bool | None:
    """Whether the child has ended, without reaping it (so its process group id cannot be reused yet). None: it is
    no longer this process's child to ask about (something else reaped it), so its id may belong to another process
    by now and nothing may be signalled."""
    if not hasattr(os, "waitid"):
        return False
    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is not None
    except ChildProcessError:
        return None


def _cut(data: bytes, total: int, cap: int, name: str) -> tuple[bytes, bool]:
    if total <= cap:
        return data, False
    return data + f"\n[okg runner: {name} cut at {cap} bytes of {total}]\n".encode(), True


def _codes(rc: int, out: bytes, err: bytes) -> tuple[str | None, str | None]:
    """(okg refusal code, okg error code) read from a command's output: exit code 2 with `<command> refused
    <code>` (or the JSON reply's error code) is a refusal; `ERROR [<code>]` is okg's own error."""
    text = (err[:20000] + b"\n" + out[:4000]).decode("utf-8", "replace")
    refusal = None
    if rc == 2:
        m = _REFUSED_TEXT.search(text) or _REFUSED_JSON.search(text)
        refusal = m.group(1) if m else "usage"
    m = _ERROR_TEXT.search(text)
    return refusal, (m.group(1) if m and rc != 0 else None)


def _json_error_code(rc: int, out: bytes, err: bytes) -> str | None:
    """The error code of a JSON error okg printed (`{"error": {"code": ...}}`, the form of okg's --json errors and
    refused replies, or `{"status": "refused"|"error", "code": ...}`), standard error first; None when the command
    succeeded or printed none."""
    if rc == 0:
        return None
    dec = json.JSONDecoder()
    for data in (err, out):
        text = data[:1 << 20].decode("utf-8", "replace")
        starts = [0] + [m.start() + 1 for m in re.finditer(r"\n(?=\s*\{)", text)]
        for i in starts[:50]:
            chunk = text[i:].lstrip()
            if not chunk.startswith("{"):
                continue
            try:
                obj, _end = dec.raw_decode(chunk)
            except (ValueError, RecursionError):
                continue
            if not isinstance(obj, dict):
                continue
            e = obj.get("error")
            code = e.get("code") if isinstance(e, dict) else (
                obj.get("code") if obj.get("status") in ("refused", "error") else None)
            if isinstance(code, str) and _CODE.fullmatch(code):
                return code
    return None


def _runner_code(key: str) -> str:
    return RUNNER_CODE_PREFIX + key.replace("-", "_")


def _argv_fields(argv: Any) -> dict[str, Any]:
    """A request's arguments as logged: the list itself when short, else only its size and sha256."""
    try:
        raw = json.dumps(argv).encode() if isinstance(argv, list) else None
    except (TypeError, ValueError):
        raw = None
    if raw is None:
        return {"argv": None, "argv_bytes": None, "argv_sha256": None}
    return {"argv": argv if len(raw) <= MAX_LOGGED_ARGV_BYTES else None, "argv_bytes": len(raw),
            "argv_sha256": hashlib.sha256(raw).hexdigest()}


class Runner:
    """One per run: checks and runs okg commands, at most `cfg.parallel` at once, and logs each."""

    def __init__(self, cfg: RunnerConfig, folder: Path):
        self.cfg = cfg
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(folder, 0o700)
        self.home, self.tmp, self.empty_env = folder / "home", folder / "tmp", folder / "empty.env"
        for d in (self.home, self.tmp):
            d.mkdir(exist_ok=True, mode=0o700)
        self.empty_env.write_text("")
        self.log_path = folder / "commands.jsonl"
        self.env = child_env(cfg, self.home, self.tmp, self.empty_env)
        pw = urlsplit(cfg.dsn).password
        self._secrets = [cfg.dsn.encode()] + [x.encode() for x in dict.fromkeys((pw, unquote(pw or "")))
                                                  if x and len(x) >= 6]
        self._slots = threading.BoundedSemaphore(cfg.parallel)
        self._log_lock = threading.Lock()
        self._closing = threading.Event()
        self._sessions: list[Session] = []
        #: Whether the okg build serves `okg guide` (probe_guide, at setup); None until asked, and guide is refused
        #: as any other command unless True.
        self.guide_offered: bool | None = None

    # -- records --

    def record(self, code_rev: str | None) -> dict[str, Any]:
        """What a result says about the runner: ids, names and limits; no host path, no connection string."""
        c = self.cfg
        src = Path(c.src).resolve()
        return {"commands": list(OFFERED if self.guide_offered else ALLOWED), "guide_offered": self.guide_offered,
                "deployment": c.deployment,
                "source_tree": {"code_rev": code_rev, "path_name": "/".join(src.parts[-2:]),
                                "path_sha256": hashlib.sha256(str(src).encode()).hexdigest()[:16]},
                "entry": {"file_name": Path(c.entry).name, "sha256": hashlib.sha256(
                    Path(c.entry).read_bytes()).hexdigest()} if c.entry else "okg.substrate.cli.main:console_main",
                "database": dict(c.dsn_info), "connection_variables": list(DSN_VARS),
                "python_flags": list(c.python_flags),
                "extra_env_names": [k for k, _v in c.env],
                "limits": {"timeout_s": c.timeout_s, "output_bytes_per_stream": c.output_bytes,
                           "parallel": c.parallel, "slots_per_try": max(1, c.parallel // 2),
                           "connections_per_try": MAX_CONNECTIONS, "stderr_logged_bytes": LOGGED_STDERR_BYTES},
                "refused_options": sorted(FORBIDDEN_OPTIONS) + [f"{ARGS_OPTION} @PATH", f"{ARGS_OPTION} -"],
                "runner_exit_codes": {"timeout": EXIT_TIMEOUT, "runner": EXIT_RUNNER,
                                      "refused_by_runner": EXIT_REFUSED}}

    def write_private(self, code_rev: str | None) -> None:
        """The full host-side settings (paths included, no connection string) in the run's private folder."""
        c = self.cfg
        p = self.folder / "runner.json"
        p.write_text(json.dumps({**self.record(code_rev), "python": c.python, "src": c.src, "entry_path": c.entry,
                                 "deployment_dir": c.deployment_dir, "pythonpath": list(c.pythonpath),
                                 "env_names": sorted(self.env)}, indent=1) + "\n")
        os.chmod(p, 0o600)

    def _log(self, row: dict) -> None:
        line = json.dumps(row, ensure_ascii=True) + "\n"
        with self._log_lock:
            fd = os.open(self.log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a") as f:
                f.write(line)

    # -- one command --

    def execute(self, try_id: str, session: str, argv: Any,
                cancelled: Callable[[], bool] = lambda: False, own_slot: Any = None,
                internal: bool = False) -> Result:
        """Check, run and log one command. Never raises for anything the caller sent. `own_slot` (a semaphore) is
        the caller's own share of the run's slots, taken first, so one try cannot hold them all. `internal`: a
        command the runner itself runs at setup (its arguments are the runner's own, never a caller's); a Session
        never passes it."""
        t0 = time.time()
        row: dict[str, Any] = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "try": try_id,
                               "session": session, **_argv_fields(argv), "command": None, "exit_code": None, "seconds": 0.0, "queued_seconds": 0.0,
                               "stdout_bytes": 0, "stderr_bytes": 0, "truncated": False, "timed_out": False,
                               "cancelled": False, "refused_by_runner": False, "refusal": None,
                               "okg_refusal_code": None, "okg_error_code": None, "leaked_processes": 0,
                               "refusal_code": None, "refusal_source": None, "stderr": "",
                               "stderr_logged_truncated": False}

        def done(rc: int, out: bytes = b"", err: bytes = b"") -> Result:
            row.update(exit_code=rc, seconds=round(time.time() - t0, 3), **self.logged_stderr(err))
            if row["refused_by_runner"]:
                row.update(refusal_code=_runner_code(row["refusal"]), refusal_source="runner")
            elif rc != 0 and not row["timed_out"] and not row["cancelled"]:
                code = _json_error_code(rc, out, err) or row["okg_refusal_code"] or row["okg_error_code"]
                if code:  # okg's code never looks like the runner's own
                    row.update(refusal_code=("okg_" + code) if code.startswith(RUNNER_CODE_PREFIX) else code,
                               refusal_source="okg")
            self._log(row)
            return Result(rc, out, err, row)

        cmd, key, why = (INTERNAL + argv[0], None, None) if internal else check_argv(argv, self.guide_offered is True)
        if key is not None:
            row.update(refused_by_runner=True, refusal=key)
            return done(EXIT_REFUSED, err=f"okg: refused by this session's runner: {why}\n".encode())
        row["command"] = cmd
        full = child_argv(self.cfg, argv, cmd)
        held = []
        try:
            for slot in ([own_slot] if own_slot is not None else []) + [self._slots]:
                while not slot.acquire(timeout=0.05):  # other commands hold the slots: wait, within the time limit
                    if cancelled() or self._closing.is_set():
                        row["cancelled"] = True
                        return done(EXIT_RUNNER, err=b"okg: the session ended before the command started\n")
                    if time.time() - t0 > self.cfg.timeout_s:
                        row["timed_out"] = True
                        return done(EXIT_TIMEOUT, err=f"okg: no free slot in {self.cfg.timeout_s:g} s (other okg "
                                                      "commands of this run were still running)\n".encode())
                held.append(slot)
            row["queued_seconds"] = round(time.time() - t0, 3)
            return self._run(full, row, cancelled, done, cmd)
        finally:
            for slot in held:
                slot.release()

    def _run(self, full: list[str], row: dict, cancelled, done, cmd: str) -> Result:
        cap = self.cfg.output_bytes
        try:
            proc = subprocess.Popen(full, cwd=self.cfg.deployment_dir, env=self.env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
                                    close_fds=True)
        except (OSError, ValueError) as e:
            return done(EXIT_RUNNER, err=f"okg: the runner could not start the command ({type(e).__name__})\n"
                        .encode())
        boxes = [{"data": [], "kept": 0, "total": 0} for _ in range(2)]

        def drain(pipe, box) -> None:
            fd = pipe.fileno()
            while True:
                try:
                    data = os.read(fd, 1 << 16)
                except OSError:
                    return
                if not data:
                    return
                box["total"] += len(data)
                room = cap - box["kept"]
                if room > 0:
                    box["data"].append(data[:room])
                    box["kept"] += len(data[:room])

        readers = [threading.Thread(target=drain, args=(p, b), daemon=True)
                   for p, b in zip((proc.stdout, proc.stderr), boxes)]
        start = time.time()
        why = None
        ours: bool | None = False
        try:
            for t in readers:
                t.start()
        except RuntimeError:  # no thread to be had: the command is stopped, not left running unread
            why = "cancelled"
        while why is None and not (ours := _exited(proc.pid)):
            if ours is None or (not hasattr(os, "waitid") and proc.poll() is not None):
                break
            if time.time() - start > self.cfg.timeout_s:
                why = "timeout"
                break
            if cancelled() or self._closing.is_set():
                why = "cancelled"
                break
            time.sleep(0.01)
        # The whole group is killed while its leader is not reaped yet, so the group id is still the child's own.
        # (Not when the child is no longer ours to wait for: its id could be another process's by now.)
        if proc.returncode is None and ours is not None:
            with_group = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                with_group = False
            left: list[int] = []
            if with_group:
                end = time.time() + 2.0
                while (left := _group_members(proc.pid, proc.pid)) and time.time() < end:
                    time.sleep(0.02)
            row["leaked_processes"] = len(left)
        rc = proc.wait()
        for t, p in zip(readers, (proc.stdout, proc.stderr)):
            if t.ident is not None:
                t.join(timeout=2.0)
            if t.is_alive():  # a process outside the group still holds the pipe: it stays open, so the reader
                row["leaked_processes"] += 1  # never reads a descriptor that was given to something else
                continue
            try:
                p.close()
            except OSError:
                pass
        out, cut_o = _cut(b"".join(boxes[0]["data"]), boxes[0]["total"], cap, "standard output")
        err, cut_e = _cut(b"".join(boxes[1]["data"]), boxes[1]["total"], cap, "standard error")
        if cut_o:
            err += f"[okg runner: standard output was cut at {cap} bytes]\n".encode()
        row.update(stdout_bytes=boxes[0]["total"], stderr_bytes=boxes[1]["total"], truncated=cut_o or cut_e)
        out, err = self._scrub(out), self._scrub(err)
        if why == "timeout":
            row["timed_out"] = True
            return done(EXIT_TIMEOUT, out, err + f"okg: stopped by this session's runner after "
                                                 f"{self.cfg.timeout_s:g} s (the time limit per command)\n".encode())
        if why == "cancelled":
            row["cancelled"] = True
            return done(EXIT_RUNNER, out, err + b"okg: the command was stopped (its caller or the session ended)\n")
        rc = 128 - rc if rc < 0 else rc
        if cmd == "--help":  # okg's whole command list never goes back: the cut-down help, or an error
            try:
                if not out.startswith(b"usage:"):
                    raise OkgCliError("okg --help did not print its help first")
                out = restrict_top_help(out.decode("utf-8", "replace"), self.guide_offered is True).encode()
            except OkgCliError as e:
                return done(EXIT_RUNNER, err=f"okg: {e}\n".encode())
        row["okg_refusal_code"], row["okg_error_code"] = _codes(rc, out, err)
        return done(rc, out, err)

    def logged_stderr(self, err: bytes) -> dict[str, Any]:
        """A command's standard error as its log line keeps it: as the caller got it (already blanked by _scrub),
        cut at LOGGED_STDERR_BYTES, with any other password in a connection string or a password= setting blanked
        too."""
        # blanked before the cut, so a secret across the cut is not left in part
        data = _KV_PASSWORD.sub(rb"\1[removed]", _URL_PASSWORD.sub(rb"\1[removed]@", self._scrub(err)))
        cut = len(data) > LOGGED_STDERR_BYTES
        return {"stderr": data[:LOGGED_STDERR_BYTES].decode("utf-8", "replace"), "stderr_logged_truncated": cut}

    def _scrub(self, data: bytes) -> bytes:
        """okg's output with the connection string and its password blanked, should okg ever print them."""
        for secret in self._secrets:
            if secret in data:
                data = data.replace(secret, b"[connection string removed]")
        return data

    def check_role(self) -> dict[str, Any]:
        """Ask okg, with the runner's own `query` (no caller can send one), which role it logs in to the database
        as. SystemExit when it is not the role of --okg-cli-dsn-file (the deployment's own settings chose another
        connection); recorded as not checked when this okg build cannot answer."""
        want = dict(self.cfg.dsn_info).get("role")
        r = self.execute("setup", "setup", ["query", "--deployment", self.cfg.deployment, "--json", ROLE_QUERY],
                         internal=True)
        try:
            seen = json.loads(r.stdout.decode("utf-8", "replace"))["rows"][0][0] if r.rc == 0 else None
        except (ValueError, KeyError, IndexError, TypeError):
            seen = None
        if seen is None:
            print(f"okg-cli: could not ask okg for its login role (exit code {r.rc}); the role is not checked",
                  flush=True)
            return {"checked": False, "role": None}
        if seen != want:
            raise SystemExit(f"okg-cli: okg logs in to the database as {seen!r}, not as the role of "
                             f"--okg-cli-dsn-file ({want!r}): the deployment's own settings chose another "
                             "connection; run refused")
        return {"checked": True, "role": seen}

    # -- help, for the system prompt --

    def probe_guide(self) -> bool:
        """Ask the okg build, once at setup and before any question, whether it serves `okg guide`: its own
        `okg guide --help` must end with exit code 0 and print guide's usage. Sets `guide_offered`; a build without
        guide (okg's parser refuses the command) leaves everything as it was before guide was offered."""
        r = self.execute("setup", "setup", [GUIDE, "--help"], internal=True)
        self.guide_offered = r.rc == 0 and r.stdout.startswith(f"usage: okg {GUIDE}".encode())
        return self.guide_offered

    def help_texts(self) -> dict[str, str]:
        """okg's own help through the runner: `okg --help` cut down to the six commands, then each command's.
        SystemExit when one cannot be read (the run would tell the agent nothing true about its commands)."""
        asks = [["--help"]] + [[c, "--help"] for c in ALLOWED]
        with ThreadPoolExecutor(max_workers=self.cfg.parallel) as pool:
            results = list(pool.map(lambda argv: self.execute("setup", "setup", argv), asks))
        out = {}
        for argv, r in zip(asks, results):
            text = r.stdout.decode("utf-8", "replace")
            if r.rc != 0 or not text.startswith("usage:") or r.row["truncated"]:
                raise SystemExit(f"okg-cli: `okg {' '.join(argv)}` did not print its help (exit code {r.rc}): "
                                 f"{r.stderr.decode('utf-8', 'replace')[-400:]}")
            out["okg " + " ".join(argv)] = text
        return out

    def system_append(self) -> tuple[str, dict[str, Any]]:
        """The text appended to the system prompt, and its record (bytes and sha256, whole and per command)."""
        texts = self.help_texts()
        heading = HELP_HEADING_GUIDE if self.guide_offered else HELP_HEADING
        body = heading + "".join(f"\n\n### `{name}`\n\n```\n{text.rstrip()}\n```" for name, text in texts.items())
        text = "\n\n" + body + "\n"
        raw = text.encode("utf-8")
        return text, {"appended": True, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                      "heading_sha256": hashlib.sha256(heading.encode()).hexdigest(),
                      "by_command": {n: {"bytes": len(t.encode()), "sha256": hashlib.sha256(t.encode()).hexdigest()}
                                     for n, t in texts.items()}}

    def check_generation(self, generation: str) -> list[str]:
        """Refuse the run (SystemExit) unless okg's own `inspect` of the graph names `generation`."""
        r = self.execute("setup", "setup", ["inspect", "--target", '{"kind": "graph"}'])
        text = r.stdout.decode("utf-8", "replace")
        seen = sorted(set(_GEN.findall(text)))
        if r.rc != 0 or generation not in text:
            raise SystemExit(f"okg-cli: okg does not serve generation {generation} (inspect graph "
                             f"{'ended with exit code ' + str(r.rc) if r.rc else 'names ' + str(seen)}): "
                             f"{r.stderr.decode('utf-8', 'replace')[-400:]}; run refused")
        return seen

    # -- sessions --

    def open(self, try_id: str, sock_path: Path) -> "Session":
        s = Session(self, try_id, sock_path)
        self._sessions.append(s)
        return s

    def close(self) -> None:
        """End of the run: stop every command still running and every session still open."""
        self._closing.set()
        for s in list(self._sessions):
            try:
                s.finish()
            except OkgCliError:
                pass


# ---- one try's socket -------------------------------------------------------------------------------------------

class Session:
    """One try's route to the runner: a unix socket in the try's own folder and a token only that try holds."""

    def __init__(self, runner: Runner, try_id: str, sock_path: Path):
        if len(str(sock_path)) > 100:
            raise OkgCliError(f"the try's socket path {sock_path} is too long for a unix socket: use a shorter temp "
                              "folder (TMPDIR)")
        self.runner, self.try_id, self.sock_path = runner, try_id, sock_path
        self.id = secrets.token_hex(6)
        self.token = secrets.token_hex(32)
        self.rows: list[dict] = []  # one per request, without its arguments
        self.requests = 0
        self.dropped = 0  # connections closed unanswered (MAX_HANDLERS)
        self._rows_lock = threading.Lock()
        self._closing = threading.Event()
        self._open = threading.BoundedSemaphore(MAX_CONNECTIONS)
        #: this try's share of the run's slots: at most half of them (at least one), so other tries get a turn
        self._own = threading.BoundedSemaphore(max(1, runner.cfg.parallel // 2))
        self._threads: list[threading.Thread] = []
        self._summary: dict | None = None
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(str(sock_path))
        os.chmod(sock_path, 0o600)
        self._listener.listen(MAX_CONNECTIONS * 2)
        self._listener.settimeout(0.2)
        self._accept = threading.Thread(target=self._serve, daemon=True)
        self._accept.start()

    def config(self) -> dict[str, Any]:
        """What the `okg` program inside the sandbox reads: the socket, the token, and how long to wait."""
        return {"socket": str(self.sock_path), "token": self.token, "wait_s": 2 * self.runner.cfg.timeout_s + 30}

    def _serve(self) -> None:
        while not self._closing.is_set():
            try:
                conn, _addr = self._listener.accept()
            except socket.timeout:
                continue
            except OSError as e:
                if self._closing.is_set() or e.errno not in (errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM,
                                                             errno.ECONNABORTED, errno.EINTR):
                    return
                time.sleep(0.2)  # out of descriptors for a moment: keep serving
                continue
            self._threads = [x for x in self._threads if x.is_alive()]
            if len(self._threads) >= MAX_HANDLERS:  # far past what a try may hold: closed, counted, no thread
                self.dropped += 1
                conn.close()
                continue
            t = threading.Thread(target=self._handle, args=(conn,), daemon=True)
            try:
                t.start()
            except RuntimeError:
                self.dropped += 1
                conn.close()
                continue
            self._threads.append(t)

    @staticmethod
    def _reply(conn: socket.socket, r: Result) -> None:
        body = json.dumps({"rc": r.rc, "stdout": base64.b64encode(r.stdout).decode(),
                           "stderr": base64.b64encode(r.stderr).decode()}).encode() + b"\n"
        try:
            conn.settimeout(30)
            conn.sendall(body)
            # The caller may still be sending (a request refused before it was read to its end): closing now would
            # reset the connection and lose the reply. Say the reply is complete, then read on for a moment.
            conn.shutdown(socket.SHUT_WR)
            end, left = time.time() + REPLY_LINGER_S, REPLY_LINGER_BYTES
            while left > 0 and (wait := end - time.time()) > 0:
                conn.settimeout(min(0.5, wait))
                try:
                    data = conn.recv(1 << 16)
                except socket.timeout:
                    continue
                if not data:
                    break
                left -= len(data)
        except OSError:
            pass

    @staticmethod
    def _gone(conn: socket.socket) -> bool:
        """The caller hung up (its shell stopped it): the command is stopped too."""
        try:  # the connection is non-blocking by now (_one): no data yet is "still there"
            return conn.recv(1, socket.MSG_PEEK) == b""
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True

    def _refuse(self, key: str, text: str, rc: int = EXIT_REFUSED, log: bool = True) -> Result:
        r = Result(rc, stderr=f"okg: {text}\n".encode())
        r.row = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "try": self.try_id, "session": self.id,
                 **_argv_fields(None), "command": None, "exit_code": rc, "seconds": 0.0, "queued_seconds": 0.0,
                 "stdout_bytes": 0, "stderr_bytes": 0, "truncated": False, "timed_out": False, "cancelled": False,
                 "refused_by_runner": True, "refusal": key, "okg_refusal_code": None, "okg_error_code": None,
                 "leaked_processes": 0, "refusal_code": _runner_code(key), "refusal_source": "runner",
                 **self.runner.logged_stderr(r.stderr)}
        if log:
            self.runner._log(r.row)
        return r

    def _handle(self, conn: socket.socket) -> None:
        got = self._open.acquire(blocking=False)
        try:
            with self._rows_lock:
                self.requests += 1
                over = self.requests > MAX_COMMANDS_PER_TRY
            if over:  # the first one past the budget is logged; the rest are only counted
                r = self._refuse("budget", f"more than {MAX_COMMANDS_PER_TRY} okg commands in this session",
                                 log=self.requests == MAX_COMMANDS_PER_TRY + 1)
            elif not got:
                r = self._refuse("busy", f"more than {MAX_CONNECTIONS} okg commands at once in this session", EXIT_RUNNER)
            else:
                try:
                    r = self._one(conn)
                except Exception as e:  # noqa: BLE001 - whatever a request does, it is answered and logged
                    r = self._refuse("request", f"the request could not be handled ({type(e).__name__})", EXIT_RUNNER)
            with self._rows_lock:
                self.rows.append({k: v for k, v in r.row.items() if k not in ("argv", "stderr")})
            self._reply(conn, r)
        finally:
            if got:
                self._open.release()
            try:
                conn.close()
            except OSError:
                pass

    def _one(self, conn: socket.socket) -> Result:
        end = time.time() + REQUEST_WAIT_S  # for the whole request, however slowly it trickles in
        buf = b""
        try:
            while b"\n" not in buf:
                if time.time() >= end or self._closing.is_set():
                    raise socket.timeout()
                conn.settimeout(min(0.5, max(0.01, end - time.time())))
                try:
                    data = conn.recv(1 << 16)
                except socket.timeout:
                    continue
                if not data:
                    break
                buf += data
                if len(buf) > MAX_REQUEST_BYTES:
                    return self._refuse("size", f"the command is longer than {MAX_REQUEST_BYTES} bytes")
        except OSError:
            return self._refuse("request", "the request did not arrive in time", EXIT_RUNNER)
        try:
            req = json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
            token, argv = req["token"], req["argv"]
        except (ValueError, KeyError, TypeError, RecursionError):
            return self._refuse("request", "the request is not the session's own form")
        if not isinstance(token, str) or not hmac.compare_digest(token.encode("utf-8", "replace"),
                                                                 self.token.encode()):
            return self._refuse("token", "this is not the session's token")
        conn.setblocking(False)  # from here the connection is only watched for the caller hanging up (_gone)
        return self.runner.execute(self.try_id, self.id, argv,
                                   cancelled=lambda: self._closing.is_set() or self._gone(conn),
                                   own_slot=self._own)

    def summary(self) -> dict[str, Any]:
        with self._rows_lock:
            rows = list(self.rows)
        ran = [r for r in rows if not r["refused_by_runner"]]
        return {"session": self.id, "commands": len(rows), "commands_run": len(ran),
                "by_command": dict(Counter(str(r["command"]) for r in ran)),
                "exit_codes": dict(Counter(str(r["exit_code"]) for r in rows)),
                "okg_refusals": dict(Counter(r["okg_refusal_code"] for r in ran if r["okg_refusal_code"])),
                "okg_errors": dict(Counter(r["okg_error_code"] for r in ran if r["okg_error_code"])),
                "runner_refusals": dict(Counter(r["refusal"] for r in rows if r["refused_by_runner"])),
                "refusal_codes": dict(Counter(r["refusal_code"] for r in rows if r.get("refusal_code"))),
                "timeouts": sum(r["timed_out"] for r in rows), "cancelled": sum(r["cancelled"] for r in rows),
                "truncated": sum(r["truncated"] for r in rows),
                "dropped_connections": self.dropped,
                "seconds": round(sum(r["seconds"] for r in ran), 3),
                "queued_seconds": round(sum(r["queued_seconds"] for r in ran), 3)}

    def finish(self) -> dict[str, Any]:
        """End of the try: no new command, every running one killed, the socket removed. Returns the try's
        summary; OkgCliError when a command's processes outlived the try."""
        if self._summary is not None:
            return self._summary
        self._closing.set()
        try:
            self._listener.close()
        except OSError:
            pass
        try:
            if stat.S_ISSOCK(os.lstat(self.sock_path).st_mode):
                os.unlink(self.sock_path)
        except OSError:
            pass
        self._accept.join(timeout=5)
        end = time.time() + 15
        for t in list(self._threads):
            t.join(timeout=max(0.0, end - time.time()))
        alive = sum(t.is_alive() for t in self._threads)
        self._summary = self.summary()
        if self in self.runner._sessions:
            self.runner._sessions.remove(self)
        leaked = sum(r["leaked_processes"] for r in self.rows)
        if alive or leaked:
            raise OkgCliError(f"okg commands of try {self.try_id} outlived it ({alive} still running, {leaked} "
                              "processes left after the kill)")
        return self._summary


# ---- the arm ----------------------------------------------------------------------------------------------------

def build(ctx) -> Any:
    """The `okg-cli` builder (arms.py): no okg MCP server and no corpus; the runner for the sandbox's `okg`
    command; and, when the run has a live-tools file, its live MCP servers exactly as in `okg-live`."""
    import arms  # here: arms imports this module to register the setup
    import live_tools

    a = ctx.args
    cfg = config_from_args(a)
    spec = live_tools.load(a.live_tools) if getattr(a, "live_tools", None) else None
    if spec is not None and spec.okg_instructions:
        raise SystemExit("okg-cli: the live-tools file says okg_instructions = true, but this arm starts no okg MCP "
                         "server whose served instructions could be appended; use a file with okg_instructions = "
                         "false")
    endpoints, toks = live_tools.live_endpoints(spec) if spec is not None else ([], {})
    if any(ep.name == "okg" for ep in endpoints):
        raise SystemExit("okg-cli: the live-tools file names an okg server; this setup has none")
    runner = Runner(cfg, Path(a.private_dir) / a.run_id / "okg-cli")
    runner.write_private(a.code_rev)
    record: dict[str, Any] = {"okg_server": None, "okg_instructions_appended": False,
                              "okg_cli": runner.record(a.code_rev), **(spec.record() if spec is not None else {})}
    toolset = arms.Toolset(endpoints=endpoints, record=record, close=runner.close, okg_cli=runner)

    async def prepare() -> dict[str, Any]:
        """Before any question: okg serves --generation (asked through the runner), the help text for the system
        prompt, and every live server."""
        seen = await asyncio.to_thread(runner.check_generation, a.generation)
        role = await asyncio.to_thread(runner.check_role)
        guide = await asyncio.to_thread(runner.probe_guide)  # before the help: the heading depends on it
        record["okg_cli"] = runner.record(a.code_rev)
        runner.write_private(a.code_rev)
        text, help_rec = await asyncio.to_thread(runner.system_append)
        toolset.system_append = text
        out: dict[str, Any] = {"generation_checked": bool(seen), "okg_cli_login_role": role, "okg_cli_help": help_rec}
        if spec is not None:
            out.update(await live_tools.check_live(spec, toks, "okg-cli"))
        out.setdefault("setup", {}).update(okg_cli_help_sha256=help_rec["sha256"], okg_cli_help_bytes=help_rec["bytes"])
        if guide:  # part of every record's setup only when offered: a build without guide keeps the setup of before
            out["setup"]["okg_cli_guide_offered"] = True
        return out

    toolset.prepare = prepare
    return toolset


def secrets_of(a: Any) -> tuple[list[str], list[str]]:
    """(secret values, paths) of this arm that may never be inside a sandbox: the connection string and its
    password; the file holding it, the okg source tree and the deployment folder (the arm has no corpus)."""
    path = getattr(a, "okg_cli_dsn_file", None)
    if not path:
        return [], []
    vals = []
    try:
        dsn = Path(path).read_text().strip()
        vals = [dsn] + ([p] if (p := urlsplit(dsn).password) else [])
    except (OSError, ValueError):
        pass
    return vals, [x for x in (path, getattr(a, "okg_cli_src", None), getattr(a, "okg_cli_deployment_dir", None),
                              getattr(a, "okg_cli_entry", None)) if x]
