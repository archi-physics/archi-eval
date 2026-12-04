"""Run configs (`okg-run/1`) and the hosts file (`okg-hosts/1`) for launch.py.

An eval config (eval.toml, eval_config.py) says what an eval is. A run config says how one run of it is made:
which eval config and variant, on which host, with how many tries at once, which okg build, generation and server,
which harness copy, and how the answers are judged. It never changes a setting the eval config holds: the model and
effort it names are checks against the variant (a mismatch is refused), and everything it adds is a per-run flag
of run.py or score.py. run-examples/ holds an example run config and hosts file.

Nothing here starts a process; launch.py does.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RUN_SCHEMA = "okg-run/1"
HOSTS_SCHEMA = "okg-hosts/1"
RESULT_SCHEMA = "okg-run-result/1"

#: Every key a run config may hold, per table ("" = top level). An unknown key stops the load.
KEYS = {
    "": {"schema", "name", "note", "host", "timed", "workers", "attempts", "ids", "harness", "setup", "questions",
         "model", "okg", "sidecars", "env", "resume", "judge", "allow_paid_usd", "dry_run"},
    "harness": {"dir", "label", "python"},
    "setup": {"eval_config", "variant", "arm", "corpus", "sandbox_binds", "extra_args"},
    "questions": {"set", "sha256"},
    "model": {"name", "effort", "provider", "key_file", "override"},
    "okg": {"generation", "build_commit", "source_dir", "instructions_shown", "server", "cli", "graph"},
    "okg.graph": {"python", "dsn_file"},
    "okg.server": {"start", "port", "pid_file", "stop_match", "url", "tunnel_from", "token_file", "ready_s",
                   "expect_tools_sha256", "expect_instructions_sha256"},
    "okg.cli": {"python", "src", "deployment_dir", "dsn_file", "pythonpath", "parallel", "entry"},
    "sidecar": {"name", "command", "port_from", "cwd", "env", "ready_s"},
    "resume": {"tries", "wait_s"},
    "judge": {"passes", "parallel", "attempts_parallel", "scores"},
}
REQUIRED = {"": {"schema", "name", "host", "workers", "attempts", "harness", "setup", "questions", "model", "okg"},
            "harness": {"dir"}, "setup": {"eval_config"}, "questions": {"set", "sha256"},
            "model": {"name", "effort"}, "okg": {"build_commit"}, "sidecar": {"name", "command", "port_from"},
}
#: [judge] keys the eval config owns (score.py runs with --config): refused here with a pointer.
JUDGE_OWNED = ("eval", "judges", "quality_judges", "ledger", "budget_usd")

#: run.py flags the launcher sets itself: refused in setup.extra_args (and run.py refuses the config's own).
LAUNCHER_FLAGS = frozenset({
    "--config", "--variant", "--arm", "--run-id", "--private-dir", "--out", "--workers", "--attempts", "--ids",
    "--code-rev", "--generation", "--okg-url", "--okg-token-file", "--provider", "--corpus",
    "--sandbox-bind", "--okg-cli-python", "--okg-cli-src", "--okg-cli-deployment-dir", "--okg-cli-dsn-file",
    "--okg-cli-pythonpath", "--okg-cli-parallel", "--okg-cli-entry", "--dry-run",
    # flags that would answer another question set than the one the config names and pins
    "--first", "--bundle", "--loader", "--snapshot-sha256", "--export-manifest"})
#: An environment name that would carry a secret's value; pass the secret's file instead (a *_FILE name).
SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|PW|DSN)$", re.I)
#: A value that looks like a secret itself, anywhere in a config.
SECRET_VALUE = re.compile(r"sk-[A-Za-z0-9_-]{8,}|\bBearer\s+\S|(?:token|password|passwd|secret|api_key)=\S"
                          r"|ghp_[A-Za-z0-9]{8,}|postgres(?:ql)?://[^/\s:@]+:[^@\s]+@", re.I)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
_SET = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
PLACEHOLDERS = ("port", "run_dir", "harness", "source_dir", "name", "work")
_PH = re.compile(r"\{([a-z_]+)\}")


def _stop(path: Path | str, why: str) -> SystemExit:
    return SystemExit(f"run config {Path(path).name}: {why}")


def _table(path, where: str, t: Any, kind: str) -> dict:
    if not isinstance(t, dict):
        raise _stop(path, f"{where or 'the file'} must be a table")
    extra = sorted(set(t) - KEYS[kind])
    if extra:
        raise _stop(path, f"unknown key(s) {extra} in {where or 'the top level'} (known: {sorted(KEYS[kind])})")
    missing = sorted(REQUIRED.get(kind, set()) - set(t))
    if missing:
        raise _stop(path, f"missing key(s) {missing} in {where or 'the top level'}")
    return t


def _strings(path, where: str, v: Any, *, empty_ok: bool = True) -> list[str]:
    if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v) or (not v and not empty_ok):
        raise _stop(path, f"{where} must be a list of non-empty strings")
    return v


def _walk(v: Any):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from _walk(k)
            yield from _walk(x)
    elif isinstance(v, list):
        for x in v:
            yield from _walk(x)
    elif isinstance(v, str):
        yield v


def _placeholders(path, where: str, s: str) -> None:
    bad = sorted(set(_PH.findall(s)) - set(PLACEHOLDERS))
    if bad:
        raise _stop(path, f"{where}: unknown placeholder(s) {bad} (known: {list(PLACEHOLDERS)})")


def fill(s: str, values: dict[str, Any]) -> str:
    """Replace {port}, {run_dir}, ... in `s`; a placeholder with no value stops."""
    def sub(m):
        k = m.group(1)
        if values.get(k) in (None, ""):
            raise SystemExit(f"placeholder {{{k}}} has no value here")
        return str(values[k])
    return _PH.sub(sub, s)


@dataclass(frozen=True)
class RunConfig:
    path: Path
    sha256: str
    raw: dict

    @property
    def name(self) -> str:
        return self.raw["name"]

    @property
    def host(self) -> str:
        return self.raw["host"]

    @property
    def timed(self) -> bool:
        return self.raw.get("timed", True)

    @property
    def set(self) -> str:
        return self.raw["questions"]["set"]

    @property
    def judge(self) -> dict | None:
        return self.raw.get("judge")

    @property
    def server(self) -> dict | None:
        return self.raw["okg"].get("server")

    def passes(self) -> list[str]:
        j = self.judge
        return [] if not j else [f"j{i}" for i in range(1, j.get("passes", 2) + 1)]

    def judge_key(self) -> str:
        """The scoreboard's judge key: judge folders are <judge root>/<key>.<pass>/a<n>/."""
        return f"{self.name}.{self.set}"


def loads(text: str, path: str | Path = "run.toml") -> RunConfig:
    path = Path(path)
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise _stop(path, f"not TOML ({e})") from None
    _check(path, raw)
    return RunConfig(path=path, sha256=hashlib.sha256(text.encode()).hexdigest(), raw=raw)


def load(path: str | Path) -> RunConfig:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"run config: no file at {path}")
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise _stop(path, "not UTF-8") from None
    return loads(text, path)


def _check(path: Path, raw: dict) -> None:
    _table(path, "", raw, "")
    if raw["schema"] != RUN_SCHEMA:
        raise _stop(path, f"schema is {raw['schema']!r}, not {RUN_SCHEMA!r}")
    for s in _walk(raw):
        if SECRET_VALUE.search(s):
            raise _stop(path, "a value looks like a secret (a key, bearer token, password or DSN with a password); "
                              "name the file that holds it instead")
    if not isinstance(raw["name"], str) or not _NAME.fullmatch(raw["name"]):
        raise _stop(path, "name must be a short id (letters, digits, . _ -; it names the run folder)")
    if not isinstance(raw["host"], str) or not raw["host"]:
        raise _stop(path, 'host must be a host of the hosts file, or "any"')
    if not isinstance(raw.get("note", ""), str):
        raise _stop(path, "note must be a string")
    if not isinstance(raw.get("timed", True), bool):
        raise _stop(path, "timed must be true or false")
    for k, hi in (("workers", 16), ("attempts", 20)):
        v = raw[k]
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= hi:
            raise _stop(path, f"{k} must be a whole number from 1 to {hi}")
    if "allow_paid_usd" in raw and (isinstance(raw["allow_paid_usd"], bool)
                                    or not isinstance(raw["allow_paid_usd"], (int, float)) or raw["allow_paid_usd"] <= 0):
        raise _stop(path, "allow_paid_usd must be a number of dollars above 0")
    if "ids" in raw:
        _strings(path, "ids", raw["ids"])
    h = _table(path, "[harness]", raw["harness"], "harness")
    for k in h:
        if not isinstance(h[k], str) or not h[k]:
            raise _stop(path, f"harness.{k} must be a non-empty string")
    if not h["dir"].startswith("/"):
        raise _stop(path, "harness.dir must be an absolute path on the run's host")
    s = _table(path, "[setup]", raw["setup"], "setup")
    for k in ("eval_config", "variant", "arm", "corpus"):
        if k in s and (not isinstance(s[k], str) or not s[k]):
            raise _stop(path, f"setup.{k} must be a non-empty string")
    _strings(path, "setup.sandbox_binds", s.get("sandbox_binds", []))
    extra = _strings(path, "setup.extra_args", s.get("extra_args", []))
    import eval_config  # the eval config's own flags (limits, model, judge...): run.py refuses them with --config
    given = {t.split("=", 1)[0] for t in extra if t.startswith("--")}
    taken = sorted(given & (LAUNCHER_FLAGS | eval_config.MANAGED["run"]))
    if taken:
        raise _stop(path, f"setup.extra_args gives {taken}, which the run config or the eval config sets (or which "
                          "would change the question set)")
    q = _table(path, "[questions]", raw["questions"], "questions")
    if not isinstance(q["set"], str) or not _SET.fullmatch(q["set"]):
        raise _stop(path, "questions.set must be a short label (letters, digits, _ -)")
    if not isinstance(q["sha256"], str) or not _HEX64.fullmatch(q["sha256"]):
        raise _stop(path, "questions.sha256 must be the bundle's 64-hex sha256 (as run.py records bundle_sha256)")
    if not isinstance(raw.get("dry_run", False), bool):
        raise _stop(path, "dry_run must be true or false")
    if raw.get("dry_run") and "judge" in raw:
        raise _stop(path, "a dry run answers nothing, so it has nothing to judge: drop [judge] or dry_run")
    m = _table(path, "[model]", raw["model"], "model")
    for k in m:
        if k == "override":
            if not isinstance(m[k], bool):
                raise _stop(path, "model.override must be true or false")
        elif not isinstance(m[k], str) or not m[k]:
            raise _stop(path, f"model.{k} must be a non-empty string")
    if m.get("override") and not raw["setup"].get("variant"):
        raise _stop(path, "model.override replaces a variant's answerer: name setup.variant (the standard's "
                          "answerer changes only with a deviation in the eval config)")
    if m.get("override") and "provider" in m:
        raise _stop(path, "model.override replaces the variant's API answerer (run.py --answerer); it does not take "
                          "an OpenRouter provider pin")
    o = _table(path, "[okg]", raw["okg"], "okg")
    if not isinstance(o["build_commit"], str) or not o["build_commit"]:
        raise _stop(path, 'okg.build_commit must be the okg commit, or "none" for a run without okg')
    for k in ("generation", "source_dir"):
        if k in o and (not isinstance(o[k], str) or not o[k]):
            raise _stop(path, f"okg.{k} must be a non-empty string")
    if not isinstance(o.get("instructions_shown", False), bool):
        raise _stop(path, "okg.instructions_shown must be true or false")
    if "server" in o:
        sv = _table(path, "[okg.server]", o["server"], "okg.server")
        if ("start" in sv) == ("url" in sv):
            raise _stop(path, "okg.server needs either start (a command that starts one on the run's host) or url "
                              "(a server already running)")
        if "token_file" not in sv:
            raise _stop(path, "okg.server needs token_file (the mode-600 file with the server's bearer token)")
        if "start" in sv:
            _strings(path, "okg.server.start", sv["start"], empty_ok=False)
            for k in ("port", "pid_file", "stop_match"):
                if k not in sv:
                    raise _stop(path, f"okg.server with start needs {k}")
            if "{port}" not in sv["pid_file"] and "{run_dir}" not in sv["pid_file"]:
                raise _stop(path, "okg.server.pid_file must hold {port} or {run_dir}, so it names this run's server")
            if "tunnel_from" in sv:
                raise _stop(path, "okg.server.tunnel_from goes with url, not start")
            if "{source_dir}" in " ".join(sv["start"]) and "source_dir" not in o:
                raise _stop(path, "okg.server.start uses {source_dir}: set okg.source_dir")
        else:
            if not isinstance(sv["url"], str) or not re.fullmatch(r"https?://[^\s/]+(/\S*)?", sv["url"]):
                raise _stop(path, "okg.server.url must be an http(s) URL")
        if "port" in sv and (isinstance(sv["port"], bool) or not isinstance(sv["port"], int)
                             or not 1024 <= sv["port"] <= 65535):
            raise _stop(path, "okg.server.port must be a port from 1024 to 65535")
        for k in ("pid_file", "stop_match", "tunnel_from", "token_file"):
            if k in sv and (not isinstance(sv[k], str) or not sv[k]):
                raise _stop(path, f"okg.server.{k} must be a non-empty string")
        for k in ("expect_tools_sha256", "expect_instructions_sha256"):
            if k in sv and (not isinstance(sv[k], str) or not _HEX64.fullmatch(sv[k])):
                raise _stop(path, f"okg.server.{k} must be a 64-hex sha256 (of served-tools.json or "
                                  "served-instructions.txt, as setup.json records them)")
        for t in sv.get("start", []) + [sv.get("pid_file", "")]:
            _placeholders(path, "okg.server", t)
    if o.get("generation") == "from-server" and "server" not in o:
        raise _stop(path, 'okg.generation "from-server" needs [okg.server]')
    if "graph" in o:
        g = _table(path, "[okg.graph]", o["graph"], "okg.graph")
        for k in ("python", "dsn_file"):
            if not isinstance(g.get(k), str) or not g[k].startswith("/"):
                raise _stop(path, f"okg.graph.{k} must be an absolute path on the run's host (python: one with "
                                  "psycopg; dsn_file: a mode-600 file holding the graph database's read-only DSN)")
        if not o.get("generation") or o["generation"] == "from-server":
            raise _stop(path, "[okg.graph] checks the latest published generation against okg.generation: name the "
                              "generation id there")
    if "server" in o and "generation" not in o:
        raise _stop(path, 'a run on an okg server must name okg.generation (an id, or "from-server")')
    if "cli" in o:
        c = _table(path, "[okg.cli]", o["cli"], "okg.cli")
        for k in ("python", "src", "deployment_dir", "dsn_file"):
            if k not in c:
                raise _stop(path, f"okg.cli needs {k}")
        for k, v in c.items():
            if k == "pythonpath":
                _strings(path, "okg.cli.pythonpath", v)
            elif k == "parallel":
                if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 16:
                    raise _stop(path, "okg.cli.parallel must be a whole number from 1 to 16")
            elif not isinstance(v, str) or not v:
                raise _stop(path, f"okg.cli.{k} must be a non-empty string")
    if ("server" in o or "cli" in o) and o["build_commit"] == "none":
        raise _stop(path, "a run that reads okg must name okg.build_commit")
    sidecars = raw.get("sidecars", [])
    if not isinstance(sidecars, list):
        raise _stop(path, "sidecars must be a list of tables ([[sidecars]])")
    names = set()
    for sc in sidecars:
        _table(path, "[[sidecars]]", sc, "sidecar")
        if not isinstance(sc["name"], str) or not _SET.fullmatch(sc["name"]) or sc["name"] in names:
            raise _stop(path, "each sidecar needs its own short name")
        names.add(sc["name"])
        _strings(path, f"sidecar {sc['name']} command", sc["command"], empty_ok=False)
        if isinstance(sc["port_from"], bool) or not isinstance(sc["port_from"], int) \
                or not 1024 <= sc["port_from"] <= 65000:
            raise _stop(path, f"sidecar {sc['name']} port_from must be a port from 1024 to 65000")
        env = sc.get("env", {})
        _env(path, f"sidecar {sc['name']} env", env)
        for t in sc["command"] + list(env.values()) + [sc.get("cwd", "")]:
            _placeholders(path, f"sidecar {sc['name']}", t)
    _env(path, "[env]", raw.get("env", {}))
    for t in raw.get("env", {}).values():
        _placeholders(path, "[env]", t)
    r = _table(path, "[resume]", raw.get("resume", {}), "resume")
    if "tries" in r and (isinstance(r["tries"], bool) or not isinstance(r["tries"], int) or not 1 <= r["tries"] <= 20):
        raise _stop(path, "resume.tries must be a whole number from 1 to 20")
    if "wait_s" in r and (isinstance(r["wait_s"], bool) or not isinstance(r["wait_s"], (int, float))
                          or not 0 <= r["wait_s"] <= 3600):
        raise _stop(path, "resume.wait_s must be seconds from 0 to 3600")
    if "judge" in raw:
        if isinstance(raw["judge"], dict) and set(raw["judge"]) & set(JUDGE_OWNED):
            raise _stop(path, f"[judge] sets {sorted(set(raw['judge']) & set(JUDGE_OWNED))}, which the eval config "
                              "owns (score.py runs with its --config): change them there, in a variant")
        j = _table(path, "[judge]", raw["judge"], "judge")
        if isinstance(j.get("passes", 2), bool) or j.get("passes", 2) not in (1, 2, 3):
            raise _stop(path, "judge.passes must be 1, 2 or 3")
        for k in ("parallel", "attempts_parallel"):
            if not isinstance(j.get(k, True), bool):
                raise _stop(path, f"judge.{k} must be true or false")
        for k in ("scores",):
            if k in j and (not isinstance(j[k], str) or not j[k]):
                raise _stop(path, f"judge.{k} must be a non-empty string")


def _env(path, where: str, env: Any) -> None:
    if not isinstance(env, dict):
        raise _stop(path, f"{where} must be a table")
    for k, v in env.items():
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", k):
            raise _stop(path, f"{where}: {k!r} is not an environment name")
        if SECRET_ENV.search(k) and not k.endswith("_FILE"):
            raise _stop(path, f"{where}: {k} would carry a secret's value; give the file that holds it (a *_FILE name)")
        if not isinstance(v, str):
            raise _stop(path, f"{where} {k} must be a string")


# ---- the hosts file -----------------------------------------------------------------------------------------------

HOST_KEYS = {"ssh", "work", "python", "launcher", "timed_runs", "max_runs"}


@dataclass(frozen=True)
class Host:
    name: str
    ssh: str            # "" = the host the launcher runs on
    work: str
    python: str
    launcher: str
    timed_runs: int = 1
    max_runs: int = 3

    @property
    def local(self) -> bool:
        return not self.ssh


def load_hosts(path: str | Path) -> dict[str, Host]:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"hosts file: no file at {path}")
    try:
        raw = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise SystemExit(f"hosts file {path.name}: not TOML ({e})") from None
    if raw.get("schema") != HOSTS_SCHEMA or set(raw) - {"schema", "hosts"} or not isinstance(raw.get("hosts"), dict) \
            or not raw["hosts"]:
        raise SystemExit(f"hosts file {path.name}: schema = {HOSTS_SCHEMA!r} and one [hosts.<name>] table per host")
    out = {}
    for name, t in raw["hosts"].items():
        where = f"hosts file {path.name} [hosts.{name}]"
        if name == "any" or not _NAME.fullmatch(name):
            raise SystemExit(f"{where}: a host name is a short id other than 'any'")
        if not isinstance(t, dict) or set(t) - HOST_KEYS or not {"work", "python", "launcher"} <= set(t):
            raise SystemExit(f"{where}: keys {sorted(HOST_KEYS)}; work, python and launcher are required")
        for k in ("ssh", "work", "python", "launcher"):
            if k in t and not isinstance(t[k], str):
                raise SystemExit(f"{where}: {k} must be a string")
        for k in ("work", "python", "launcher"):
            if not t[k].startswith("/"):
                raise SystemExit(f"{where}: {k} must be an absolute path on that host")
        for k, lo in (("timed_runs", 0), ("max_runs", 1)):
            if k in t and (isinstance(t[k], bool) or not isinstance(t[k], int) or not lo <= t[k] <= 16):
                raise SystemExit(f"{where}: {k} must be a whole number from {lo} to 16")
        out[name] = Host(name=name, ssh=t.get("ssh", ""), work=t["work"], python=t["python"], launcher=t["launcher"],
                         timed_runs=t.get("timed_runs", 1), max_runs=t.get("max_runs", 3))
    if sum(h.local for h in out.values()) > 1:
        raise SystemExit(f"hosts file {path.name}: at most one host without ssh (the launcher's own)")
    return out


# ---- per-try timing from records.jsonl ----------------------------------------------------------------------------

def try_timing(rec: dict) -> dict:
    """One try's wall, tool and model seconds. Tool = sum of call `ms`; model = sum of llm turn `ms`. A turn with
    no time (agent backends) makes model seconds unknown (None), never 0; calls marked ms_unknown are counted."""
    a = rec.get("answer") or {}
    calls, turns = a.get("calls") or [], a.get("llm_turns") or []
    unknown_calls = sum(1 for c in calls if c.get("ms_unknown") or c.get("ms") is None)
    # an untimed call makes the sum unknown (never a smaller number shown as exact)
    tool_ms = None if unknown_calls else sum((c.get("ms") or 0) for c in calls)
    # no turns at all (a try that failed before the model answered) is unknown model time too, never 0
    model_known = bool(turns) and all(isinstance(t.get("ms"), (int, float)) for t in turns)
    model_ms = sum(t["ms"] for t in turns) if model_known else None
    wall = a.get("wall_ms")
    return {"qid": rec.get("qid"), "attempt": rec.get("attempt"), "stopped": a.get("stopped"),
            "wall_s": None if wall is None else round(wall / 1000, 2),
            "tool_s": None if tool_ms is None else round(tool_ms / 1000, 2), "tool_calls": len(calls),
            "tool_calls_untimed": unknown_calls,
            "model_s": None if model_ms is None else round(model_ms / 1000, 2), "model_turns": len(turns)}


def _stats(xs: list[float]) -> dict | None:
    if not xs:
        return None
    return {"mean": round(statistics.mean(xs), 2), "median": round(statistics.median(xs), 2),
            "sum": round(sum(xs), 2), "n": len(xs)}


def timing_summary(records_path: str | Path) -> dict:
    """Per-try timing of a records file and its summary. The last record of a (qid, attempt) wins, as on resume."""
    by_key: dict = {}
    torn = 0
    for r in json_lines(records_path):
        if r is None:
            torn += 1
        else:
            by_key[(r.get("qid"), r.get("attempt"))] = try_timing(r)
    tries = list(by_key.values())
    model = [t["model_s"] for t in tries if t["model_s"] is not None]
    tool = [t["tool_s"] for t in tries if t["tool_s"] is not None]
    return {"tries": len(tries), "wall_s": _stats([t["wall_s"] for t in tries if t["wall_s"] is not None]),
            "tool_s": _stats(tool), "tool_s_unknown_tries": len(tries) - len(tool), "model_s": _stats(model),
            "model_s_unknown_tries": len(tries) - len(model), "unreadable_lines": torn,
            "tool_calls_untimed": sum(t["tool_calls_untimed"] for t in tries), "per_try": tries}


def json_lines(path: str | Path):
    """The JSON objects of a JSON-lines file, None for a line that does not parse (a torn last line of a process
    killed mid-write); no file: nothing."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(errors="replace").splitlines():
        if line.strip():
            try:
                yield json.loads(line)
            except ValueError:
                yield None


def harness_digest(harness_dir: str | Path, eval_dir: str | Path | None = None) -> str:
    """sha256 over the harness copy's eval code (eval/golden-bench/*.py and prompts) and, when given, the files
    directly in the eval config's folder (its prompt and tool files), name and content."""
    root = Path(harness_dir) / "eval" / "golden-bench"
    h = hashlib.sha256()
    files = [(str(f.relative_to(root)), f) for f in sorted(list(root.glob("*.py")) + list((root / "prompts").glob("*")))]
    if eval_dir is not None:
        files += [(f"eval-config-folder/{f.name}", f) for f in sorted(Path(eval_dir).glob("*"))]
    for name, f in files:
        if f.is_file():
            h.update(f"{name}\t{hashlib.sha256(f.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()
