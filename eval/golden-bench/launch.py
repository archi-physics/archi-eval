"""Launch eval runs from run configs, across hosts.

    launch.py check  [--hosts H] RUN.toml...           validate the configs (and the hosts file); start nothing
    launch.py run    --hosts H [--poll S] RUN.toml...  place, start and follow the runs; resume by running it again
    launch.py status --hosts H                         the last state of every run this launcher knows
    launch.py manifest --hosts H --set SET             the scoreboard manifest of a question set, from the index
    launch.py job    CONFIG --work W --host-name N     (started by `run` on the run's host) one run, then its judging
    launch.py job-status RUN_DIR OFFSET                (used by `run`) the job's state and its new events

`run` runs on one host (the hosts file's host without `ssh`) and reaches the others with ssh. Layout on every host,
under the host's `work` folder:

    runs/<name>/   config-<sha12>.toml, config.sha256, job.lock, status.json, events.jsonl, launch.json, logs/,
                   private/<name>/records.jsonl (run.py's private dir), <name>.json (run.py's --out),
                   and for a variant with okg_deployment: deploy/<deployment>/, served/, setup.json, setup.txt
    judge/<name>.<set>.<pass>/a<n>/   score.py's private dir per try number (rows.jsonl, summary.json)
    results/index.jsonl, results/manifest-<set>.json   (the launcher's host only)
    state/<name>.json, launch.log                      (the launcher's host only)

run-examples/ holds an example run config and hosts file.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import runcfg

TERMINAL = ("done", "failed", "refused", "stopped")
#: Polls without a status before a job counts as lost (reported; its slot released).
LOST_AFTER_POLLS = 10
#: Seconds an okg server this job started gets to stop on SIGTERM before SIGKILL.
SERVER_STOP_WAIT_S = 60.0
#: Seconds a started server's pid may take to show stop_match in its command line (it may still be exec-ing).
PID_CMDLINE_WAIT_S = 10.0
#: Seconds a job waits for its run folder's lock before it refuses (a status probe holds it only briefly).
LOCK_WAIT_S = 10.0
#: Phases in which a timed run holds its host's timed slot (judging does not).
TIMED_PHASES = ("dispatched", "preflight", "starting", "answering", "resuming")
LOAD_SAMPLE_S = 30.0


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_avg() -> list[float] | None:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def top_cpu(n: int = 8) -> list[dict] | None:
    """The busiest processes on this host: command name and CPU share only (never arguments, which can hold paths
    or secrets of other users)."""
    for argv in (["ps", "-eo", "pcpu=,comm=", "--sort=-pcpu"], ["ps", "-Ao", "pcpu=,comm=", "-r"]):
        try:
            out = subprocess.run(argv, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if out.returncode != 0:
            continue
        rows = []
        for line in out.stdout.splitlines()[:n]:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                try:
                    rows.append({"cpu": float(parts[0]), "command": Path(parts[1]).name[:40]})
                except ValueError:
                    pass
        return rows
    return None


def listening(port: int, host: str = "127.0.0.1") -> bool:
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def free_port(start: int, *, span: int = 200) -> int:
    for port in range(start, start + span):
        if listening(port):
            continue
        with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise SystemExit(f"no free port from {start} to {start + span - 1}")


def wait_until(check: Callable[[], bool], timeout_s: float, step_s: float = 1.0) -> bool:
    end = time.monotonic() + timeout_s
    while True:
        if check():
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(step_s)


def write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str) + "\n")
    os.replace(tmp, path)


# ---- one run on its host (launch.py job) --------------------------------------------------------------------------

#: Run inside the run's harness copy: the eval config with the variant applied, as run.py will see it. Prints JSON.
RESOLVE_PY = r'''
import json, sys
import cases, eval_config
cfg = eval_config.load(sys.argv[1])
if sys.argv[2]:
    cfg = cfg.with_variant(sys.argv[2])
gs = cfg.raw["golden_set"]
bundle = cfg.host_path(gs["path"])
loader = cfg.loader()
s = cfg.settings
print(json.dumps({"eval": cfg.raw["eval"], "eval_config_sha256": cfg.sha256, "variant_arm": cfg.variant_arm,
                  "facts_judge": s["facts_judge"], "quality_judges": s["quality_judges"],
                  "score_budget_usd": cfg.raw["spend"]["score_budget_usd"],
                  "run_cap_usd": cfg.raw["spend"]["run_cap_usd"],
                  "model": s["answerer"]["model"], "effort": s["answerer"]["reasoning_effort"],
                  "backend": s["backend"], "judge": cfg.raw["answer"].get("judge", "inline"),
                  "bundle": bundle, "loader": loader, "loader_name": gs["loader"],
                  "bundle_sha256": cases.digest(cases.load_adapter(loader), bundle),
                  "system_prompt": cfg.host_path(cfg.raw["answer"]["system_prompt"]),
                  "live_tools": cfg.host_path(cfg.raw["answer"].get("live_tools")),
                  "okg_tools": s["okg_tools"], "okg_server": cfg.okg_server, "judge_block": cfg.judge,
                  "variant": (cfg.variant or {}).get("name")}))
'''

#: Run with the harness Python (it has mcp): what an okg server serves, saved verbatim: served-tools.json (name,
#: description, inputSchema of every tool, sorted by name, json indent 1, sorted keys) and served-instructions.txt.
#: Prints JSON.
SERVED_PY = r'''
import asyncio, hashlib, json, sys
from pathlib import Path
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client as shc
url, tok, out = sys.argv[1], open(sys.argv[2]).read().strip(), Path(sys.argv[3])
async def main():
    async with shc(url, headers={"Authorization": "Bearer " + tok}, timeout=60, sse_read_timeout=200) as (r, w, _):
        async with ClientSession(r, w) as s:
            init = await s.initialize()
            ins = init.instructions or ""
            tools = (await s.list_tools()).tools
    rows = [{"name": t.name, "description": t.description or "", "inputSchema": t.inputSchema}
            for t in sorted(tools, key=lambda t: t.name)]
    tj = json.dumps(rows, indent=1, sort_keys=True).encode()
    out.mkdir(parents=True, exist_ok=True)
    (out / "served-tools.json").write_bytes(tj)
    (out / "served-instructions.txt").write_bytes(ins.encode())
    print(json.dumps({"tools": [r["name"] for r in rows], "tools_sha256": hashlib.sha256(tj).hexdigest(),
                      "instructions_sha256": hashlib.sha256(ins.encode()).hexdigest(),
                      "instructions_chars": len(ins)}))
asyncio.run(main())
'''

#: Run with okg.graph.python (it has psycopg): the latest published generation in the graph database, read with the
#: read-only DSN from a file. Prints JSON.
GRAPH_PY = r'''
import json, sys
import psycopg
dsn = open(sys.argv[1]).read().strip()
with psycopg.connect(dsn, connect_timeout=20) as c:
    rows = c.execute("select id, published_at from okg.v_generations where status = 'published' "
                     "order by published_at").fetchall()
print(json.dumps({"latest": str(rows[-1][0]) if rows else None,
                  "published_at": str(rows[-1][1]) if rows else None, "published": len(rows)}))
'''

#: Run with the harness Python: the generation an okg server serves, from its search reply (as fixedgraph-run.sh).
GENERATION_PY = r'''
import asyncio, re, sys
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client as shc
url, tok = sys.argv[1], open(sys.argv[2]).read().strip()
async def main():
    async with shc(url, headers={"Authorization": "Bearer " + tok}) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            res = await s.call_tool("search", {"query": "transfer", "limit": 1})
            t = "\n".join(getattr(c, "text", "") for c in res.content)
            m = re.search(r"generation (okg:[^\s|]+)", t)
            print(m.group(1) if m else "")
asyncio.run(main())
'''


class Refused(Exception):
    """The run cannot start as configured; nothing was answered."""


# ---- the okg server's deployment, built from the variant -----------------------------------------------------------

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tree_digest(root: Path) -> str:
    """sha256 over every file under `root`: relative path and content sha256, sorted by path."""
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(f"{f.relative_to(root).as_posix()}\t{_sha256(f.read_bytes())}\n".encode())
    return h.hexdigest()


def set_served(text: str, served: list[str]) -> str:
    """deployment.yaml's text with agent_surface.served replaced by `served` (one `  - name` line each, in order),
    every other byte unchanged. The block must be the plain form okg writes (`agent_surface:` at the top level,
    `  served:` and its `  - name` items); anything else is refused, never guessed."""
    lines = text.splitlines(keepends=True)
    try:
        top = next(i for i, x in enumerate(lines) if x.rstrip("\n") == "agent_surface:")
    except StopIteration:
        raise Refused("the deployment has no top-level `agent_surface:` block, so its served tools cannot be "
                      "set") from None
    end = next((i for i in range(top + 1, len(lines)) if lines[i].strip() and not lines[i].startswith((" ", "#"))),
               len(lines))
    at = [i for i in range(top + 1, end) if lines[i].rstrip("\n") == "  served:"]
    if len(at) != 1:
        raise Refused("agent_surface has no single plain `  served:` list, so its served tools cannot be set")
    i = at[0] + 1
    j = i
    while j < end and re.fullmatch(r"  - [A-Za-z0-9_.-]+\n?", lines[j]):
        j += 1
    if j == i or (j < end and lines[j].startswith("  - ")):
        raise Refused("agent_surface.served is not a plain list of tool names, so it cannot be set")
    return "".join(lines[:i] + [f"  - {t}\n" for t in served] + lines[j:])


def prepare_deployment(src: Path, dest_root: Path, served: list[str], guidance: Path | None) -> dict:
    """A copy of deployment folder `src` under `dest_root/<name>` (name = deployment.yaml's `name:`), with
    agent_surface.served set to `served` and, when `guidance` is given, its agent_surface.instructions file holding
    that file's bytes. `dest_root` is the run's own: an earlier copy there is replaced. Returns what was built:
    paths, the served list, the instructions file's sha256 and size, and the digests of the source and the copy."""
    import yaml  # requirements.txt; also checks the edit below

    src = Path(src)
    text = (src / "deployment.yaml").read_text(encoding="utf-8")
    m = re.search(r"^name:\s*([A-Za-z0-9][A-Za-z0-9_.-]*)\s*$", text, re.M)
    if not m:
        raise Refused(f"{src}/deployment.yaml has no plain top-level `name:`")
    name = m.group(1)
    new = set_served(text, served)
    surface = (yaml.safe_load(new) or {}).get("agent_surface") or {}
    if surface.get("served") != list(served) or yaml.safe_load(new).get("name") != name:
        raise Refused("the served-tools edit did not give agent_surface.served the variant's okg_tools")
    instr = surface.get("instructions")
    if instr is not None and (not isinstance(instr, str) or Path(instr).is_absolute() or ".." in Path(instr).parts):
        raise Refused(f"agent_surface.instructions {instr!r} is not a file inside the deployment folder")
    if guidance is not None and not instr:
        raise Refused("the variant sets okg_guidance but the deployment names no agent_surface.instructions file")
    dest_root = Path(dest_root)
    dest = dest_root / name
    if dest.exists():
        shutil.rmtree(dest)
    dest_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest, symlinks=False)
    (dest / "deployment.yaml").write_text(new, encoding="utf-8")
    if guidance is not None:
        (dest / instr).write_bytes(Path(guidance).read_bytes())
    ib = (dest / instr).read_bytes() if instr and (dest / instr).is_file() else None
    return {"source": str(src), "source_tree_sha256": tree_digest(src), "copy": str(dest),
            "deployments_dir": str(dest_root), "name": name, "served": list(served),
            "served_edit": "unchanged" if new == text else "set",
            "guidance": None if guidance is None else str(guidance),
            "instructions_file": instr, "instructions_sha256": None if ib is None else _sha256(ib),
            "instructions_bytes": None if ib is None else len(ib),
            "deployment_yaml_sha256": _sha256(new.encode()), "copy_tree_sha256": tree_digest(dest)}


def _json_of(argv: list[str], timeout_s: float, what: str) -> dict:
    """The JSON object a helper script prints last; a failure, a timeout or other output is a refusal."""
    try:
        res = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, cwd="/tmp")
    except subprocess.TimeoutExpired:
        raise Refused(f"{what} took more than {timeout_s:.0f} s") from None
    try:
        if res.returncode != 0:
            raise ValueError
        out = json.loads(res.stdout.strip().splitlines()[-1])
        if not isinstance(out, dict):
            raise ValueError
        return out
    except (ValueError, IndexError):
        raise Refused(f"{what} failed: {(res.stderr or res.stdout).strip()[-300:]}") from None


def okg_commit_of(source_dir: str) -> tuple[str | None, str]:
    """The okg commit of a source tree: a REV file in it or its parent (an exported tree), else `git rev-parse
    HEAD` in it. Returns (commit or None, where it came from)."""
    d = Path(source_dir)
    for f in (d / "REV", d.parent / "REV"):
        if f.is_file() and f.read_text().strip():
            return f.read_text().strip(), str(f)
    g = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True)
    if g.returncode == 0 and g.stdout.strip():
        dirty = subprocess.run(["git", "-C", str(d), "status", "--porcelain", "--", "."], capture_output=True,
                               text=True)
        if dirty.returncode != 0 or dirty.stdout.strip():
            return None, f"git checkout {d} has uncommitted changes, so it is not commit {g.stdout.strip()[:12]}"
        return g.stdout.strip(), f"git -C {d} rev-parse HEAD"
    return None, "no REV file and no git checkout"


class Job:
    """One run on this host: preflight, helpers, run.py with restarts, cleanup, judge passes. Every step is an event
    (events.jsonl) and the current state is status.json."""

    def __init__(self, cfg: runcfg.RunConfig, work: str | Path, host_name: str, *,
                 sleep: Callable[[float], None] = time.sleep):
        self.cfg, self.work, self.host = cfg, Path(work), host_name
        self.dir = self.work / "runs" / cfg.name
        self.sleep = sleep
        self.status: dict = {}
        self.started: list[tuple[str, Any]] = []   # what this job started, stopped in reverse order
        self.env: dict[str, str] = {}
        self.record: dict = {}
        self._loads: list[list[float]] = []
        self._stop_sampling = threading.Event()
        self._child: subprocess.Popen | None = None
        self._judges: list[subprocess.Popen] = []
        self._lock = None
        self.quiet = False   # --preflight-only: write no event and no status
        self.plan: dict | None = None            # preflight's plan (the eval config as resolved)
        self._source_commit: dict | None = None  # the okg source tree's commit, when a variant defines the server

    # -- events --------------------------------------------------------------------------------------------------
    def event(self, kind: str, detail: str = "", **status) -> None:
        if self.quiet:
            print(f"{kind} {detail}".rstrip(), file=sys.stderr)
            return
        line = {"t": now(), "event": kind, "detail": detail}
        with open(self.dir / "events.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        self.status.update(status, last_event=kind, updated=line["t"])
        write_json(self.dir / "status.json", self.status)

    # -- the run ------------------------------------------------------------------------------------------------
    def run(self, *, preflight_only: bool = False) -> int:
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)
        (self.dir / "logs").mkdir(exist_ok=True)
        self._lock = open(self.dir / "job.lock", "a")
        if not _flock_within(self._lock, LOCK_WAIT_S):  # the launcher's status probe holds it for a moment
            print(f"REFUSED: another job holds {self.dir}/job.lock", file=sys.stderr)
            return 3
        sha_file = self.dir / "config.sha256"
        if sha_file.is_file() and sha_file.read_text().strip() != self.cfg.sha256:
            print(f"REFUSED: {self.dir} belongs to another run config (sha256 {sha_file.read_text().strip()[:12]}); "
                  "give this config another name", file=sys.stderr)
            return 3
        old = json.loads((self.dir / "status.json").read_text()) if (self.dir / "status.json").is_file() else {}
        self.quiet = preflight_only
        self.status = {"name": self.cfg.name, "host": self.host, "config_sha256": self.cfg.sha256,
                       "timed": self.cfg.timed, "phase": "preflight", "pid": os.getpid(),
                       "job_starts": old.get("job_starts", 0) + (0 if preflight_only else 1)}
        if (self.dir / "launch.json").is_file():
            self.record = json.loads((self.dir / "launch.json").read_text())
        main = threading.current_thread() is threading.main_thread()  # a job run in a thread (tests) has no handler
        prev = signal.signal(signal.SIGTERM, self._on_term) if main else None
        try:
            self.event("preflight", f"host {self.host}, load {load_avg()}", phase="preflight")
            plan = self.preflight()
            self.plan = plan
            if preflight_only:
                print(json.dumps(plan, indent=1))
                return 0
            sha_file.write_text(self.cfg.sha256 + "\n")
            self.record.update(self.static_record(plan))
            self.check_pins({"eval_config_sha256": plan["eval"]["eval_config_sha256"],
                             "harness_digest": self.record["harness"]["digest"],
                             "bundle_sha256": plan["eval"]["bundle_sha256"]})
            ok = True
            if self.record.get("run", {}).get("done"):
                self.event("answering-skipped", "run.py already finished for this config")
            else:
                ok = self.answer(plan)
            if ok and self.cfg.judge:
                ok = self.judge(plan)
            final = "done" if ok else "failed"
            self.event(final, "", phase=final)
            return 0 if ok else 1
        except (Refused, SystemExit) as e:
            self.event("refused", str(e), phase="refused")
            return 3
        except _Terminated:
            self.event("stopped", "the job was stopped (SIGTERM); run.py resumes on the next start", phase="stopped")
            return 4
        except Exception as e:  # a launcher bug: say so in the status, then fail loudly
            self.event("failed", f"launcher error {type(e).__name__}: {str(e)[:300]}", phase="failed")
            raise
        finally:
            self._cleanup()
            if self.record and not preflight_only:
                write_json(self.dir / "launch.json", self.record)
            if main:
                signal.signal(signal.SIGTERM, prev)

    def check_pins(self, now_values: dict) -> None:
        """A resumed run must answer and be judged with what its first start used: refuse a changed eval config,
        harness code, question set or okg generation (their first values are kept in launch.json `pinned`)."""
        pins = self.record.setdefault("pinned", {})
        changed = [f"{k} {str(pins[k])[:16]} -> {str(v)[:16]}" for k, v in now_values.items()
                   if pins.get(k) is not None and pins[k] != v]
        if changed:
            raise Refused("this run's tries were made with other inputs than now: " + "; ".join(changed)
                          + ". Give the run a new name, or restore the inputs")
        for k, v in now_values.items():
            pins.setdefault(k, v)
        if not self.quiet:  # kept at once: a job killed during its first run.py start must not lose them
            write_json(self.dir / "launch.json", self.record)

    def _on_term(self, signum, frame):
        raise _Terminated()

    def _hpath(self, p: str) -> str:
        return p if p.startswith("/") else str(Path(self.cfg.raw["harness"]["dir"]) / p)

    def _values(self, **more) -> dict:
        o = self.cfg.raw["okg"]
        return {"run_dir": str(self.dir), "harness": self.cfg.raw["harness"]["dir"], "name": self.cfg.name,
                "work": str(self.work), "source_dir": o.get("source_dir"), **more}

    def python(self) -> str:
        return self.cfg.raw["harness"].get("python") or sys.executable

    def preflight(self) -> dict:
        r = self.cfg.raw
        harness = Path(r["harness"]["dir"])
        gb = harness / "eval" / "golden-bench"
        if not (gb / "run.py").is_file():
            raise Refused(f"no eval/golden-bench/run.py in harness.dir {harness}")
        paths = {"model.key_file": r["model"].get("key_file"),
                 "setup.corpus": r["setup"].get("corpus"), "okg.source_dir": r["okg"].get("source_dir"),
                 "okg.server.token_file": (self.cfg.server or {}).get("token_file")}
        for i, b in enumerate(r["setup"].get("sandbox_binds", [])):
            paths[f"setup.sandbox_binds[{i}]"] = b
        for k, v in (r["okg"].get("cli") or {}).items():
            if k in ("python", "src", "deployment_dir", "dsn_file", "entry"):
                paths[f"okg.cli.{k}"] = v
        for k, v in (r["okg"].get("graph") or {}).items():
            paths[f"okg.graph.{k}"] = v
        missing = [f"{k} {v}" for k, v in paths.items() if v and not Path(v).exists()]
        if missing:
            raise Refused(f"missing on host {self.host}: {'; '.join(missing)}")
        run_py = (gb / "run.py").read_text()
        if r["model"].get("provider") and '"--provider"' not in run_py:
            raise Refused("model.provider is set but this harness copy's run.py has no --provider flag (use a "
                          "harness copy that has it)")
        if "parallel" in (r["okg"].get("cli") or {}) and '"--okg-cli-parallel"' not in run_py:
            raise Refused("okg.cli.parallel is set but this harness copy's run.py has no --okg-cli-parallel flag")
        self.env = self._base_env()
        res = subprocess.run([self.python(), "-c", RESOLVE_PY, self._hpath(r["setup"]["eval_config"]),
                              r["setup"].get("variant", "")], cwd=gb, env={**self.env, "PYTHONPATH": str(gb)},
                             capture_output=True, text=True, timeout=300)
        if res.returncode != 0:
            raise Refused(f"the eval config does not load: {(res.stderr or res.stdout).strip()[-400:]}")
        ev = json.loads(res.stdout.strip().splitlines()[-1])
        m = r["model"]
        same = ev["model"] == m["name"] and ev["effort"] == m["effort"]
        if m.get("override") and same:
            raise Refused(f"model.override is set but {m['name']} {m['effort']} is the variant's own answerer: drop "
                          "override")
        if m.get("override") and '"--answerer"' not in (gb / "eval_config.py").read_text():
            raise Refused("model.override is set but this harness copy's eval_config.py has no --answerer override")
        if not same and not m.get("override"):
            raise Refused(f"model {m['name']} {m['effort']} in the run config, but the eval config's setup answers "
                          f"with {ev['model']} {ev['effort']}: fix one of them, or set model.override = true to "
                          "answer with the run config's model (recorded as an answerer override)")
        if ev["bundle_sha256"] != r["questions"]["sha256"]:
            raise Refused(f"the eval config's question set has sha256 {str(ev['bundle_sha256'])[:16]}..., the run "
                          f"config pins {r['questions']['sha256'][:16]}...")
        self.check_paid_judges(ev)
        arm = r["setup"].get("arm") or ev["variant_arm"]
        if self.cfg.server and not arm:
            raise Refused("the run reads an okg server but names no arm (setup.arm, or a variant that sets one)")
        if ev.get("okg_server"):
            self.check_server_setup(ev)
        return {"eval": ev, "arm": arm or "okg", "harness": str(harness), "python": self.python()}

    def check_server_setup(self, ev: dict) -> None:
        """A variant that says what its okg server serves (okg_deployment) is run only on a
        server this job starts from that deployment, at a checked generation and okg commit."""
        o, sv = self.cfg.raw["okg"], self.cfg.server or {}
        v = ev.get("variant")
        srv = ev["okg_server"]
        if not (Path(srv["okg_deployment"]) / "deployment.yaml").is_file():
            raise Refused(f"variant {v}: okg_deployment {srv['okg_deployment']} has no deployment.yaml")
        if srv.get("okg_guidance") and not Path(srv["okg_guidance"]).is_file():
            raise Refused(f"variant {v}: okg_guidance {srv['okg_guidance']} does not exist")
        if "start" not in sv:
            raise Refused(f"variant {v} defines its okg server's deployment (okg_deployment): the run config must "
                          "start the server ([okg.server] start), so the job can build that deployment")
        if "graph" not in o:
            raise Refused(f"variant {v} serves a fixed graph: add [okg.graph] (python, dsn_file) so the job checks "
                          "the latest published generation against okg.generation before the server starts")
        if not o.get("source_dir"):
            raise Refused(f"variant {v}: set okg.source_dir (the okg source tree the server runs) so the job can "
                          "check its commit against okg.build_commit")
        rev, where = okg_commit_of(o["source_dir"])
        bc = o["build_commit"]
        if rev is None or len(bc) < 7 or not rev.startswith(bc):
            raise Refused(f"okg.build_commit {bc} does not match the okg source tree's commit {rev} ({where})")
        self._source_commit = {"commit": rev, "from": where}

    def paid_judges(self, ev: dict) -> list[str]:
        """The judges this run would call through OpenRouter (paid): the facts judge when run.py judges inline,
        and, for the scores the run config asks score.py for, the facts and support judge and the quality panel."""
        paid = []
        fj = ev["facts_judge"]
        if ev["judge"] == "inline" and fj["backend"] == "openrouter":
            paid.append(f"{fj['name']} (run.py, inline facts)")
        j = self.cfg.judge
        if j:
            scores = set(j.get("scores", "facts,citations,quality").split(","))
            if scores & {"facts", "support"} and fj["backend"] == "openrouter" and ev["judge"] != "inline":
                paid.append(f"{fj['name']} (facts)")
            if "quality" in scores:
                paid += [f"{q['name']} (quality)" for q in ev["quality_judges"] if q["backend"] == "openrouter"]
        return paid

    def check_paid_judges(self, ev: dict) -> None:
        """No paid judge without an explicit budget. The top-level allow_paid_usd must cover the cap each paid
        path spends under (the run config cannot change either cap): run.py's inline facts judge spends from the
        eval config's run_cap_usd, score.py's paid judges from its score_budget_usd. allow_paid_usd turns no
        judging on; [judge] alone decides whether score.py runs."""
        paid = self.paid_judges(ev)
        self.record["paid_judges"] = paid
        if not paid:
            return
        caps = {}
        if any("(run.py, inline facts)" in x for x in paid):
            caps["run_cap_usd (inline facts judge)"] = ev["run_cap_usd"]
        if any("(run.py, inline facts)" not in x for x in paid):
            caps["score_budget_usd (score.py judges)"] = ev["score_budget_usd"]
        need = max(caps.values())
        allow = self.cfg.raw.get("allow_paid_usd")
        self.record["allow_paid_usd"] = allow
        what = ", ".join(f"{k} {v}" for k, v in caps.items())
        if allow is None:
            raise Refused(f"this run would call paid judge(s) through OpenRouter: {', '.join(paid)}. Set "
                          f"allow_paid_usd to at least {need} (the eval config's {what})")
        if allow < need:
            raise Refused(f"allow_paid_usd {allow} is below the eval config's {what}, which paid judges may spend")

    def _base_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for k, v in self.cfg.raw.get("env", {}).items():
            env[k] = runcfg.fill(v, self._values())
        if self.cfg.raw["model"].get("key_file"):
            env["OPENROUTER_KEY_FILE"] = self.cfg.raw["model"]["key_file"]
        return env

    def static_record(self, plan: dict) -> dict:
        r = self.cfg.raw
        harness = Path(plan["harness"])
        git = None
        if (harness / ".git").exists():
            g = subprocess.run(["git", "-C", str(harness), "rev-parse", "HEAD"], capture_output=True, text=True)
            d = subprocess.run(["git", "-C", str(harness), "status", "--porcelain", "--", "eval"], capture_output=True,
                               text=True)
            git = {"commit": g.stdout.strip() or None, "eval_dirty": bool(d.stdout.strip())}
        m = r["model"]
        ev = plan["eval"]
        return {"schema": runcfg.RESULT_SCHEMA, "name": self.cfg.name, "config_sha256": self.cfg.sha256,
                "config_file": self.cfg.path.name, "host": self.host, "note": r.get("note", ""),
                "timed": self.cfg.timed, "workers": r["workers"], "attempts": r["attempts"], "ids": r.get("ids", []),
                "set": self.cfg.set, "bundle_sha256": ev["bundle_sha256"],
                # a subset of the set (ids) is a partial run of it: the manifest says so
                "partial": bool(r.get("ids")),
                "harness": {"dir": plan["harness"], "label": r["harness"].get("label"),
                            "digest": runcfg.harness_digest(harness, Path(self._hpath(r["setup"]["eval_config"])).parent),
                            "git": git},
                "setup": {"eval": ev["eval"], "eval_config": r["setup"]["eval_config"],
                          "eval_config_sha256": ev["eval_config_sha256"], "variant": r["setup"].get("variant"),
                          "arm": plan["arm"], "backend": ev["backend"],
                          "extra_args": list(r["setup"].get("extra_args", []))},
                "model": {"name": m["name"], "effort": m["effort"],
                          "route": "openai-direct" if m["name"].startswith("openai-direct/") else "openrouter",
                          "provider": m.get("provider"), **({"override": True} if m.get("override") else {})},
                "dry_run": bool(r.get("dry_run")),
                "okg": {"build_commit": r["okg"]["build_commit"], "source_dir": r["okg"].get("source_dir"),
                        "source_commit": self._source_commit,
                        "generation": self.record.get("okg", {}).get("generation"),
                        "instructions_shown": r["okg"].get("instructions_shown", False),
                        "server": None if not self.cfg.server else (
                            "started" if "start" in self.cfg.server else
                            "tunnel" if "tunnel_from" in self.cfg.server else "existing"),
                        "cli": "cli" in r["okg"]},
                "paths": self.paths()}

    def paths(self, base: Path | None = None) -> dict:
        base = Path(base or self.work)
        d = base / "runs" / self.cfg.name
        return {"run_dir": str(d), "records": str(d / "private" / self.cfg.name / "records.jsonl"),
                "result": str(d / f"{self.cfg.name}.json"), "judge_root": str(base / "judge"),
                "judge_key": self.cfg.judge_key()}

    # -- helpers this job starts ----------------------------------------------------------------------------------
    def _spawn(self, argv: list[str], log: Path, *, cwd: str | None = None, env: dict | None = None) -> subprocess.Popen:
        f = open(log, "ab")
        try:
            return subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd,
                                    env=env or self.env, start_new_session=True)
        finally:
            f.close()

    def start_helpers(self) -> dict:
        """Sidecars, the ssh tunnel and the okg server; returns the run.py flags they decide."""
        flags: dict = {}
        for sc in self.cfg.raw.get("sidecars", []):
            with port_lock():  # no other job on this host picks a port until this sidecar listens on its own
                port = free_port(sc["port_from"])
                vals = self._values(port=port)
                argv = [runcfg.fill(t, vals) for t in sc["command"]]
                p = self._spawn(argv, self.dir / "logs" / f"sidecar-{sc['name']}.log",
                                cwd=runcfg.fill(sc.get("cwd", "{harness}"), vals))
                self.started.append(("process", p))
                if not _ready(p, port, sc.get("ready_s", 90)):
                    raise Refused(f"sidecar {sc['name']} is not listening on {port}, or exited (log "
                                  f"logs/sidecar-{sc['name']}.log)")
            for k, v in sc.get("env", {}).items():
                self.env[k] = runcfg.fill(v, vals)
            self.event("sidecar", f"{sc['name']} pid {p.pid} on :{port}")
        sv = self.cfg.server
        if sv:
            url = sv.get("url")
            if "tunnel_from" in sv:
                from urllib.parse import urlsplit, urlunsplit
                u = urlsplit(url)
                rport = u.port or (443 if u.scheme == "https" else 80)
                with port_lock():
                    lport = free_port(17000)
                    p = self._spawn(["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                                     "-o", "ServerAliveInterval=30", "-L",
                                     f"127.0.0.1:{lport}:{u.hostname}:{rport}", sv["tunnel_from"]],
                                    self.dir / "logs" / "tunnel.log")
                    self.started.append(("process", p))
                    if not _ready(p, lport, sv.get("ready_s", 60)):
                        raise Refused(f"ssh tunnel to {sv['tunnel_from']} did not open (log logs/tunnel.log)")
                url = urlunsplit((u.scheme, f"127.0.0.1:{lport}", u.path, u.query, u.fragment))
                self.event("tunnel", f"{sv['tunnel_from']} {u.hostname}:{rport} -> 127.0.0.1:{lport}")
            srv = (self.plan or {}).get("eval", {}).get("okg_server") if "start" in sv else None
            if "start" in sv:
                url = self.start_server(sv, self.build_server_setup(srv) if srv else None)
            flags["url"] = url
            gen = self.cfg.raw["okg"]["generation"]
            if gen == "from-server":
                gen = self.read_generation(url, sv["token_file"])
                if not gen:
                    raise Refused(f"could not read the generation from the okg server at {url}")
            self.check_pins({"generation": gen})
            flags["generation"] = gen
            self.record.setdefault("okg", {})["generation"] = gen
            self.event("generation", gen)
            if srv:
                self.record_served(url, sv["token_file"])
                self.write_setup_record()
        elif self.cfg.raw["okg"].get("generation"):
            self.check_pins({"generation": self.cfg.raw["okg"]["generation"]})
            flags["generation"] = self.cfg.raw["okg"]["generation"]
            self.record.setdefault("okg", {})["generation"] = flags["generation"]
        return flags

    def build_server_setup(self, srv: dict) -> dict:
        """The server's setup from the variant, before the server starts: the latest
        published generation must be okg.generation (okg.graph), and the variant's deployment is copied into the run
        folder with its served tools and guidance applied. Returns the environment the server start gets:
        OKG_DEPLOYMENTS_DIR and OKG_DEPLOYMENT (the copy) and OKG_MCP_TOOL_ALLOWLIST (the variant's okg_tools), and
        OKG_SOURCE_DIR (the checked okg source tree, which okg-serve.sh puts first on the server's PYTHONPATH)."""
        ev, o = self.plan["eval"], self.cfg.raw["okg"]
        info = self.read_graph()
        rec = self.record.setdefault("okg", {})
        rec["graph_check"] = {**info, "checked": now()}
        if info["latest"] != o["generation"]:
            raise Refused(f"the graph's latest published generation is {info['latest']} ({info['published']} "
                          f"published), not okg.generation {o['generation']}: the run would read another graph")
        self.event("graph-checked", f"latest published {info['latest']} at {info['published_at']}")
        dep = prepare_deployment(Path(srv["okg_deployment"]), self.dir / "deploy", list(ev["okg_tools"]),
                                 Path(srv["okg_guidance"]) if srv.get("okg_guidance") else None)
        self.check_pins({"deployment_sha256": dep["copy_tree_sha256"]})
        allow = ",".join(sorted(ev["okg_tools"]))
        rec["deployment"], rec["tool_allowlist"] = dep, allow
        self.event("okg-deployment", f"{dep['name']}: served {','.join(dep['served'])} ({dep['served_edit']}); "
                                     f"instructions {dep['instructions_file']} {dep['instructions_bytes']} bytes")
        return {"OKG_DEPLOYMENTS_DIR": dep["deployments_dir"], "OKG_DEPLOYMENT": dep["name"],
                "OKG_MCP_TOOL_ALLOWLIST": allow, "OKG_SOURCE_DIR": o["source_dir"]}

    def record_served(self, url: str, token_file: str) -> None:
        """Save what the started server serves (served/), refuse a tool list other than the variant's okg_tools,
        and pin the served text: a resume on a server that serves other text is refused."""
        ev = self.plan["eval"]
        info = self.read_served(url, token_file, self.dir / "served")
        if sorted(info["tools"]) != sorted(ev["okg_tools"]):
            raise Refused(f"the okg server serves {info['tools']}, but the variant offers {sorted(ev['okg_tools'])}")
        sv = self.cfg.server or {}
        for key, got, what in (("expect_tools_sha256", info["tools_sha256"], "tool list"),
                               ("expect_instructions_sha256", info["instructions_sha256"], "instructions")):
            if sv.get(key) and sv[key] != got:  # checked before the pin, so a bad start never becomes the pin
                raise Refused(f"the okg server's {what} has sha256 {got[:16]}..., not okg.server.{key} "
                              f"{sv[key][:16]}... (served/ holds what it served; a cold start can serve a dataset "
                              "card without its dates: restart and compare)")
        self.check_pins({"served_tools_sha256": info["tools_sha256"],
                         "served_instructions_sha256": info["instructions_sha256"]})
        self.record.setdefault("okg", {})["served"] = {**info, "tools_file": "served/served-tools.json",
                                                       "instructions_file": "served/served-instructions.txt"}
        self.event("okg-served", f"tools {','.join(info['tools'])} sha256 {info['tools_sha256'][:16]}; instructions "
                                 f"sha256 {info['instructions_sha256'][:16]}, {info['instructions_chars']} chars")

    def write_setup_record(self) -> None:
        """setup.json and setup.txt in the run folder (and launch.json `setup_record`): everything that defines this
        graph run."""
        r, ev, o = self.cfg.raw, self.plan["eval"], self.record["okg"]
        m, dep, sv = r["model"], o["deployment"], o["served"]
        prompt = Path(ev["system_prompt"])
        lt = ev.get("live_tools")
        live = None
        if lt:
            raw = Path(lt).read_bytes()
            live = {"file": lt, "sha256": _sha256(raw),
                    "endpoints": [e.get("name") for e in tomllib.loads(raw.decode()).get("endpoints", [])]}
        setup = {
            "okg": {"build_commit": r["okg"]["build_commit"], "source_dir": r["okg"].get("source_dir"),
                    "source_commit": self._source_commit},
            "deployment": dep, "tool_allowlist": o["tool_allowlist"], "served": sv,
            "generation": {"id": o["generation"], "check": o.get("graph_check")},
            "harness": {"dir": self.plan["harness"], "digest": self.record.get("harness", {}).get("digest")},
            "eval_config": {"file": r["setup"]["eval_config"], "sha256": ev["eval_config_sha256"],
                            "variant": r["setup"].get("variant")},
            "prompt": {"file": str(prompt), "sha256": _sha256(prompt.read_bytes())},
            "answerer": {"model": m["name"], "effort": m["effort"], "override": bool(m.get("override")),
                         "variant_answerer": {"model": ev["model"], "effort": ev["effort"]}},
            "judge": {"mode": ev["judge"], "facts_judge": ev["facts_judge"], "judge_block": ev.get("judge_block")},
            "live_tools": live,
            "questions": {"set": self.cfg.set, "bundle_sha256": ev["bundle_sha256"], "ids": r.get("ids", []),
                          "attempts": r["attempts"], "workers": r["workers"]},
            "dry_run": bool(r.get("dry_run"))}
        self.record["setup_record"] = setup
        write_json(self.dir / "setup.json", setup)
        fj, sc, gc = ev["facts_judge"], self._source_commit or {}, o.get("graph_check") or {}
        jb = ev.get("judge_block")
        guide = f" (guidance {dep['guidance']})" if dep["guidance"] else ""
        over = f" (override of the variant's {ev['model']} {ev['effort']})" if m.get("override") else ""
        passes = f", passes {jb.get('passes')}, max_tokens {jb.get('max_tokens')}" if jb else ""
        lines = [  # one expression per line (no implicit string concatenation in this list)
            f"--- {now()} {self.cfg.name} ({'dry run' if setup['dry_run'] else 'run'})",
            f"okg commit {r['okg']['build_commit']} (source {r['okg'].get('source_dir')}: {sc.get('commit')} from "
            + f"{sc.get('from')})",
            f"deployment {dep['source']} -> {dep['copy']} (tree sha256 {dep['copy_tree_sha256'][:16]}); served "
            + f"{','.join(dep['served'])}; instructions file {dep['instructions_file']} sha256 "
            + f"{(dep['instructions_sha256'] or '')[:16]}, {dep['instructions_bytes']} bytes{guide}",
            f"OKG_MCP_TOOL_ALLOWLIST {o['tool_allowlist']}",
            f"served tools={','.join(sv['tools'])} tools_sha={sv['tools_sha256'][:16]} "
            + f"instructions_sha={sv['instructions_sha256'][:16]} instructions_chars={sv['instructions_chars']} "
            + "(files served/served-tools.json, served/served-instructions.txt)",
            f"harness {self.plan['harness']} digest {str(setup['harness']['digest'])[:16]}; config "
            + f"{r['setup']['eval_config']} sha {ev['eval_config_sha256'][:16]}; variant {r['setup'].get('variant')}",
            f"prompt {prompt.name} sha {setup['prompt']['sha256'][:16]}",
            f"answerer {m['name']} {m['effort']}{over}",
            f"judge {ev['judge']}: {fj.get('name')} {fj.get('backend')} {fj.get('model')} "
            + f"{fj.get('reasoning_effort')}{passes}",
            (f"live tools {Path(lt).name} sha {live['sha256'][:16]}: endpoints {','.join(live['endpoints'])}"
             if live else "live tools none"),
            f"questions set {self.cfg.set} bundle sha {ev['bundle_sha256'][:16]}; ids "
            + f"{','.join(r.get('ids', [])) or 'all'}; attempts {r['attempts']} workers {r['workers']}",
            f"generation {o['generation']} (latest published {gc.get('latest')} at {gc.get('published_at')}, "
            + f"{gc.get('published')} published)"]
        with open(self.dir / "setup.txt", "a") as f:
            f.write("\n".join(lines) + "\n")

    def start_server(self, sv: dict, server_env: dict | None = None) -> str:
        """Start the okg server; registered for shutdown only once it started and its pid file names a live
        process that this start wrote (a stale pid file of another server is never used to stop anything).
        `server_env` (the variant's deployment and tool allowlist) is given to the start command only."""
        port = sv["port"]
        if listening(port):
            raise Refused(f"okg server port {port} is busy; the run config starts its own server there")
        vals = self._values(port=port)
        pid_file = Path(runcfg.fill(sv["pid_file"], vals))
        old = _read_pid(pid_file)
        if old is not None and _alive(old):
            raise Refused(f"pid file {pid_file} names a running process ({old}); it is not this job's to reuse")
        t0 = time.time()
        with open(self.dir / "logs" / "okg-server-start.log", "ab") as log:
            res = subprocess.run([runcfg.fill(t, vals) for t in sv["start"]], env={**self.env, **(server_env or {})},
                                 stdout=log,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=120)
        if res.returncode != 0:
            raise Refused(f"okg server start exited {res.returncode} (log logs/okg-server-start.log)")
        pid = _read_pid(pid_file)
        fresh = pid is not None and pid_file.stat().st_mtime >= t0 - 1 and pid != old
        # a start script that detaches (setsid nohup ... &) writes the pid before that process has replaced its
        # command line with the server's: give it a few seconds (a dry start lost this race)
        if not fresh or not wait_until(lambda: not _alive(pid) or sv["stop_match"] in _cmdline(pid),
                                       PID_CMDLINE_WAIT_S, 0.2) \
                or not _alive(pid) or sv["stop_match"] not in _cmdline(pid):
            left = (f"; pid {pid} from this start is still alive, not stopped (its command line lacks the "
                    "match): stop it by hand") if fresh and _alive(pid) else ""
            raise Refused(f"okg server start wrote no fresh pid file at {pid_file} naming a live process with "
                          f"{sv['stop_match']!r} in its command line (log logs/okg-server-start.log){left}")
        self.started.append(("server", (pid_file, pid, sv["stop_match"], port)))
        if not wait_until(lambda: listening(port) or not _alive(pid), sv.get("ready_s", 120)) or not _alive(pid):
            raise Refused(f"okg server is not listening on {port} (log logs/okg-server-start.log)")
        self.event("okg-server", f"started on :{port}, pid {pid}")
        return f"http://127.0.0.1:{port}/mcp"

    def stop_helpers(self) -> None:
        """Stop the sidecars, tunnel and okg server this job started (newest first)."""
        while self.started:
            kind, obj = self.started.pop()
            if kind == "process":
                if obj.poll() is None:
                    _kill_group(obj)
            elif kind == "server":
                pid_file, pid, match, port = obj
                stopped = _stop_server(pid_file, pid, match)
                if not wait_until(lambda: not listening(port) and not _alive(pid), SERVER_STOP_WAIT_S, 0.5) \
                        and _alive(pid) and match in _cmdline(pid):
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)  # outlived SIGTERM: its port must be free for a restart
                    stopped += "; killed after it outlived SIGTERM"
                    wait_until(lambda: not listening(port), 30, 0.5)
                with contextlib.suppress(Exception):
                    self.event("okg-server-stopped", f":{port} {stopped}")

    def read_graph(self) -> dict:
        """{latest, published_at, published}: the graph database's latest published generation (GRAPH_PY with
        okg.graph's python and DSN file)."""
        g = self.cfg.raw["okg"]["graph"]
        return _json_of([g["python"], "-I", "-c", GRAPH_PY, g["dsn_file"]], 120, "the generation check")

    def read_served(self, url: str, token_file: str, out: Path) -> dict:
        """{tools, tools_sha256, instructions_sha256, instructions_chars}: what the server at `url` serves, saved
        in `out` (SERVED_PY with the harness Python)."""
        return _json_of([self.python(), "-c", SERVED_PY, url, token_file, str(out)], 300,
                        "reading what the okg server serves")

    def read_generation(self, url: str, token_file: str) -> str:
        res = subprocess.run([self.python(), "-c", GENERATION_PY, url, token_file], capture_output=True, text=True,
                             timeout=120, cwd="/tmp")
        return res.stdout.strip().splitlines()[-1] if res.returncode == 0 and res.stdout.strip() else ""

    def _cleanup(self) -> None:
        self._stop_sampling.set()
        if self._child is not None and self._child.poll() is None:
            _kill_group(self._child)
        for p in self._judges:
            if p.poll() is None:
                _kill_group(p)
        self.stop_helpers()

    # -- answering ------------------------------------------------------------------------------------------------
    def run_argv(self, plan: dict, flags: dict) -> list[str]:
        r, gb = self.cfg.raw, Path(plan["harness"]) / "eval" / "golden-bench"
        s, o, m = r["setup"], r["okg"], r["model"]
        priv = self.dir / "private"
        argv = [plan["python"], str(gb / "run.py"), "--config", self._hpath(s["eval_config"])]
        if s.get("variant"):
            argv += ["--variant", s["variant"]]
        if s.get("arm"):
            argv += ["--arm", s["arm"]]
        argv += ["--run-id", self.cfg.name, "--private-dir", str(priv), "--out", self.paths()["result"],
                 "--workers", str(r["workers"]), "--attempts", str(r["attempts"]), "--code-rev", o["build_commit"]]
        if r.get("ids"):
            argv += ["--ids", ",".join(r["ids"])]
        if flags.get("generation"):
            argv += ["--generation", flags["generation"]]
        if flags.get("url"):
            argv += ["--okg-url", flags["url"], "--okg-token-file", self.cfg.server["token_file"]]
        if m.get("provider"):
            argv += ["--provider", m["provider"]]
        if m.get("override"):  # the run config's model replaces the variant's answerer (recorded by run.py)
            argv += ["--answerer", m["name"], "--answerer-effort", m["effort"]]
        if r.get("dry_run"):
            argv += ["--dry-run"]
        if s.get("corpus"):
            argv += ["--corpus", s["corpus"]]
        for b in s.get("sandbox_binds", []):
            argv += ["--sandbox-bind", b]
        c = o.get("cli")
        if c:
            argv += ["--okg-cli-python", c["python"], "--okg-cli-src", c["src"], "--okg-cli-deployment-dir",
                     c["deployment_dir"], "--okg-cli-dsn-file", c["dsn_file"]]
            for p in c.get("pythonpath", []):
                argv += ["--okg-cli-pythonpath", p]
            if "parallel" in c:
                argv += ["--okg-cli-parallel", str(c["parallel"])]
            if "entry" in c:
                argv += ["--okg-cli-entry", c["entry"]]
        return argv + list(s.get("extra_args", []))

    def _sample(self) -> None:
        while not self._stop_sampling.wait(LOAD_SAMPLE_S):
            la = load_avg()
            if la:
                self._loads.append(la)

    def answer(self, plan: dict) -> bool:
        self.event("starting", "sidecars, tunnel, okg server", phase="starting")
        flags = self.start_helpers()
        argv = self.run_argv(plan, flags)
        (self.dir / "logs" / "run-argv.json").write_text(json.dumps(argv) + "\n")
        rec_path = Path(self.paths()["records"])
        resume = self.cfg.raw.get("resume", {})
        tries, wait_s = resume.get("tries", 6), resume.get("wait_s", 120)
        run = self.record.setdefault("run", {})
        run.setdefault("invocations", [])
        load = self.record.setdefault("load", {})
        load["start"] = load.get("start") or load_avg()
        self.record["top_cpu_start"] = self.record.get("top_cpu_start") or top_cpu()
        run["started"] = run.get("started") or now()
        sampler = threading.Thread(target=self._sample, daemon=True)
        self._stop_sampling.clear()
        sampler.start()
        no_progress, ok = 0, False
        for i in range(1, tries + 1):
            if i > 1:  # a helper may be what stopped run.py (a dropped tunnel, a dead sidecar): start them anew
                self.stop_helpers()
                self.event("starting", "helpers again before resuming", phase="resuming")
                flags = self.start_helpers()
                argv = self.run_argv(plan, flags)
            before = _record_keys(rec_path)
            log = self.dir / "logs" / f"run.{len(run['invocations']) + 1}.log"
            self.event("answering" if i == 1 else "resuming",
                       f"run.py invocation {len(run['invocations']) + 1}, {len(before)} tries recorded, "
                       f"load {load_avg()}", phase="answering" if i == 1 else "resuming")
            t0, l0 = now(), load_avg()
            self._child = self._spawn(argv, log, cwd=plan["harness"])
            try:
                rc = self._child.wait()
            except _Terminated:  # the job was stopped: record the cut invocation, so a resume shows it
                run["invocations"].append({"started": t0, "ended": now(), "rc": "stopped", "log": log.name,
                                           "tries_before": len(before), "tries_after": len(_record_keys(rec_path)),
                                           "load_start": l0, "load_end": load_avg()})
                raise
            self._child = None
            after = _record_keys(rec_path)
            run["invocations"].append({"started": t0, "ended": now(), "rc": rc, "log": log.name,
                                       "tries_before": len(before), "tries_after": len(after),
                                       "load_start": l0, "load_end": load_avg()})
            write_json(self.dir / "launch.json", self.record)
            if rc == 0:
                ok = True
                break
            tail = _tail(log)
            if len(after) > len(before):
                no_progress = 0
            else:
                no_progress += 1
            refused = _refusal(log)
            self.event("run-stopped", f"rc {rc}, {len(after)} tries recorded; {tail[-200:]}")
            if (refused and len(after) == len(before)) or no_progress >= 2 or i == tries:
                break
            self.event("waiting", f"{wait_s} s before resuming")
            self.sleep(wait_s)
        self._stop_sampling.set()
        run["ended"] = now()
        run["done"] = ok
        run["rc"] = run["invocations"][-1]["rc"]
        run["restarts"] = len(run["invocations"]) - 1
        load["end"] = load_avg()
        samples = self._loads + [x for x in (load.get("start"), load["end"]) if x]
        prior = load.get("samples_1min") or []
        ones = prior + [s[0] for s in samples]
        load["samples_1min"] = ones
        load["max_1min"] = max(ones) if ones else None
        load["mean_1min"] = round(sum(ones) / len(ones), 2) if ones else None
        self.record["top_cpu_end"] = top_cpu()
        self._cleanup()
        self.record["timing"] = runcfg.timing_summary(rec_path)
        t = self.record["timing"]
        self.event("answered" if ok else "answering-failed",
                   f"{t['tries']} tries; tool s mean {(t['tool_s'] or {}).get('mean')}, model s mean "
                   f"{(t['model_s'] or {}).get('mean')}; load {load['start']} -> {load['end']}",
                   phase="judging" if ok and self.cfg.judge else ("answered" if ok else "failed"))
        return ok

    # -- judging --------------------------------------------------------------------------------------------------
    def judge_argv(self, plan: dict, p: str, attempt: int) -> tuple[list[str], Path]:
        """score.py through the eval config (--config, --variant): the judges, the eval name, the question set,
        the ledger and the budget are the eval config's, locked as for run.py. Every score.py of one run shares
        one run id, so the eval config's score budget is one budget over all passes and try numbers (score.py
        keeps its spend under the run id's prefix)."""
        j = self.cfg.judge
        gb = Path(plan["harness"]) / "eval" / "golden-bench"
        jd = self.work / "judge" / f"{self.cfg.judge_key()}.{p}"
        out = jd / f"a{attempt}"
        rec_dir = Path(self.paths()["records"]).parent
        argv = [plan["python"], str(gb / "score.py"), "--config", self._hpath(self.cfg.raw["setup"]["eval_config"])]
        if self.cfg.raw["setup"].get("variant"):
            argv += ["--variant", self.cfg.raw["setup"]["variant"]]
        argv += ["--run", f"ag=golden-bench:{rec_dir}", "--only-attempt", str(attempt),
                 "--run-id", self.judge_run_id(), "--scores", j.get("scores", "facts,citations,quality")]
        argv += ["--private-dir", str(out),
                 "--out", str(out / "summary.json")]
        return argv, out

    def judge_run_id(self) -> str:
        """score.py's run id, which its budget matches as a prefix of ledger rows: ':' appears in no run name or
        set label, so no other run's id starts with this one."""
        return f"judge:{self.cfg.name}:{self.cfg.set}:"

    def judge(self, plan: dict) -> bool:
        j = self.cfg.judge
        jr = self.record.setdefault("judge", {"passes": {}})
        jr["started"] = jr.get("started") or now()
        self.event("judging", f"passes {self.cfg.passes()}, {'at once' if j.get('parallel', True) else 'in turn'}",
                   phase="judging")
        attempts = list(range(1, self.cfg.raw["attempts"] + 1))
        lock = threading.Lock()

        def one_pass(p: str) -> None:
            done = jr["passes"].get(p) or {}
            todo = [a for a in attempts if done.get(f"a{a}") != 0
                    or not (self.work / "judge" / f"{self.cfg.judge_key()}.{p}" / f"a{a}" / "summary.json").is_file()]
            if not todo:
                with lock:
                    self.event("judge-pass-skipped", f"{p}: already judged")
                return

            def one(a: int) -> None:
                argv, out = self.judge_argv(plan, p, a)
                if out.exists():  # a try number judged before but not finished: keep it aside, judge it again
                    out.rename(out.with_name(f"{out.name}.stale-{int(time.time())}"))
                out.mkdir(parents=True)
                proc = self._spawn(argv, out.parent / f"a{a}.log", cwd=plan["harness"])
                self._judges.append(proc)
                rc = proc.wait()
                with lock:
                    jr["passes"].setdefault(p, {})[f"a{a}"] = rc
                    self.event("judged", f"{p} a{a} rc {rc}")

            if j.get("attempts_parallel", True):
                ts = [threading.Thread(target=one, args=(a,)) for a in todo]
                for i, t in enumerate(ts):
                    t.start()
                    if i + 1 < len(ts):
                        self.sleep(10)  # stagger the score.py starts
                for t in ts:
                    t.join()
            else:
                for a in todo:
                    one(a)

        if j.get("parallel", True):
            ts = [threading.Thread(target=one_pass, args=(p,)) for p in self.cfg.passes()]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        else:
            for p in self.cfg.passes():
                one_pass(p)
        jr["ended"] = now()
        ok = all(jr["passes"].get(p, {}).get(f"a{a}") == 0 for p in self.cfg.passes() for a in attempts)
        jr["ok"] = ok
        return ok


class _Terminated(Exception):
    pass


def _flock_within(f, wait_s: float) -> bool:
    end = time.monotonic() + wait_s
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            if time.monotonic() >= end:
                return False
            time.sleep(0.2)


def _kill_group(p: subprocess.Popen, wait_s: float = 30) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(wait_s)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(p.pid, signal.SIGKILL)
        p.wait(10)


def _cmdline(pid: int) -> str:
    f = Path(f"/proc/{pid}/cmdline")
    if f.is_file():
        return f.read_bytes().replace(b"\0", b" ").decode(errors="replace")
    res = subprocess.run(["ps", "-p", str(pid), "-o", "args="], capture_output=True, text=True)
    return res.stdout


def _read_pid(pid_file: Path) -> int | None:
    try:
        return int(pid_file.read_text().strip())
    except (OSError, ValueError):
        return None


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _ready(p: subprocess.Popen, port: int, timeout_s: float) -> bool:
    """Our child listens on `port`: it is alive once the port answers, and still alive a moment later (a child
    that failed to bind exits, while another process's listener would make the port answer anyway)."""
    if not wait_until(lambda: listening(port) or p.poll() is not None, timeout_s) or p.poll() is not None:
        return False
    time.sleep(1.0)
    return p.poll() is None and listening(port)


def port_lock_path() -> Path:
    """One fixed file per user and host (not under TMPDIR, which differs between processes)."""
    return Path("/tmp") / f"okg-launch-ports-{os.getuid()}.lock"


@contextlib.contextmanager
def port_lock():
    """One job at a time on this host picks a port and starts its listener (all launchers of this user)."""
    with open(port_lock_path(), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _stop_server(pid_file: Path, pid: int, match: str) -> str:
    """Stop the okg server this job started: the pid its start wrote, only while the pid file still names it and
    its command line holds `match`."""
    if _read_pid(pid_file) != pid:
        return f"not stopped: {pid_file} no longer names pid {pid}"
    if not _alive(pid):
        return f"pid {pid} already gone"
    if match not in _cmdline(pid):
        return f"not stopped: pid {pid} is not the server (its command line lacks {match!r})"
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGTERM)
    return f"pid {pid} stopped"


def _record_keys(path: Path) -> set:
    if not path.is_file():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        with contextlib.suppress(ValueError):
            r = json.loads(line)
            keys.add((r.get("qid"), r.get("attempt")))
    return keys


#: The last line run.py writes when it refuses to start (its own SystemExit messages), not a tool's
#: "Connection refused" or a provider error.
_REFUSAL = re.compile(r"^(resume refused|eval config \S+: |run config |--\S+ .*(refused|not a number|more than))"
                      r"|^usage: run\.py|^run\.py: error:")


def _refusal(log: Path) -> bool:
    try:
        lines = [x for x in log.read_text(errors="replace").splitlines() if x.strip()]
    except OSError:
        return False
    return bool(lines) and bool(_REFUSAL.search(lines[-1].strip()))


def _tail(path: Path, n: int = 4) -> str:
    try:
        return " | ".join(path.read_text(errors="replace").strip().splitlines()[-n:])
    except OSError:
        return ""


def job_status(run_dir: str | Path, offset: int) -> dict:
    """The job's status, its events after line `offset` (whole lines only: a line still being written is left for
    the next call; a whole line that does not parse is skipped), the offset to ask from next, and whether a job
    holds the folder's lock."""
    d = Path(run_dir)
    st = None
    with contextlib.suppress(OSError, ValueError):
        st = json.loads((d / "status.json").read_text())
    events, next_offset = [], offset
    with contextlib.suppress(OSError):
        lines = (d / "events.jsonl").read_text(errors="replace").split("\n")
        whole = lines[:-1]  # the part after the last newline is not a whole line yet
        for x in whole[offset:]:
            with contextlib.suppress(ValueError):
                if x.strip():
                    events.append(json.loads(x))
        next_offset = max(offset, len(whole))
    alive = False
    if (d / "job.lock").is_file():
        with open(d / "job.lock", "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f, fcntl.LOCK_UN)
            except OSError:
                alive = True
    rec = None
    with contextlib.suppress(OSError, ValueError):
        rec = json.loads((d / "launch.json").read_text())
    return {"status": st, "events": events, "next_offset": next_offset, "alive": alive, "record": rec}


# ---- the launcher (launch.py run) ---------------------------------------------------------------------------------

class Launcher:
    """Places runs on hosts within each host's limits, starts their jobs, follows them, writes the log, the index
    and the scoreboard manifests. Every host other than the local one is reached with ssh."""

    def __init__(self, hosts: dict[str, runcfg.Host], configs: list[runcfg.RunConfig], *, poll_s: float = 30,
                 sleep: Callable[[float], None] = time.sleep, out=sys.stdout):
        local = [h for h in hosts.values() if h.local]
        if not local:
            raise SystemExit("hosts file: one host must have no ssh (the host this launcher runs on)")
        self.hosts, self.local = hosts, local[0]
        self.work = Path(self.local.work)
        self.configs = configs
        self.poll_s, self.sleep, self.out = poll_s, sleep, out
        for d in ("results", "state"):
            (self.work / d).mkdir(parents=True, exist_ok=True)
        self.index_path = self.work / "results" / "index.jsonl"
        self.jobs: dict[str, dict] = {}   # name -> {cfg, host, offset, phase}
        self._check()

    # -- transport ------------------------------------------------------------------------------------------------
    def exec(self, host: runcfg.Host, argv: list[str], *, input: str | None = None,
             timeout: float = 120) -> subprocess.CompletedProcess:
        if host.local:
            return subprocess.run(argv, input=input, capture_output=True, text=True, timeout=timeout)
        return subprocess.run(["ssh", "-o", "BatchMode=yes", host.ssh, shlex.join(argv)], input=input,
                              capture_output=True, text=True, timeout=timeout)

    def start_detached(self, host: runcfg.Host, argv: list[str], log: str) -> None:
        cmd = f"setsid nohup {shlex.join(argv)} >> {shlex.quote(log)} 2>&1 < /dev/null &"
        if host.local:
            subprocess.run(["bash", "-c", cmd], check=True, timeout=60)
        else:
            subprocess.run(["ssh", "-o", "BatchMode=yes", host.ssh, cmd], check=True, timeout=60)

    def pull(self, host: runcfg.Host, cfg: runcfg.RunConfig) -> None:
        """Copy a remote run's folder and judge folders to the same places under the local work folder."""
        if host.local:
            return
        dst = self.work / "runs" / cfg.name
        dst.mkdir(parents=True, exist_ok=True)
        ssh = "ssh -o BatchMode=yes"
        subprocess.run(["rsync", "-a", "-e", ssh, f"{host.ssh}:{host.work}/runs/{cfg.name}/", f"{dst}/"],
                       check=True, timeout=1800)
        (self.work / "judge").mkdir(exist_ok=True)
        if cfg.judge:
            inc = [x for p in cfg.passes() for x in ("--include", f"{cfg.judge_key()}.{p}/***")]
            subprocess.run(["rsync", "-a", "-e", ssh, *inc, "--exclude", "*",
                            f"{host.ssh}:{host.work}/judge/", f"{self.work}/judge/"], check=True, timeout=1800)

    # -- bookkeeping ----------------------------------------------------------------------------------------------
    def say(self, host: str, name: str, event: str, detail: str = "", t: str | None = None) -> None:
        line = f"{t or now()} {host} {name} {event} {detail}".rstrip()
        with open(self.work / "launch.log", "a") as f:
            f.write(line + "\n")
        print(line, file=self.out, flush=True)

    def index(self) -> list[dict]:
        rows = list(runcfg.json_lines(self.index_path))
        if None in rows and not getattr(self, "_torn_said", False):
            self._torn_said = True
            self.say(self.local.name, "-", "index-line-skipped",
                     f"{rows.count(None)} unreadable line(s) in results/index.jsonl (a launcher stopped mid-write?)")
        return [r for r in rows if r is not None]

    def status_of(self, host: runcfg.Host, name: str, offset: int) -> dict | None:
        """job-status of a run on its host, or None when the host does not answer or the reply is not JSON."""
        try:
            res = self.exec(host, [host.python, host.launcher, "job-status", f"{host.work}/runs/{name}", str(offset)])
            if res.returncode != 0:
                self._last_error = res.stderr.strip()[-200:]
                return None
            return json.loads(res.stdout)
        except (subprocess.SubprocessError, OSError, ValueError) as e:
            self._last_error = f"{type(e).__name__}: {str(e)[:200]}"
            return None

    def _check(self) -> None:
        seen = {}
        for c in self.configs:
            if c.name in seen:
                raise SystemExit(f"two run configs are named {c.name}: {seen[c.name]} and {c.path}")
            seen[c.name] = c.path
            if c.host != "any" and c.host not in self.hosts:
                raise SystemExit(f"run config {c.path.name}: host {c.host} is not in the hosts file "
                                 f"({sorted(self.hosts)})")
            room = [self.hosts[c.host]] if c.host != "any" else list(self.hosts.values())
            if c.timed and not any(h.timed_runs > 0 for h in room):
                raise SystemExit(f"run config {c.path.name} is a timed run, but no host it may use has a timed slot "
                                 "(timed_runs = 0): it could never start")
        for e in self.index():
            c = next((c for c in self.configs if c.name == e["name"]), None)
            if c is not None and e["config_sha256"] != c.sha256:
                raise SystemExit(f"run {c.name} is in the results index under another config (sha256 "
                                 f"{e['config_sha256'][:12]}); give the new config another name")
        for c in self.configs:
            was = self._state(c.name).get("config_sha256")
            if was and was != c.sha256:
                raise SystemExit(f"run {c.name} was started with another config (sha256 {was[:12]}); its folder "
                                 "holds those tries. Give the new config another name")

    def _state(self, name: str) -> dict:
        p = self.work / "state" / f"{name}.json"
        return json.loads(p.read_text()) if p.is_file() else {}

    def _save_state(self, name: str, st: dict) -> None:
        write_json(self.work / "state" / f"{name}.json", st)

    def _done(self, cfg: runcfg.RunConfig) -> bool:
        return any(e["name"] == cfg.name and e["config_sha256"] == cfg.sha256 and e["status"] == "done"
                   for e in self.index())

    # -- placement ------------------------------------------------------------------------------------------------
    def _load_on(self, host: str) -> tuple[int, int]:
        """Runs and timed runs answering on a host: this launcher's and those it found from earlier sessions.
        A lost job (no status for many polls) may still be answering: it keeps its slot until a poll shows it
        ended or gone."""
        running = [j for j in self.jobs.values() if j["host"].name == host and j["phase"] not in TERMINAL]
        timed = [j for j in running if j["timed"] and (j["phase"] in TIMED_PHASES or j["phase"] == "lost")]
        return len(running), len(timed)

    def _fits(self, host: runcfg.Host, cfg: runcfg.RunConfig) -> bool:
        n, t = self._load_on(host.name)
        return n < host.max_runs and (not cfg.timed or t < host.timed_runs)

    def place(self, cfg: runcfg.RunConfig) -> runcfg.Host | None:
        st = self._state(cfg.name)
        if st.get("host"):   # a run that started somewhere resumes there: its records are on that host
            name = st["host"]
            if name not in self.hosts:
                raise SystemExit(f"run {cfg.name} started on {name}, which the hosts file no longer names")
            if cfg.host not in ("any", name):
                raise SystemExit(f"run {cfg.name} started on {name}; its config now names {cfg.host}. Give it "
                                 "another name to run it there")
            host = self.hosts[name]
            return host if self._fits(host, cfg) else None
        cands = [self.hosts[cfg.host]] if cfg.host != "any" else sorted(self.hosts.values(), key=lambda h: h.name)
        cands = [h for h in cands if self._fits(h, cfg)]
        if not cands:
            return None
        return min(cands, key=lambda h: self._load_on(h.name)[0])

    def dispatch(self, cfg: runcfg.RunConfig, host: runcfg.Host) -> None:
        run_dir = f"{host.work}/runs/{cfg.name}"
        cfg_path = f"{run_dir}/config-{cfg.sha256[:12]}.toml"
        text = cfg.path.read_text()
        res = self.exec(host, ["bash", "-c", f"umask 077 && mkdir -p {shlex.quote(run_dir)} && "
                                             f"cat > {shlex.quote(cfg_path)}"], input=text)
        if res.returncode != 0:
            raise SystemExit(f"could not write {cfg_path} on {host.name}: {res.stderr.strip()[-300:]}")
        self.start_detached(host, [host.python, host.launcher, "job", cfg_path, "--work", host.work,
                                   "--host-name", host.name], f"{run_dir}/job.out")
        st = self._state(cfg.name)
        st.update(host=host.name, config_sha256=cfg.sha256, dispatched=st.get("dispatched", []) + [now()])
        self._save_state(cfg.name, st)
        self.say(host.name, cfg.name, "dispatched", f"timed={cfg.timed} workers={cfg.raw['workers']}")

    def poll(self, name: str) -> None:
        j = self.jobs[name]
        host = j["host"]
        s = self.status_of(host, name, j["offset"])
        if s is None:
            j["poll_failures"] = j.get("poll_failures", 0) + 1
            if j["phase"] == "lost":
                return  # said once; it keeps its slot and is probed again next loop
            self.say(host.name, name, "poll-failed", getattr(self, "_last_error", ""))
            if j["poll_failures"] >= LOST_AFTER_POLLS:
                j["phase"] = "lost"
                self.say(host.name, name, "lost", f"no status for {LOST_AFTER_POLLS} polls; it keeps its slot "
                                                  "until a poll shows it ended. Run the launcher again to follow it")
            return
        if j["phase"] == "lost":
            self.say(host.name, name, "found", "the host answers again")
        j["poll_failures"] = 0
        for e in s["events"]:
            self.say(host.name, name, e["event"], e.get("detail", ""), t=e.get("t"))
        j["offset"] = s.get("next_offset", j["offset"] + len(s["events"]))
        st = s["status"] or {}
        # a status written before this dispatch (the last job's) does not count until the new job starts
        phase = st.get("phase", "dispatched") if st.get("job_starts", 0) > j.get("starts_before", 0) else "dispatched"
        if phase not in TERMINAL and not s["alive"] and time.monotonic() - j["since"] > 60:
            phase = "stopped"   # no job holds the folder and none finished: it died
            self.say(host.name, name, "job-gone", "no job holds the run folder; run the launcher again to resume")
        j["phase"] = phase
        if phase in TERMINAL and j["cfg"] is not None:
            self.finish(name, s.get("record"), phase)

    def finish(self, name: str, record: dict | None, phase: str) -> None:
        j = self.jobs[name]
        host, cfg = j["host"], j["cfg"]
        if phase == "done":
            try:
                self.pull(host, cfg)
            except (subprocess.SubprocessError, OSError) as e:
                self.say(host.name, name, "pull-failed", str(e)[:200])
                j["phase"] = "failed"
                return
            local = Path(self.work / "runs" / name / "launch.json")
            record = json.loads(local.read_text()) if local.is_file() else record
        if record is None:
            return
        entry = dict(record)
        entry["status"] = phase
        entry["host"] = host.name
        entry["indexed"] = now()
        entry["paths"] = Job(cfg, self.work, host.name).paths()
        entry["overlap"] = self.overlap(entry)
        if phase == "done":
            with open(self.index_path, "a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
            self.write_manifests()
            self.say(host.name, name, "indexed", f"results/index.jsonl; manifest-{cfg.set}.json")

    def overlap(self, entry: dict) -> dict:
        """Other runs on the same host whose answering or judging overlapped this run's answering (indexed runs,
        this launcher's, and live runs of earlier launcher sessions), with the config's note and the host load."""
        run = entry.get("run") or {}
        a0, a1 = run.get("started"), run.get("ended")
        found = []
        if a0 and a1:
            for e in self.index() + [self._live_record(n) for n in self.jobs if n != entry["name"]]:
                if not e or e.get("name") == entry["name"] or e.get("host") != entry["host"]:
                    continue
                for what, (b0, b1) in (("answering", ((e.get("run") or {}).get("started"),
                                                       (e.get("run") or {}).get("ended"))),
                                       ("judging", ((e.get("judge") or {}).get("started"),
                                                    (e.get("judge") or {}).get("ended")))):
                    if b0 and b0 < a1 and (b1 or now()) > a0:
                        found.append({"name": e["name"], "phase": what, "workers": e.get("workers")})
        load = entry.get("load") or {}
        return {"runs": found, "note": entry.get("note", ""), "load_start": load.get("start"),
                "load_end": load.get("end"), "load_max_1min": load.get("max_1min")}

    def _live_record(self, name: str) -> dict | None:
        j = self.jobs[name]
        s = self.status_of(j["host"], name, 0)
        rec = (s or {}).get("record")
        return None if rec is None else {**rec, "host": j["host"].name}

    def write_manifests(self) -> None:
        sets = sorted({e["set"] for e in self.index() if e["status"] == "done"})
        for s in sets:
            write_json(self.work / "results" / f"manifest-{s}.json", manifest(self.index(), s, self.work))

    # -- main loop ------------------------------------------------------------------------------------------------
    def run(self) -> int:
        lock = open(self.work / "launch.lock", "a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f"another launcher is running on {self.work} (launch.lock): host limits hold only "
                             "within one launcher, so add the configs to that one or wait for it") from None
        try:
            return self._run()
        finally:
            lock.close()

    def _job(self, cfg, host, phase, offset, **more) -> dict:
        return {"cfg": cfg, "host": host, "phase": phase, "offset": offset, "since": time.monotonic(),
                "timed": cfg.timed if cfg is not None else more.pop("timed", True), **more}

    def _run(self) -> int:
        pending = []
        mine = {c.name for c in self.configs}
        # runs started by earlier sessions that are still answering hold their host's slots too
        for f in sorted((self.work / "state").glob("*.json")):
            name, st = f.stem, json.loads(f.read_text())
            if name in mine or st.get("host") not in self.hosts:
                continue
            s = self.status_of(self.hosts[st["host"]], name, 0)
            if s and s["alive"]:
                ss = s["status"] or {}
                self.jobs[name] = self._job(None, self.hosts[st["host"]], ss.get("phase", "answering"),
                                            s.get("next_offset", 0), timed=ss.get("timed", True), other=True)
                self.say(st["host"], name, "following-other", "a run of an earlier launcher session; it holds a "
                                                              "slot until it ends")
        for cfg in self.configs:
            if self._done(cfg):
                self.say(self._state(cfg.name).get("host", "-"), cfg.name, "already-done", "in results/index.jsonl")
                continue
            st = self._state(cfg.name)
            if st.get("host") in self.hosts:
                host = self.hosts[st["host"]]
                s = self.status_of(host, cfg.name, 0)
                if s is not None:
                    ss = s["status"] or {}
                    if s["alive"]:
                        self.jobs[cfg.name] = self._job(cfg, host, ss.get("phase", "answering"), s.get("next_offset", 0),
                                                        starts_before=ss.get("job_starts", 0) - 1)
                        self.say(host.name, cfg.name, "following", "a job is already running this run")
                        continue
                    if ss.get("phase") == "done" and ss.get("config_sha256") == cfg.sha256:
                        self.jobs[cfg.name] = self._job(cfg, host, "done", s.get("next_offset", 0))
                        self.finish(cfg.name, s.get("record"), "done")
                        continue
            pending.append(cfg)
        waiting_said = set()
        while True:
            for cfg in list(pending):
                host = self.place(cfg)
                if host is None:
                    if cfg.name not in waiting_said:
                        waiting_said.add(cfg.name)
                        self.say(cfg.host, cfg.name, "waiting", "for a free slot")
                    continue
                pending.remove(cfg)
                prev = self._state(cfg.name).get("host")
                seen, starts = self._seen(host, cfg.name)
                self.jobs[cfg.name] = self._job(cfg, host, "dispatched", seen, starts_before=starts)
                try:
                    self.dispatch(cfg, host)
                except (SystemExit, subprocess.SubprocessError, OSError) as e:
                    self.say(host.name, cfg.name, "dispatch-failed", str(e)[:300])
                    self.jobs[cfg.name]["phase"] = "failed"
                if prev:
                    self.say(host.name, cfg.name, "resuming", "started again on the host that holds its records")
            for name, j in list(self.jobs.items()):
                if j["phase"] not in TERMINAL:  # a lost job too: it holds its slot until it shows it ended
                    self.poll(name)
            own = [j for j in self.jobs.values() if j["cfg"] is not None]
            if not pending and all(j["phase"] in TERMINAL or j["phase"] == "lost" for j in own):
                break
            self.sleep(self.poll_s)
        own = {n: j for n, j in self.jobs.items() if j["cfg"] is not None}
        bad = sorted(n for n, j in own.items() if j["phase"] != "done")
        self.say(self.local.name, "-", "launcher-done",
                 f"{sum(j['phase'] == 'done' for j in own.values())} done"
                 + (f"; not done: {', '.join(bad)}" if bad else ""))
        return 1 if bad else 0

    def _seen(self, host: runcfg.Host, name: str) -> tuple[int, int]:
        """Events already in the run's folder, and how many jobs have started there."""
        s = self.status_of(host, name, 0)
        if s is None:
            return 0, 0
        return s.get("next_offset", len(s["events"])), (s["status"] or {}).get("job_starts", 0)


def manifest(index: list[dict], set_name: str, work: Path | str) -> dict:
    """The scoreboard's manifest for one question set: the last finished entry of every run, oldest first."""
    last: dict[str, dict] = {}
    for e in index:
        if e.get("set") == set_name and e.get("status") == "done" and not e.get("dry_run"):  # a dry run answers nothing
            last[e["name"]] = e
    setups = []
    for e in last.values():
        m, o = e.get("model") or {}, e.get("okg") or {}
        setups.append({"name": e["name"], "run": e["name"], "records": e["paths"]["records"],
                       "judge_key": e["paths"]["judge_key"], "build": o.get("build_commit"),
                       "generation": o.get("generation") or "none",
                       "harness": (e.get("harness") or {}).get("label") or (e.get("harness") or {}).get("dir"),
                       "model": f"{m.get('name')} {m.get('effort')}" + (f" via {m['provider']}" if m.get("provider")
                                                                         else "")
                                + (" (override of the variant's answerer)" if m.get("override") else ""),
                       "instructions_shown": o.get("instructions_shown", False), "host": e.get("host"),
                       "workers": e.get("workers"), "variant": (e.get("setup") or {}).get("variant"),
                       "partial": e.get("partial", False), "ids": e.get("ids") or [],
                       "extra_args": (e.get("setup") or {}).get("extra_args") or []})
    return {"set": set_name, "judge_root": str(Path(work) / "judge"), "setups": setups}


# ---- command line -------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="launch.py", description=__doc__.split("\n\n")[0], allow_abbrev=False)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", allow_abbrev=False)
    c.add_argument("--hosts")
    c.add_argument("configs", nargs="+")
    r = sub.add_parser("run", allow_abbrev=False)
    r.add_argument("--hosts", required=True)
    r.add_argument("--poll", type=float, default=30.0)
    r.add_argument("configs", nargs="+")
    s = sub.add_parser("status", allow_abbrev=False)
    s.add_argument("--hosts", required=True)
    m = sub.add_parser("manifest", allow_abbrev=False)
    m.add_argument("--hosts", required=True)
    m.add_argument("--set", required=True)
    j = sub.add_parser("job", allow_abbrev=False)
    j.add_argument("config")
    j.add_argument("--work", required=True)
    j.add_argument("--host-name", required=True)
    j.add_argument("--preflight-only", action="store_true")
    js = sub.add_parser("job-status", allow_abbrev=False)
    js.add_argument("run_dir")
    js.add_argument("offset", type=int)
    a = p.parse_args(argv)
    os.umask(0o077)
    if a.cmd == "check":
        hosts = runcfg.load_hosts(a.hosts) if a.hosts else None
        cfgs = [runcfg.load(x) for x in a.configs]
        names = [x.name for x in cfgs]
        if len(set(names)) != len(names):
            raise SystemExit(f"two run configs share a name: {sorted(n for n in names if names.count(n) > 1)}")
        for x in cfgs:
            if hosts is not None and x.host != "any" and x.host not in hosts:
                raise SystemExit(f"run config {x.path.name}: host {x.host} is not in the hosts file")
            print(f"ok {x.name} host={x.host} timed={x.timed} workers={x.raw['workers']} set={x.set} "
                  f"judge_passes={len(x.passes())} sha256={x.sha256[:12]}")
        return 0
    if a.cmd == "run":
        hosts = runcfg.load_hosts(a.hosts)
        return Launcher(hosts, [runcfg.load(x) for x in a.configs], poll_s=a.poll).run()
    if a.cmd in ("status", "manifest"):
        hosts = runcfg.load_hosts(a.hosts)
        local = next((h for h in hosts.values() if h.local), None)
        if local is None:
            raise SystemExit("hosts file: one host must have no ssh")
        work = Path(local.work)
        idx = work / "results" / "index.jsonl"
        index = [json.loads(x) for x in idx.read_text().splitlines() if x.strip()] if idx.is_file() else []
        if a.cmd == "manifest":
            print(json.dumps(manifest(index, a.set, work), indent=1))
            return 0
        done = {e["name"] for e in index if e.get("status") == "done"}
        for f in sorted((work / "state").glob("*.json")):
            st = json.loads(f.read_text())
            print(f"{f.stem} host={st.get('host')} dispatched={len(st.get('dispatched', []))}x "
                  f"{'indexed' if f.stem in done else 'not indexed'}")
        return 0
    if a.cmd == "job":
        cfg = runcfg.load(a.config)
        return Job(cfg, a.work, a.host_name).run(preflight_only=a.preflight_only)
    if a.cmd == "job-status":
        print(json.dumps(job_status(a.run_dir, a.offset), default=str))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
