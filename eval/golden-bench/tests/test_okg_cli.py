"""The `okg-cli` arm: okg's read commands as shell commands, run outside the sandbox by a runner.

No real okg, no network and no model: a fake `okg` script stands in as the runner's entry point. It records every
invocation (arguments, environment, working folder, standard input), so a test can prove that a refused command ran
nothing and that an accepted one got exactly the arguments sent. All text is synthetic. The sandbox tests need Linux
with bubblewrap, as test_sandbox.py's."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import arms
import backends
import eval_config as ec
import okg_cli
import run
import sandbox
import scan_private
from test_live_setup import BASE, GEN, FakeLLM, _patch, _q, _records, cfg, live  # noqa: F401
from test_nonokg_baselines import QUESTION, SYSTEM, bwrap_ready, linux_bwrap, short_tmp  # noqa: F401

BWRAP = shutil.which("bwrap") or "/usr/bin/bwrap"
DSN = "postgresql://reader:pw-Zq7-synthetic@127.0.0.1:5999/graphdb"
SIX = list(okg_cli.ALLOWED)

TOP_HELP = """usage: okg [-h] [--json] [--version]
           {migrate,db,run,search,inspect,expand,filter,aggregate,map,query,install}
           ...

Synthetic CLI

New here? Start with `okg install` - the one way in.

positional arguments:
  {migrate,db,run,search,inspect,expand,filter,aggregate,map,query,install}
    install             [START HERE] Set up a graph on this machine
                        with a second line.
    migrate             Apply the schema
    db                  Database tools
    run                 Run a pipeline
    search              Search nodes
    inspect             Read one record (MCP
                        inspect)
    expand              Follow edges
    filter              List records
    aggregate           Count records
    map                 Read chosen fields
    query               Run SQL

options:
  -h, --help            show this help message and exit
  --json                Machine-readable output

Internal commands are not listed above: audit, bench.
Each still runs; see `okg <command> --help`.
"""

FAKE = r'''
import json, os, subprocess, sys, time
argv = sys.argv[1:]
with open(os.environ["FAKE_OKG_LOG"], "a") as f:
    f.write(json.dumps({"argv": argv, "env": dict(os.environ), "cwd": os.getcwd(), "stdin": sys.stdin.read()}) + "\n")
if argv[:1] == ["query"]:  # only the runner's own role question ever gets here
    print(json.dumps({"rows": [[os.environ.get("FAKE_ROLE", "reader")]], "columns": ["login_role"]}))
    sys.exit(0)
if argv[:1] == ["guide"] and os.environ.get("FAKE_NO_GUIDE"):  # an okg build without guide: argparse's refusal
    sys.stderr.write("usage: okg [-h]\nokg: error: argument command: invalid choice: 'guide'\n")
    sys.exit(2)
if argv in ([], ["--help"], ["-h"]):
    sys.stdout.write(os.environ.get("FAKE_HELP_PREFIX", "") + TOP_HELP)
    sys.exit(0 if argv else 2)
if argv[-1] == "--help":
    print("usage: okg %s [-h] [--json] --deployment DEPLOYMENT [--dsn DSN]" % argv[0])
    sys.exit(0)
for a in argv:
    if not a.startswith("fake:"):
        continue
    kind, _, val = a[5:].partition(":")
    if kind == "sleep":
        time.sleep(float(val))
    elif kind == "echo":
        time.sleep(0.3)
        print("echo " + val)
    elif kind == "big":
        sys.stdout.write("o" * int(val))
    elif kind == "bigerr":
        sys.stderr.write("e" * int(val))
    elif kind == "spawn":  # a grandchild in the same process group, which outlives this process unless killed
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        open(val, "w").write(str(child.pid))
        time.sleep(120)
    elif kind == "orphan":  # the same, but this process ends at once
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        open(val, "w").write(str(child.pid))
    elif kind == "refuse":
        sys.stderr.write("noise line\nsearch refused %s \u00b7 retry: fix it\n" % val)
        sys.exit(2)
    elif kind == "refusejson":
        sys.stderr.write(json.dumps({"status": "refused", "operator_name": "map", "error": {"code": val}}) + "\n")
        sys.exit(2)
    elif kind == "error":
        sys.stderr.write("ERROR [%s]: something\n" % val)
        sys.exit(1)
    elif kind == "errjson":  # okg --json's error form, after a stray log line
        sys.stderr.write("2020-01-01 INFO stray log line\n" + json.dumps({"error": {"code": val, "message": "m",
                                                                                   "data": {}}}) + "\n")
        sys.exit(1)
    elif kind == "errjsonpretty":  # the same, spread over lines, and a refused reply's own "code" form on stdout
        sys.stderr.write("note\n" + json.dumps({"error": {"code": val, "message": "m"}}, indent=2) + "\n")
        sys.exit(1)
    elif kind == "statusjson":
        sys.stdout.write(json.dumps({"status": "refused", "code": val}) + "\n")
        sys.exit(2)
    elif kind == "okjson":  # an answer that names an error code is not an error
        print(json.dumps({"error": {"code": val}}))
    elif kind == "rawerr":
        sys.stderr.write(val + "\n")
        sys.exit(1)
    elif kind == "othersecret":
        sys.stderr.write("cannot reach postgresql://owner:other-Secret-9@db.example:5432/x; password=kv-Secret-8 "
                         "pw again " + os.environ["OKG_DSN"].split(":")[2].split("@")[0] + "\n")
        sys.exit(1)
    elif kind == "usage":
        sys.stderr.write("okg: error: unrecognized arguments\n")
        sys.exit(2)
    elif kind == "leak":
        print("connecting to " + os.environ["OKG_DSN"])
        sys.stderr.write("password " + os.environ["OKG_DSN"].split(":")[2].split("@")[0] + "\n")
    elif kind == "graph":
        print("inspect ok \u00b7 complete \u00b7 generation " + val)
if argv[:1] == ["inspect"] and "--target" in argv and os.environ.get("FAKE_GENERATION"):
    print("inspect ok \u00b7 complete \u00b7 generation " + os.environ["FAKE_GENERATION"])
'''.replace("TOP_HELP", repr(TOP_HELP), 1)


@pytest.fixture
def box(tmp_path):
    """A runner configuration over the fake okg, and where the fake logs its invocations."""
    (tmp_path / "tree" / "src" / "okg").mkdir(parents=True)
    (tmp_path / "deploys" / "dep").mkdir(parents=True)
    fake = tmp_path / "fake_okg.py"
    fake.write_text(FAKE)
    log = tmp_path / "fake.log"

    def make(**kw):
        return okg_cli.RunnerConfig(**{
            "python": sys.executable, "src": str(tmp_path / "tree" / "src"), "deployment": "dep",
            "deployment_dir": str(tmp_path / "deploys" / "dep"), "dsn": DSN, "entry": str(fake),
            "env": (("FAKE_OKG_LOG", str(log)),), "timeout_s": 30.0, **kw})

    def invocations():
        return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

    made: list[okg_cli.Runner] = []

    def runner(**kw):
        r = okg_cli.Runner(make(**kw), tmp_path / "priv" / "okg-cli")
        made.append(r)
        return r

    yield {"tmp": tmp_path, "make": make, "runner": runner, "invocations": invocations, "fake": fake}
    for r in made:
        r.close()


def _rows(runner):
    return [json.loads(x) for x in runner.log_path.read_text().splitlines()]


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _ask(sess_or_path, token, argv, raw: bytes | None = None, wait: float = 60.0) -> dict:
    """One request over a session's socket, as the sandbox's `okg` program sends it."""
    path = str(sess_or_path.sock_path) if hasattr(sess_or_path, "sock_path") else str(sess_or_path)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(wait)
    s.connect(path)
    s.sendall(raw if raw is not None else json.dumps({"token": token, "argv": argv}).encode() + b"\n")
    buf = b""
    while data := s.recv(65536):
        buf += data
    s.close()
    out = json.loads(buf)
    return {"rc": out["rc"], "stdout": base64.b64decode(out["stdout"]).decode(),
            "stderr": base64.b64decode(out["stderr"]).decode()}


# ---- 1. arguments pass through unchanged, as an argument vector -------------------------------------------------

NASTY = [
    ["search", "two words"],
    ["search", "a 'single' and \"double\" quoted"],
    ["search", "x; touch /tmp/okg-cli-test-pwned"],
    ["search", "$(touch /tmp/okg-cli-test-pwned) `id` ${HOME} && || | > /dev/null < /etc/passwd"],
    ["search", "line one\nline two\ttab"],
    ["search", "--query", "-leading-dash"],
    ["search", "--", "--deployment", "--dsn", "@/etc/passwd"],
    ["search", "--dsn x one token with a space is plain text"],
    ["search", "unicode \u00e9\u4e2d\U0001f600 text"],
    ["search", "v" * 100_000],
    ["search", "", " ", "*", "?", "~", "\\", "%s", "{}"],
    ["expand", "node:1", "--depth", "2", "--edge-type", "[\"a\", \"b\"]"],
    ["inspect", "--args", '{"target": {"kind": "graph"}}'],
    ["filter", "--args={\"limit\": 1}", "--json"],
    ["--json", "aggregate", "--by", "a,b"],
    ["map", "--projection", "x", "-h"],
    ["search", "--no-concept-expansion", "q", "--generation-id", "g", "--authority", "{}"],
]


@pytest.mark.parametrize("argv", NASTY, ids=range(len(NASTY)))
def test_an_allowed_command_reaches_okg_with_its_arguments_unchanged(box, argv):
    r = box["runner"]().execute("q1", "s", list(argv))
    assert r.rc == 0, r.stderr
    (inv,) = box["invocations"]()
    i = next(k for k, x in enumerate(argv) if x in SIX)
    assert inv["argv"] == argv[:i + 1] + ["--deployment", "dep"] + argv[i + 1:]
    assert not Path("/tmp/okg-cli-test-pwned").exists()
    assert inv["cwd"] == str(box["tmp"] / "deploys" / "dep") and inv["stdin"] == ""


def test_the_child_command_line_is_the_fixed_interpreter_and_entry(box):
    cfg_ = box["make"]()
    assert okg_cli.child_argv(cfg_, ["search", "q"], "search") == [
        sys.executable, str(box["fake"]), "search", "--deployment", "dep", "q"]
    plain = box["make"](entry=None)
    assert okg_cli.child_argv(plain, ["--json", "map", "x"], "map") == [
        sys.executable, "-c", okg_cli.ENTRY_CODE, "--json", "map", "--deployment", "dep", "x"]
    assert "console_main" in okg_cli.ENTRY_CODE
    assert okg_cli.child_argv(plain, ["--help"], "--help")[-1] == "--help"
    src = Path(okg_cli.__file__).read_text()
    assert "shell=True" not in src.replace('"shell=True"', "") and "os.system" not in src


# ---- 2 and 3. refused before anything runs ----------------------------------------------------------------------

REFUSED = [
    # another command
    (["query", "select 1"], "command"), (["--json", "query", "select 1"], "command"), (["migrate"], "command"),
    (["db", "drop"], "command"), (["run"], "command"), (["ingest"], "command"), (["publish"], "command"),
    (["mcp-serve"], "command"), (["install"], "command"), (["audit"], "command"), (["--version"], "command"),
    (["--", "search", "q"], "command"), (["searc", "q"], "command"), (["Search", "q"], "command"),
    (["search ", "q"], "command"), (["-h", "query"], "command"), (["--help", "search"], "command"),
    (["--json"], "command"), (["agent-ssh-run", "--route", "x"], "command"),
    # the deployment, in every spelling the parser takes
    (["search", "--deployment", "other", "q"], "deployment"), (["search", "--deployment=other", "q"], "deployment"),
    (["search", "q", "--deployment", "other"], "deployment"), (["search", "--dep", "other", "q"], "deployment"),
    (["search", "--de=other", "q"], "deployment"), (["search", "--d", "other"], "deployment"),
    (["inspect", "--deploymen", "other"], "deployment"), (["--json", "map", "--deployment", "o"], "deployment"),
    (["search", "--query", "q", "--deployment"], "deployment"),
    # the database
    (["inspect", "--dsn", "postgresql://a/b"], "dsn"), (["search", "--dsn=postgresql://a/b", "q"], "dsn"),
    (["search", "--ds", "postgresql://a/b", "q"], "dsn"), (["search", "--ds=x", "q"], "dsn"),
    # the embedder
    (["search", "--embedder", "hash", "q"], "embedder"), (["search", "--em=hash", "q"], "embedder"),
    (["search", "--e", "hash", "q"], "embedder"), (["search", "--embed", "hash", "q"], "embedder"),
    # an access context on the command line
    (["search", "--nomos-access-context-json", "{}", "q"], "nomos-access-context-json"),
    (["search", "--nomos=x", "q"], "nomos-access-context-json"), (["search", "--no", "{}"], "nomos-access-context-json"),
    # a host file or standard input through --args
    (["inspect", "--args", "@/etc/passwd"], "args-file"), (["inspect", "--args=@/etc/passwd"], "args-file"),
    (["inspect", "--args", "-"], "args-file"), (["inspect", "--args=-"], "args-file"),
    (["search", "--ar", "@f", "q"], "args-file"), (["search", "--arg=@f", "q"], "args-file"),
    (["search", "--a", "@f"], "args-file"), (["inspect", "--args", "--", "@/etc/passwd"], "args-file"),
    (["inspect", "--args"], "args-file"), (["inspect", "--args", " @/etc/passwd"], "args-file"),
    (["inspect", "--args", "[1]"], "args-file"), (["inspect", "--args", "--target", "{}"], "args-file"),
    (["map", "--args", '{"a": 1}', "--args", "@x"], "args-file"),
    # not text an argument vector can carry
    (["search", "a\0b"], "text"), (["search", "\ud800"], "text"),
    (["search"] + ["x"] * 300, "size"), (["search", "v" * 200_000], "size"),
    ("search q", "request"), (["search", 5], "request"), ({"0": "search"}, "request"), (None, "request"),
]


@pytest.mark.parametrize("argv, key", REFUSED, ids=range(len(REFUSED)))
def test_a_refused_form_runs_nothing(box, argv, key):
    runner = box["runner"]()
    r = runner.execute("q1", "s", argv)
    assert r.rc == okg_cli.EXIT_REFUSED and r.stdout == b"" and b"refused by this session's runner" in r.stderr
    assert box["invocations"]() == []  # the fake okg never started
    (row,) = _rows(runner)
    assert row["refused_by_runner"] is True and row["refusal"] == key and row["exit_code"] == okg_cli.EXIT_REFUSED
    assert row["command"] is None and row["stdout_bytes"] == 0


def test_the_forbidden_options_are_the_ones_okgs_parsers_take():
    """Every prefix of at least `--x` of a forbidden option is refused; the options that only look alike pass."""
    for option in okg_cli.FORBIDDEN_OPTIONS:
        for n in range(3, len(option) + 1):
            for form in ([option[:n], "v"], [option[:n] + "=v"]):
                key = okg_cli.check_argv(["search", *form])[1]  # `--d` is refused as the first it could mean
                assert key in {o.lstrip("-") for o in okg_cli.FORBIDDEN_OPTIONS if o.startswith(option[:n])}, form
    for fine in (["--no-concept-expansion"], ["--depth", "2"], ["--direction", "out"], ["--edge-type", "x"],
                 ["--expand-concepts", "false"], ["--next", "t"], ["--attr-filter", "k=v"], ["--authority", "{}"],
                 ["--allow-unverified-embedding-provenance"], ["--select", "a,b"], ["--scope", "all"]):
        assert okg_cli.check_argv(["search", *fine]) == ("search", None, None), fine


def test_help_is_allowed_and_cut_down_to_the_six_commands(box):
    runner = box["runner"]()
    for argv in (["--help"], ["-h"]):
        r = runner.execute("q1", "s", argv)
        text = r.stdout.decode()
        assert r.rc == 0 and text.startswith("usage: okg [-h]")
        assert "{search,inspect,expand,filter,aggregate,map}" in text and "inspect)" in text
        for other in ("migrate", "query", "install", "second line", "Database tools", "Run a pipeline", "audit",
                      "Each still runs"):
            assert other not in text
        assert all(f"    {c} " in text for c in SIX) and "This session offers only" in text and "--json" in text
    r = runner.execute("q1", "s", [])  # okg with no command prints its help and exits 2: the same cut
    assert r.rc == 2 and b"migrate" not in r.stdout and b"    search " in r.stdout
    r = runner.execute("q1", "s", ["expand", "--help"])
    assert r.rc == 0 and r.stdout.decode().startswith("usage: okg expand")
    assert box["invocations"]()[-1]["argv"] == ["expand", "--deployment", "dep", "--help"]


def test_help_with_anything_before_it_is_an_error_not_the_whole_command_list(box):
    runner = box["runner"](env=(("FAKE_OKG_LOG", str(box["tmp"] / "fake.log")), ("FAKE_HELP_PREFIX", "warning: x\n")))
    r = runner.execute("q1", "s", ["--help"])
    assert r.rc == okg_cli.EXIT_RUNNER and r.stdout == b"" and b"did not print its help first" in r.stderr
    with pytest.raises(SystemExit, match="did not print its help"):
        runner.help_texts()


def test_okgs_output_never_carries_the_connection_string(box):
    runner = box["runner"]()
    r = runner.execute("q1", "s", ["search", "fake:leak"])
    assert r.rc == 0 and b"pw-Zq7" not in r.stdout + r.stderr
    assert r.stdout == b"connecting to [connection string removed]\n"
    assert r.stderr == b"password [connection string removed]\n"


def test_the_login_role_is_asked_by_the_runner_itself_and_must_be_the_files(box):
    info = (("database", "graphdb"), ("role", "reader"))
    runner = box["runner"](dsn_info=info)
    assert runner.check_role() == {"checked": True, "role": "reader"}
    inv = box["invocations"]()[-1]["argv"]
    assert inv == ["query", "--deployment", "dep", "--json", okg_cli.ROLE_QUERY]
    assert _rows(runner)[-1]["command"] == "runner:query" and _rows(runner)[-1]["try"] == "setup"
    assert runner.execute("q1", "s", ["query", "--deployment", "dep", "--json", okg_cli.ROLE_QUERY]).rc == 126
    other = box["runner"](dsn_info=info, env=(("FAKE_OKG_LOG", str(box["tmp"] / "fake.log")), ("FAKE_ROLE", "owner")))
    with pytest.raises(SystemExit, match="logs in to the database as 'owner'"):
        other.check_role()


def test_help_that_is_not_okgs_is_an_error_not_a_guess():
    with pytest.raises(okg_cli.OkgCliError):
        okg_cli.restrict_top_help("usage: something else\n\npositional arguments:\n  {a,b}\n    a   A\n")
    out = okg_cli.restrict_top_help(TOP_HELP)
    assert out.count("{search,inspect,expand,filter,aggregate,map}") == 2 and "New here" not in out


# ---- 4. limits ---------------------------------------------------------------------------------------------------

def test_the_time_limit_kills_the_command_and_its_children(box):
    runner = box["runner"](timeout_s=1.0)
    pidfile = box["tmp"] / "grandchild.pid"
    t0 = time.time()
    r = runner.execute("q1", "s", ["search", f"fake:spawn:{pidfile}"])
    assert r.rc == okg_cli.EXIT_TIMEOUT and time.time() - t0 < 10
    assert b"stopped by this session's runner after 1 s" in r.stderr
    row = _rows(runner)[-1]
    assert row["timed_out"] is True and row["leaked_processes"] == 0 and row["exit_code"] == okg_cli.EXIT_TIMEOUT
    assert not _alive(int(pidfile.read_text()))


def test_a_child_left_behind_by_a_finished_command_is_killed_too(box):
    runner = box["runner"]()
    pidfile = box["tmp"] / "orphan.pid"
    r = runner.execute("q1", "s", ["search", f"fake:orphan:{pidfile}"])
    assert r.rc == 0 and _rows(runner)[-1]["leaked_processes"] == 0
    time.sleep(0.2)
    assert not _alive(int(pidfile.read_text()))


def test_output_over_the_cap_is_cut_and_says_so(box):
    runner = box["runner"](output_bytes=2048)
    r = runner.execute("q1", "s", ["search", "fake:big:300000", "fake:bigerr:5000"])
    assert r.rc == 0 and r.stdout.startswith(b"o" * 2048)
    assert b"[okg runner: standard output cut at 2048 bytes of 300000]" in r.stdout and len(r.stdout) < 2200
    assert b"[okg runner: standard error cut at 2048 bytes of 5000]" in r.stderr
    assert b"standard output was cut at 2048 bytes" in r.stderr and len(r.stderr) < 2300
    row = _rows(runner)[-1]
    assert row["truncated"] is True and row["stdout_bytes"] == 300000 and row["stderr_bytes"] == 5000
    small = runner.execute("q1", "s", ["search", "fake:big:2048"])
    assert small.stdout == b"o" * 2048 and _rows(runner)[-1]["truncated"] is False


def test_at_most_parallel_commands_run_at_once_and_the_rest_wait(box):
    runner = box["runner"](parallel=2)
    t0 = time.time()
    threads = [threading.Thread(target=runner.execute, args=("q1", "s", ["search", "fake:sleep:0.5"]))
               for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert time.time() - t0 >= 1.4  # three rounds of two
    rows = _rows(runner)
    assert len(rows) == 6 and all(r["exit_code"] == 0 for r in rows) and max(r["queued_seconds"] for r in rows) > 0.4


# ---- 5. the child's environment ----------------------------------------------------------------------------------

PLANTED = {"OPENROUTER_API_KEY": "sk-planted-1", "ANTHROPIC_API_KEY": "sk-planted-2", "OPENAI_API_KEY": "sk-planted-3",
           "OPENROUTER_KEY_FILE": "/planted/key", "AGENT_OAUTH_TOKEN": "planted-4", "AGENT_HOME": "/planted/home",
           "EMBED_KEY_FILE": "/planted/embed", "OKG_MCP_ALLOW_WRITES": "1",
           "OKG_MCP_RW_DSN": "postgresql://writer:planted-5@h/db", "OKG_DSN": "postgresql://owner:planted-6@h/db",
           "OKG_MCP_AUTH_TOKEN": "planted-7", "OKG_AGENT": "1", "OKG_DEPLOYMENT": "planted-8",
           "OKG_MCP_EMBEDDER": "planted-9", "OKG_ENVIRONMENT_DESCRIPTOR": "/planted/desc", "PYTHONSTARTUP": "/planted.py",
           "PYTHONINSPECT": "1", "LD_PRELOAD": "/planted.so", "OKG_NOMOS_ACCESS_CONTEXT": "{}", "PGPASSWORD": "planted-10",
           "OKG_LOCAL_ENV": "/planted/local.env", "HOME": "/planted/home", "TMPDIR": "/planted/tmp"}


def test_the_child_environment_is_built_from_scratch(box, monkeypatch):
    for k, v in PLANTED.items():
        monkeypatch.setenv(k, v)
    runner = box["runner"](pythonpath=(str(box["tmp"] / "deploys"),))
    assert runner.execute("q1", "s", ["search", "q"]).rc == 0
    env = box["invocations"]()[-1]["env"]
    priv = box["tmp"] / "priv" / "okg-cli"
    want = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "HOME": str(priv / "home"),
            "TMPDIR": str(priv / "tmp"), "OKG_LOCAL_ENV": str(priv / "empty.env"), "OKG_DSN": DSN,
            "OKG_MCP_RO_DSN": DSN, "OKG_DEPLOYMENTS_DIR": str(box["tmp"] / "deploys"),
            "PYTHONPATH": os.pathsep.join([str(box["tmp"] / "tree" / "src"), str(box["tmp"] / "deploys")]),
            "FAKE_OKG_LOG": str(box["tmp"] / "fake.log")}
    assert {k: v for k, v in env.items() if k not in ("LC_CTYPE", "__CF_USER_TEXT_ENCODING")} == want
    blob = json.dumps(env)
    assert not any(v in blob for v in PLANTED.values() if "planted" in v)
    assert not (set(PLANTED) - set(want)) & set(env)  # no planted name at all, whatever its value
    assert "OKG_MCP_ALLOW_WRITES" not in env and "OKG_MCP_RW_DSN" not in env
    assert (priv / "empty.env").read_text() == ""


@pytest.mark.parametrize("entry", [
    "OKG_MCP_ALLOW_WRITES=1", "OKG_MCP_RW_DSN=postgresql://a/b", "OKG_DSN=postgresql://a/b", "OKG_MCP_RO_DSN=x",
    "OPENROUTER_API_KEY=k", "MY_TOKEN=t", "SOME_SECRET=s", "DB_PASSWORD=p", "PGPASSWORD=p", "PYTHONSTARTUP=/x.py",
    "PYTHONPATH=/x", "LD_PRELOAD=/x.so", "PATH=/x", "HOME=/x", "OKG_AGENT=1", "OKG_DEPLOYMENT=other",
    "OKG_MCP_EMBEDDER=hash", "OKG_ENVIRONMENT_DESCRIPTOR=/d", "OKG_LOCAL_ENV=/x", "OKG_TEST_DSN=x", "bad name=1",
    "NOEQUALS", "FOLDER=postgresql://u:pw@host/db", "ALLOW_WRITE=1"])
def test_a_host_side_variable_that_could_carry_a_secret_or_a_write_switch_is_refused(entry):
    with pytest.raises(SystemExit):
        okg_cli.parse_env([entry])


def test_a_plain_host_side_variable_is_passed(box):
    assert okg_cli.parse_env(["OKG_CODE_REPOS_ROOT=/data/repos", "TWIKI_ROOT=/eos/x"]) == {
        "OKG_CODE_REPOS_ROOT": "/data/repos", "TWIKI_ROOT": "/eos/x"}


def test_the_dsn_file_must_be_private_and_a_url(tmp_path):
    f = tmp_path / "ro.dsn"
    f.write_text(DSN + "\n")
    f.chmod(0o644)
    with pytest.raises(SystemExit, match="owner only"):
        okg_cli.read_dsn(str(f))
    f.chmod(0o600)
    assert okg_cli.read_dsn(str(f)) == (DSN, {"role": "reader", "database": "graphdb"})
    f.write_text("host=h user=u password=p")
    with pytest.raises(SystemExit, match="one connection string"):
        okg_cli.read_dsn(str(f))
    with pytest.raises(SystemExit, match="no file"):
        okg_cli.read_dsn(str(tmp_path / "none"))


# ---- 6. the log and the summary ----------------------------------------------------------------------------------

ROW_KEYS = {"time", "try", "session", "argv", "argv_bytes", "argv_sha256", "command", "exit_code", "seconds", "queued_seconds", "stdout_bytes",
            "stderr_bytes", "truncated", "timed_out", "cancelled", "refused_by_runner", "refusal",
            "okg_refusal_code", "okg_error_code", "leaked_processes", "refusal_code", "refusal_source", "stderr",
            "stderr_logged_truncated"}


def test_every_command_is_one_complete_log_line(box):
    runner = box["runner"]()
    runner.execute("q7", "sess1", ["search", "a\nb", "fake:echo:x"])
    runner.execute("q7", "sess1", ["query", "select 1"])
    lines = runner.log_path.read_text().splitlines()
    assert len(lines) == 2 and oct(runner.log_path.stat().st_mode & 0o777) == "0o600"
    ok, refused = (json.loads(x) for x in lines)
    assert set(ok) == ROW_KEYS == set(refused)
    assert ok["try"] == "q7" and ok["session"] == "sess1" and ok["argv"] == ["search", "a\nb", "fake:echo:x"]
    assert ok["command"] == "search" and ok["exit_code"] == 0 and ok["seconds"] >= 0.3 and ok["stdout_bytes"] == 7
    assert ok["refused_by_runner"] is False and ok["refusal"] is None and ok["time"].endswith("Z")
    assert refused["refused_by_runner"] is True and refused["refusal"] == "command" and refused["exit_code"] == 126
    assert DSN not in runner.log_path.read_text() and "pw-Zq7" not in runner.log_path.read_text()


def test_a_long_refused_request_is_logged_without_its_arguments(box):
    runner = box["runner"]()
    runner.execute("q1", "s", ["query", "x" * 10_000])
    row = _rows(runner)[-1]
    assert row["argv"] is None and row["argv_bytes"] > 10_000 and len(row["argv_sha256"]) == 64
    runner.execute("q1", "s", ["search", "--bogus", "y" * 100_000])  # an accepted one too
    row = _rows(runner)[-1]
    assert row["argv"] is None and row["argv_bytes"] > 100_000 and row["exit_code"] == 0
    assert runner.log_path.stat().st_size < 3000


def test_okgs_refusal_and_error_codes_are_read_from_its_output(box):
    runner = box["runner"]()
    codes = []
    for arg in ("fake:refuse:agent_surface_kind_unserved", "fake:refusejson:invalid_operator_arguments",
                "fake:error:read_args_invalid", "fake:usage", "fake:echo:fine"):
        runner.execute("q1", "s", ["search", arg])
        row = _rows(runner)[-1]
        codes.append((row["exit_code"], row["okg_refusal_code"], row["okg_error_code"]))
    assert codes == [(2, "agent_surface_kind_unserved", None), (2, "invalid_operator_arguments", None),
                     (1, None, "read_args_invalid"), (2, "usage", None), (0, None, None)]


def test_a_try_summary_counts_its_commands(box):
    runner = box["runner"](timeout_s=1.0)
    sess = runner.open("q9", box["tmp"] / "s.sock")
    for argv in (["search", "fake:echo:a"], ["search", "fake:refuse:some_code"], ["map", "fake:error:bad_thing"],
                 ["query", "x"], ["inspect", "--dsn", "x"], ["expand", "fake:sleep:5"]):
        _ask(sess, sess.token, argv)
    s = sess.finish()
    assert s == sess.finish()  # a second call changes nothing
    assert s["commands"] == 6 and s["commands_run"] == 4
    assert s["by_command"] == {"search": 2, "map": 1, "expand": 1}
    assert s["okg_refusals"] == {"some_code": 1} and s["okg_errors"] == {"bad_thing": 1}
    assert s["runner_refusals"] == {"command": 1, "dsn": 1} and s["timeouts"] == 1
    assert s["exit_codes"] == {"0": 1, "2": 1, "1": 1, "126": 2, "124": 1} and s["seconds"] >= 1.3
    assert s["session"] == sess.id and all(r["session"] == sess.id and r["try"] == "q9" for r in _rows(runner))
    assert not (box["tmp"] / "s.sock").exists()


# ---- 7. one socket and one token per try -------------------------------------------------------------------------

def test_a_try_cannot_use_another_trys_token_or_reach_it_without_one(box):
    runner = box["runner"]()
    a, b = runner.open("qa", box["tmp"] / "a.sock"), runner.open("qb", box["tmp"] / "b.sock")
    assert a.token != b.token and a.sock_path != b.sock_path and len(a.token) == 64
    assert oct(os.stat(a.sock_path).st_mode & 0o777) == "0o600"
    for token in (b.token, "", "x" * 64, a.token[:-1], a.token + "0", None, 7, ["x"]):
        out = _ask(a, token, ["search", "q"])
        assert out["rc"] == okg_cli.EXIT_REFUSED and "not the session's token" in out["stderr"]
    for raw in (b"not json\n", b"[]\n", b'{"argv": ["search"]}\n', b"\n", b'{"token": "' + a.token.encode() + b'"}\n'):
        assert _ask(a, None, None, raw=raw)["rc"] == okg_cli.EXIT_REFUSED
    assert box["invocations"]() == []
    assert _ask(a, a.token, ["search", "fake:echo:mine"])["stdout"] == "echo mine\n"
    rows = _rows(runner)
    assert [r["refusal"] for r in rows[:8]] == ["token"] * 8 and all(r["try"] == "qa" for r in rows)
    assert a.config() == {"socket": str(a.sock_path), "token": a.token, "wait_s": 90.0}
    assert "TCP" not in str(type(a._listener)) and a._listener.family == socket.AF_UNIX


def test_an_over_long_request_is_refused_without_reading_it_all(box):
    runner = box["runner"]()
    sess = runner.open("q1", box["tmp"] / "s.sock")
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(30)
    s.connect(str(sess.sock_path))
    try:
        s.sendall(b"x" * (okg_cli.MAX_REQUEST_BYTES + 200_000))
    except OSError:
        pass  # the runner hung up first
    buf = b""
    try:
        while data := s.recv(65536):
            buf += data
    except OSError:
        pass
    s.close()
    sess.finish()
    assert _rows(runner)[-1]["refusal"] == "size" and box["invocations"]() == []


def test_a_slow_or_malformed_request_is_answered_logged_and_let_go(box, monkeypatch):
    monkeypatch.setattr(okg_cli, "REQUEST_WAIT_S", 1.0)
    monkeypatch.setattr(okg_cli, "REPLY_LINGER_S", 0.5)
    runner = box["runner"]()
    sess = runner.open("q1", box["tmp"] / "s.sock")
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(10)
    s.connect(str(sess.sock_path))
    t0 = time.time()
    got = b""
    try:
        for _ in range(40):  # one byte every 0.2 s, never a whole request
            s.sendall(b"x")
            time.sleep(0.2)
    except OSError:
        pass
    try:
        while data := s.recv(65536):
            got += data
    except OSError:
        pass
    s.close()
    assert time.time() - t0 < 9.5 and _rows(runner)[-1]["refusal"] == "request"
    deep = b'{"token": "x", "argv": ' + b"[" * 200_000 + b"\n"
    assert _ask(sess, None, None, raw=deep)["rc"] in (okg_cli.EXIT_REFUSED, okg_cli.EXIT_RUNNER)
    assert _rows(runner)[-1]["refusal"] == "request" and box["invocations"]() == []
    time.sleep(1.0)
    assert not [t for t in sess._threads if t.is_alive()]
    sess.finish()


def test_connections_far_past_a_trys_share_get_no_thread(box, monkeypatch):
    monkeypatch.setattr(okg_cli, "MAX_HANDLERS", 6)
    runner = box["runner"]()
    sess = runner.open("q1", box["tmp"] / "s.sock")
    socks = []
    for _ in range(20):  # twenty connections that send nothing
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        c.connect(str(sess.sock_path))
        socks.append(c)
    time.sleep(1.0)
    assert len([t for t in sess._threads if t.is_alive()]) <= 6 and sess.dropped >= 10
    for c in socks:
        c.close()
    assert sess.finish()["dropped_connections"] == sess.dropped


def test_a_try_has_a_budget_of_requests(box, monkeypatch):
    monkeypatch.setattr(okg_cli, "MAX_COMMANDS_PER_TRY", 3)
    runner = box["runner"]()
    sess = runner.open("q1", box["tmp"] / "s.sock")
    codes = [_ask(sess, sess.token, ["query", "x"])["rc"] for _ in range(3)]
    over = [_ask(sess, sess.token, ["search", "q"]) for _ in range(5)]
    assert codes == [126] * 3 and all(o["rc"] == 126 and "more than 3 okg commands" in o["stderr"] for o in over)
    assert box["invocations"]() == [] and len(_rows(runner)) == 4  # three refusals and the first one past the budget
    assert sess.finish()["runner_refusals"] == {"command": 3, "budget": 5}


def test_a_live_caller_is_not_taken_for_one_that_hung_up(box):
    a, b = socket.socketpair()
    a.setblocking(False)
    assert okg_cli.Session._gone(a) is False
    b.sendall(b"more")
    assert okg_cli.Session._gone(a) is False
    b.close()
    a.recv(10)
    assert okg_cli.Session._gone(a) is True
    a.close()
    assert "import select" not in Path(okg_cli.__file__).read_text()  # select() fails past 1024 open descriptors


def test_commands_of_two_tries_at_once_do_not_mix(box):
    runner = box["runner"](parallel=4)
    a, b = runner.open("qa", box["tmp"] / "a.sock"), runner.open("qb", box["tmp"] / "b.sock")
    got: dict[str, list[str]] = {"qa": [], "qb": []}

    def one(sess, name, i):
        got[name].append(_ask(sess, sess.token, ["search", f"fake:echo:{name}-{i}"])["stdout"])

    threads = [threading.Thread(target=one, args=(s, n, i)) for i in range(4) for s, n in ((a, "qa"), (b, "qb"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for name in ("qa", "qb"):
        assert sorted(got[name]) == [f"echo {name}-{i}\n" for i in range(4)]
    sa, sb = a.finish(), b.finish()
    assert sa["commands"] == sb["commands"] == 4 and sa["session"] != sb["session"]
    for r in _rows(runner):
        assert r["argv"][1].startswith(f"fake:echo:{r['try']}-")
        assert r["session"] == (a.id if r["try"] == "qa" else b.id)


def test_one_try_cannot_hold_every_slot_of_the_run(box):
    runner = box["runner"](parallel=2)
    a, b = runner.open("qa", box["tmp"] / "a.sock"), runner.open("qb", box["tmp"] / "b.sock")
    hogs = [threading.Thread(target=_ask, args=(a, a.token, ["search", "fake:sleep:1.5"])) for _ in range(4)]
    for t in hogs:
        t.start()
    time.sleep(0.4)  # the first try now has four commands asked for; it may run one at a time (half of two slots)
    t0 = time.time()
    assert _ask(b, b.token, ["search", "fake:echo:b"])["stdout"] == "echo b\n"
    assert time.time() - t0 < 1.2  # the second try did not wait behind them
    for s_ in (a, b):
        s_.finish()
    for t in hogs:
        t.join(timeout=20)


def test_more_connections_than_a_try_may_hold_are_answered_busy(box):
    runner = box["runner"](parallel=1)
    sess = runner.open("q1", box["tmp"] / "s.sock")
    out: list[dict] = []
    n = okg_cli.MAX_CONNECTIONS + 4
    threads = [threading.Thread(target=lambda: out.append(_ask(sess, sess.token, ["search", "fake:sleep:0.4"])))
               for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    busy = [o for o in out if o["rc"] == okg_cli.EXIT_RUNNER and "at once" in o["stderr"]]
    assert len(busy) >= 1 and len(busy) + sum(o["rc"] == 0 for o in out) == n
    assert len(box["invocations"]()) == n - len(busy) <= okg_cli.MAX_CONNECTIONS
    assert sess.finish()["runner_refusals"] == {"busy": len(busy)}


def test_a_caller_that_hangs_up_stops_its_command(box):
    runner = box["runner"]()
    sess = runner.open("q1", box["tmp"] / "s.sock")
    pidfile = box["tmp"] / "g.pid"
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(str(sess.sock_path))
    s.sendall(json.dumps({"token": sess.token, "argv": ["search", f"fake:spawn:{pidfile}"]}).encode() + b"\n")
    for _ in range(200):
        if pidfile.exists() and pidfile.read_text():
            break
        time.sleep(0.05)
    s.close()  # the agent's shell stopped the `okg` program
    for _ in range(100):
        if runner.log_path.exists() and _rows(runner):
            break
        time.sleep(0.05)
    row = _rows(runner)[-1]
    assert row["cancelled"] is True and row["exit_code"] == okg_cli.EXIT_RUNNER and row["seconds"] < 15
    assert not _alive(int(pidfile.read_text()))
    assert sess.finish()["cancelled"] == 1


def test_the_end_of_a_try_kills_its_running_commands_and_leaves_none(box):
    runner = box["runner"]()
    sess = runner.open("q1", box["tmp"] / "s.sock")
    pidfile = box["tmp"] / "g.pid"
    out: list[dict] = []
    t = threading.Thread(target=lambda: out.append(_ask(sess, sess.token, ["search", f"fake:spawn:{pidfile}"])))
    t.start()
    for _ in range(200):
        if pidfile.exists() and pidfile.read_text():
            break
        time.sleep(0.05)
    t0 = time.time()
    summary = sess.finish()
    t.join(timeout=10)
    assert time.time() - t0 < 10 and summary["cancelled"] == 1 and out[0]["rc"] == okg_cli.EXIT_RUNNER
    assert not _alive(int(pidfile.read_text())) and not sess.sock_path.exists()
    with pytest.raises(OSError):  # nothing listens any more
        _ask(box["tmp"] / "s.sock", sess.token, ["search", "q"])


def test_a_socket_path_swapped_by_the_sandbox_is_not_followed(box):
    """The try's folder is writable inside the sandbox: a symlink put where the socket was is left alone."""
    runner = box["runner"]()
    sess = runner.open("q1", box["tmp"] / "s.sock")
    victim = box["tmp"] / "victim.txt"
    victim.write_text("keep")
    os.unlink(sess.sock_path)
    os.symlink(victim, sess.sock_path)
    sess.finish()
    assert victim.read_text() == "keep" and os.path.islink(sess.sock_path)


def test_a_socket_path_too_long_for_a_unix_socket_is_refused(box):
    with pytest.raises(okg_cli.OkgCliError, match="too long"):
        box["runner"]().open("q1", box["tmp"] / ("d" * 120) / "s.sock")


# ---- the `okg` program of the sandbox ----------------------------------------------------------------------------

def _shim(sess, argv, tmp, stdin=None):
    conf = tmp / f"okgcli-{sess.id}.json"
    conf.write_text(json.dumps(sess.config()))
    return subprocess.run([sys.executable, "-I", str(okg_cli.SHIM), *argv], capture_output=True, text=True,
                          env={"OKG_CLI_CONFIG": str(conf), "PATH": "/usr/bin:/bin"}, input=stdin, timeout=120)


def test_the_okg_program_repeats_okgs_output_and_exit_code(box):
    runner = box["runner"](timeout_s=1.0)
    sess = runner.open("q1", box["tmp"] / "s.sock")
    r = _shim(sess, ["search", "it's; $(x)", "fake:echo:hello"], box["tmp"])
    assert (r.returncode, r.stdout, r.stderr) == (0, "echo hello\n", "")
    assert box["invocations"]()[-1]["argv"] == ["search", "--deployment", "dep", "it's; $(x)", "fake:echo:hello"]
    r = _shim(sess, ["search", "fake:refuse:some_code"], box["tmp"])
    assert r.returncode == 2 and "search refused some_code" in r.stderr and r.stdout == ""
    r = _shim(sess, ["query", "select 1"], box["tmp"])
    assert r.returncode == 126 and "is not offered here" in r.stderr
    r = _shim(sess, ["search", "fake:sleep:30"], box["tmp"])
    assert r.returncode == 124 and "time limit" in r.stderr
    r = _shim(sess, ["--help"], box["tmp"], stdin="ignored")
    assert r.returncode == 0 and "{search,inspect,expand,filter,aggregate,map}" in r.stdout
    assert box["invocations"]()[-1]["stdin"] == ""  # the caller's standard input never reaches okg
    sess.finish()
    r = _shim(sess, ["search", "q"], box["tmp"])
    assert r.returncode == 125 and "cannot reach the runner" in r.stderr
    r = subprocess.run([sys.executable, "-I", str(okg_cli.SHIM), "search"], capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 125 and "no session configuration" in r.stderr


def test_the_okg_program_holds_no_harness_import_and_runs_on_an_old_python():
    src = okg_cli.SHIM.read_text()
    imports = {ln.split()[1].split(".")[0] for ln in src.splitlines() if ln.startswith(("import ", "from "))}
    assert imports == {"base64", "json", "os", "socket", "sys"}
    assert "match " not in src and " | None" not in src and ":=" not in src  # Python 3.9 inside the sandbox


# ---- the arm, run.py's flags and the setup identity --------------------------------------------------------------

def _plain(tmp_path, *extra):
    return ["--bundle", str(tmp_path / "b"), "--run-id", "r", "--code-rev", "c", "--private-dir", str(tmp_path),
            "--out", str(tmp_path / "o.json"), "--ledger", str(tmp_path / "l.jsonl"), *extra]


def _cli_flags(box, dsn_file):
    return ["--okg-cli-python", sys.executable, "--okg-cli-src", str(box["tmp"] / "tree" / "src"),
            "--okg-cli-deployment-dir", str(box["tmp"] / "deploys" / "dep"), "--okg-cli-dsn-file", str(dsn_file),
            "--okg-cli-entry", str(box["fake"]), "--okg-cli-env", f"FAKE_OKG_LOG={box['tmp'] / 'fake.log'}",
            "--okg-cli-env", f"FAKE_GENERATION={GEN}"]


@pytest.fixture
def dsn_file(tmp_path):
    f = tmp_path / "ro.dsn"
    f.write_text(DSN + "\n")
    f.chmod(0o600)
    return f


def test_the_arm_is_registered_and_the_older_arms_are_as_they_were():
    arm = arms.resolve("okg-cli")
    assert arm.okg_cli and arm.corpus_kind == "okg-generation" and arm.takes_live_tools and arm.live_tools_optional
    assert not arm.uses_okg and not arm.starts_okg_server and not arm.external_okg and arm.has_tools and arm.okgq
    assert arms.names() == ["corpus", "corpus-live", "live", "no-tools", "none", "okg", "okg-cli", "okg-live", "okg-url"]
    for name in ("okg", "none", "okg-live", "corpus-live", "okg-url", "corpus"):
        a = arms.resolve(name)
        assert not a.okg_cli and not a.live_tools_optional
        assert len(run._arm_info(name)) == 4  # the config's arm lookup is as before for them
    assert run._arm_info("okg-cli") == ("okg-cli", False, True, False, True)
    assert run._arm_info("okg-live") == ("okg-live", False, True, True)
    assert run._arm_info("corpus") == ("corpus", False, True, False)
    assert sandbox.SandboxConfig().record() == {
        "tool": "bubblewrap", "namespaces": ["user", "pid", "ipc", "uts", "net", "cgroup"], "read_only_binds": 0,
        "routes": "unix sockets to the try's MCP proxies and model proxy"}
    ts = arms.Toolset()
    assert ts.okg_cli is None and ts.system_append is None


def test_without_the_runner_a_try_folder_holds_no_okg_program(tmp_path):
    env = sandbox.prepare_dir(tmp_path / "t1", okgq_servers={"s": {"url": "u", "token": "t"}}, python="/usr/bin/python3")
    assert set(env) == {"OKGQ_CONFIG", "PATH_PREFIX"}
    assert sorted(p.name for p in (tmp_path / "t1" / "okg-sandbox" / "bin").iterdir()) == ["okgq"]
    assert sandbox.prepare_dir(tmp_path / "t2", okgq_servers=None, python="/usr/bin/python3") == {}
    assert sorted(p.name for p in (tmp_path / "t2" / "okg-sandbox").iterdir()) == ["bin", "sandbox_launch.py"]


def test_with_the_runner_a_try_folder_holds_the_okg_program_and_its_settings(box):
    sess = box["runner"]().open("q1", box["tmp"] / "s.sock")
    env = sandbox.prepare_dir(box["tmp"] / "t", okgq_servers=None, python="/usr/bin/python3", okg_cli=sess)
    bx = box["tmp"] / "t" / "okg-sandbox"
    assert env == {"OKG_CLI_CONFIG": str(bx / "okgcli.json"), "PATH_PREFIX": str(bx / "bin")}
    assert (bx / "bin" / "okg").read_text().startswith("#!/usr/bin/python3 -I\n")
    assert json.loads((bx / "okgcli.json").read_text()) == sess.config()
    assert oct((bx / "okgcli.json").stat().st_mode & 0o777) == "0o600"
    assert DSN not in "".join(p.read_text() for p in bx.rglob("*") if p.is_file())
    full = sandbox.sandbox_env({"PATH": "/usr/bin"}, env, home=box["tmp"], tmp=box["tmp"])
    assert full["OKG_CLI_CONFIG"] == env["OKG_CLI_CONFIG"] and full["PATH"].startswith(str(bx / "bin") + ":")


HARNESS_KEYS = {"variant", "system_prompt_sha256", "backend", "tool_reply_cap_bytes", "max_output_tokens",
                "final_answer_at_limit"}


def test_the_older_arms_setup_keys_and_flags_are_unchanged(cfg, tmp_path):  # noqa: F811
    live_file = str(cfg["dir"] / "live-tools.toml")
    okg_flags = ["--okg-url", cfg["okg"]["url"], "--okg-token-file", cfg["okg"]["token_file"], "--generation", GEN]
    sets = {
        "none": (["--arm", "none"], HARNESS_KEYS),
        "okg": (["--arm", "okg", "--okg-bin", "okg", "--port", "1", "--mode", "off", "--generation", GEN],
                HARNESS_KEYS),
        "okg-live": (["--arm", "okg-live", *okg_flags, "--live-tools", live_file],
                     HARNESS_KEYS | {"live_tools_sha256", "okg_url", "generation"}),
        "okg-url": (["--arm", "okg-url", *okg_flags], HARNESS_KEYS | {"okg_url", "generation", "arm"}),
        "corpus": (["--arm", "corpus", "--corpus", str(tmp_path), "--shell", "with-tools", "--sandbox-bind", "/x"],
                   HARNESS_KEYS | {"shell", "agent_prompt", "arm"}),
        "corpus-live": (["--arm", "corpus-live", "--corpus", str(tmp_path), "--shell", "with-tools",
                         "--sandbox-bind", "/x", "--live-tools", live_file],
                        HARNESS_KEYS | {"shell", "agent_prompt", "live_tools_sha256", "okg_url", "generation"}),
    }
    for name, (flags, keys) in sets.items():
        a = run._args(_plain(tmp_path, *flags))
        setup = run.setup_identity(a, SYSTEM)
        assert set(setup) == keys, name
        assert not any(k.startswith("okg_cli") for k in setup) and not any("okg_cli" in k for k in run.features(a))
        assert a.okg_cli_python is None and a.okg_cli_timeout == 120.0 and a.okg_cli_parallel == 8
    # their config flags too: the same argument list as before this change for an arm with no okg command line
    a = ec.expand(["--config", cfg["path"], "--variant", "live"], "run", arm_info=run._arm_info)[0]
    assert "--no-leakage-guard" not in a and "--okg-tools" in a and a[-2:] == ["--arm", "okg-live"]


@pytest.mark.parametrize("extra, match", [
    (["--arm", "okg-cli"], "give --shell with-tools or only"),
    (["--arm", "okg-cli", "--shell", "with-tools", "--sandbox-bind", "/x"], "needs --okg-cli-python"),
    (["--arm", "okg-cli", "--shell", "only", "--sandbox-bind", "/x", "CLI"], "needs --generation"),
    (["--arm", "okg-cli", "--shell", "with-tools", "CLI", "--generation", "g"], "give --sandbox-bind"),
    (["--arm", "okg-cli", "--shell", "with-tools", "--sandbox-bind", "/x", "CLI", "--generation", "g", "--okg-url",
      "u"], "drop --okg-url"),
    (["--arm", "okg-cli", "--shell", "with-tools", "--sandbox-bind", "/x", "CLI", "--generation", "g",
      "--okg-allow-query"], "does not use the okg server"),
    (["--arm", "okg-cli", "--shell", "with-tools", "--sandbox-bind", "/x", "CLI", "--generation", "g", "--okg-tools",
      "search,query"], "only with --okg-allow-query"),
    (["--arm", "okg-cli", "--shell", "with-tools", "--sandbox-bind", "/x", "CLI", "--generation", "g", "--corpus",
      "/c"], "takes no --corpus"),
    (["--arm", "none", "--okg-cli-timeout", "5"], "runs no okg command line; drop --okg-cli-timeout"),
    (["--arm", "okg", "--okg-bin", "okg", "--port", "1", "--mode", "off", "--generation", "g", "--okg-cli-src", "/s"],
     "runs no okg command line; drop --okg-cli-src"),
    (["--arm", "none", "--okg-cli-env", "A=b"], "drop --okg-cli-env"),
])
def test_run_refuses_wrong_flags(box, dsn_file, tmp_path, capsys, extra, match):
    flags = []
    for x in extra:
        flags += _cli_flags(box, dsn_file) if x == "CLI" else [x]
    with pytest.raises(SystemExit):
        run._args(_plain(tmp_path, *flags))
    assert match in capsys.readouterr().err


def test_the_arms_setup_names_what_decides_an_answer(box, dsn_file, tmp_path):
    a = run._args(_plain(tmp_path, "--arm", "okg-cli", "--shell", "with-tools", "--sandbox-bind", "/x",
                         "--generation", GEN, "--deployment", "dep", *_cli_flags(box, dsn_file)))
    setup = run.setup_identity(a, SYSTEM)
    assert set(setup) == HARNESS_KEYS | {"shell", "agent_prompt", "arm", "generation", "okg_cli_code_rev",
                                         "okg_cli_deployment", "okg_cli_commands", "okg_cli_timeout_s",
                                         "okg_cli_output_cap_bytes", "okg_cli_help_appended",
                                         "okg_cli_entry_sha256", "okg_cli_env_names"}
    assert setup["okg_cli_env_names"] == "FAKE_GENERATION,FAKE_OKG_LOG" and len(setup["okg_cli_entry_sha256"]) == 64
    assert setup["arm"] == "okg-cli" and setup["generation"] == GEN and setup["okg_cli_code_rev"] == "c"
    assert setup["okg_cli_commands"] == "search,inspect,expand,filter,aggregate,map"
    assert setup["okg_cli_timeout_s"] == 120.0 and setup["okg_cli_output_cap_bytes"] == 1 << 19
    f = run.features(a)
    assert f["arm"] == "okg-cli" and f["okg_tools_allow_list"] is None and f["mcp_sessions_per_question"] == 0
    assert str(dsn_file) in run.sandbox_secrets(a, None, None)
    assert {str(box["tmp"] / "tree" / "src"), str(box["tmp"] / "deploys" / "dep")} <= set(run.private_paths(a))
    vals, _paths = okg_cli.secrets_of(a)
    assert vals == [DSN, "pw-Zq7-synthetic"]
    # another limit, build label or graph is another setup: no resume into these records
    done = {("q1", 1): {"setup": setup}}
    run.check_resume_setup(done, dict(setup), later=run.LATER_SETUP_KEYS)
    for change in ({"okg_cli_timeout_s": 60.0}, {"okg_cli_code_rev": "other"}, {"generation": "g2"},
                   {"okg_cli_help_sha256": "x"}):
        with pytest.raises(SystemExit, match="resume refused"):
            run.check_resume_setup({("q1", 1): {"setup": {**setup, "okg_cli_help_sha256": "h"}}},
                                   {**setup, "okg_cli_help_sha256": "h", **change})


def test_the_builder_has_no_okg_server_and_records_no_secret_or_path(box, dsn_file, tmp_path):
    a = run._args(_plain(tmp_path, "--arm", "okg-cli", "--shell", "with-tools", "--sandbox-bind", "/x",
                         "--generation", GEN, "--deployment", "dep", *_cli_flags(box, dsn_file)))
    ts = arms.resolve("okg-cli").build(arms.ArmContext(args=a, corpus=GEN))
    try:
        assert ts.endpoints == [] and ts.local_tools == [] and ts.okg_cli is not None and ts.system_append is None
        rec = ts.record
        assert rec["okg_server"] is None and rec["okg_instructions_appended"] is False
        c = rec["okg_cli"]
        assert c["commands"] == SIX and c["guide_offered"] is None and c["deployment"] == "dep" and c["source_tree"]["code_rev"] == "c"
        assert c["source_tree"]["path_name"] == "tree/src" and c["database"] == {"role": "reader", "database": "graphdb"}
        assert c["limits"] == {"timeout_s": 120.0, "output_bytes_per_stream": 1 << 19, "parallel": 8,
                               "slots_per_try": 4, "connections_per_try": okg_cli.MAX_CONNECTIONS,
                               "stderr_logged_bytes": okg_cli.LOGGED_STDERR_BYTES}
        assert c["entry"]["file_name"] == "fake_okg.py" and c["extra_env_names"] == ["FAKE_GENERATION", "FAKE_OKG_LOG"]
        blob = json.dumps(rec)
        assert "pw-Zq7" not in blob and str(tmp_path) not in blob and "127.0.0.1" not in blob
        out = asyncio.run(ts.prepare())
        assert out["generation_checked"] is True
        h = out["okg_cli_help"]
        assert h["appended"] is True and h["bytes"] == len(ts.system_append.encode()) and len(h["sha256"]) == 64
        assert list(h["by_command"]) == ["okg --help"] + [f"okg {c_} --help" for c_ in SIX]
        assert out["setup"] == {"okg_cli_help_sha256": h["sha256"], "okg_cli_help_bytes": h["bytes"],
                                "okg_cli_guide_offered": True}
        text = ts.system_append
        assert text.startswith("\n\n## okg shell commands\n\nIn this session `okg` is a command in your shell")
        assert "### `okg search --help`" in text and "usage: okg search [-h]" in text and "migrate" not in text
        assert "leave out --deployment, --dsn and --embedder" in text
        private = json.loads((tmp_path / "r" / "okg-cli" / "runner.json").read_text())
        assert private["src"] == str(box["tmp"] / "tree" / "src") and "pw-Zq7" not in json.dumps(private)
        rows = [json.loads(x) for x in (tmp_path / "r" / "okg-cli" / "commands.jsonl").read_text().splitlines()]
        assert len(rows) == 10 and {r["try"] for r in rows} == {"setup"}
        assert rec["okg_cli"]["commands"] == SIX + ["guide"] and rec["okg_cli"]["guide_offered"] is True
        assert out["okg_cli_login_role"] == {"checked": True, "role": "reader"}
    finally:
        ts.close()


def test_another_generation_refuses_the_run(box, dsn_file, tmp_path):
    a = run._args(_plain(tmp_path, "--arm", "okg-cli", "--shell", "with-tools", "--sandbox-bind", "/x",
                         "--generation", GEN.replace("0123", "0000"), "--deployment", "dep",
                         *_cli_flags(box, dsn_file)))
    ts = arms.resolve("okg-cli").build(arms.ArmContext(args=a, corpus=a.generation))
    try:
        with pytest.raises(SystemExit, match="does not serve generation"):
            asyncio.run(ts.prepare())
    finally:
        ts.close()


CLI_VARIANTS = '''
[variants.cli]
description = "okg as shell commands, no live server"
arm = "okg-cli"
shell = "with-tools"
system_prompt = "live-prompt.md"

[variants.cli-live]
description = "okg as shell commands plus the live servers"
arm = "okg-cli"
shell = "with-tools"
live_tools = "live-tools-noinstr.toml"
system_prompt = "live-prompt.md"

[variants.cli-instr]
description = "the served-instructions switch has no server to read in this arm"
arm = "okg-cli"
shell = "with-tools"
live_tools = "live-tools-instr.toml"
'''


@pytest.fixture()
def cfg3(cfg):  # noqa: F811
    d = cfg["dir"]
    text = (d / "live-tools.toml").read_text()
    assert "okg_instructions = " in text
    (d / "live-tools-noinstr.toml").write_text(text.replace("okg_instructions = true", "okg_instructions = false"))
    (d / "live-tools-instr.toml").write_text(text.replace("okg_instructions = false", "okg_instructions = true"))
    p = d / "eval3.toml"
    p.write_text(BASE + CLI_VARIANTS)
    return {**cfg, "path": str(p)}


def _per_run3(cfg, box, dsn_file, run_id, *extra):
    t = cfg["tmp"]
    return ["--generation", GEN, "--code-rev", "rev-label", "--run-id", run_id, "--private-dir", str(t / "priv"),
            "--out", str(t / f"{run_id}.json"), *_cli_flags(box, dsn_file), *extra]


def test_a_variant_turns_into_the_arms_flags(cfg3, box, dsn_file):
    a = run._args(["--config", cfg3["path"], "--variant", "cli", "--sandbox-bind", "/x",
                   *_per_run3(cfg3, box, dsn_file, "c1")])
    assert a.arm == "okg-cli" and a.shell == "with-tools" and a.live_tools is None and a.okg_tools is None
    assert a.no_leakage_guard is False and a.deployment == "cms"
    b = run._args(["--config", cfg3["path"], "--variant", "cli-live", "--sandbox-bind", "/x",
                   *_per_run3(cfg3, box, dsn_file, "c2")])
    assert Path(b.live_tools).name == "live-tools-noinstr.toml"
    assert {"live_tools_sha256", "arm", "generation"} <= set(run.setup_identity(b, SYSTEM))
    waived = Path(cfg3["dir"]) / "waived.toml"
    waived.write_text((BASE + CLI_VARIANTS).replace("leakage_guard = false", 'leakage_guard = "waived"'))
    argv = ec.expand(["--config", str(waived), "--variant", "cli"], "run", arm_info=run._arm_info)[0]
    assert "--no-leakage-guard" in argv and "--okg-tools" not in argv and "--mode" not in argv
    guard = Path(cfg3["dir"]) / "guard.toml"
    guard.write_text((BASE + CLI_VARIANTS).replace("leakage_guard = false", "leakage_guard = true"))
    with pytest.raises(SystemExit, match="cannot run the leak check"):
        ec.expand(["--config", str(guard), "--variant", "cli"], "run", arm_info=run._arm_info)


def test_the_served_instructions_switch_is_refused_not_ignored(cfg3, box, dsn_file):
    a = run._args(["--config", cfg3["path"], "--variant", "cli-instr", "--sandbox-bind", "/x",
                   *_per_run3(cfg3, box, dsn_file, "c3")])
    with pytest.raises(SystemExit, match="okg_instructions = true"):
        arms.resolve("okg-cli").build(arms.ArmContext(args=a, corpus=GEN))


# ---- in the sandbox (Linux with bubblewrap) ---------------------------------------------------------------------

def _ctx(short_tmp, runner):  # noqa: F811
    ctx = backends.make_context("harness", model="openai/gpt-6-luna", effort="medium", ledger=None, run_id="t",
                                log_dir=short_tmp / "logs")
    ctx.shell = "with-tools"
    ctx.sandbox = sandbox.SandboxConfig(bwrap=BWRAP, shell_timeout_s=60, okg_cli=runner)
    ctx.tmp_root = str(short_tmp / "agent-tmp")
    (short_tmp / "agent-tmp").mkdir(exist_ok=True)
    return ctx


class _Shell:
    """A model stand-in that asks bash for each command in turn, then answers."""

    def __init__(self, cmds):
        self.cmds, self.n, self.systems = cmds, 0, []

    async def chat(self, messages, **kw):
        self.systems.append(messages[0]["content"])
        self.n += 1
        if self.n <= len(self.cmds):
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"c{self.n}", "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": self.cmds[self.n - 1]})}}]}, {}
        return {"role": "assistant", "content": "done", "finish_reason": "stop"}, {}

    async def aclose(self):
        return None


@linux_bwrap
def test_the_shell_check_runs_the_sandboxs_okg_and_three_refused_forms(box, short_tmp):  # noqa: F811
    runner = box["runner"]()
    out = asyncio.run(backends.shell_check(_ctx(short_tmp, runner), [], base_prompt=SYSTEM, tool_timeout=30,
                                           setup_retries=0, secret_values=[DSN, "pw-Zq7-synthetic"],
                                           secret_paths=[str(box["tmp"])]))
    assert out["passed"] and out["nothing_left"] and out["okg_cli"] == {"help_commands": 6, "refused_forms": 3}
    assert out["okgq_tools"] is None and out["mcp_servers"] == []
    assert [i["argv"] for i in box["invocations"]()] == [["--help"]]  # the refused forms never reached okg
    rows = _rows(runner)
    assert [r["refusal"] for r in rows] == [None, "command", "dsn", "args-file"]
    assert {r["try"] for r in rows} == {"shell-check"}


@linux_bwrap
def test_a_shell_check_fails_when_the_runner_would_run_a_forbidden_form(box, short_tmp, monkeypatch):  # noqa: F811
    monkeypatch.setattr(okg_cli, "ALLOWED", okg_cli.ALLOWED + ("query",))
    with pytest.raises(sandbox.SandboxError, match="okg"):
        asyncio.run(backends.shell_check(_ctx(short_tmp, box["runner"]()), [], base_prompt=SYSTEM, tool_timeout=30,
                                         setup_retries=0, secret_values=[], secret_paths=[]))


@linux_bwrap
def test_a_sandboxed_try_runs_okg_through_its_own_socket_only(box, short_tmp):  # noqa: F811
    runner = box["runner"]()
    ctx = _ctx(short_tmp, runner)
    other = runner.open("other-try", short_tmp / "other.sock")  # another try's socket, outside this try's folder
    cmds = ["okg search 'two words' \"it's; \\$(id)\" fake:echo:hi; echo rc=$?",
            "okg --help | head -3; okg query 'select 1'; echo rc=$?",
            "okg search --dsn postgresql://x/y q; echo rc=$?; okg inspect --args @/etc/hostname; echo rc=$?",
            f"ls {other.sock_path} 2>&1; echo rc=$?; command -v okg; command -v okgq || echo no-okgq",
            "env | grep -c -e OKG_DSN -e OKG_MCP -e PYTHONPATH; cat $OKG_CLI_CONFIG | head -c 12; echo",
            "okg search fake:refuse:some_code; echo rc=$?"]
    model = _Shell(cmds)
    ans = asyncio.run(backends.answer(ctx, model, [], {"id": "q1", "question": QUESTION}, max_calls=8,
                                      base_prompt=SYSTEM + "\n\n## okg shell commands\n", tool_timeout=60,
                                      answer_timeout=180, setup_retries=0))
    assert ans["stopped"] == "answered", ans["error"]
    a, b, c, d, e, f = (x["response"] for x in ans["calls"])
    assert "echo hi" in a and "rc=0" in a
    assert "usage: okg [-h]" in b and "{search,inspect,expand,filter,aggregate,map}" in b
    assert "'query' is not offered here" in b and "rc=126" in b
    assert c.count("rc=126") == 2 and "--dsn is not taken here" in c and "--args takes a JSON object" in c
    assert "No such file" in d and "okg-sandbox/bin/okg" in d and "no-okgq" in d
    assert e.splitlines()[0] == "0" and '{"socket": ' in e  # no connection variable inside; its own settings only
    assert "search refused some_code" in f and "rc=2" in f
    inv = [i["argv"] for i in box["invocations"]()]
    assert inv[0] == ["search", "--deployment", "dep", "two words", "it's; $(id)", "fake:echo:hi"]
    assert inv[1] == ["--help"] and len(inv) == 3
    s = ans["backend"]["okg_cli"]
    assert s["commands"] == 6 and s["commands_run"] == 3 and s["by_command"] == {"search": 2, "--help": 1}
    assert s["runner_refusals"] == {"command": 1, "dsn": 1, "args-file": 1} and s["okg_refusals"] == {"some_code": 1}
    assert ans["tools_offered"] == ["bash"] and model.systems[0].endswith("## okg shell commands\n")
    assert ans["backend"]["sandbox"]["okg_command"] == "runner outside the sandbox"
    assert DSN not in json.dumps(ans) and "pw-Zq7" not in json.dumps(ans)
    assert other.finish()["commands"] == 0  # nothing of this try reached the other try's socket
    assert not list((short_tmp / "agent-tmp").iterdir())


@linux_bwrap
def test_a_bash_time_limit_stops_the_okg_command_behind_it(box, short_tmp):  # noqa: F811
    runner = box["runner"]()
    ctx = _ctx(short_tmp, runner)
    ctx.sandbox.shell_timeout_s = 2
    pidfile = box["tmp"] / "g.pid"
    ans = asyncio.run(backends.answer(ctx, _Shell([f"okg search fake:spawn:{pidfile}"]), [],
                                      {"id": "q1", "question": QUESTION}, max_calls=3, base_prompt=SYSTEM,
                                      tool_timeout=60, answer_timeout=120, setup_retries=0))
    assert ans["stopped"] == "answered", ans["error"]
    assert "stopped after 2 s" in ans["calls"][0]["response"]
    assert ans["backend"]["okg_cli"]["cancelled"] == 1 and not _alive(int(pidfile.read_text()))


@linux_bwrap
def test_a_whole_run_appends_the_help_and_counts_the_okg_commands(cfg3, box, dsn_file, monkeypatch, short_tmp):  # noqa: F811
    """run.py end to end with a fake model and the fake okg: the generation check, the appended help, the shell
    check, one try, the record, the summary and the resume rule."""
    def reply(qid, messages, tools):
        if not any(m.get("role") == "tool" for m in messages):
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": "c1", "type": "function", "function": {"name": "bash", "arguments": json.dumps(
                    {"command": "okg search 'rule pins' fake:echo:r; okg query x; okg map fake:refuse:bad_field"})}}]}
        return {"role": "assistant", "content": "rule r pins it"}

    fake = FakeLLM(reply)
    _patch(monkeypatch, fake, [_q("q1")])
    bind = short_tmp / "tools"
    bind.mkdir()
    argv = ["--config", cfg3["path"], "--variant", "cli-live", "--sandbox-bind", str(bind), "--sandbox-bwrap", BWRAP,
            *_per_run3(cfg3, box, dsn_file, "w1"), "--attempts", "1"]
    asyncio.run(run._main(run._args(argv)))
    t = cfg3["tmp"]
    res = json.loads((t / "w1.json").read_text())
    system = fake.answers()[0]["system"]
    assert system.startswith("You answer with okg and live services.\n\n\n## okg shell commands\n")
    assert "### `okg map --help`" in system and "usage: okg map [-h]" in system
    assert sorted(fake.answers()[0]["tools"]) == ["bash", "rucio_events_search", "rucio_get_rse", "rucio_list_rules"]
    assert res["arm"]["name"] == "okg-cli" and res["arm"]["corpus"]["generation"] == GEN
    assert res["arm"]["corpus"]["code_rev"] == "rev-label" and res["generation"] == GEN
    ts = res["run_record"]["arm"]["toolset"]
    assert ts["generation_checked"] is True and ts["okg_cli"]["commands"] == SIX + ["guide"] and ts["okg_server"] is None
    assert ts["okg_cli_help"]["bytes"] == len(system.encode()) - len("You answer with okg and live services.\n".encode())
    assert sorted(ts["live_endpoints"]) == ["events", "rucio"]
    # the run record keeps the prompt file's own digest; the appended text has its own
    assert res["run_record"]["system_prompt"]["sha256"] == run._sha256(b"You answer with okg and live services.\n")
    sc = res["run_record"]["backend"]["shell_check"]
    assert sc["okg_cli"] == {"help_commands": 6, "refused_forms": 3} and sc["passed"]
    row = res["questions"][0]
    assert row["okg_cli"]["commands"] == 3 and row["okg_cli"]["by_command"] == {"search": 1, "map": 1}
    assert row["okg_cli"]["runner_refusals"] == {"command": 1} and row["okg_cli"]["okg_refusals"] == {"bad_field": 1}
    assert "session" not in row["okg_cli"]
    agg = res["aggregate"]["okg_cli"]
    assert agg["commands_run"] == 2 and agg["by_command"] == {"map": 1, "search": 1} and agg["seconds"] > 0
    assert agg["tries_with_no_okg_command"] == 0 and agg["seconds_per_command"] > 0
    rec = _records(t / "priv" / "w1" / "records.jsonl")[0]
    assert rec["setup"]["arm"] == "okg-cli" and rec["setup"]["okg_cli_help_sha256"] == ts["okg_cli_help"]["sha256"]
    assert rec["setup"]["okg_cli_code_rev"] == "rev-label" and rec["setup"]["okg_cli_help_appended"] is True
    assert rec["setup"]["okg_cli_guide_offered"] is True and "`okg guide --json` for JSON" in system
    assert rec["answer"]["backend"]["okg_cli"]["session"]
    log = [json.loads(x) for x in (t / "priv" / "w1" / "okg-cli" / "commands.jsonl").read_text().splitlines()]
    assert [r["try"] for r in log].count("q1") == 3 and {r["try"] for r in log} == {"setup", "shell-check", "q1"}
    blob = (t / "w1.json").read_text() + (t / "priv" / "w1" / "records.jsonl").read_text() + json.dumps(log)
    assert "pw-Zq7" not in blob and not any(s in blob for s in cfg3["secrets"])
    assert str(box["tmp"]) not in (t / "w1.json").read_text()
    mine = [b for b in scan_private.check_result(res) if "okg_cli" in b or "okg_command" in b or "okg_instructions" in b
            or "python_flags" in b]
    assert mine == [], mine
    # resume: nothing more to answer; another okg build label is another setup
    fake.calls.clear()
    asyncio.run(run._main(run._args(argv)))
    assert fake.answers() == []
    other = [x if x != "rev-label" else "other-label" for x in argv]
    with pytest.raises(SystemExit, match="resume refused"):
        asyncio.run(run._main(run._args(other)))


# ---- how many okg commands run at once ---------------------------------------------------------------------------

def test_the_default_is_eight_commands_at_once_four_for_one_try_and_it_is_recorded(box):
    assert okg_cli.DEFAULT_PARALLEL == 8
    cfg = box["make"]()  # the dataclass default
    assert cfg.parallel == 8
    runner = box["runner"]()
    lim = runner.record("c")["limits"]
    assert lim["parallel"] == 8 and lim["slots_per_try"] == 4
    assert lim["stderr_logged_bytes"] == okg_cli.LOGGED_STDERR_BYTES
    sess = runner.open("q1", box["tmp"] / "s.sock")
    out: list[dict] = []
    t0 = time.time()
    threads = [threading.Thread(target=lambda: out.append(_ask(sess, sess.token, ["search", "fake:sleep:0.6"])))
               for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [o["rc"] for o in out] == [0] * 4 and time.time() - t0 < 1.15  # four at once in one try, not one by one
    sess.finish()
    assert box["runner"](parallel=3).record(None)["limits"]["slots_per_try"] == 1
    with pytest.raises(SystemExit, match="between 1 and 32"):
        box["make"](parallel=33).check()


def test_the_log_line_keeps_standard_error_cut_and_without_secrets(box):
    runner = box["runner"]()
    r = runner.execute("q1", "s", ["search", "fake:error:read_args_invalid"])
    row = _rows(runner)[-1]
    assert row["stderr"] == r.stderr.decode() == "ERROR [read_args_invalid]: something\n"
    assert row["stderr_logged_truncated"] is False
    runner.execute("q1", "s", ["search", f"fake:bigerr:{okg_cli.LOGGED_STDERR_BYTES + 500}"])
    row = _rows(runner)[-1]
    assert row["stderr"] == "e" * okg_cli.LOGGED_STDERR_BYTES and row["stderr_logged_truncated"] is True
    assert row["stderr_bytes"] == okg_cli.LOGGED_STDERR_BYTES + 500
    # a password across the cut is blanked whole, not left in part
    pad = "x" * (okg_cli.LOGGED_STDERR_BYTES - 25)
    runner.execute("q1", "s", ["search", f"fake:rawerr:{pad} postgresql://u:Cut-Secret-7@h/d"])
    assert "Cut-Secret" not in runner.log_path.read_text() and _rows(runner)[-1]["stderr_logged_truncated"] is True
    runner.execute("q1", "s", ["search", "fake:othersecret"])
    row = _rows(runner)[-1]
    text = runner.log_path.read_text()
    for secret in ("pw-Zq7-synthetic", "other-Secret-9", "kv-Secret-8", "Cut-Sec"):
        assert secret not in text
    assert "postgresql://owner:[removed]@db.example" in row["stderr"] and "password=[removed]" in row["stderr"]
    assert "[connection string removed]" in row["stderr"]
    # a runner refusal keeps the text the caller was shown
    runner.execute("q1", "s", ["query", "x"])
    assert _rows(runner)[-1]["stderr"].startswith("okg: refused by this session's runner: 'query' is not offered")
    ok = runner.execute("q1", "s", ["search", "fake:echo:x"])
    assert ok.rc == 0 and _rows(runner)[-1]["stderr"] == ""
    assert all(set(x) == ROW_KEYS for x in _rows(runner))


def test_the_exit_code_and_the_code_of_okgs_json_error_are_recorded(box):
    runner = box["runner"](timeout_s=1.0)
    got = []
    for arg in ("fake:errjson:read_command_failed", "fake:errjsonpretty:lexical_index_scan_cap",
                "fake:refusejson:invalid_operator_arguments", "fake:statusjson:select_unknown_field",
                "fake:refuse:agent_surface_kind_unserved", "fake:error:read_args_invalid", "fake:usage",
                "fake:okjson:not_an_error", "fake:echo:fine", "fake:sleep:5"):
        runner.execute("q1", "s", ["search", arg])
        row = _rows(runner)[-1]
        got.append((row["exit_code"], row["refusal_code"], row["refusal_source"]))
    assert got == [(1, "read_command_failed", "okg"), (1, "lexical_index_scan_cap", "okg"),
                   (2, "invalid_operator_arguments", "okg"), (2, "select_unknown_field", "okg"),
                   (2, "agent_surface_kind_unserved", "okg"), (1, "read_args_invalid", "okg"), (2, "usage", "okg"),
                   (0, None, None), (0, None, None), (okg_cli.EXIT_TIMEOUT, None, None)]
    # the older fields are unchanged beside it
    assert [(r["okg_refusal_code"], r["okg_error_code"]) for r in _rows(runner)[:2]] == [(None, None), (None, None)]


def test_json_error_codes_are_read_without_trusting_the_text():
    f = okg_cli._json_error_code
    assert f(1, b"", b'{"error": {"code": "a_b"}}\n') == "a_b"
    assert f(0, b"", b'{"error": {"code": "a_b"}}\n') is None
    assert f(1, b"", b'{"error": {"code": "two words"}}') is None
    assert f(1, b"", b'{"error": {"code": 5}}') is None
    assert f(1, b"", b'{"error": "text"}') is None
    assert f(1, b"", b"[1, 2]\n{not json\n") is None
    assert f(1, b"", b'{"status": "ok", "code": "x"}') is None
    assert f(2, b'{"status": "error", "code": "from_stdout"}', b"plain text\n") == "from_stdout"
    assert f(1, b"", b'{"a": ' * 100000) is None  # deep nesting is no code, not a crash


def test_a_busy_refusal_has_its_own_code_never_okgs(box):
    runner = box["runner"](parallel=1)
    sess = runner.open("q1", box["tmp"] / "s.sock")
    out: list[dict] = []
    n = okg_cli.MAX_CONNECTIONS + 4
    threads = [threading.Thread(target=lambda: out.append(_ask(sess, sess.token, ["search", "fake:sleep:0.4"])))
               for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    busy = sum(o["rc"] == okg_cli.EXIT_RUNNER and "at once" in o["stderr"] for o in out)
    assert busy >= 1
    # okg's own refusal that happens to be named "busy" stays okg's, and one named like the runner's is renamed
    _ask(sess, sess.token, ["search", "fake:refusejson:busy"])
    _ask(sess, sess.token, ["search", "fake:refusejson:runner_busy"])
    _ask(sess, sess.token, ["inspect", "--dsn", "x"])
    s = sess.finish()
    rows = _rows(runner)
    runner_busy = [r for r in rows if r["refusal_code"] == "runner_busy"]
    assert len(runner_busy) == busy and all(r["refusal_source"] == "runner" and r["refusal"] == "busy"
                                            and r["exit_code"] == okg_cli.EXIT_RUNNER for r in runner_busy)
    assert all("more than" in r["stderr"] for r in runner_busy)
    okg_busy = [r for r in rows if r["refusal_code"] == "busy"]
    assert len(okg_busy) == 1 and okg_busy[0]["refusal_source"] == "okg" and not okg_busy[0]["refused_by_runner"]
    assert s["refusal_codes"] == {"runner_busy": busy, "busy": 1, "okg_runner_busy": 1, "runner_dsn": 1}
    assert s["runner_refusals"] == {"busy": busy, "dsn": 1} and s["okg_refusals"] == {"busy": 1, "runner_busy": 1}
    assert all("stderr" not in r for r in sess.rows)  # the try's own rows stay small


def test_the_aggregate_counts_refusal_codes_and_old_records_still_load():
    old = {"okg_cli": {"commands": 3, "commands_run": 2, "by_command": {"search": 2}, "exit_codes": {"0": 2, "125": 1},
                       "okg_refusals": {}, "okg_errors": {}, "runner_refusals": {"busy": 1}, "timeouts": 0,
                       "cancelled": 0, "truncated": 0, "seconds": 1.0, "queued_seconds": 0.5}}
    new = {"okg_cli": {**old["okg_cli"], "refusal_codes": {"runner_busy": 1, "read_command_failed": 2}}}
    assert run.okg_cli_totals([old])["refusal_codes"] == {}
    tot = run.okg_cli_totals([old, new])
    assert tot["refusal_codes"] == {"read_command_failed": 2, "runner_busy": 1}
    assert tot["runner_refusals"] == {"busy": 2} and tot["commands"] == 6
    assert scan_private.check_result({"okg_cli": tot}) == []
    assert scan_private.check_result({"okg_cli": {"limits": {"slots_per_try": 4, "stderr_logged_bytes": 1}}}) == []


# ---- okg guide ---------------------------------------------------------------------------------------------------

def _guide_runner(box, served=True):
    env = (("FAKE_OKG_LOG", str(box["tmp"] / "fake.log")),) + ((("FAKE_NO_GUIDE", "1"),) if not served else ())
    runner = box["runner"](env=env)
    assert runner.guide_offered is None
    assert runner.probe_guide() is served and runner.guide_offered is served
    assert box["invocations"]()[-1]["argv"] == ["guide", "--help"]  # the runner's own question, no deployment
    return runner


GUIDE_RUNS = [["guide"], ["guide", "--json"], ["--json", "guide"], ["--json", "--json", "guide"]]


@pytest.mark.parametrize("argv", GUIDE_RUNS, ids=range(len(GUIDE_RUNS)))
def test_okg_guide_runs_with_the_runners_deployment_when_the_build_serves_it(box, argv):
    runner = _guide_runner(box)
    r = runner.execute("q1", "s", list(argv))
    assert r.rc == 0, r.stderr
    i = argv.index("guide")
    assert box["invocations"]()[-1]["argv"] == argv[:i + 1] + ["--deployment", "dep"] + argv[i + 1:]
    row = _rows(runner)[-1]
    assert row["command"] == "guide" and row["refused_by_runner"] is False and row["refusal_code"] is None


GUIDE_REFUSED = [["guide", "x"], ["guide", "--json", "--json"], ["guide", "--help"], ["guide", "-h"], ["guide", "--"],
                 ["guide", "--deployment", "other"], ["guide", "--dsn", "postgresql://a/b"], ["--json", "guide", ""],
                 ["guide", "--args", "@/etc/passwd"], ["guide", "--json", "x"]]


@pytest.mark.parametrize("argv", GUIDE_REFUSED, ids=range(len(GUIDE_REFUSED)))
def test_okg_guide_with_another_argument_is_refused_and_runs_nothing(box, argv):
    runner = _guide_runner(box)
    n = len(box["invocations"]())
    r = runner.execute("q1", "s", list(argv))
    assert r.rc == okg_cli.EXIT_REFUSED and r.stdout == b"" and b"okg guide takes no arguments here" in r.stderr
    assert len(box["invocations"]()) == n
    row = _rows(runner)[-1]
    assert row["refusal"] == "guide-arguments" and row["refusal_code"] == "runner_guide_arguments"
    assert row["refusal_source"] == "runner" and row["command"] is None


@pytest.mark.parametrize("served", [None, False])
def test_without_guide_in_the_build_or_before_asking_guide_is_refused_as_before(box, served):
    runner = _guide_runner(box, served=False) if served is False else box["runner"]()
    n = len(box["invocations"]())
    for argv in (["guide"], ["guide", "--json"], ["--json", "guide"]):
        r = runner.execute("q1", "s", argv)
        assert r.rc == okg_cli.EXIT_REFUSED and _rows(runner)[-1]["refusal_code"] == "runner_command"
        assert r.stderr == f"okg: refused by this session's runner: 'guide' {okg_cli._NOT_OFFERED}\n".encode()
    assert len(box["invocations"]()) == n
    assert b"okg guide" not in runner.execute("q1", "s", ["--help"]).stdout
    rec = runner.record("c")
    assert rec["commands"] == SIX and rec["guide_offered"] is served


def test_the_agent_is_told_of_okg_guide_only_when_the_build_serves_it(box):
    old_heading = ("Only these six commands are offered: search, inspect, expand, filter, aggregate, map. The "
                   "deployment")
    assert old_heading in okg_cli.HELP_HEADING and "guide" not in okg_cli.HELP_HEADING
    assert ("Only these commands are offered: search, inspect, expand, filter, aggregate, map, and `okg guide` "
            "(`okg guide --json` for JSON) with no other arguments, which prints") in okg_cli.HELP_HEADING_GUIDE
    assert okg_cli.check_argv(["query"])[2].endswith("(okg <command> --help)")  # unchanged without guide
    assert okg_cli.check_argv(["query"], guide=True)[2].endswith(", and okg guide (okg guide --json for JSON)")
    for served in (True, False):
        box["tmp"].joinpath("fake.log").unlink(missing_ok=True)
        runner = _guide_runner(box, served=served)
        text, rec = runner.system_append()
        heading = okg_cli.HELP_HEADING_GUIDE if served else okg_cli.HELP_HEADING
        assert text.startswith("\n\n" + heading) and rec["heading_sha256"] == okg_cli.hashlib.sha256(
            heading.encode()).hexdigest()
        top = text.split("### `okg --help`", 1)[1]
        assert "{search,inspect,expand,filter,aggregate,map}" in top and "    guide " not in top
        last = ("This session offers only: search, inspect, expand, filter, aggregate, map"
                + (", and `okg guide` (`okg guide --json` for JSON) with no other arguments." if served else "."))
        assert last + "\n```" in top


def test_the_setup_names_guide_only_when_offered_so_old_runs_resume_only_without_it(box, dsn_file, tmp_path):
    a = run._args(_plain(tmp_path, "--arm", "okg-cli", "--shell", "with-tools", "--sandbox-bind", "/x",
                         "--generation", GEN, "--deployment", "dep", *_cli_flags(box, dsn_file)))
    early = run.setup_identity(a, SYSTEM)
    assert early["okg_cli_commands"] == ",".join(SIX) and "okg_cli_guide_offered" not in early
    before = {**early, "okg_cli_help_sha256": "h", "okg_cli_help_bytes": 1}  # a record made before this change
    with_guide = {**before, "okg_cli_guide_offered": True}
    run.check_resume_setup({("q1", 1): {"setup": with_guide}}, early, later=run.LATER_SETUP_KEYS)  # not known yet
    run.check_resume_setup({("q1", 1): {"setup": before}}, dict(before))  # a build without guide: as before
    for stored, now in ((before, with_guide), (with_guide, before)):
        with pytest.raises(SystemExit, match="resume refused"):
            run.check_resume_setup({("q1", 1): {"setup": stored}}, now)
    assert scan_private.check_result({"okg_cli": {"guide_offered": False}}) == []
