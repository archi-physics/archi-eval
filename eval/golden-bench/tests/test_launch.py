"""runcfg.py and launch.py: run configs, the hosts file, one job per run (fake run.py and score.py: no model, no
network), the launcher across two hosts (the second reached locally), the results index and the manifest."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import backends
import launch
import run as run_mod
import runcfg

HARNESS = Path(__file__).resolve().parents[1]
EXAMPLES = HARNESS / "run-examples"

FAKE_RUN = r'''
import argparse, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
for f in ("--config", "--variant", "--arm", "--run-id", "--private-dir", "--out", "--workers", "--attempts",
          "--code-rev", "--ids", "--generation", "--okg-url", "--okg-token-file", "--corpus",
          *os.environ.get("FAKE_EXTRA_FLAGS", "").split()):
    p.add_argument(f)
p.add_argument("--sandbox-bind", action="append")
a, _ = p.parse_known_args()
log = Path(os.environ["FAKE_LOG"])
n = sum(1 for _ in open(log)) + 1 if log.exists() else 1
t0 = time.time()
mode = os.environ.get("FAKE_MODE", "ok")
d = Path(a.private_dir) / a.run_id
d.mkdir(parents=True, exist_ok=True)
rec = d / "records.jsonl"
have = set()
if rec.exists():
    for line in open(rec):
        r = json.loads(line)
        have.add((r["qid"], r["attempt"]))
def done(rc):
    with open(log, "a") as f:
        f.write(json.dumps({"argv": sys.argv[1:], "events_url": os.environ.get("CMS_LIVE_EVENTS_URL"),
                            "home": os.environ.get("CMS_EVAL_HOME"), "key_file": os.environ.get("OPENROUTER_KEY_FILE"),
                            "start": t0, "end": time.time(), "rc": rc, "run": a.run_id}) + "\n")
    sys.exit(rc)
if mode == "refuse":
    print("resume refused: q1#1 was answered with another setup")
    done(1)
if mode == "noprog":
    print("STOP error: provider down")
    done(1)
if mode == "connrefused-once" and n == 1:
    print("httpx.ConnectError: [Errno 111] Connection refused")
    done(1)
wrote = 0
for q in ("q1", "q2"):
    for att in range(1, int(a.attempts) + 1):
        if (q, att) in have:
            continue
        r = {"qid": q, "attempt": att, "answer": {"stopped": "answered", "wall_ms": 7000,
             "calls": [{"tool": "bash", "ms": 1500}, {"tool": "bash", "ms": 500}],
             "llm_turns": [{"ms": 3000}, {"ms": 1000}]}}
        with open(rec, "a") as f:
            f.write(json.dumps(r) + "\n")
        wrote += 1
        if mode == "stop-once" and n == 1 and wrote == 1:
            print("STOP error: rate limited")
            done(1)
time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
Path(a.out).write_text(json.dumps({"run_id": a.run_id}))
done(0)
'''

FAKE_SCORE = r'''
import argparse, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
for f in ("--config", "--variant", "--run", "--only-attempt", "--run-id", "--scores", "--private-dir", "--out"):
    p.add_argument(f)
a = p.parse_args()
t0 = time.time()
time.sleep(float(os.environ.get("FAKE_JUDGE_SLEEP", "0.6")))
out = Path(a.private_dir)
(out / "rows.jsonl").write_text(json.dumps({"item_id": "q1", "attempt": int(a.only_attempt), "status": "answered",
                                            "facts": {"score": {"required_recall": 1.0, "contradicted": 0}}}) + "\n")
Path(a.out).write_text("{}")
with open(os.environ["FAKE_SCORE_LOG"], "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "start": t0, "end": time.time()}) + "\n")
sys.exit(int(os.environ.get("FAKE_SCORE_RC", "0")))
'''

EVAL_TOML = '''schema = "okg-eval/1"
eval = "t-eval"
deployment = "cms"
owner = "test team"
changes_log = "CHANGES.md"

[golden_set]
loader = "cases.json"
path = "${T_GOLD}"

[answer]
system_prompt = "prompt.md"
okg_mode = "off"
leakage_guard = false

[spend]
ledger = "${T_HOME}/ledger.jsonl"
run_cap_usd = 5.0
run_reserve_usd = 0.5
score_budget_usd = 3.0

[standard]
arms = ["okg", "none"]

[[deviations]]
id = "S1"
setting = "arms"
reason = "standard-agent and docs-rag are not built yet"

[variants.bash-luna]
description = "luna xhigh answers with no tools, judged afterwards by luna through OpenAI's API"
arm = "none"
answerer = {model = "openai/gpt-6-luna", reasoning_effort = "xhigh"}
judge = "after"
facts_judge = {name = "luna-api", backend = "openai-direct", model = "gpt-6-luna", reasoning_effort = "xhigh"}

[variants.bash-luna-paid]
description = "luna xhigh answers, judged after, with the standard quality panel (over OpenRouter)"
arm = "none"
answerer = {model = "openai/gpt-6-luna", reasoning_effort = "xhigh"}
judge = "after"
facts_judge = {name = "luna-api", backend = "openai-direct", model = "gpt-6-luna", reasoning_effort = "xhigh"}

[variants.bash-luna-inline]
description = "luna xhigh answers and the standard facts judge judges inline over OpenRouter"
arm = "none"
answerer = {model = "openai/gpt-6-luna", reasoning_effort = "xhigh"}
'''


@pytest.fixture
def h(tmp_path, monkeypatch):
    """A harness copy: the real eval code, with fake run.py and score.py; an eval config; a two-question set."""
    root = tmp_path / "harness"
    gb = root / "eval" / "golden-bench"
    gb.mkdir(parents=True)
    for f in HARNESS.glob("*.py"):
        shutil.copy(f, gb / f.name)
    (gb / "run.py").write_text(FAKE_RUN)
    (gb / "score.py").write_text(FAKE_SCORE)
    gold = tmp_path / "gold"
    gold.mkdir()
    for q in ("q1", "q2"):
        (gold / f"{q}.json").write_text(json.dumps({"id": q, "question": f"Which team owns queue {q} on the north "
                                                    "cluster today?", "answer": "B.", "atoms": [
            {"id": "G1", "text": "team b owns it", "required": True}]}))
    ev = root / "ev"
    ev.mkdir()
    (ev / "eval.toml").write_text(EVAL_TOML)
    (ev / "CHANGES.md").write_text("| S1 | arms |\n")
    (ev / "prompt.md").write_text("You answer questions.\n")
    (ev / "cases.json").write_text(json.dumps({"glob": "*.json", "fields": {
        "id": "id", "question": "question", "reference_answer": "answer", "atoms": "atoms"}}))
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("T_GOLD", str(gold))
    monkeypatch.setenv("T_HOME", str(home))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake-run.log"))
    monkeypatch.setenv("FAKE_SCORE_LOG", str(tmp_path / "fake-score.log"))
    monkeypatch.setattr(launch, "LOAD_SAMPLE_S", 0.2)
    import cases
    sha = cases.digest(cases.load_adapter(str(ev / "cases.json")), str(gold))
    return {"root": root, "gb": gb, "tmp": tmp_path, "sha": sha, "work": tmp_path / "work",
            "run_log": tmp_path / "fake-run.log", "score_log": tmp_path / "fake-score.log"}


def cfg_text(h, name="r1", *, host="h1", model="openai/gpt-6-luna", effort="xhigh", sha=None, timed=True, judge=True,
             extra="", top=""):
    t = f'''schema = "okg-run/1"
name = "{name}"
note = "test run"
host = "{host}"
timed = {str(timed).lower()}
workers = 2
attempts = 2
{top}
[harness]
dir = "{h['root']}"
label = "test copy"
python = "{sys.executable}"

[setup]
eval_config = "ev/eval.toml"
variant = "bash-luna"

[questions]
set = "ts"
sha256 = "{sha or h['sha']}"

[model]
name = "{model}"
effort = "{effort}"

[okg]
build_commit = "none"

[env]
CMS_EVAL_HOME = "{{work}}"

[resume]
tries = 4
wait_s = 0
'''
    if judge:
        t += '''
[judge]
passes = 2
parallel = true
attempts_parallel = true
scores = "facts,citations"
'''
    return t + extra


def write_cfg(h, text, name="r1.toml") -> Path:
    p = h["tmp"] / "cfgs" / name
    p.parent.mkdir(exist_ok=True)
    p.write_text(text)
    return p


def run_job(h, text, host="h1", **kw) -> tuple[int, Path]:
    cfg = runcfg.load(write_cfg(h, text))
    job = launch.Job(cfg, h["work"], host, sleep=lambda s: None)
    rc = job.run(**kw)
    return rc, h["work"] / "runs" / cfg.name


def events(d: Path) -> list[str]:
    return [json.loads(x)["event"] for x in (d / "events.jsonl").read_text().splitlines()]


def runs(h) -> list[dict]:
    return [json.loads(x) for x in h["run_log"].read_text().splitlines()] if h["run_log"].exists() else []


# ---- run configs --------------------------------------------------------------------------------------------------

def test_the_example_run_config_loads():
    c = runcfg.load(EXAMPLES / "example-run.toml")
    assert c.passes() == ["j1", "j2"] and c.judge_key() == f"{c.name}.{c.set}"
    assert c.raw["setup"] == {"eval_config": "examples/compops/paper-rerun.toml", "variant": "paper-graph",
                              "extra_args": ["--max-model-turns", "30", "--tool-call-safety-cap", "200"]}
    assert c.raw["model"] == {"name": "openai-direct/gpt-6-luna", "effort": "medium"}


def test_example_hosts_file_loads():
    hosts = runcfg.load_hosts(EXAMPLES / "hosts.toml")
    assert hosts["host-a"].local and not hosts["host-b"].local
    assert hosts["host-b"].timed_runs == 1 and hosts["host-b"].max_runs == 3


@pytest.mark.parametrize("change, why", [
    (("workers = 2", "workers = 2\ncolour = 1"), "unknown key"),
    (('note = "test run"', 'note = "sk-12345678"'), "looks like a secret"),
    (('CMS_EVAL_HOME = "{work}"', 'CMS_EVAL_HOME = "{work}"\nOPENROUTER_API_KEY = "x"'), "carry a secret"),
    (('variant = "bash-luna"', 'variant = "bash-luna"\nextra_args = ["--run-id", "x"]'), "run config or the eval config sets"),
    (('sha256 = "', 'sha256 = "abc'), "64-hex"),
    (('name = "r1"', 'name = "../r1"'), "short id"),
    (("workers = 2", "workers = 0"), "from 1 to 16"),
    (('build_commit = "none"', 'build_commit = "none"\ngeneration = "from-server"'), r"needs \[okg.server\]"),
    (('CMS_EVAL_HOME = "{work}"', 'CMS_EVAL_HOME = "{nope}"'), "unknown placeholder"),
    (('scores = "facts,citations"', 'scores = "facts,citations"\nledger = "/tmp/l.jsonl"'), "the eval config"),
    (('variant = "bash-luna"', 'variant = "bash-luna"\nextra_args = ["--first", "1"]'), "question set"),
    (('variant = "bash-luna"', 'variant = "bash-luna"\nextra_args = ["--max-calls=3"]'), "eval config sets"),
])
def test_bad_run_configs_are_refused(h, change, why):
    text = cfg_text(h).replace(*change, 1)
    with pytest.raises(SystemExit, match=why):
        runcfg.loads(text)


def test_okg_server_needs_start_or_url_and_a_token_file(h):
    base = cfg_text(h).replace('build_commit = "none"', 'build_commit = "abc"\ngeneration = "from-server"')
    with pytest.raises(SystemExit, match="either start"):
        runcfg.loads(base + '\n[okg.server]\ntoken_file = "/t"\n'.replace("[okg.server]", "[okg.server]"))
    with pytest.raises(SystemExit, match="token_file"):
        runcfg.loads(base.replace("[env]", '[okg.server]\nurl = "http://127.0.0.1:1/mcp"\n\n[env]'))
    ok = runcfg.loads(base.replace("[env]", '[okg.server]\nurl = "http://127.0.0.1:7001/mcp"\ntunnel_from = "host-b"\n'
                                             'token_file = "/t"\n\n[env]'))
    assert ok.server["tunnel_from"] == "host-b"


def test_hosts_file_refusals(tmp_path):
    p = tmp_path / "hosts.toml"
    p.write_text('schema = "okg-hosts/1"\n[hosts.a]\nwork = "/w"\npython = "/p"\nlauncher = "/l"\n'
                 '[hosts.b]\nwork = "/w"\npython = "/p"\nlauncher = "/l"\n')
    with pytest.raises(SystemExit, match="at most one host without ssh"):
        runcfg.load_hosts(p)
    p.write_text('schema = "okg-hosts/1"\n[hosts.any]\nwork = "/w"\npython = "/p"\nlauncher = "/l"\n')
    with pytest.raises(SystemExit, match="other than 'any'"):
        runcfg.load_hosts(p)
    p.write_text('schema = "okg-hosts/1"\n[hosts.a]\nwork = "w"\npython = "/p"\nlauncher = "/l"\n')
    with pytest.raises(SystemExit, match="absolute"):
        runcfg.load_hosts(p)


# ---- timing -------------------------------------------------------------------------------------------------------

def test_try_timing_sums_calls_and_turns_and_leaves_unknown_model_time_unknown(tmp_path):
    a = {"qid": "q1", "attempt": 1, "answer": {"wall_ms": 9000, "stopped": "answered",
                                                "calls": [{"ms": 1200}, {"ms": 0, "ms_unknown": True}],
                                                "llm_turns": [{"ms": 4000}, {"ms": 2500}]}}
    t = runcfg.try_timing(a)
    # an untimed call makes the try's tool time unknown, not a smaller exact number
    assert (t["wall_s"], t["tool_s"], t["model_s"], t["tool_calls_untimed"]) == (9.0, None, 6.5, 1)
    assert runcfg.try_timing({"answer": {"calls": [], "llm_turns": []}})["model_s"] is None  # no turns: unknown
    b = {"qid": "q2", "attempt": 1, "answer": {"wall_ms": 5000, "calls": [], "llm_turns": [{"ms": None}]}}
    assert runcfg.try_timing(b)["model_s"] is None
    p = tmp_path / "records.jsonl"
    # the later record of a (qid, attempt) wins, as on resume
    p.write_text("\n".join(json.dumps(r) for r in (a, b, {**a, "answer": {**a["answer"], "calls": []}}))
                 + '\n{"qid": "q3", "att')  # a torn last line (a run killed mid-write) is skipped and counted
    s = runcfg.timing_summary(p)
    assert s["unreadable_lines"] == 1
    assert s["tries"] == 2 and s["model_s_unknown_tries"] == 1 and s["tool_s"]["sum"] == 0
    assert s["model_s"] == {"mean": 6.5, "median": 6.5, "sum": 6.5, "n": 1}


def test_run_rows_carry_model_ms_and_untimed_calls():
    q = {"id": "q1", "category": "c", "atoms": []}
    rec = {"attempt": 1, "answer": {"stopped": "answered", "wall_ms": 10, "tools_offered": [],
                                    "calls": [{"tool": "t", "endpoint": "x", "ms": 0, "ms_unknown": True, "error": False,
                                               "bytes": 1}],
                                    "llm_turns": [{"ms": 5, "cost": 0, "prompt_tokens": 1, "completion_tokens": 1},
                                                  {"ms": 7, "cost": 0, "prompt_tokens": 1, "completion_tokens": 1}]}}
    row = run_mod._summarize_question(q, rec)
    assert row["model_ms"] == 12 and row["tool_ms_unknown_calls"] == 1
    rec["answer"]["llm_turns"][1]["ms"] = None
    assert run_mod._summarize_question(q, rec)["model_ms"] is None
    rec["answer"]["llm_turns"] = []
    assert run_mod._summarize_question(q, rec)["model_ms"] is None
    import scan_private
    assert {"model_ms", "tool_ms_unknown_calls"} <= scan_private.RESULT_KEYS


def test_agent_call_rows_mark_a_missing_time():
    routes = {"t": ("okg", "x")}
    assert backends.call_row(routes, "t", {}, "ok", False, None)["ms_unknown"] is True
    assert "ms_unknown" not in backends.call_row(routes, "t", {}, "ok", False, 12)


# ---- one job ------------------------------------------------------------------------------------------------------

def test_job_answers_records_timing_and_load_and_judges_both_passes_at_once(h):
    rc, d = run_job(h, cfg_text(h))
    assert rc == 0, (d / "events.jsonl").read_text()
    ev = events(d)
    assert ev[0] == "preflight" and ev[-1] == "done" and "answered" in ev and "judging" in ev
    st = json.loads((d / "status.json").read_text())
    assert st["phase"] == "done" and st["config_sha256"]
    rec = json.loads((d / "launch.json").read_text())
    assert rec["host"] == "h1" and rec["workers"] == 2 and rec["note"] == "test run" and rec["set"] == "ts"
    assert rec["bundle_sha256"] == h["sha"] and rec["model"] == {"name": "openai/gpt-6-luna", "effort": "xhigh",
                                                                 "route": "openrouter", "provider": None}
    assert rec["setup"]["arm"] == "none" and rec["setup"]["variant"] == "bash-luna"
    assert len(rec["load"]["start"]) == 3 and len(rec["load"]["end"]) == 3 and rec["load"]["max_1min"] is not None
    assert isinstance(rec["top_cpu_start"], list)
    t = rec["timing"]
    assert t["tries"] == 4 and t["tool_s"]["mean"] == 2.0 and t["model_s"]["mean"] == 4.0 and t["wall_s"]["mean"] == 7.0
    assert len(t["per_try"]) == 4 and rec["run"]["restarts"] == 0 and rec["run"]["done"] is True
    assert rec["harness"]["label"] == "test copy" and len(rec["harness"]["digest"]) == 64
    (r,) = runs(h)
    argv = r["argv"]
    for flag, val in (("--variant", "bash-luna"), ("--run-id", "r1"), ("--workers", "2"), ("--attempts", "2"),
                      ("--code-rev", "none")):
        assert argv[argv.index(flag) + 1] == val
    assert argv[argv.index("--private-dir") + 1] == str(d / "private")
    assert r["home"] == str(h["work"])  # {work} filled in
    # judging: 2 passes x 2 try numbers, folders as the scoreboard reads them, the two passes overlapping in time
    sc = [json.loads(x) for x in h["score_log"].read_text().splitlines()]
    assert len(sc) == 4
    for p in ("j1", "j2"):
        for a in (1, 2):
            assert (h["work"] / "judge" / f"r1.ts.{p}" / f"a{a}" / "rows.jsonl").is_file()
    by_pass = {p: [s for s in sc if f".{p}/" in s["argv"][s["argv"].index("--private-dir") + 1]] for p in ("j1", "j2")}
    # through the eval config, one run id (one budget) for every score.py
    for x in sc:
        argv = x["argv"]
        assert argv[argv.index("--config") + 1].endswith("ev/eval.toml") and argv[argv.index("--variant") + 1] == "bash-luna"
        assert argv[argv.index("--run-id") + 1] == "judge:r1:ts:"
        for owned in ("--eval", "--judge", "--quality-judges", "--ledger", "--budget", "--bundle", "--spend-prefix"):
            assert owned not in argv
    assert len({x["argv"][x["argv"].index("--private-dir") + 1] for x in sc}) == 4  # one folder each
    assert min(s["end"] for s in by_pass["j1"]) > min(s["start"] for s in by_pass["j2"])
    assert rec["judge"]["ok"] is True and rec["judge"]["passes"]["j2"] == {"a1": 0, "a2": 0}


def test_job_restarts_run_py_after_an_early_stop_and_keeps_its_tries(h):
    import os
    os.environ["FAKE_MODE"] = "stop-once"
    try:
        rc, d = run_job(h, cfg_text(h, judge=False))
    finally:
        del os.environ["FAKE_MODE"]
    assert rc == 0
    rec = json.loads((d / "launch.json").read_text())
    assert rec["run"]["restarts"] == 1 and [i["rc"] for i in rec["run"]["invocations"]] == [1, 0]
    assert [i["tries_after"] for i in rec["run"]["invocations"]] == [1, 4]
    assert "resuming" in events(d) and rec["timing"]["tries"] == 4


@pytest.mark.parametrize("mode, calls", [("noprog", 2), ("refuse", 1)])
def test_job_stops_resuming_without_progress_or_on_a_refusal(h, monkeypatch, mode, calls):
    monkeypatch.setenv("FAKE_MODE", mode)
    rc, d = run_job(h, cfg_text(h))
    assert rc == 1 and events(d)[-1] == "failed" and len(runs(h)) == calls
    assert not h["score_log"].exists()  # a failed run is not judged


@pytest.mark.parametrize("kw, why", [({"model": "openai/gpt-6-astra"}, "answers with openai/gpt-6-luna xhigh"),
                                     ({"effort": "low"}, "answers with"),
                                     ({"sha": "0" * 64}, "pins 0000")])
def test_job_refuses_a_model_or_question_set_other_than_the_eval_configs(h, kw, why):
    rc, d = run_job(h, cfg_text(h, **kw))
    assert rc == 3 and events(d)[-1] == "refused" and runs(h) == []
    detail = json.loads((d / "events.jsonl").read_text().splitlines()[-1])["detail"]
    assert why in detail


def test_job_refuses_a_provider_pin_this_run_py_cannot_take_and_passes_it_to_one_that_can(h, monkeypatch):
    text = cfg_text(h, judge=False).replace('effort = "xhigh"', 'effort = "xhigh"\nprovider = "deepinfra/bf16"\n'
                                                                  f'key_file = "{h["tmp"]}"')
    rc, d = run_job(h, text)
    assert rc == 3 and "no --provider flag" in (d / "events.jsonl").read_text() and runs(h) == []
    run_py = h["gb"] / "run.py"
    run_py.write_text(run_py.read_text() + '\n# "--provider" (the provider-pin change)\n')
    monkeypatch.setenv("FAKE_EXTRA_FLAGS", "--provider")
    rc, d = run_job(h, text.replace('name = "r1"', 'name = "r2"'))
    assert rc == 0
    (r,) = runs(h)
    assert r["argv"][r["argv"].index("--provider") + 1] == "deepinfra/bf16" and r["key_file"] == str(h["tmp"])
    assert json.loads((d / "launch.json").read_text())["model"]["provider"] == "deepinfra/bf16"


def test_job_refuses_a_missing_path(h):
    rc, d = run_job(h, cfg_text(h).replace('variant = "bash-luna"', 'variant = "bash-luna"\ncorpus = "/nonexistent/c"'))
    assert rc == 3 and "setup.corpus /nonexistent/c" in (d / "events.jsonl").read_text()


def test_one_folder_one_job_one_config(h):
    text = cfg_text(h, judge=False)
    d = h["work"] / "runs" / "r1"
    d.mkdir(parents=True)
    import fcntl
    with open(d / "job.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert launch.job_status(d, 0)["alive"] is True
        rc, _ = run_job(h, text)
        assert rc == 3 and runs(h) == []
    assert launch.job_status(d, 0)["alive"] is False
    rc, _ = run_job(h, text)
    assert rc == 0
    rc, _ = run_job(h, text.replace("workers = 2", "workers = 3"))  # same name, another config
    assert rc == 3 and len(runs(h)) == 1


def test_a_finished_run_is_not_answered_again_and_judged_passes_are_kept(h, monkeypatch):
    rc, d = run_job(h, cfg_text(h))
    assert rc == 0 and len(runs(h)) == 1
    n_score = len(h["score_log"].read_text().splitlines())
    rc, d = run_job(h, cfg_text(h))
    assert rc == 0 and len(runs(h)) == 1 and "answering-skipped" in events(d)
    assert len(h["score_log"].read_text().splitlines()) == n_score and "judge-pass-skipped" in events(d)


def test_failed_judge_try_is_judged_again_into_a_fresh_folder(h, monkeypatch):
    monkeypatch.setenv("FAKE_SCORE_RC", "1")
    rc, d = run_job(h, cfg_text(h))
    assert rc == 1
    monkeypatch.setenv("FAKE_SCORE_RC", "0")
    rc, d = run_job(h, cfg_text(h))
    assert rc == 0
    kept = list((h["work"] / "judge").glob("r1.ts.j1/a1.stale-*"))
    assert kept  # the failed try's folder is kept aside, not deleted


def test_sidecar_is_started_its_url_exported_and_it_is_stopped(h):
    extra = f'''
[[sidecars]]
name = "events"
command = ["{sys.executable}", "-m", "http.server", "{{port}}", "--bind", "127.0.0.1"]
port_from = 18900
cwd = "{{run_dir}}"
env = {{CMS_LIVE_EVENTS_URL = "http://127.0.0.1:{{port}}/mcp"}}
'''
    rc, d = run_job(h, cfg_text(h, judge=False, extra=extra))
    assert rc == 0
    (r,) = runs(h)
    port = int(r["events_url"].split(":")[2].split("/")[0])
    assert port >= 18900 and not launch.listening(port)
    assert "sidecar" in events(d)


def test_okg_server_started_by_the_job_gives_url_and_generation_and_is_stopped(h, monkeypatch):
    port = launch.free_port(18950)
    pid_file = h["tmp"] / f"srv-{port}.pid"
    starter = h["tmp"] / "start.sh"
    starter.write_text(f'#!/bin/bash\nsetsid nohup {sys.executable} -m http.server $1 --bind 127.0.0.1 '
                       f'> /dev/null 2>&1 < /dev/null &\necho $! > $2\n')
    starter.chmod(0o755)
    tok = h["tmp"] / "tok"
    tok.write_text("x")
    tok.chmod(0o600)
    monkeypatch.setattr(launch.Job, "read_generation", lambda self, url, tf: f"okg:t:gen:{url.rsplit(':', 1)[1]}")
    text = cfg_text(h, judge=False).replace('build_commit = "none"', f'''build_commit = "abc123"
generation = "from-server"
source_dir = "{h['tmp']}"

[okg.server]
start = ["{starter}", "{{port}}", "{h['tmp']}/srv-{{port}}.pid"]
port = {port}
pid_file = "{h['tmp']}/srv-{{port}}.pid"
stop_match = "http.server"
token_file = "{tok}"''')
    rc, d = run_job(h, text)
    assert rc == 0, (d / "events.jsonl").read_text()
    (r,) = runs(h)
    argv = r["argv"]
    assert argv[argv.index("--okg-url") + 1] == f"http://127.0.0.1:{port}/mcp"
    assert argv[argv.index("--generation") + 1] == f"okg:t:gen:{port}/mcp"
    assert argv[argv.index("--code-rev") + 1] == "abc123"
    rec = json.loads((d / "launch.json").read_text())
    assert rec["okg"]["generation"] == f"okg:t:gen:{port}/mcp" and rec["okg"]["server"] == "started"
    assert launch.wait_until(lambda: not launch.listening(port), 10)
    # a busy port is refused: the job never runs on a server it did not start
    busy = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert launch.wait_until(lambda: launch.listening(port), 10)
        rc, d = run_job(h, text.replace('name = "r1"', 'name = "r2"'))
        assert rc == 3 and "is busy" in (d / "events.jsonl").read_text()
    finally:
        busy.terminate()
        busy.wait()


def test_preflight_only_starts_nothing_and_writes_no_status(h, capsys):
    rc, d = run_job(h, cfg_text(h), preflight_only=True)
    assert rc == 0 and runs(h) == [] and not (d / "status.json").exists()
    assert json.loads(capsys.readouterr().out)["arm"] == "none"


# ---- the launcher -------------------------------------------------------------------------------------------------

class LocalLauncher(launch.Launcher):
    """Every host is this machine (no ssh): the 'remote' host has its own work folder, and pull copies it."""

    def exec(self, host, argv, *, input=None, timeout=120):
        return subprocess.run(argv, input=input, capture_output=True, text=True, timeout=timeout)

    def start_detached(self, host, argv, log):
        subprocess.run(["bash", "-c", f"setsid nohup {' '.join(map(str, argv))} >> {log} 2>&1 < /dev/null &"],
                       check=True)

    def pull(self, host, cfg):
        if host.local:
            return
        shutil.copytree(Path(host.work) / "runs" / cfg.name, self.work / "runs" / cfg.name, dirs_exist_ok=True)
        for d in (Path(host.work) / "judge").glob(f"{cfg.judge_key()}.*"):
            shutil.copytree(d, self.work / "judge" / d.name, dirs_exist_ok=True)


def two_hosts(h, timed_runs=1, max_runs=3):
    launcher = h["gb"] / "launch.py"
    return {"h1": runcfg.Host("h1", "", str(h["tmp"] / "w1"), sys.executable, str(launcher), timed_runs, max_runs),
            "h2": runcfg.Host("h2", "fake-h2", str(h["tmp"] / "w2"), sys.executable, str(launcher), timed_runs,
                              max_runs)}


def test_launcher_spreads_runs_keeps_one_timed_run_per_host_indexes_and_writes_the_manifest(h, monkeypatch):
    monkeypatch.setenv("FAKE_SLEEP", "1.0")
    monkeypatch.setenv("FAKE_JUDGE_SLEEP", "0.2")
    cfgs = [runcfg.load(write_cfg(h, cfg_text(h, name=n, host=host), f"{n}.toml"))
            for n, host in (("a1", "h1"), ("a2", "h1"), ("b1", "h2"), ("any1", "any"))]
    out = []

    class Out:
        def write(self, s):
            out.append(s)

        def flush(self):
            pass

    lz = LocalLauncher(two_hosts(h), cfgs, poll_s=0.2, out=Out())
    assert lz.run() == 0
    log = (h["tmp"] / "w1" / "launch.log").read_text()
    for n in ("a1", "a2", "b1", "any1"):
        assert f" {n} dispatched" in log and f" {n} indexed" in log
    # one timed run answering per host at a time
    rs = runs(h)
    hosts_of = {}
    for n in ("a1", "a2", "b1", "any1"):
        e = json.loads((h["tmp"] / "w1" / "state" / f"{n}.json").read_text())
        hosts_of[n] = e["host"]
    assert hosts_of["a1"] == hosts_of["a2"] == "h1" and hosts_of["b1"] == "h2"
    for host in ("h1", "h2"):
        spans = sorted((r["start"], r["end"]) for r in rs if hosts_of[r["run"]] == host)
        for (s0, e0), (s1, e1) in zip(spans, spans[1:]):
            assert s1 >= e0, f"two timed runs answered at once on {host}"
    idx = [json.loads(x) for x in (h["tmp"] / "w1" / "results" / "index.jsonl").read_text().splitlines()]
    assert sorted(e["name"] for e in idx) == ["a1", "a2", "any1", "b1"]
    for e in idx:
        assert e["status"] == "done" and e["host"] == hosts_of[e["name"]]
        assert Path(e["paths"]["records"]).is_file()  # local copy, also for the run on h2
        assert set(e["overlap"]) == {"runs", "note", "load_start", "load_end", "load_max_1min"}
        assert e["overlap"]["note"] == "test run" and e["timing"]["tries"] == 4
    man = json.loads((h["tmp"] / "w1" / "results" / "manifest-ts.json").read_text())
    assert man["judge_root"] == str(h["tmp"] / "w1" / "judge") and len(man["setups"]) == 4
    s0 = man["setups"][0]
    assert {"name", "run", "records", "judge_key", "build", "generation", "harness", "model",
            "instructions_shown"} <= set(s0)
    for s in man["setups"]:
        for p in ("j1", "j2"):
            assert (Path(man["judge_root"]) / f"{s['judge_key']}.{p}" / "a1" / "rows.jsonl").is_file()
    # judging of one run may overlap the next timed run's answering: recorded as overlap
    a2 = next(e for e in idx if e["name"] == "a2")
    a1 = next(e for e in idx if e["name"] == "a1")
    if a1["judge"]["ended"] > a2["run"]["started"]:
        assert any(o["name"] == "a1" and o["phase"] == "judging" for o in a2["overlap"]["runs"])
    # run again: nothing is answered twice
    n = len(runs(h))
    assert LocalLauncher(two_hosts(h), cfgs, poll_s=0.2, out=Out()).run() == 0
    assert len(runs(h)) == n and "already-done" in (h["tmp"] / "w1" / "launch.log").read_text()


def test_launcher_resumes_a_stopped_run_on_its_host(h, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "noprog")
    cfg = runcfg.load(write_cfg(h, cfg_text(h, name="s1", host="any", judge=False), "s1.toml"))
    assert LocalLauncher(two_hosts(h), [cfg], poll_s=0.2).run() == 1
    host = json.loads((h["tmp"] / "w1" / "state" / "s1.json").read_text())["host"]
    monkeypatch.setenv("FAKE_MODE", "ok")
    assert LocalLauncher(two_hosts(h), [cfg], poll_s=0.2).run() == 0
    st = json.loads((h["tmp"] / "w1" / "state" / "s1.json").read_text())
    assert st["host"] == host and len(st["dispatched"]) == 2
    assert all(r["run"] == "s1" for r in runs(h)) and runs(h)[-1]["rc"] == 0


def test_launcher_refusals(h):
    a = runcfg.load(write_cfg(h, cfg_text(h, name="x"), "x1.toml"))
    b = runcfg.load(write_cfg(h, cfg_text(h, name="x", host="h2"), "x2.toml"))
    with pytest.raises(SystemExit, match="two run configs are named x"):
        LocalLauncher(two_hosts(h), [a, b])
    c = runcfg.load(write_cfg(h, cfg_text(h, name="y", host="h9"), "y.toml"))
    with pytest.raises(SystemExit, match="not in the hosts file"):
        LocalLauncher(two_hosts(h), [c])
    w1 = h["tmp"] / "w1"
    (w1 / "state").mkdir(parents=True, exist_ok=True)
    (w1 / "state" / "x.json").write_text(json.dumps({"host": "h1", "config_sha256": "f" * 64}))
    with pytest.raises(SystemExit, match="started with another config"):
        LocalLauncher(two_hosts(h), [a])
    (w1 / "state" / "x.json").unlink()
    (w1 / "results").mkdir(exist_ok=True)
    (w1 / "results" / "index.jsonl").write_text(json.dumps({"name": "x", "config_sha256": "e" * 64,
                                                            "status": "done"}) + "\n")
    with pytest.raises(SystemExit, match="under another config"):
        LocalLauncher(two_hosts(h), [a])


def test_only_one_launcher_per_work_folder(h):
    import fcntl
    w1 = h["tmp"] / "w1"
    w1.mkdir()
    cfg = runcfg.load(write_cfg(h, cfg_text(h, name="z"), "z.toml"))
    lz = LocalLauncher(two_hosts(h), [cfg], poll_s=0.2)
    with open(w1 / "launch.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit, match="another launcher"):
            lz.run()


def test_check_command_validates_without_starting_anything(h, capsys):
    p = write_cfg(h, cfg_text(h))
    assert launch.main(["check", str(p)]) == 0
    assert "ok r1 host=h1" in capsys.readouterr().out
    hosts = h["tmp"] / "hosts.toml"
    hosts.write_text(f'schema = "okg-hosts/1"\n[hosts.h2]\nwork = "/w"\npython = "/p"\nlauncher = "/l"\n')
    with pytest.raises(SystemExit, match="not in the hosts file"):
        launch.main(["check", "--hosts", str(hosts), str(p)])
    assert runs(h) == []


def test_manifest_takes_the_last_finished_entry_per_run():
    idx = [{"name": "r", "set": "s", "status": "done", "paths": {"records": "/a", "judge_key": "r.s"},
            "model": {"name": "m", "effort": "e", "provider": "p/q"}, "okg": {"build_commit": "c1"}},
           {"name": "r", "set": "s", "status": "done", "paths": {"records": "/b", "judge_key": "r.s"},
            "model": {"name": "m", "effort": "e"}, "okg": {"build_commit": "c2", "generation": "g"}},
           {"name": "o", "set": "other", "status": "done", "paths": {"records": "/c", "judge_key": "o.other"}}]
    m = launch.manifest(idx, "s", "/w")
    assert m["judge_root"] == "/w/judge" and len(m["setups"]) == 1
    assert m["setups"][0]["records"] == "/b" and m["setups"][0]["generation"] == "g"


def test_a_placeholder_with_no_value_refuses_the_run_before_any_answer(h):
    rc, d = run_job(h, cfg_text(h).replace('CMS_EVAL_HOME = "{work}"', 'CMS_EVAL_HOME = "{source_dir}"'))
    assert rc == 3 and runs(h) == [] and events(d)[-1] == "refused"
    assert "{source_dir} has no value" in (d / "events.jsonl").read_text()


def test_okg_cli_parallel_is_refused_without_the_flag_and_passed_with_it(h, monkeypatch):
    t = h["tmp"]
    text = cfg_text(h, judge=False).replace('build_commit = "none"', f'''build_commit = "abc123"

[okg.cli]
python = "{sys.executable}"
src = "{t}"
deployment_dir = "{t}"
dsn_file = "{t}"
parallel = 8''')
    rc, d = run_job(h, text)
    assert rc == 3 and "no --okg-cli-parallel flag" in (d / "events.jsonl").read_text() and runs(h) == []
    run_py = h["gb"] / "run.py"
    run_py.write_text(run_py.read_text() + '\n# "--okg-cli-parallel" (on main)\n')
    monkeypatch.setenv("FAKE_EXTRA_FLAGS", "--okg-cli-python --okg-cli-src --okg-cli-deployment-dir "
                                           "--okg-cli-dsn-file --okg-cli-parallel")
    rc, d = run_job(h, text.replace('name = "r1"', 'name = "r2"'))
    assert rc == 0
    (r,) = runs(h)
    assert r["argv"][r["argv"].index("--okg-cli-parallel") + 1] == "8"


# ---- slots, ports, locks, pid files and resumes -------------------------------------------------------------------

def test_live_runs_of_an_earlier_session_hold_their_slot(h, monkeypatch):
    monkeypatch.setenv("FAKE_SLEEP", "3")
    a = runcfg.load(write_cfg(h, cfg_text(h, name="a", judge=False), "a.toml"))
    b = runcfg.load(write_cfg(h, cfg_text(h, name="b", judge=False), "b.toml"))
    first = LocalLauncher(two_hosts(h), [a], poll_s=0.2)
    first.dispatch(a, first.hosts["h1"])          # session 1 starts a, then its launcher goes away
    assert launch.wait_until(lambda: launch.job_status(h["tmp"] / "w1" / "runs" / "a", 0)["alive"], 20, 0.2)
    assert LocalLauncher(two_hosts(h), [b], poll_s=0.2).run() == 0
    assert "a following-other" in (h["tmp"] / "w1" / "launch.log").read_text()
    ra = next(r for r in runs(h) if r["run"] == "a")
    rb = next(r for r in runs(h) if r["run"] == "b")
    assert rb["start"] >= ra["end"], "b answered while a (an earlier session's timed run) was answering"


def test_a_lost_job_keeps_its_slot_until_it_shows_it_ended(h, monkeypatch):
    """A lost job (its host stops answering) may still be answering, so no second timed run starts
    there until a poll shows the first ended; the launcher does not crash on a hanging ssh (13), and it ends."""
    monkeypatch.setattr(launch, "LOST_AFTER_POLLS", 3)
    monkeypatch.setenv("FAKE_SLEEP", "2")
    deaf = {"on": True}

    class Deaf(LocalLauncher):
        def exec(self, host, argv, *, input=None, timeout=120):
            if host.name == "h2" and "job-status" in argv and deaf["on"]:
                raise subprocess.TimeoutExpired(argv, timeout)  # an ssh that hangs
            return super().exec(host, argv, input=input, timeout=timeout)

    b1 = runcfg.load(write_cfg(h, cfg_text(h, name="b1", host="h2", judge=False), "b1.toml"))
    b2 = runcfg.load(write_cfg(h, cfg_text(h, name="b2", host="h2", judge=False), "b2.toml"))
    lz = Deaf(two_hosts(h), [b1, b2], poll_s=0.1)
    done = []
    t = threading.Thread(target=lambda: done.append(lz.run()), daemon=True)
    t.start()
    log = h["tmp"] / "w1" / "launch.log"
    assert launch.wait_until(lambda: log.exists() and "b1 lost" in log.read_text(), 30, 0.1)
    time.sleep(4)  # b1's job has ended by now, but the launcher cannot see it
    assert "b2 dispatched" not in log.read_text(), "a second timed run started beside a lost one"
    deaf["on"] = False
    t.join(90)
    assert done == [0], log.read_text()
    text = log.read_text()
    assert "b1 found" in text and text.index("b1 found") < text.index("b2 dispatched")


def test_a_timed_run_no_host_can_take_is_refused(h):
    hosts = two_hosts(h, timed_runs=0)
    c = runcfg.load(write_cfg(h, cfg_text(h, name="t0", host="any"), "t0.toml"))
    with pytest.raises(SystemExit, match="could never start"):
        LocalLauncher(hosts, [c])


def test_two_jobs_starting_at_once_never_share_a_sidecar_port(h):
    side = f'''
[[sidecars]]
name = "events"
command = ["bash", "-c", "sleep 1.5; exec {sys.executable} -m http.server {{port}} --bind 127.0.0.1"]
port_from = 18800
cwd = "{{run_dir}}"
env = {{CMS_LIVE_EVENTS_URL = "http://127.0.0.1:{{port}}/mcp"}}
'''
    cfgs = [runcfg.load(write_cfg(h, cfg_text(h, name=n, judge=False, extra=side), f"{n}.toml")) for n in ("p1", "p2")]
    rcs = {}

    def go(c):
        rcs[c.name] = launch.Job(c, h["work"], "h1", sleep=lambda s: None).run()

    ts = [threading.Thread(target=go, args=(c,)) for c in cfgs]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    assert rcs == {"p1": 0, "p2": 0}
    urls = {r["run"]: r["events_url"] for r in runs(h)}
    assert urls["p1"] != urls["p2"], "two runs used one sidecar"


def test_a_resumed_run_refuses_changed_inputs(h, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "noprog")
    rc, d = run_job(h, cfg_text(h, judge=False))
    assert rc == 1
    monkeypatch.setenv("FAKE_MODE", "ok")
    ev = h["root"] / "ev"
    (ev / "eval.toml").write_text((ev / "eval.toml").read_text() + "\n# edited\n")
    rc, d = run_job(h, cfg_text(h, judge=False))
    assert rc == 3 and "eval_config_sha256" in (d / "events.jsonl").read_text()
    (ev / "eval.toml").write_text((ev / "eval.toml").read_text().replace("\n# edited\n", ""))
    (ev / "prompt.md").write_text("You answer questions briefly.\n")  # the prompt the eval config names
    rc, d = run_job(h, cfg_text(h, judge=False))
    assert rc == 3 and "harness_digest" in (d / "events.jsonl").read_text()
    (ev / "prompt.md").write_text("You answer questions.\n")
    rc, d = run_job(h, cfg_text(h, judge=False))
    assert rc == 0


def test_a_subset_is_recorded_as_partial_in_the_index_and_manifest(h):
    rc, d = run_job(h, cfg_text(h, judge=False, top='ids = ["q1"]'))
    assert rc == 0
    rec = json.loads((d / "launch.json").read_text())
    assert rec["partial"] is True and rec["ids"] == ["q1"] and rec["setup"]["extra_args"] == []
    m = launch.manifest([{**rec, "status": "done", "paths": {"records": "/r", "judge_key": "r1.ts"}}], "ts", "/w")
    assert m["setups"][0]["partial"] is True and m["setups"][0]["ids"] == ["q1"]


def test_a_server_is_never_stopped_by_a_pid_file_this_job_did_not_write(h):
    port = launch.free_port(18990)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "mcp-serve"])
    try:
        stale = h["tmp"] / f"srv-{port}.pid"
        stale.write_text(f"{other.pid}\n")  # another run's live server, same stop_match
        failing = h["tmp"] / "fail.sh"
        failing.write_text("#!/bin/bash\nexit 1\n")
        failing.chmod(0o755)
        tok = h["tmp"] / "tok"
        tok.write_text("x")
        server = lambda start: cfg_text(h, judge=False).replace('build_commit = "none"', f'''build_commit = "abc"
generation = "okg:t:gen:1"

[okg.server]
start = ["{start}"]
port = {port}
pid_file = "{h['tmp']}/srv-{{port}}.pid"
stop_match = "mcp-serve"
token_file = "{tok}"''')
        rc, d = run_job(h, server(failing))
        assert rc == 3 and "names a running process" in (d / "events.jsonl").read_text()
        assert other.poll() is None
        other.terminate()
        other.wait()
        rc, d = run_job(h, server(failing).replace('name = "r1"', 'name = "r2"'))  # stale, dead pid file
        assert rc == 3 and "start exited 1" in (d / "events.jsonl").read_text()
        assert "okg-server-stopped" not in (d / "events.jsonl").read_text()
    finally:
        if other.poll() is None:
            other.terminate()
            other.wait()


def test_pid_file_must_be_per_run(h):
    text = cfg_text(h).replace('build_commit = "none"', '''build_commit = "abc"
generation = "g"

[okg.server]
start = ["/bin/true"]
port = 7000
pid_file = "/tmp/shared.pid"
stop_match = "x"
token_file = "/t"''')
    with pytest.raises(SystemExit, match="pid_file must hold"):
        runcfg.loads(text)


def test_connection_refused_is_resumed_and_helpers_are_started_again(h, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "connrefused-once")
    side = f'''
[[sidecars]]
name = "events"
command = ["{sys.executable}", "-m", "http.server", "{{port}}", "--bind", "127.0.0.1"]
port_from = 18700
cwd = "{{run_dir}}"
env = {{CMS_LIVE_EVENTS_URL = "http://127.0.0.1:{{port}}/mcp"}}
'''
    rc, d = run_job(h, cfg_text(h, judge=False, extra=side))
    assert rc == 0
    rec = json.loads((d / "launch.json").read_text())
    assert rec["run"]["restarts"] == 1 and events(d).count("sidecar") == 2


def test_a_job_waits_for_a_status_probe_holding_its_lock(h):
    import fcntl
    d = h["work"] / "runs" / "r1"
    d.mkdir(parents=True)
    f = open(d / "job.lock", "a")
    fcntl.flock(f, fcntl.LOCK_EX)
    threading.Timer(1.0, lambda: (fcntl.flock(f, fcntl.LOCK_UN), f.close())).start()
    rc, _ = run_job(h, cfg_text(h, judge=False))
    assert rc == 0


def test_a_torn_index_line_does_not_stop_the_launcher(h):
    w1 = h["tmp"] / "w1"
    (w1 / "results").mkdir(parents=True)
    (w1 / "results" / "index.jsonl").write_text(json.dumps({"name": "old", "config_sha256": "a" * 64,
                                                            "status": "done", "set": "ts"}) + '\n{"name": "x", "con')
    c = runcfg.load(write_cfg(h, cfg_text(h, name="z", judge=False), "z.toml"))
    lz = LocalLauncher(two_hosts(h), [c], poll_s=0.2)
    assert [e["name"] for e in lz.index()] == ["old"]


def test_smoke_bug_a_stopped_invocation_is_recorded_for_the_resume(h, monkeypatch):
    """A job stopped by SIGTERM records the cut run.py invocation."""
    import signal
    monkeypatch.setenv("FAKE_SLEEP", "30")
    p = write_cfg(h, cfg_text(h, judge=False))
    job = subprocess.Popen([sys.executable, str(h["gb"] / "launch.py"), "job", str(p), "--work", str(h["work"]),
                            "--host-name", "h1"])
    d = h["work"] / "runs" / "r1"
    assert launch.wait_until(lambda: (d / "logs" / "run.1.log").exists(), 60, 0.2)
    time.sleep(1)
    job.send_signal(signal.SIGTERM)
    assert job.wait(60) == 4
    rec = json.loads((d / "launch.json").read_text())
    assert [i["rc"] for i in rec["run"]["invocations"]] == ["stopped"]
    assert events(d)[-1] == "stopped"



def test_paid_quality_judges_need_allow_paid_usd_covering_the_score_budget(h):
    """No paid judge without an explicit budget. The standard quality panel's judges are paid (OpenRouter) and
    spend from the eval config's score_budget_usd (3.0 here)."""
    text = cfg_text(h).replace('variant = "bash-luna"', 'variant = "bash-luna-paid"').replace(
        'scores = "facts,citations"', 'scores = "facts,citations,quality"')
    rc, d = run_job(h, text)
    assert rc == 3 and runs(h) == [] and "fable (quality)" in (d / "events.jsonl").read_text()
    rc, d = run_job(h, cfg_text(h, name="r2", top="allow_paid_usd = 1.0").replace(
        'variant = "bash-luna"', 'variant = "bash-luna-paid"').replace('scores = "facts,citations"',
                                                                         'scores = "facts,citations,quality"'))
    assert rc == 3 and "score_budget_usd (score.py judges) 3.0" in (d / "events.jsonl").read_text()
    rc, d = run_job(h, cfg_text(h, name="r3", top="allow_paid_usd = 3.0").replace(
        'variant = "bash-luna"', 'variant = "bash-luna-paid"').replace('scores = "facts,citations"',
                                                                         'scores = "facts,citations,quality"'))
    assert rc == 0
    rec = json.loads((d / "launch.json").read_text())
    assert rec["paid_judges"] == ["astra (quality)", "fable (quality)"] and rec["allow_paid_usd"] == 3.0


def test_an_inline_paid_judge_needs_the_run_cap_and_opting_in_starts_no_score_pass(h):
    """run.py's inline facts judge spends from run_cap_usd (5.0 here), so allow_paid_usd must cover it, not only
    the score budget; allow_paid_usd is a top-level key, so opting in turns no judging on."""
    inline = lambda name, top="": cfg_text(h, name=name, judge=False, top=top).replace(
        'variant = "bash-luna"', 'variant = "bash-luna-inline"')
    rc, d = run_job(h, inline("i1"))
    assert rc == 3 and "astra-api (run.py, inline facts)" in (d / "events.jsonl").read_text()
    rc, d = run_job(h, inline("i2", "allow_paid_usd = 3.0"))
    assert rc == 3 and "run_cap_usd (inline facts judge) 5.0" in (d / "events.jsonl").read_text()
    rc, d = run_job(h, inline("i3", "allow_paid_usd = 5.0"))
    assert rc == 0 and not h["score_log"].exists() and "judging" not in events(d)
    with pytest.raises(SystemExit, match="unknown key"):
        runcfg.loads(cfg_text(h).replace('scores = "facts,citations"', 'scores = "facts,citations"\nallow_paid_usd = 5.0'))


def test_the_astra_only_variant_calls_no_paid_judge(h):
    rc, d = run_job(h, cfg_text(h))
    assert rc == 0 and json.loads((d / "launch.json").read_text())["paid_judges"] == []



def test_one_runs_judge_budget_never_matches_another_runs_ledger_rows(h):
    a = launch.Job(runcfg.loads(cfg_text(h, name="r1-a").replace('set = "ts"', 'set = "ab"')), h["work"], "h1")
    b = launch.Job(runcfg.loads(cfg_text(h, name="r1-a-ab").replace('set = "ts"', 'set = "abc"')), h["work"], "h1")
    assert not b.judge_run_id().startswith(a.judge_run_id()) and not a.judge_run_id().startswith(b.judge_run_id())


def test_job_status_tolerates_a_torn_events_line(h):
    d = h["work"] / "runs" / "r1"
    d.mkdir(parents=True)
    (d / "events.jsonl").write_text('{"t": "1", "event": "a", "detail": ""}\nnot json\n{"t": "2", "event": "b"')
    (d / "status.json").write_text('{"phase": "answ')
    s = launch.job_status(d, 0)
    assert [e["event"] for e in s["events"]] == ["a"] and s["next_offset"] == 2 and s["status"] is None
    with open(d / "events.jsonl", "a") as f:
        f.write(', "detail": ""}\n')
    assert [e["event"] for e in launch.job_status(d, 2)["events"]] == ["b"]


def test_the_port_lock_does_not_depend_on_tmpdir(monkeypatch):
    import tempfile
    first = launch.port_lock_path()
    monkeypatch.setenv("TMPDIR", "/var/tmp")
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert launch.port_lock_path() == first


def test_pins_are_kept_before_the_first_run_py_ends(h, monkeypatch):
    import signal
    monkeypatch.setenv("FAKE_SLEEP", "5")
    p = write_cfg(h, cfg_text(h, judge=False))
    job = subprocess.Popen([sys.executable, str(h["gb"] / "launch.py"), "job", str(p), "--work", str(h["work"]),
                            "--host-name", "h1"])
    d = h["work"] / "runs" / "r1"
    assert launch.wait_until(lambda: (d / "logs" / "run.1.log").exists(), 60, 0.2)
    job.send_signal(signal.SIGKILL)
    job.wait(30)
    rec = json.loads((d / "launch.json").read_text())
    assert {"eval_config_sha256", "harness_digest", "bundle_sha256"} <= set(rec["pinned"])


def test_a_server_that_outlives_sigterm_is_killed_so_the_resume_can_restart_it(h, monkeypatch):
    monkeypatch.setattr(launch, "SERVER_STOP_WAIT_S", 2.0)
    monkeypatch.setattr(launch.Job, "read_generation", lambda self, url, tf: "okg:t:gen:1")
    monkeypatch.setenv("FAKE_MODE", "connrefused-once")
    port = launch.free_port(18960)
    srv = h["tmp"] / "stubborn.py"
    srv.write_text("import signal, sys, http.server\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                   "http.server.test(HandlerClass=http.server.SimpleHTTPRequestHandler, port=int(sys.argv[1]), "
                   "bind='127.0.0.1')\n")
    starter = h["tmp"] / "start-stubborn.sh"
    starter.write_text(f"#!/bin/bash\nsetsid nohup {sys.executable} {srv} $1 mcp-serve > /dev/null 2>&1 < /dev/null &\n"
                       "echo $! > $2\n")
    starter.chmod(0o755)
    tok = h["tmp"] / "tok"
    tok.write_text("x")
    text = cfg_text(h, judge=False).replace('build_commit = "none"', f'''build_commit = "abc"
generation = "from-server"

[okg.server]
start = ["{starter}", "{{port}}", "{h['tmp']}/stub-{{port}}.pid"]
port = {port}
pid_file = "{h['tmp']}/stub-{{port}}.pid"
stop_match = "mcp-serve"
token_file = "{tok}"''')
    rc, d = run_job(h, text)
    assert rc == 0, (d / "events.jsonl").read_text()
    assert "killed after it outlived SIGTERM" in (d / "events.jsonl").read_text()
    assert launch.wait_until(lambda: not launch.listening(port), 30)


# ---- a variant that defines its okg server -------------------------------------------------------------------------

GRAPH_GEN = "okg:t:branch:default:gen:20260101T000000Z:0123456789ab"
DEP_YAML = """# a test deployment
name: tdep
description: x
agent_surface:
  served:
  - inspect
  - search
  instructions: mcp_instructions.md
  live_bindings: {}
"""


def graph_setup(h, monkeypatch, *, served=None, latest=GRAPH_GEN, rev="abc1234def", guidance=True, top="",
                model="openai/gpt-6-luna", effort="xhigh", server=True, graph=True, dep_yaml=True):
    """The fixture harness plus a variant `g7` with okg_deployment (and guidance), a fake okg server start that
    records its environment, and fake graph and served reads. Returns the run config text."""
    ev = h["root"] / "ev"
    (ev / "dep").mkdir(exist_ok=True)
    if dep_yaml:
        (ev / "dep" / "deployment.yaml").write_text(DEP_YAML)
    (ev / "dep" / "mcp_instructions.md").write_text("")
    (ev / "guide.md").write_text("COMPUTING: on the server.\n")
    (ev / "live.toml").write_text('schema = "okg-live-tools/1"\nmethod = "live"\n\n[[endpoints]]\nname = "events"\n'
                                  'url = "${T_HOME}/x"\ntools = "all"\n')
    with open(ev / "eval.toml", "a") as f:
        f.write('\n[variants.g7]\ndescription = "luna with seven okg tools and guidance"\narm = "okg-live"\n'
                'answerer = {model = "openai/gpt-6-luna", reasoning_effort = "xhigh"}\njudge = "after"\n'
                'live_tools = "live.toml"\n'
                'facts_judge = {name = "luna-api", backend = "openai-direct", model = "gpt-6-luna", reasoning_effort = "xhigh"}\n'
                'okg_tools = ["inspect", "search", "run"]\nokg_deployment = "dep"\n'
                + ('okg_guidance = "guide.md"\n' if guidance else ""))
    src = h["tmp"] / "okgsrc" / "src"
    src.mkdir(parents=True, exist_ok=True)
    (src.parent / "REV").write_text(rev + "\n")
    port = launch.free_port(18970)
    starter = h["tmp"] / "start-okg.sh"
    starter.write_text('#!/bin/bash\nenv | grep -E "^OKG_(DEPLOYMENTS_DIR|DEPLOYMENT|MCP_TOOL_ALLOWLIST|SOURCE_DIR)=" '
                       '| sort '
                       f'> {h["tmp"]}/server-env-$1.txt\n'
                       f'setsid nohup {sys.executable} -m http.server $1 --bind 127.0.0.1 > /dev/null 2>&1 < /dev/null &\n'
                       'echo $! > $2\n')
    starter.chmod(0o755)
    tok = h["tmp"] / "tok"
    tok.write_text("x")
    dsn = h["tmp"] / "dsn"
    dsn.write_text("postgresql://ro@127.0.0.1/x")
    monkeypatch.setattr(launch.Job, "read_graph", lambda self: {"latest": latest, "published_at": "2026-01-01 12:53",
                                                                "published": 24})

    def read_served(self, url, token_file, out):
        out.mkdir(parents=True, exist_ok=True)
        (out / "served-tools.json").write_text("[]")
        (out / "served-instructions.txt").write_text("hello")
        return {"tools": sorted(served or ["inspect", "search", "run"]), "tools_sha256": "a" * 64,
                "instructions_sha256": "b" * 64, "instructions_chars": 5}
    monkeypatch.setattr(launch.Job, "read_served", read_served)
    text = cfg_text(h, judge=False, model=model, effort=effort, top=top).replace(
        'variant = "bash-luna"', 'variant = "g7"')
    okg = f'''build_commit = "abc1234"
generation = "{GRAPH_GEN}"
source_dir = "{src}"
'''
    if graph:
        okg += f'''
[okg.graph]
python = "{sys.executable}"
dsn_file = "{dsn}"
'''
    if not server:
        okg += f'''
[okg.server]
url = "http://127.0.0.1:1/mcp"
token_file = "{tok}"
'''
    else:
        okg += f'''
[okg.server]
start = ["{starter}", "{{port}}", "{{run_dir}}/okg.pid"]
port = {port}
pid_file = "{{run_dir}}/okg.pid"
stop_match = "http.server"
token_file = "{tok}"
'''
    return text.replace('build_commit = "none"', okg), port


def test_graph_variant_job_builds_the_deployment_starts_the_server_with_it_and_records_the_setup(h, monkeypatch):
    text, port = graph_setup(h, monkeypatch, top="dry_run = true")
    rc, d = run_job(h, text)
    assert rc == 0, (d / "events.jsonl").read_text()
    # the server got the run's copy of the deployment and the variant's tools (and nothing else of them leaked)
    env = dict(x.split("=", 1) for x in (h["tmp"] / f"server-env-{port}.txt").read_text().split())
    assert env == {"OKG_DEPLOYMENTS_DIR": str(d / "deploy"), "OKG_DEPLOYMENT": "tdep",
                   "OKG_MCP_TOOL_ALLOWLIST": "inspect,run,search", "OKG_SOURCE_DIR": str(h["tmp"] / "okgsrc" / "src")}
    copy = d / "deploy" / "tdep"
    assert (copy / "deployment.yaml").read_text() == DEP_YAML.replace("  - search\n", "  - search\n  - run\n")
    assert (copy / "mcp_instructions.md").read_text() == "COMPUTING: on the server.\n"
    assert (h["root"] / "ev" / "dep" / "deployment.yaml").read_text() == DEP_YAML  # the source is untouched
    (r,) = runs(h)
    assert "--dry-run" in r["argv"] and "--answerer" not in r["argv"]
    assert r["argv"][r["argv"].index("--generation") + 1] == GRAPH_GEN
    ev_ = events(d)
    assert ev_.index("graph-checked") < ev_.index("okg-deployment") < ev_.index("okg-server") < ev_.index("okg-served")
    rec = json.loads((d / "launch.json").read_text())
    assert rec["dry_run"] is True and rec["okg"]["source_commit"]["commit"] == "abc1234def"
    assert rec["pinned"]["served_instructions_sha256"] == "b" * 64 and "deployment_sha256" in rec["pinned"]
    s = json.loads((d / "setup.json").read_text())
    assert s == rec["setup_record"]
    assert s["deployment"]["served"] == ["inspect", "search", "run"] and s["deployment"]["served_edit"] == "set"
    assert s["deployment"]["instructions_sha256"] == hashlib.sha256(b"COMPUTING: on the server.\n").hexdigest()
    assert s["tool_allowlist"] == "inspect,run,search" and s["served"]["tools_file"] == "served/served-tools.json"
    assert s["generation"]["id"] == GRAPH_GEN and s["generation"]["check"]["published"] == 24
    assert s["prompt"]["sha256"] == hashlib.sha256(b"You answer questions.\n").hexdigest()
    assert s["live_tools"]["endpoints"] == ["events"] and s["dry_run"] is True
    assert s["answerer"] == {"model": "openai/gpt-6-luna", "effort": "xhigh", "override": False,
                             "variant_answerer": {"model": "openai/gpt-6-luna", "effort": "xhigh"}}
    assert s["judge"]["facts_judge"]["name"] == "luna-api" and s["questions"]["bundle_sha256"] == h["sha"]
    txt = (d / "setup.txt").read_text()
    for want in ("okg commit abc1234 (source", "OKG_MCP_TOOL_ALLOWLIST inspect,run,search", "served tools=inspect,run,search",
                 "prompt prompt.md sha", "live tools live.toml sha", f"generation {GRAPH_GEN} (latest published"):
        assert want in txt, (want, txt)
    assert launch.wait_until(lambda: not launch.listening(port), 10)


@pytest.mark.parametrize("kw, why", [
    ({"latest": "okg:t:gen:other"}, "latest published generation is okg:t:gen:other"),
    ({"served": ["inspect", "search"]}, "but the variant offers"),
    ({"rev": "fff0000"}, "does not match the okg source tree"),
    ({"graph": False}, r"add \[okg.graph\]"),
    ({"server": False}, "must start the server"),
    ({"dep_yaml": False}, "has no deployment.yaml"),
])
def test_graph_variant_job_refusals(h, monkeypatch, kw, why):
    text, port = graph_setup(h, monkeypatch, **kw)
    rc, d = run_job(h, text)
    assert rc == 3 and runs(h) == []
    assert re.search(why, (d / "events.jsonl").read_text()), (d / "events.jsonl").read_text()
    assert launch.wait_until(lambda: not launch.listening(port), 10)


def test_model_override_answers_with_the_run_configs_model(h, monkeypatch):
    text, _ = graph_setup(h, monkeypatch, model="openai/gpt-6.1-sol", effort="medium")
    rc, d = run_job(h, text)
    assert rc == 3 and "set model.override = true" in (d / "events.jsonl").read_text()
    text = text.replace('effort = "medium"', 'effort = "medium"\noverride = true', 1).replace(
        'name = "r1"', 'name = "r2"')
    rc, d = run_job(h, text)
    assert rc == 0, (d / "events.jsonl").read_text()
    argv = runs(h)[-1]["argv"]
    assert argv[argv.index("--answerer") + 1] == "openai/gpt-6.1-sol"
    assert argv[argv.index("--answerer-effort") + 1] == "medium"
    s = json.loads((d / "setup.json").read_text())
    assert s["answerer"]["override"] is True and s["answerer"]["variant_answerer"]["model"] == "openai/gpt-6-luna"
    same = text.replace('name = "openai/gpt-6.1-sol"', 'name = "openai/gpt-6-luna"').replace(
        'effort = "medium"', 'effort = "xhigh"').replace('name = "r2"', 'name = "r3"')
    rc, d = run_job(h, same)
    assert rc == 3 and "drop override" in (d / "events.jsonl").read_text()


@pytest.mark.parametrize("change, why", [
    (("timed = true", "timed = true\ndry_run = 1"), "dry_run must be true or false"),
    (("timed = true", "timed = true\ndry_run = true"), "nothing to judge"),
    (('effort = "xhigh"', 'effort = "xhigh"\noverride = "yes"'), "model.override must be true or false"),
])
def test_new_run_config_keys_are_checked(h, change, why):
    with pytest.raises(SystemExit, match=why):
        runcfg.loads(cfg_text(h).replace(*change, 1))


def test_okg_graph_needs_a_fixed_generation(h):
    base = cfg_text(h).replace('build_commit = "none"', 'build_commit = "abc"\n\n'
                               '[okg.graph]\npython = "/usr/bin/python3"\ndsn_file = "/d"')
    with pytest.raises(SystemExit, match="name the generation id"):
        runcfg.loads(base)
    with pytest.raises(SystemExit, match="absolute path"):
        runcfg.loads(base.replace('dsn_file = "/d"', 'dsn_file = "d"'))


def test_a_server_whose_command_line_shows_late_is_still_taken(h, monkeypatch):
    """The start script writes the pid of a detached process that becomes the server a moment later (exec): the
    job waits for stop_match to appear instead of refusing at once (a graph dry start lost this race)."""
    monkeypatch.setattr(launch.Job, "read_generation", lambda self, url, tf: "okg:t:gen:1")
    port = launch.free_port(18990)
    starter = h["tmp"] / "start-late.sh"
    starter.write_text("#!/bin/bash\nsetsid nohup bash -c 'sleep 2; exec \"$0\" -m \"http.ser\"\"ver\" \"$1\" --bind 127.0.0.1' "
                       f"{sys.executable} $1 > /dev/null 2>&1 < /dev/null &\necho $! > $2\n")
    starter.chmod(0o755)
    tok = h["tmp"] / "tok"
    tok.write_text("x")
    text = cfg_text(h, judge=False).replace('build_commit = "none"', f'''build_commit = "abc"
generation = "from-server"

[okg.server]
start = ["{starter}", "{{port}}", "{{run_dir}}/late.pid"]
port = {port}
pid_file = "{{run_dir}}/late.pid"
stop_match = "-m http.server"
token_file = "{tok}"''')
    rc, d = run_job(h, text)
    assert rc == 0, (d / "events.jsonl").read_text()
    assert launch.wait_until(lambda: not launch.listening(port), 10)


@pytest.mark.parametrize("tools_sha, why", [("a" * 64, None), ("c" * 64, "tool list has sha256 aaaaaaaaaaaaaaaa")])
def test_expected_served_shas_are_checked_before_the_pin(h, monkeypatch, tools_sha, why):
    text, port = graph_setup(h, monkeypatch, top="dry_run = true")
    text = text.replace('token_file = "', f'expect_tools_sha256 = "{tools_sha}"\nexpect_instructions_sha256 = '
                        f'"{"b" * 64}"\ntoken_file = "', 1)
    rc, d = run_job(h, text)
    if why is None:
        assert rc == 0, (d / "events.jsonl").read_text()
    else:
        assert rc == 3 and why in (d / "events.jsonl").read_text() and runs(h) == []
        assert "served_tools_sha256" not in json.loads((d / "launch.json").read_text()).get("pinned", {})
    assert launch.wait_until(lambda: not launch.listening(port), 10)


def test_model_override_needs_a_variant(h):
    text = cfg_text(h).replace('effort = "xhigh"', 'effort = "xhigh"\noverride = true', 1).replace(
        'variant = "bash-luna"\n', "")
    with pytest.raises(SystemExit, match="name setup.variant"):
        runcfg.loads(text)


def test_a_dirty_git_checkout_is_no_okg_commit(tmp_path):
    d = tmp_path / "okg"
    d.mkdir()
    for argv in (["init", "-q"], ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty",
                                  "-m", "x"]):
        subprocess.run(["git", "-C", str(d), *argv], check=True)
    rev, _ = launch.okg_commit_of(str(d))
    assert rev and len(rev) == 40
    (d / "edit.py").write_text("x = 1\n")
    rev, where = launch.okg_commit_of(str(d))
    assert rev is None and "uncommitted changes" in where


def test_manifest_leaves_out_dry_runs():
    e = {"set": "s", "status": "done", "paths": {"records": "r", "judge_key": "k"}, "model": {"name": "m"}}
    idx = [{**e, "name": "real"}, {**e, "name": "dry", "dry_run": True},
           {**e, "name": "sol", "model": {"name": "m2", "effort": "medium", "override": True}}]
    m = launch.manifest(idx, "s", "/w")
    assert [s["name"] for s in m["setups"]] == ["real", "sol"]
    assert m["setups"][1]["model"].endswith("(override of the variant's answerer)")
