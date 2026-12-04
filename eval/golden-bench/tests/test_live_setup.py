"""The okg-live setup (live_tools.py), eval.toml's live experiments, the dry run's model input and --workers.

Loopback stand-in MCP servers (fixtures.py) play okg and the live services; a fake LLM answers and judges. No
model, no dataset, no database, no live service."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import types
from pathlib import Path

import pytest

import answer
import arms
import eval_config as ec
import fixtures
import live_tools
import llm
import run
import scan_private
import serve

SIX = ["inspect", "search", "expand", "filter", "map", "aggregate"]
GEN = "okg:example-deployment:branch:default:gen:20260101T000000000000Z:0123456789ab"
USAGE = {"cost": 0.001, "prompt_tokens": 1, "completion_tokens": 1}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _tools(*names):
    return [{"name": n, "description": f"{n} tool", "inputSchema": {"type": "object", "properties": {}}}
            for n in names]


def _server(tmp_path: Path, name: str, tools: list[dict], instructions: str | None = None):
    port = _free_port()
    (tmp_path / f"{name}-tools.json").write_text(json.dumps(tools))
    (tmp_path / f"{name}-fx.json").write_text("{}")
    instr = None
    if instructions:
        instr = tmp_path / f"{name}-instr.md"
        instr.write_text(instructions)
    proc, token = fixtures.start(tools=tmp_path / f"{name}-tools.json", fixtures=tmp_path / f"{name}-fx.json",
                                 port=port, log=tmp_path / f"{name}.log", call_log=tmp_path / f"{name}-calls.jsonl",
                                 instructions_file=instr)
    tok = tmp_path / f"{name}.token"
    tok.write_text(token + "\n")
    os.chmod(tok, 0o600)
    return proc, {"url": f"http://127.0.0.1:{port}/mcp", "token": token, "token_file": str(tok)}


@pytest.fixture()
def live(tmp_path, monkeypatch):
    """okg-like (six tools plus query, served instructions), rucio-like and events-like stand-ins, and the env."""
    procs = []
    try:
        p, okg = _server(tmp_path, "okg", _tools(*SIX, "query"), "okg served instructions, never appended here")
        procs.append(p)
        p, rucio = _server(tmp_path, "rucio", _tools("rucio_list_rules", "rucio_get_rse"), "rucio instructions")
        procs.append(p)
        p, events = _server(tmp_path, "events", _tools("rucio_events_search", "rucio_events_aggregation"))
        procs.append(p)
        # one bearer token for both live stand-ins, as a shared gate in front of the live servers has: the events
        # stand-in reads its own
        live_tok = tmp_path / "live.token"
        live_tok.write_text(rucio["token"])
        os.chmod(live_tok, 0o600)
        monkeypatch.setenv("T_RUCIO_URL", rucio["url"])
        monkeypatch.setenv("T_EVENTS_URL", events["url"])
        monkeypatch.setenv("T_LIVE_TOKEN", str(live_tok))
        monkeypatch.setenv("T_EVENTS_TOKEN", events["token_file"])
        yield {"okg": okg, "rucio": rucio, "events": events, "tmp": tmp_path,
               "secrets": [okg["token"], rucio["token"], events["token"]]}
    finally:
        for p in procs:
            serve.stop(p)


LIVE_TOOLS = '''schema = "okg-live-tools/1"
method = "live"
okg_instructions = false

[[endpoints]]
name = "rucio"
url = "${T_RUCIO_URL}"
token_file = "${T_LIVE_TOKEN}"
tools = "all"
server = "rucio stand-in"

[[endpoints]]
name = "events"
url = "${T_EVENTS_URL}"
token_file = "${T_EVENTS_TOKEN}"
tools = ["rucio_events_search"]
server = "events stand-in"
'''


def _live_file(tmp_path: Path, text: str = LIVE_TOOLS, name: str = "live-tools.toml") -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


# --- the live-tools file ---------------------------------------------------------------------------------------

def test_live_tools_file_resolves_env_and_records_no_secret(live):
    spec = live_tools.load(_live_file(live["tmp"]))
    assert [e.name for e in spec.endpoints] == ["rucio", "events"]
    assert spec.endpoints[0].url == live["rucio"]["url"] and spec.endpoints[0].tools is None
    assert spec.endpoints[1].tools == ("rucio_events_search",)
    rec = json.dumps(spec.record())
    assert "token" not in rec.lower() and str(live["tmp"]) not in rec
    assert spec.record()["live_tools_file"]["sha256"] == hashlib.sha256(
        (live["tmp"] / "live-tools.toml").read_bytes()).hexdigest()


@pytest.mark.parametrize("change, match", [
    (("okg_instructions = false", "okg_instructions = false\nextra = 1"), "unknown key"),
    (('method = "live"', 'method = "replay"'), "method must be"),
    (('name = "rucio"', 'name = "okg"'), "short lowercase label"),
    (('name = "events"', 'name = "rucio"'), "occurs twice"),
    (('tools = "all"', 'tools = "some"'), 'tools must be "all"'),
    (('${T_RUCIO_URL}', '${T_UNSET_VAR}'), "T_UNSET_VAR"),
    (('server = "rucio stand-in"', 'server = "a b c d e f g h"'), "short label"),
    (('url = "${T_RUCIO_URL}"', 'url = "ftp://x"'), "not an http"),
])
def test_bad_live_tools_files_are_refused(live, change, match):
    with pytest.raises(SystemExit, match=match):
        live_tools.load(_live_file(live["tmp"], LIVE_TOOLS.replace(*change)))


def test_token_files_must_be_private(tmp_path):
    f = tmp_path / "tok"
    f.write_text("abc")
    os.chmod(f, 0o644)
    with pytest.raises(SystemExit, match="chmod 600"):
        live_tools.read_token(str(f), "x")
    os.chmod(f, 0o600)
    assert live_tools.read_token(str(f), "x") == "abc"


def test_generation_check_refuses_another_generation():
    text = f"graph {GEN} with 10 nodes"
    assert live_tools.check_generation(text, False, GEN) == [GEN]
    other = GEN.replace("0123456789ab", "000000000000")
    with pytest.raises(SystemExit, match="does not serve generation"):
        live_tools.check_generation(text, False, other)
    with pytest.raises(SystemExit, match="failed"):
        live_tools.check_generation(text, True, GEN)


# --- eval.toml: a variant names its setup -----------------------------------------------------------------------

BASE = '''schema = "okg-eval/1"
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

[variants.live]
description = "okg plus live stand-ins"
arm = "okg-live"
live_tools = "live-tools.toml"
system_prompt = "live-prompt.md"
'''


@pytest.fixture()
def cfg(live, monkeypatch):
    tmp = live["tmp"]
    d = tmp / "eval"
    d.mkdir()
    gold = tmp / "gold"
    gold.mkdir()
    (gold / "q1.json").write_text(json.dumps({"id": "q1", "question": "Which rule pins the dataset at the site?",
                                             "answer": "R.", "atoms": [{"id": "G1", "text": "rule r pins it",
                                                                        "required": True}]}))
    monkeypatch.setenv("T_GOLD", str(gold))
    monkeypatch.setenv("T_HOME", str(tmp))
    (d / "cases.json").write_text(json.dumps({"glob": "*.json", "fields": {
        "id": "id", "question": "question", "reference_answer": "answer", "atoms": "atoms"}}))
    (d / "CHANGES.md").write_text("| S1 | arms |\n")
    (d / "prompt.md").write_text("You answer questions.\n")
    (d / "live-prompt.md").write_text("You answer with okg and live services.\n")
    _live_file(d)
    (d / "eval.toml").write_text(BASE)
    return {"path": str(d / "eval.toml"), "dir": d, **live}


def _per_run(cfg, run_id="live1", *extra):
    t = cfg["tmp"]
    return ["--okg-url", cfg["okg"]["url"], "--okg-token-file", cfg["okg"]["token_file"], "--generation", GEN,
            "--code-rev", "c", "--run-id", run_id, "--private-dir", str(t / "priv"), "--out", str(t / f"{run_id}.json"),
            *extra]


def test_a_variant_runs_its_arm_with_the_live_tools(cfg):
    a = run._args(["--config", cfg["path"], "--variant", "live", *_per_run(cfg)])
    assert a.arm == "okg-live" and Path(a.live_tools).name == "live-tools.toml"
    assert a.okg_tools == ",".join(SIX) and a.mode is None and not a.leakage_guard
    assert Path(a.system_prompt_file).name == "live-prompt.md"
    assert a.eval_config["variant"]["overrides"]["arm"] == "okg-live"
    assert run._args(["--config", cfg["path"], "--variant", "live", "--arm", "okg-live", *_per_run(cfg)]).arm \
        == "okg-live"
    with pytest.raises(SystemExit, match="runs arm 'okg-live'; drop --arm okg"):
        run._args(["--config", cfg["path"], "--variant", "live", "--arm", "okg", *_per_run(cfg)])
    with pytest.raises(SystemExit, match="set by the config"):  # the file sets it; never the command line too
        run._args(["--config", cfg["path"], "--variant", "live", "--live-tools", "x.toml", *_per_run(cfg)])
    with pytest.raises(SystemExit, match="not one of this eval's arms"):  # without the variant it is no eval arm
        run._args(["--config", cfg["path"], "--arm", "okg-live", *_per_run(cfg)])


@pytest.mark.parametrize("table, match", [
    ('[variants.x]\ndescription = "a b c"\narm = "nope"\n', "not a registered arm"),
    ('[variants.x]\ndescription = "a b c"\narm = 3\n', "not a registered arm"),
    ('[variants.x]\ndescription = "a b c"\nlive_tools = 3\n', "must be a string"),
])
def test_bad_variant_arms_are_refused(cfg, table, match):
    p = cfg["dir"] / "bad.toml"
    p.write_text(BASE + "\n" + table)
    with pytest.raises(SystemExit, match=match):
        ec.load(p)


def test_an_external_okg_arm_cannot_promise_the_leak_check(cfg):
    p = cfg["dir"] / "guard.toml"
    p.write_text(BASE.replace("leakage_guard = false", "leakage_guard = true"))
    with pytest.raises(SystemExit, match="cannot run the leak check"):
        ec.expand(["--config", str(p), "--variant", "live"], "run", arm_info=run._arm_info)


@pytest.mark.parametrize("extra, match", [
    (["--arm", "okg-live", "--okg-token-file", "t", "--generation", "g"], "needs --okg-url"),
    (["--arm", "okg-live", "--okg-url", "u", "--okg-token-file", "t", "--generation", "g"], "needs --live-tools"),
    (["--arm", "okg-live", "--okg-url", "u", "--okg-token-file", "t", "--generation", "g", "--live-tools", "L",
      "--mode", "off"], "drop --mode"),
    (["--arm", "none", "--okg-url", "u"], "drop --okg-url"),
    (["--arm", "none", "--live-tools", "L"], "takes no live tools"),
    (["--arm", "none", "--workers", "0"], "must be positive"),
    (["--arm", "none", "--workers", "2", "--backend", "pi"], "one try at a time per key"),
])
def test_run_refuses_wrong_live_and_worker_flags(cfg, extra, match, capsys):
    t = cfg["tmp"]
    argv = ["--bundle", "b", "--run-id", "r", "--code-rev", "c", "--private-dir", str(t), "--out", str(t / "o.json"),
            "--ledger", str(t / "l.jsonl"), *[x.replace("L", str(cfg["dir"] / "live-tools.toml")) if x == "L" else x
                                              for x in extra]]
    with pytest.raises(SystemExit):
        run._args(argv)
    assert match in capsys.readouterr().err


# --- the arm builds the right endpoints -------------------------------------------------------------------------

def test_okg_live_builds_okg_then_the_live_endpoints(cfg):
    a = run._args(["--config", cfg["path"], "--variant", "live", *_per_run(cfg)])
    ts = arms.resolve("okg-live").build(arms.ArmContext(args=a, corpus=GEN))
    assert [(e.name, e.allow, e.instructions) for e in ts.endpoints] == [
        ("okg", SIX, False), ("rucio", None, False), ("events", ["rucio_events_search"], False)]
    assert ts.endpoints[0].url == cfg["okg"]["url"] and ts.endpoints[0].token == cfg["okg"]["token"]
    assert ts.endpoints[1].token == cfg["rucio"]["token"] and ts.endpoints[2].token == cfg["events"]["token"]
    rec = json.dumps(ts.record)
    assert not any(s in rec for s in cfg["secrets"]) and ".token" not in rec
    assert ts.record["live_endpoints"]["events"]["tools"] == ["rucio_events_search"]


# --- whole runs: fake model, stand-in servers --------------------------------------------------------------------

class FakeLLM:
    """Answers by `answer_fn(qid, messages, tools)` (may be async); judges every atom entailed. Records calls."""

    def __init__(self, answer_fn, delay: float = 0.0):
        self.answer_fn = answer_fn
        self.calls: list[dict] = []
        self.ledger = None  # set by _patch: the run's own ledger, charged as llm.Client charges it
        self.delay = delay  # seconds between the ledger check and the cost row, as a real call takes

    async def chat(self, messages, *, purpose, qid, tools=None, tool_choice=None, **_):
        if self.ledger is not None:
            self.ledger.check()
            await asyncio.sleep(self.delay)
            self.ledger.add(USAGE["cost"], purpose, qid, USAGE)
        self.calls.append({"purpose": purpose, "qid": qid, "system": messages[0]["content"],
                           "tools": [t["function"]["name"] for t in tools or []], "specs": tools})
        if purpose == "judge":
            ids = [x["id"] for x in json.loads(messages[1]["content"])["gold_atoms"]]
            return {"role": "assistant", "content": json.dumps({"judgments": [
                {"atom_id": i, "outcome": "entailed", "rationale": "r"} for i in ids]})}, USAGE
        res = self.answer_fn(qid, messages, tools)
        if asyncio.iscoroutine(res):
            res = await res
        return res, USAGE

    async def aclose(self):
        pass

    def answers(self, qid=None):
        return [c for c in self.calls if c["purpose"] == "answer" and (qid is None or c["qid"] == qid)]


def _q(qid):
    return {"id": qid, "question": f"question {qid}?", "reference_answer": "", "category": "cat",
            "atoms": [{"id": "a", "text": "t", "required": True, "answer_source": "live_rucio"}]}


def _patch(monkeypatch, fake, qs, gen_seen=True):
    monkeypatch.setattr(run.cases, "load_adapter", lambda _s: types.SimpleNamespace(load=lambda _p: qs))
    def client(_key, ledger, **_kw):
        fake.ledger = ledger
        return fake

    monkeypatch.setattr(run.llm, "Client", client)
    monkeypatch.setattr(run.llm, "key_file_from_env", lambda: "unused")
    monkeypatch.delenv("OKG_DSN", raising=False)

    def no_server(**_kw):
        raise AssertionError("okg-live started an okg server")

    monkeypatch.setattr(run.serve, "start", no_server)
    if gen_seen:  # the stand-in okg answers no inspect; the check itself is tested above and below
        monkeypatch.setattr(live_tools, "check_generation", lambda text, err, gen: [gen])


def _go(cfg, *argv):
    asyncio.run(run._main(run._args(["--config", cfg["path"], "--variant", "live", *argv])))


def test_a_live_run_offers_okg_and_live_tools_and_records_no_secret(cfg, monkeypatch):
    fake = FakeLLM(lambda qid, m, t: {"role": "assistant", "content": "rule r pins it"})
    _patch(monkeypatch, fake, [_q("q1"), _q("q2")])
    _go(cfg, *_per_run(cfg), "--attempts", "1")
    res = json.loads((cfg["tmp"] / "live1.json").read_text())
    names = SIX + ["rucio_get_rse", "rucio_list_rules", "rucio_events_search"]
    assert sorted(fake.answers()[0]["tools"]) == sorted(names) and "query" not in fake.answers()[0]["tools"]
    assert fake.answers()[0]["tools"][:6] == SIX  # okg first, in the allow-list's order
    assert fake.answers()[0]["system"] == "You answer with okg and live services.\n"  # no served text appended
    assert res["arm"]["name"] == "okg-live" and res["arm"]["corpus"]["generation"] == GEN
    assert res["run_record"]["generation"] == GEN and res["generation"] == GEN
    ts = res["run_record"]["arm"]["toolset"]
    assert ts["generation_checked"] is True and "query" in ts["server_tools"]
    assert ts["live_endpoints"]["rucio"]["server_tools"] == ["rucio_get_rse", "rucio_list_rules"]
    assert ts["live_endpoints"]["rucio"]["served_instructions"]["bytes"] == len("rucio instructions")
    assert res["features"]["live_tools"] == "live-tools.toml" and res["features"]["mcp_sessions_per_question"] == 3
    assert res["features"]["okg_tools_allow_list"] == SIX and res["features"]["workers"] == 1
    assert res["run_record"]["eval_config"]["variant"]["name"] == "live"
    priv = (cfg["tmp"] / "priv" / "live1" / "records.jsonl").read_text()
    out = (cfg["tmp"] / "live1.json").read_text()
    for blob in (priv, out):
        assert not any(s in blob for s in cfg["secrets"])
    rec = json.loads(priv.splitlines()[0])
    assert rec["answer"]["instructions_by_endpoint"]["okg"]["appended"] is False
    assert {k: v["appended"] for k, v in rec["answer"]["instructions_by_endpoint"].items()} == {
        "okg": False, "rucio": False, "events": False}
    # the new result keys pass the committed-result allow-list (other, known findings are not this change's)
    new_keys = ("live", "workers", "mcp_url", "server_label", "generation_checked")
    bad = [b for b in scan_private.check_result(res) if any(k in b for k in new_keys)]
    assert bad == []


def test_a_server_serving_another_generation_refuses_the_run_before_any_call(cfg, monkeypatch):
    fake = FakeLLM(lambda qid, m, t: {"role": "assistant", "content": "x"})
    _patch(monkeypatch, fake, [_q("q1")], gen_seen=False)  # the real check: the stand-in names no generation
    with pytest.raises(SystemExit, match="does not serve generation"):
        _go(cfg, *_per_run(cfg), "--attempts", "1")
    assert fake.calls == [] and not (cfg["tmp"] / "priv" / "live1" / "records.jsonl").exists()


def test_a_live_server_lacking_an_allowed_tool_refuses_the_run(cfg, monkeypatch):
    (cfg["dir"] / "live-tools.toml").write_text(LIVE_TOOLS.replace('["rucio_events_search"]', '["no_such_tool"]'))
    fake = FakeLLM(lambda qid, m, t: {"role": "assistant", "content": "x"})
    _patch(monkeypatch, fake, [_q("q1")])
    with pytest.raises(SystemExit, match="does not offer allowed tools"):
        _go(cfg, *_per_run(cfg), "--attempts", "1")
    assert fake.calls == []


def test_dry_run_stores_the_exact_model_input_with_no_model_call(cfg, monkeypatch, capsys):
    def no_client(*a, **k):
        raise AssertionError("a dry run made a model client")

    _patch(monkeypatch, FakeLLM(lambda *a: None), [_q("q1"), _q("q2")])
    monkeypatch.setattr(run.llm, "Client", no_client)
    _go(cfg, *_per_run(cfg, "dry1"), "--dry-run")
    out = json.loads(capsys.readouterr().out)
    priv = cfg["tmp"] / "priv" / "dry1"
    files = sorted(p.name for p in (priv / "prompts").iterdir())
    assert len(files) == 2 and not (priv / "records.jsonl").exists()
    system = next(p for p in (priv / "prompts").iterdir() if p.name.startswith("system-"))
    tools = next(p for p in (priv / "prompts").iterdir() if p.name.startswith("tools-"))
    assert system.read_text(encoding="utf-8") == (cfg["dir"] / "live-prompt.md").read_text(encoding="utf-8")
    specs = json.loads(tools.read_text(encoding="utf-8"))
    assert [s["function"]["name"] for s in specs][:6] == SIX and len(specs) == 9
    # the file name is the sha256 of the canonical JSON, as answer.prompt_sha256 hashes what a try sends
    assert tools.name == f"tools-{answer.prompt_sha256(None, specs)['tools_sha256']}.json"
    assert not (cfg["tmp"] / "ledger.jsonl").exists() or llm.Ledger(cfg["tmp"] / "ledger.jsonl", 1, 0, "x").total() == 0
    shas = [json.loads(x) for x in out["model_input"]]
    assert shas == [{"system_sha256": system.name[7:-4], "tools_sha256": tools.name[6:-5]}]
    assert out["cases_checked"] == 2 and out["by_endpoint"] == {"okg": 6, "rucio": 2, "events": 1}
    assert out["toolset"]["generation_checked"] is True and out["features"]["dry_run"] is True


def test_dry_run_tool_list_equals_what_a_real_try_sends(cfg, monkeypatch):
    fake = FakeLLM(lambda qid, m, t: {"role": "assistant", "content": "x"})
    _patch(monkeypatch, fake, [_q("q1")])
    _go(cfg, *_per_run(cfg, "dry2"), "--dry-run")
    _go(cfg, *_per_run(cfg, "real2"), "--attempts", "1")
    dry = sorted(p.name for p in (cfg["tmp"] / "priv" / "dry2" / "prompts").iterdir())
    real = sorted(p.name for p in (cfg["tmp"] / "priv" / "real2" / "prompts").iterdir())
    assert dry == real
    tools = json.loads(next((cfg["tmp"] / "priv" / "real2" / "prompts").glob("tools-*.json")).read_text())
    assert tools == fake.answers()[0]["specs"]


# --- --workers: tries at once, one ledger, resume ---------------------------------------------------------------

def _slow_answers(state):
    async def fn(qid, m, t):
        state["now"] += 1
        state["max"] = max(state["max"], state["now"])
        await asyncio.sleep(0.05)
        state["now"] -= 1
        return {"role": "assistant", "content": f"answer {qid}"}
    return fn


def _records(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def test_workers_answer_tries_at_once_and_keep_every_record(cfg, monkeypatch):
    state = {"now": 0, "max": 0}
    fake = FakeLLM(_slow_answers(state))
    qs = [_q(f"q{i}") for i in range(1, 5)]
    _patch(monkeypatch, fake, qs)
    _go(cfg, *_per_run(cfg, "w1"), "--attempts", "2", "--workers", "3")
    recs = _records(cfg["tmp"] / "priv" / "w1" / "records.jsonl")
    assert sorted((r["qid"], r["attempt"]) for r in recs) == [(f"q{i}", n) for i in range(1, 5) for n in (1, 2)]
    assert 1 < state["max"] <= 3
    res = json.loads((cfg["tmp"] / "w1.json").read_text())
    # the summary is in question order whatever order the tries finished in
    assert [(r["qid"], r["attempt"]) for r in res["questions"]] == [(f"q{i}", n) for i in range(1, 5) for n in (1, 2)]
    assert res["features"]["workers"] == 3 and res["aggregate"]["headline"]["correctness"] == 1.0
    rows = llm.Ledger(cfg["tmp"] / "ledger.jsonl", 10, 0, "x").total()
    assert round(rows, 6) == round(16 * USAGE["cost"], 6)  # 8 answers + 8 judgments, on the one ledger


def test_workers_resume_answers_only_the_missing_tries(cfg, monkeypatch):
    fake = FakeLLM(_slow_answers({"now": 0, "max": 0}))
    _patch(monkeypatch, fake, [_q("q1"), _q("q2"), _q("q3")])
    _go(cfg, *_per_run(cfg, "w2"), "--attempts", "1", "--workers", "2")
    path = cfg["tmp"] / "priv" / "w2" / "records.jsonl"
    kept = [r for r in _records(path) if r["qid"] != "q2"]
    path.write_text("".join(json.dumps(r) + "\n" for r in kept))
    fake.calls.clear()
    _go(cfg, *_per_run(cfg, "w2"), "--attempts", "2", "--workers", "2")
    assert sorted({c["qid"] for c in fake.answers()}) == ["q1", "q2", "q3"]
    assert sorted((c["qid"]) for c in fake.answers()) == ["q1", "q2", "q2", "q3"]  # q2 twice, the others once
    assert sorted((r["qid"], r["attempt"]) for r in _records(path)) == [
        ("q1", 1), ("q1", 2), ("q2", 1), ("q2", 2), ("q3", 1), ("q3", 2)]


def test_a_budget_stop_in_one_worker_stops_them_all_and_resumes(cfg, monkeypatch):
    async def fn(qid, m, t):
        if qid == "q2":
            await asyncio.sleep(1.0)  # after q1 is answered and recorded
            raise llm.BudgetExceeded("cap reached")
        if qid in ("q3", "q4"):  # still in flight when q2 stops the run: they finish, nothing is cut off
            await asyncio.sleep(2.0)
        return {"role": "assistant", "content": f"answer {qid}"}

    fake = FakeLLM(fn)
    _patch(monkeypatch, fake, [_q("q1"), _q("q2"), _q("q3"), _q("q4"), _q("q5")])
    _go(cfg, *_per_run(cfg, "w3"), "--attempts", "1", "--workers", "3")
    res = json.loads((cfg["tmp"] / "w3.json").read_text())
    assert res["stopped_early"].startswith("budget:")
    done = {r["qid"] for r in _records(cfg["tmp"] / "priv" / "w3" / "records.jsonl")}
    assert done == {"q1", "q3", "q4"}  # the tries in flight finished; q2 failed unrecorded; nothing new started
    assert [r["qid"] for r in res["questions"]] == ["q1", "q3", "q4"]
    fake.answer_fn = lambda qid, m, t: {"role": "assistant", "content": f"answer {qid}"}
    _go(cfg, *_per_run(cfg, "w3"), "--attempts", "1", "--workers", "3")
    recs = _records(cfg["tmp"] / "priv" / "w3" / "records.jsonl")
    assert {r["qid"] for r in recs} == {"q1", "q2", "q3", "q4", "q5"}


def test_run_tries_with_one_worker_is_the_sequential_loop():
    order = []

    async def one(q, n):
        order.append((q["id"], n))
        await asyncio.sleep(0)

    jobs = [({"id": "a"}, 1), ({"id": "a"}, 2), ({"id": "b"}, 1)]
    asyncio.run(run.run_tries(jobs, one, 1))
    assert order == [("a", 1), ("a", 2), ("b", 1)]
    asyncio.run(run.run_tries([], one, 4))  # nothing to do


# --- the spend cap with tries in flight ---------------------------------------------------------------------------

def _cap_run(tmp_path, monkeypatch, workers: int, *, guard=True):
    """4 questions, no tools; the ledger already holds $1 and the cap leaves room for one call (1.5 calls' worth)."""
    qs = [_q(f"q{i}") for i in range(1, 5)]
    fake = FakeLLM(lambda qid, m, t: {"role": "assistant", "content": f"answer {qid}"}, delay=0.2)
    _patch(monkeypatch, fake, qs)
    if not guard:  # the scenario without the fix: calls in flight are not reserved
        monkeypatch.setattr(run, "GuardedClient", lambda inner, g: inner)
    led = tmp_path / "cap-ledger.jsonl"
    llm.Ledger(led, 100, 0, "earlier").add(1.0, "answer", "q0", USAGE)
    c = USAGE["cost"]
    argv = ["--bundle", "b", "--arm", "none", "--run-id", f"cap{workers}{guard}", "--code-rev", "c",
            "--private-dir", str(tmp_path / "priv"), "--out", str(tmp_path / "cap.json"), "--ledger", str(led),
            "--cap", str(1.0 + 1.5 * c), "--reserve", str(c), "--attempts", "1", "--workers", str(workers)]
    asyncio.run(run._main(run._args(argv)))
    return llm.Ledger(led, 100, 0, "x").total(), 1.0 + 1.5 * c, json.loads((tmp_path / "cap.json").read_text())


def test_workers_never_pass_the_spend_cap(tmp_path, monkeypatch):
    total, cap, res = _cap_run(tmp_path, monkeypatch, 4)
    assert total <= cap + 1e-12 and res["stopped_early"].startswith("budget:")
    assert round(total - 1.0, 6) == USAGE["cost"]  # exactly the one call the cap leaves room for


def test_without_the_reservation_the_same_workers_pass_the_cap(tmp_path, monkeypatch):
    """The scenario bites: llm.Ledger.check alone lets every worker's first call through."""
    total, cap, _res = _cap_run(tmp_path, monkeypatch, 4, guard=False)
    assert total > cap


def test_one_worker_keeps_the_plain_ledger_check(tmp_path, monkeypatch):
    import cross_judge

    def no_guard(*a, **k):
        raise AssertionError("--workers 1 built a SpendGuard")

    monkeypatch.setattr(cross_judge, "SpendGuard", no_guard)
    total, cap, res = _cap_run(tmp_path, monkeypatch, 1)
    assert total <= cap + 1e-12 and res["stopped_early"].startswith("budget:")


def test_guarded_client_frees_the_reservation_of_a_failed_call():
    import cross_judge

    class Boom:
        async def chat(self, *a, **k):
            raise llm.APIError("http 500")

    guard = cross_judge.SpendGuard("/nonexistent/ledger.jsonl", "", 1.0, 0.4, 0.0)
    g = run.GuardedClient(Boom(), guard)
    for _ in range(3):  # three failures in a row would exhaust the cap if reservations leaked
        with pytest.raises(llm.APIError):
            asyncio.run(g.chat([], purpose="answer", qid="q"))
    assert guard.inflight == 0


# --- the live setup is part of every record's setup (resume) ------------------------------------------------------

def test_live_records_name_the_live_setup_and_resume_checks_it(cfg, monkeypatch):
    fake = FakeLLM(lambda qid, m, t: {"role": "assistant", "content": "rule r pins it"})
    _patch(monkeypatch, fake, [_q("q1")])
    _go(cfg, *_per_run(cfg, "s1"), "--attempts", "1")
    path = cfg["tmp"] / "priv" / "s1" / "records.jsonl"
    setup = _records(path)[0]["setup"]
    spec = live_tools.load(cfg["dir"] / "live-tools.toml")
    assert setup["live_tools_sha256"] == spec.sha256 and setup["okg_url"] == cfg["okg"]["url"]
    assert setup["generation"] == GEN and len(setup["live_tool_list_sha256"]) == 64
    res = json.loads((cfg["tmp"] / "s1.json").read_text())
    assert res["run_record"]["arm"]["toolset"]["live_tool_list_sha256"] == setup["live_tool_list_sha256"]
    fake.calls.clear()
    _go(cfg, *_per_run(cfg, "s1"), "--attempts", "1")  # the same setup resumes (nothing left to answer)
    assert fake.answers() == []
    # another live tool list under the same file: refused once the servers are read, before any call
    rec = _records(path)[0]
    rec["setup"]["live_tool_list_sha256"] = "0" * 64
    path.write_text(json.dumps(rec) + "\n")
    with pytest.raises(SystemExit, match="live_tool_list_sha256"):
        _go(cfg, *_per_run(cfg, "s1"), "--attempts", "2")
    assert fake.answers() == []
    # another live-tools file: refused before the servers are read
    (cfg["dir"] / "live-tools.toml").write_text(LIVE_TOOLS.replace("rucio stand-in", "rucio stand-in two"))
    with pytest.raises(SystemExit, match="live_tools_sha256"):
        _go(cfg, *_per_run(cfg, "s1"), "--attempts", "2")
