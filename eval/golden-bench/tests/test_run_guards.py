"""The default (CMS) answer path, the run-level guards and the recorded features. No network beyond loopback, no model."""
from __future__ import annotations

import asyncio
import json
import socket
import types

import pytest

import answer
import fixtures
import run
import serve

TOOLS = [
    {"name": "search", "description": "find", "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}}},
    {"name": "inspect", "description": "read", "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}}},
]
SERVED = "Served instructions for the test server."


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def server(tmp_path):
    (tmp_path / "tools.json").write_text(json.dumps(TOOLS))
    (tmp_path / "fx.json").write_text(json.dumps({}))
    (tmp_path / "instr.md").write_text(SERVED)
    port = _free_port()
    proc, token = fixtures.start(tools=tmp_path / "tools.json", fixtures=tmp_path / "fx.json", port=port,
                                 log=tmp_path / "serve.log", call_log=tmp_path / "calls.jsonl",
                                 instructions_file=tmp_path / "instr.md")
    try:
        yield {"url": f"http://127.0.0.1:{port}/mcp", "token": token, "calls": tmp_path / "calls.jsonl"}
    finally:
        serve.stop(proc)


class _FakeLLM:
    def __init__(self, script):
        self.script = list(script)
        self.first_messages = None
        self.tools = None

    async def chat(self, messages, *, purpose, qid, tools=None, tool_choice=None, **_):
        if self.first_messages is None:
            self.first_messages = [dict(m) for m in messages]
            self.tools = [t["function"]["name"] for t in tools or []]
        step = self.script.pop(0)
        usage = {"cost": 0.0, "prompt_tokens": 1, "completion_tokens": 1}
        if step is None:
            return {"role": "assistant", "content": "final"}, usage
        calls = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                 for i, (n, a) in enumerate(step)]
        return {"role": "assistant", "content": None, "tool_calls": calls}, usage


def test_allow_list_keeps_server_schemas(server):
    ep = answer.Endpoint("okg", server["url"], server["token"], allow=["search"], expose_prefix="gw_")
    llm = _FakeLLM([[("gw_search", {"query": "x"}), ("inspect", {})], None])
    out = asyncio.run(answer.answer_multi(llm, [ep], {"id": "q1", "question": "Q?"}))
    assert llm.tools == ["gw_search"]
    assert out["calls"][0]["target"] == "search" and out["calls"][1]["endpoint"] is None  # not allowed: not routed


BASE_ARGS = ["--bundle", "b", "--okg-bin", "/x/bin/okg", "--port", "1", "--mode", "off", "--run-id", "r",
             "--code-rev", "c", "--generation", "g", "--private-dir", "PRIV", "--out", "o.json", "--ledger", "l.jsonl"]


def _args(tmp_path, *extra):
    return run._args([a.replace("PRIV", str(tmp_path)) for a in BASE_ARGS] + list(extra))


def _patch_cases(monkeypatch, forbidden=True):
    q = {"id": "c1", "question": "q", "reference_answer": "", "category": "x", "atoms": [],
         **({"forbidden": ["https://forum.example.org/t/x/1"], "forbidden_ids": ["1"]} if forbidden else {})}
    adapter = types.SimpleNamespace(load=lambda _p: [q], ID_PATTERN=r"forum\.example\.org/t/(?P<id>[0-9]+)")
    monkeypatch.setattr(run.cases, "load_adapter", lambda _s: adapter)
    monkeypatch.setenv("OKG_DSN", "postgresql://unused")

    def no_spend(*_a, **_k):
        raise AssertionError("reached a model client or server start")

    monkeypatch.setattr(run.llm, "Client", no_spend)
    monkeypatch.setattr(run.serve, "start", no_spend)


def test_leak_refuses_the_run_before_any_spend(tmp_path, monkeypatch):
    _patch_cases(monkeypatch)
    monkeypatch.setattr(run, "run_leakage", lambda *a, **k: {
        "ok": False, "cases_leaked": ["c1"], "hits": [{"case": "c1"}], "nodes_in_generation": 5,
        "edges_in_generation": 4, "rows_after_prefilter": 1, "pattern_urls_seen": 1})
    with pytest.raises(SystemExit, match="LEAKAGE"):
        asyncio.run(run._main(_args(tmp_path, "--leakage-guard")))


def test_guard_is_fail_closed(tmp_path, monkeypatch):
    _patch_cases(monkeypatch)
    with pytest.raises(SystemExit, match="--no-leakage-guard"):
        asyncio.run(run._main(_args(tmp_path)))


def test_guard_needs_forbidden_sources(tmp_path, monkeypatch):
    _patch_cases(monkeypatch, forbidden=False)
    with pytest.raises(SystemExit, match="names no forbidden sources"):
        asyncio.run(run._main(_args(tmp_path, "--leakage-guard")))


def test_fixture_tools_need_a_port(tmp_path):
    with pytest.raises(SystemExit):
        _args(tmp_path, "--fixture-tools", "t.json")


STANDARD = {"limits": {"max_calls": 50, "tool_timeout_s": 120.0, "answer_timeout_s": 900.0,
                       "setup_retries": 2, "tool_reply_cap_bytes": 1 << 19, "max_output_tokens": 64000,
                       "forced_answer_at_limit": True,
                       "parallel_calls_each_count": True},
            "failed_attempts": "labelled, scored 0, run continues",
            "judge_failures": "evaluation_failed, excluded and counted", "attempts": 1, "smoke": True,
            "headline": "correctness (per-question mean over attempts) + hallucination_rate",
            "source_pools": "required atoms"}


def test_features_default_and_crab(tmp_path):
    assert run.features(_args(tmp_path)) == {
        "case_loader": "golden", "custom_system_prompt": False, "arm": "okg", "backend": "harness",
        "okg_tools_allow_list": ["inspect", "search", "expand", "filter", "map", "aggregate"],
        "okg_query_offered": False, "okg_tool_schemas": "server (live list_tools)", "fixture_server": False,
        "live_tools": None, "mcp_sessions_per_question": 1, "workers": 1, **STANDARD, "leakage_guard": False,
        "leakage_guard_waived": False, "report_by_group": False, "dry_run": False}
    f = run.features(_args(tmp_path, "--loader", "/d/cases.json", "--system-prompt-file", "p.md",
                           "--okg-tools", "search,inspect", "--okg-tool-prefix", "gw_", "--fixture-tools", "t.json",
                           "--fixture-port", "9", "--leakage-guard", "--report-by-group", "--dry-run"))
    assert f == {
        "case_loader": "cases.json", "custom_system_prompt": True, "arm": "okg", "backend": "harness",
        "okg_tools_allow_list": ["search", "inspect"], "okg_query_offered": False,
        "okg_tool_schemas": "server (live list_tools)",
        "fixture_server": True, "live_tools": None, "mcp_sessions_per_question": 2, "workers": 1, **STANDARD,
        "leakage_guard": True,
        "leakage_guard_waived": False, "report_by_group": True, "dry_run": True}
    assert run.features(_args(tmp_path, "--no-leakage-guard"))["leakage_guard_waived"] is True


# ---- the judge on every record, and the resume guard ------------------------------------------------------------

NONE_ARGS = ["--bundle", "b", "--run-id", "j1", "--code-rev", "c", "--private-dir", "PRIV", "--out", "OUT",
             "--ledger", "LEDGER", "--arm", "none"]


def _jq(qid):
    return {"id": qid, "question": f"question {qid}?", "reference_answer": "", "category": "cat",
            "atoms": [{"id": "a", "text": "t", "required": True, "answer_source": "doc"},
                      {"id": "b", "text": "t", "required": False, "answer_source": "doc"}]}


class _JudgingLLM:
    """Answers every question; q2 overflows its context (a failed attempt, never judged). Judges all entailed."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    async def chat(self, messages, *, purpose, qid, **_):
        self.calls.append((purpose, qid))
        usage = {"cost": 0.0, "prompt_tokens": 1, "completion_tokens": 1}
        if purpose == "judge":
            ids = [a["id"] for a in json.loads(messages[1]["content"])["gold_atoms"]]
            return {"role": "assistant", "content": json.dumps({"judgments": [
                {"atom_id": i, "outcome": "entailed", "rationale": "r"} for i in ids]})}, usage
        if qid == "q2":
            raise run.llm.APIError("http 400: maximum context length exceeded")
        return {"role": "assistant", "content": f"answer {qid}"}, usage

    async def aclose(self):
        pass


def _setup_none_arm(monkeypatch, fake):
    monkeypatch.setattr(run.cases, "load_adapter", lambda _s: types.SimpleNamespace(load=lambda _p: [_jq("q1"),
                                                                                                    _jq("q2")]))
    monkeypatch.delenv("OKG_DSN", raising=False)
    monkeypatch.setattr(run.llm, "key_file_from_env", lambda: "unused")
    monkeypatch.setattr(run.llm, "Client", lambda *a, **k: fake)


def _no_client(monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("reached a model client")
    monkeypatch.setattr(run.llm, "Client", refuse)


def _run_none(tmp_path, *extra):
    out = tmp_path / "out.json"
    argv = [x.replace("PRIV", str(tmp_path / "priv")).replace("OUT", str(out))
            .replace("LEDGER", str(tmp_path / "ledger.jsonl")) for x in NONE_ARGS]
    asyncio.run(run._main(run._args(argv + list(extra))))
    return json.loads(out.read_text())


def _records(tmp_path):
    path = tmp_path / "priv" / "j1" / "records.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()]


def _rewrite(tmp_path, recs):
    (tmp_path / "priv" / "j1" / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


JUDGE = {"model": run.llm.MODEL, "reasoning_effort": "medium",
         "prompt_source_sha256": run.judge_mod.PROMPT_SOURCE_SHA256}
ANSWERER = {"model": run.llm.MODEL, "reasoning_effort": "medium"}


def test_every_judged_record_names_its_judge(tmp_path, monkeypatch):
    fake = _JudgingLLM()
    _setup_none_arm(monkeypatch, fake)
    res = _run_none(tmp_path)
    recs = {r["qid"]: r for r in _records(tmp_path)}
    assert recs["q1"]["judge"] == JUDGE and recs["q1"]["score"]["required_recall"] == 1.0
    # q2 failed: scored 0, never judged, so its record names no judge
    assert recs["q2"]["answer"]["failure"] == "context_overflow" and recs["q2"]["judge"] is None
    # every record, answered or failed, names the run's answering client settings
    assert recs["q1"]["answerer"] == recs["q2"]["answerer"] == ANSWERER == res["run_record"]["answerer"]
    assert ("judge", "q2") not in fake.calls
    assert "resume_legacy" not in res["run_record"]
    # the judge is the run's own model and effort, as the run record says
    rr = res["run_record"]["judge"]
    assert {k: rr[k] for k in JUDGE} == JUDGE


def test_other_callers_get_no_judge_key():
    """score.py, cross_judge.py and rejudge.py call attempt_record without `judge`: their records are unchanged."""
    ledger = types.SimpleNamespace(total=lambda: 0.0)
    ans = {"answer": "", "stopped": "failed", "failure": "step_limit", "calls": [], "llm_turns": [], "wall_ms": 1}
    rec = asyncio.run(run.attempt_record(None, _jq("q1"), ans, 1, ledger))
    assert "judge" not in rec
    rec = asyncio.run(run.attempt_record(None, _jq("q1"), ans, 1, ledger, judge=JUDGE))
    assert rec["judge"] is None


def test_resume_with_the_same_judge_continues(tmp_path, monkeypatch):
    fake = _JudgingLLM()
    _setup_none_arm(monkeypatch, fake)
    _run_none(tmp_path)
    before = len(fake.calls)
    res = _run_none(tmp_path, "--attempts", "2")
    # only attempt 2 is new: one answer + one judge call for q1, one answer call for q2
    assert fake.calls[before:] == [("answer", "q1"), ("judge", "q1"), ("answer", "q2")]
    assert [(r["qid"], r["attempt"]) for r in res["questions"]] == [("q1", 1), ("q1", 2), ("q2", 1), ("q2", 2)]
    assert [r["judge"] for r in _records(tmp_path)] == [JUDGE, None, JUDGE, None]


@pytest.mark.parametrize("extra, digest, field", [
    (["--model", "other/model"], None, "model"),
    (["--effort", "high"], None, "reasoning_effort"),
    ([], "f" * 64, "prompt_source_sha256"),
])
def test_resume_with_another_judge_is_refused_before_any_call(tmp_path, monkeypatch, extra, digest, field):
    _setup_none_arm(monkeypatch, _JudgingLLM())
    _run_none(tmp_path)
    stored = (tmp_path / "priv" / "j1" / "records.jsonl").read_bytes()
    _no_client(monkeypatch)
    if digest:
        monkeypatch.setattr(run.judge_mod, "PROMPT_SOURCE_SHA256", digest)
    with pytest.raises(SystemExit, match=rf"resume refused: q1#1 was judged with another judge \({field}:"):
        _run_none(tmp_path, "--attempts", "2", *extra)
    assert (tmp_path / "priv" / "j1" / "records.jsonl").read_bytes() == stored


def test_legacy_records_need_resume_legacy_which_is_recorded(tmp_path, monkeypatch):
    fake = _JudgingLLM()
    _setup_none_arm(monkeypatch, fake)
    _run_none(tmp_path)
    legacy = [{k: v for k, v in r.items() if k != "judge"} for r in _records(tmp_path)]
    _rewrite(tmp_path, legacy)
    _no_client(monkeypatch)
    with pytest.raises(SystemExit, match=r"2 records name no judge .*--resume-legacy"):
        _run_none(tmp_path, "--attempts", "2")
    monkeypatch.setattr(run.llm, "Client", lambda *a, **k: fake)
    res = _run_none(tmp_path, "--attempts", "2", "--resume-legacy")
    assert res["run_record"]["resume_legacy"] is True
    recs = _records(tmp_path)
    assert ["judge" in r for r in recs] == [False, False, True, True]
    assert recs[2]["judge"] == JUDGE and recs[3]["judge"] is None


def test_resume_legacy_without_legacy_records_is_refused(tmp_path, monkeypatch):
    _setup_none_arm(monkeypatch, _JudgingLLM())
    _run_none(tmp_path)
    _no_client(monkeypatch)
    with pytest.raises(SystemExit, match="--resume-legacy: no stored record lacks a judge"):
        _run_none(tmp_path, "--attempts", "2", "--resume-legacy")


def test_an_answered_record_without_a_judge_is_refused(tmp_path, monkeypatch):
    _setup_none_arm(monkeypatch, _JudgingLLM())
    _run_none(tmp_path)
    recs = _records(tmp_path)
    recs[0]["judge"] = None
    _rewrite(tmp_path, recs)
    _no_client(monkeypatch)
    with pytest.raises(SystemExit, match="q1#1 was answered but its record names no judge"):
        _run_none(tmp_path, "--attempts", "2")


@pytest.mark.parametrize("extra, field", [(["--model", "other/model"], "model"), (["--effort", "high"],
                                                                                 "reasoning_effort")])
def test_all_failed_resume_with_another_answerer_is_refused_before_any_call(tmp_path, monkeypatch, extra, field):
    """Only q2 runs and it fails, so no stored record names a judge: the answerer check alone refuses the switch."""
    _setup_none_arm(monkeypatch, _JudgingLLM())
    _run_none(tmp_path, "--ids", "q2")
    recs = _records(tmp_path)
    assert [(r["qid"], r["judge"], r["answerer"]) for r in recs] == [("q2", None, ANSWERER)]
    stored = (tmp_path / "priv" / "j1" / "records.jsonl").read_bytes()
    _no_client(monkeypatch)
    with pytest.raises(SystemExit, match=rf"resume refused: q2#1 was answered with other answerer settings "
                                         rf"\({field}:"):
        _run_none(tmp_path, "--ids", "q2", "--attempts", "2", *extra)
    assert (tmp_path / "priv" / "j1" / "records.jsonl").read_bytes() == stored


def test_all_failed_resume_with_the_same_answerer_continues(tmp_path, monkeypatch):
    fake = _JudgingLLM()
    _setup_none_arm(monkeypatch, fake)
    _run_none(tmp_path, "--ids", "q2")
    before = len(fake.calls)
    res = _run_none(tmp_path, "--ids", "q2", "--attempts", "2")
    assert fake.calls[before:] == [("answer", "q2")]
    assert [(r["qid"], r["attempt"]) for r in res["questions"]] == [("q2", 1), ("q2", 2)]
    assert [r["answerer"] for r in _records(tmp_path)] == [ANSWERER, ANSWERER]


def test_a_judged_record_without_an_answerer_is_legacy(tmp_path, monkeypatch):
    """A record with `judge` but no `answerer` (an older record) needs --resume-legacy."""
    fake = _JudgingLLM()
    _setup_none_arm(monkeypatch, fake)
    _run_none(tmp_path)
    _rewrite(tmp_path, [{k: v for k, v in r.items() if k != "answerer"} for r in _records(tmp_path)])
    _no_client(monkeypatch)
    with pytest.raises(SystemExit, match=r"2 records name no judge or answerer .*--resume-legacy"):
        _run_none(tmp_path, "--attempts", "2")
    monkeypatch.setattr(run.llm, "Client", lambda *a, **k: fake)
    assert _run_none(tmp_path, "--attempts", "2", "--resume-legacy")["run_record"]["resume_legacy"] is True
