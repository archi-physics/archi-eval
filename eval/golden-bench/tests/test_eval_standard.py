"""The eval standard's harness rules: required-atom pools, labels, the tool allow-list, limits
and labelled failures, attempts, the headline metrics, the paired bootstrap, the no-tools arm, rejudge and the
scanner's self-test. Fake LLM, loopback fixture server; no model, no dataset, no database."""
from __future__ import annotations

import asyncio
import hashlib
import json
import socket
import types
import zipfile
from pathlib import Path

import pytest

import answer
import arms
import compare
import fixtures
import golden
import judge
import llm
import rejudge
import run
import scan_private
import serve

SIX = ["inspect", "search", "expand", "filter", "map", "aggregate"]
OKG_TOOLS = [{"name": n, "description": f"{n} tool",
              "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}}
             for n in SIX + ["query"]]
SERVED = "Served instructions for the okg-like test server."
USAGE = {"cost": 0.0, "prompt_tokens": 1, "completion_tokens": 1}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_okg_like(tmp_path, port):
    (tmp_path / "okg-tools.json").write_text(json.dumps(OKG_TOOLS))
    (tmp_path / "okg-fx.json").write_text(json.dumps({}))
    (tmp_path / "okg-instr.md").write_text(SERVED)
    return fixtures.start(tools=tmp_path / "okg-tools.json", fixtures=tmp_path / "okg-fx.json", port=port,
                          log=tmp_path / "okg-serve.log", call_log=tmp_path / "okg-calls.jsonl",
                          instructions_file=tmp_path / "okg-instr.md")


@pytest.fixture()
def okg_like(tmp_path):
    """A loopback MCP server offering okg's six read tools plus `query` (every call answers 'no case')."""
    port = _free_port()
    proc, token = _start_okg_like(tmp_path, port)
    try:
        yield {"url": f"http://127.0.0.1:{port}/mcp", "token": token, "calls": tmp_path / "okg-calls.jsonl"}
    finally:
        serve.stop(proc)


def _tool_msg(*names):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps({"q": "x"})}}
        for i, n in enumerate(names)]}


class FakeLLM:
    """Answers by `answer_fn(fake, qid, messages, tools, tool_choice)`; judges by `judge_fn(qid, n, atom_ids)`,
    where n counts judge calls per question (1, 2, ...). Records every call."""

    def __init__(self, answer_fn, judge_fn=None):
        self.answer_fn = answer_fn
        self.judge_fn = judge_fn or (lambda qid, n, ids: {i: "entailed" for i in ids})
        self.calls: list[dict] = []
        self.judged: dict[str, int] = {}

    async def chat(self, messages, *, purpose, qid, tools=None, tool_choice=None, **_):
        self.calls.append({"purpose": purpose, "qid": qid, "tools": [t["function"]["name"] for t in tools or []],
                           "tools_none": tools is None, "tool_choice": tool_choice,
                           "system": messages[0]["content"]})
        if purpose == "judge":
            ids = [a["id"] for a in json.loads(messages[1]["content"])["gold_atoms"]]
            self.judged[qid] = self.judged.get(qid, 0) + 1
            outs = self.judge_fn(qid, self.judged[qid], ids)
            return {"role": "assistant", "content": json.dumps({"judgments": [
                {"atom_id": i, "outcome": outs[i], "rationale": "r"} for i in ids]})}, USAGE
        res = self.answer_fn(self, qid, messages, tools, tool_choice)
        if asyncio.iscoroutine(res):
            res = await res
        return res, USAGE

    async def aclose(self):
        pass

    def turns(self, purpose="answer", qid=None):
        return [c for c in self.calls if c["purpose"] == purpose and (qid is None or c["qid"] == qid)]


# --- 1. source and reach pools over required atoms only ------------------------------------------------------

QS = {"id": "q", "atoms": [{"id": "a", "text": "t", "required": True, "answer_source": "ticket"},
                           {"id": "b", "text": "t", "required": True, "answer_source": "live_rucio"},
                           {"id": "c", "text": "t", "required": False, "answer_source": "doc"}]}


def _js(**outs):
    return [{"atom_id": k, "outcome": v, "rationale": "r"} for k, v in outs.items()]


def test_score_pools_required_atoms_only():
    s = judge.score(QS, _js(a="entailed", b="not_mentioned", c="contradicted"))
    assert s["by_answer_source"] == {"ticket": [1, 1], "live_rucio": [0, 1]}  # the optional doc atom is out
    assert s["by_reach"] == {"graph": [1, 1], "live_only": [0, 1]}
    assert s["by_answer_source_all_atoms"] == {"ticket": [1, 1], "live_rucio": [0, 1], "doc": [0, 1]}
    assert s["by_reach_all_atoms"] == {"graph": [1, 2], "live_only": [0, 1]}
    # static recall: the live-only required atom is out; contradictions count any atom
    assert (s["static_required_atoms"], s["static_recall"], s["contradicted"]) == (1, 1.0, 1)
    assert s["required_recall"] == 0.5


def test_is_static_and_failed_score():
    assert judge.is_static("live_rucio or ticket") and judge.is_static("unknown") and judge.is_static(None)
    assert not judge.is_static("live_rucio+ticket") and not judge.is_static("live_dbs or monitoring")
    f = judge.failed_score(QS)
    assert (f["required_recall"], f["static_recall"], f["contradicted"], f["correct"]) == (0.0, 0.0, 0, False)
    assert f["by_answer_source"] == {"ticket": [0, 1], "live_rucio": [0, 1]}  # failed: denominators kept


# --- 2. labels from labels.json ----------------------------------------------------------------------------

def _bundle(tmp_path, monkeypatch, labels):
    bench = [{"id": "q1", "question": "Q1?", "answer": "A1", "time_sensitive": False, "category": "c",
              "expected_atoms": [{"id": "G1", "text": "fact one", "required": True}]},
             {"id": "q2", "question": "Q2?", "answer": "A2", "time_sensitive": False, "category": "c",
              "expected_atoms": str([{"id": "G1", "text": "fact two", "required": False}])}]
    p = tmp_path / "bundle.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(golden._ROOT + "benchmark.json", json.dumps(bench))
        z.writestr(golden._ROOT + "labels.json", json.dumps(labels))
    monkeypatch.setattr(golden, "ANSWER_KEYS", {"v0": hashlib.sha256(p.read_bytes()).hexdigest()})
    monkeypatch.setattr(golden, "EXPECTED_QUESTIONS", 2)
    return p


LABELS = {"q1": {"tier": "golden", "time_sensitive": True, "task_type": "procedure", "domain": "rucio",
                 "atoms": [{"id": "G1", "required": True, "answer_source": "ticket", "implicit": True}]},
          "q2": {"tier": "unit_test", "time_sensitive": False, "task_type": "lookup", "domain": "dbs",
                 "atoms": [{"id": "G1", "required": False, "answer_source": "live_dbs", "implicit": False}]}}


def test_golden_reads_time_sensitive_and_tier_from_labels(tmp_path, monkeypatch):
    qs = {q["id"]: q for q in golden.load(_bundle(tmp_path, monkeypatch, LABELS))}
    # benchmark.json says false for both; labels.json says q1 is time-sensitive
    assert (qs["q1"]["time_sensitive"], qs["q1"]["tier"]) == (True, "golden")
    assert (qs["q2"]["time_sensitive"], qs["q2"]["tier"]) == (False, "unit_test")
    assert qs["q1"]["labels"]["task_type"] == "procedure" and qs["q2"]["labels"]["domain"] == "dbs"
    assert qs["q1"]["atoms"][0]["answer_source"] == "ticket" and qs["q2"]["atoms"][0]["required"] is False


@pytest.mark.parametrize("broken", ["no_question", "no_atom", "no_tier"])
def test_golden_refuses_missing_labels(tmp_path, monkeypatch, broken):
    labels = json.loads(json.dumps(LABELS))
    if broken == "no_question":
        del labels["q2"]
    elif broken == "no_atom":
        labels["q1"]["atoms"] = []
    else:
        del labels["q1"]["tier"]
    with pytest.raises(SystemExit, match="labels.json"):
        golden.load(_bundle(tmp_path, monkeypatch, labels))


def test_golden_answer_keys_and_folder_are_settings(tmp_path, monkeypatch):
    """Answer keys set: another file is refused. None set: any bundle loads, without a version. The question set's
    folder is found when the zip has one, and must be named when it has several."""
    monkeypatch.setattr(golden, "_ROOT", "")
    p = _bundle(tmp_path, monkeypatch, LABELS)
    assert golden.answer_key(p) == "v0" and len(golden.load(p)) == 2
    monkeypatch.setattr(golden, "ANSWER_KEYS", {"v0": "0" * 64})
    with pytest.raises(SystemExit, match="not a recorded answer key"):
        golden.load(p)
    monkeypatch.setattr(golden, "ANSWER_KEYS", {})
    assert len(golden.load(p)) == 2 and golden.answer_key(p) is None and len(golden.digest(p)) == 64
    with zipfile.ZipFile(p, "a") as z:
        z.writestr("other/benchmark.json", "[]")
    with pytest.raises(SystemExit, match="2 folders with a benchmark.json.*CMS_BUNDLE_ROOT"):
        golden.load(p)
    with zipfile.ZipFile(p) as z:
        monkeypatch.setattr(golden, "_ROOT", "other/")
        assert golden._root(z) == "other/"
        monkeypatch.setattr(golden, "_ROOT", "none/")
        with pytest.raises(SystemExit, match="no none/benchmark.json"):
            golden._root(z)
    assert golden._answer_keys(f" v0={'a' * 64}, v1={'b' * 64} ") == {"v0": "a" * 64, "v1": "b" * 64}
    assert golden._answer_keys("") == {}
    for bad in ("v0=abc", "=" + "a" * 64, "v0"):
        with pytest.raises(SystemExit, match="CMS_BUNDLE_ANSWER_KEYS"):
            golden._answer_keys(bad)


# --- 3. the okg tool allow-list -----------------------------------------------------------------------------

BASE_ARGS = ["--bundle", "b", "--okg-bin", "/x/bin/okg", "--port", "1", "--mode", "off", "--run-id", "r",
             "--code-rev", "c", "--generation", "g", "--private-dir", "PRIV", "--out", "o.json", "--ledger", "l.jsonl"]


def _args(tmp_path, *extra, base=BASE_ARGS):
    return run._args([a.replace("PRIV", str(tmp_path)) for a in base] + list(extra))


def test_allow_list_default_and_query_flag(tmp_path):
    assert run.okg_allow(_args(tmp_path)) == SIX
    a = _args(tmp_path, "--okg-allow-query")
    assert run.okg_allow(a) == SIX + ["query"] and run.features(a)["okg_query_offered"] is True
    assert run.okg_allow(_args(tmp_path, "--okg-tools", "search,query", "--okg-allow-query")) == ["search", "query"]
    with pytest.raises(SystemExit):  # there is no catalog option
        _args(tmp_path, "--okg-catalog", "c.json")


@pytest.mark.parametrize("extra", [["--okg-tools", "search,query"], ["--attempts", "0"]])
def test_allow_list_refusals(tmp_path, extra):
    with pytest.raises(SystemExit):
        _args(tmp_path, *extra)


def test_allow_list_offers_six_server_tools_and_never_routes_query(okg_like):
    ep = answer.Endpoint("okg", okg_like["url"], okg_like["token"], allow=list(SIX))
    fake = FakeLLM(lambda f, qid, m, t, tc: _tool_msg("search", "query") if len(f.turns()) == 1
                   else {"role": "assistant", "content": "done"})
    out = asyncio.run(answer.answer_multi(fake, [ep], {"id": "q1", "question": "Q?"}))
    assert fake.turns()[0]["tools"] == SIX and out["tools_offered"] == sorted(SIX)
    assert (out["calls"][1]["endpoint"], out["calls"][1]["result_head"]) == (None, "unknown tool: query")
    logged = [json.loads(x)["tool"] for x in okg_like["calls"].read_text().splitlines()]
    assert logged == ["search"]  # `query` never reached the server


# --- 4. limits and labelled failures --------------------------------------------------------------------------

def _always_tools(f, qid, m, t, tc):
    assert tc != "none"  # with the rule off: no forced answer
    return _tool_msg("search")


def test_step_limit_fails_the_attempt_without_a_forced_answer(okg_like):
    """With final_answer_at_limit off (a deviation from the standard)."""
    ep = answer.Endpoint("okg", okg_like["url"], okg_like["token"], allow=list(SIX))
    fake = FakeLLM(_always_tools)
    out = asyncio.run(answer.answer_multi(fake, [ep], {"id": "q1", "question": "Q?"}, max_calls=3,
                                          final_answer_at_limit=False))
    assert (out["stopped"], out["failure"], out["answer"]) == ("failed", "step_limit", "")
    assert len(out["calls"]) == 3 and len(fake.turns()) == 4
    assert out["limits"] == {"max_calls": 3, "tool_timeout_s": 120.0, "answer_timeout_s": 900.0, "setup_retries": 2,
                             "tool_reply_cap_bytes": 1 << 19, "max_output_tokens": 64000,
                             "final_answer_at_limit": False}


def test_step_limit_by_default_asks_once_for_a_final_answer(okg_like):
    """The standard: one more call with tool_choice "none"; its answer is the try's."""
    ep = answer.Endpoint("okg", okg_like["url"], okg_like["token"], allow=list(SIX))
    fake = FakeLLM(lambda f, qid, m, t, tc: {"role": "assistant", "content": "best effort"} if tc == "none"
                   else _tool_msg("search"))
    out = asyncio.run(answer.answer_multi(fake, [ep], {"id": "q1", "question": "Q?"}, max_calls=3))
    assert (out["stopped"], out["failure"], out["answer"], out["forced_final"]) == (
        "answered", None, "best effort", True)
    assert [c["tool_choice"] for c in fake.turns()] == ["auto"] * 4 + ["none"]


def test_step_limit_counts_a_parallel_batch(okg_like):
    ep = answer.Endpoint("okg", okg_like["url"], okg_like["token"], allow=list(SIX))
    fake = FakeLLM(lambda f, qid, m, t, tc: _tool_msg("search", "inspect"))
    out = asyncio.run(answer.answer_multi(fake, [ep], {"id": "q1", "question": "Q?"}, max_calls=3))
    assert out["failure"] == "step_limit" and len(out["calls"]) == 2  # 2 + 2 > 3: the second batch is refused


def test_answer_timeout_with_an_open_mcp_session(okg_like):
    async def slow(f, qid, m, t, tc):
        await asyncio.sleep(30)

    ep = answer.Endpoint("okg", okg_like["url"], okg_like["token"], allow=list(SIX))
    out = asyncio.run(answer.answer_multi(FakeLLM(slow), [ep], {"id": "q1", "question": "Q?"}, answer_timeout=0.5))
    assert (out["stopped"], out["failure"]) == ("failed", "answer_timeout")
    assert out["wall_ms"] < 10_000


def test_tool_timeout_is_reported_to_the_model_and_the_attempt_goes_on(okg_like, monkeypatch):
    real = answer.ClientSession.call_tool

    async def slow_search(self, name, arguments=None, *a, **k):
        if name == "search":
            await asyncio.sleep(30)
        return await real(self, name, arguments, *a, **k)

    monkeypatch.setattr(answer.ClientSession, "call_tool", slow_search)
    ep = answer.Endpoint("okg", okg_like["url"], okg_like["token"], allow=list(SIX))
    fake = FakeLLM(lambda f, qid, m, t, tc: _tool_msg("search", "inspect") if len(f.turns()) == 1
                   else {"role": "assistant", "content": "done"})
    out = asyncio.run(answer.answer_multi(fake, [ep], {"id": "q1", "question": "Q?"}, tool_timeout=0.3))
    assert (out["stopped"], out["failure"], out["answer"]) == ("answered", None, "done")
    s, i = out["calls"]
    assert (s["timed_out"], s["error"], s["result_head"]) == (True, True, "tool call timed out after 0.3 s")
    assert (i["timed_out"], i["error"]) == (False, True)  # inspect reached the server (which answers 'no case')


@pytest.mark.parametrize("exc,label", [
    (llm.APIError("http 400: This model's maximum context length is 400000 tokens"), "context_overflow"),
    (llm.APIError("gave up after retries: api error: {'message': 'context window exceeded'}"), "context_overflow"),
    (llm.APIError("gave up after retries: http 503: busy"), "api_error"),
    (llm.APIError("http 401: no auth"), "api_error"),
    (ValueError("model returned no choices"), "other"),
    (KeyError("choices"), "other"),
])
def test_failure_labels(exc, label):
    def boom(f, qid, m, t, tc):
        raise exc

    out = asyncio.run(answer.answer_multi(FakeLLM(boom), [], {"id": "q1", "question": "Q?"}))
    assert (out["stopped"], out["failure"]) == ("failed", label)
    assert answer.failure_label(answer.StepLimit("x")) == "step_limit"


@pytest.mark.parametrize("exc", [llm.BudgetExceeded("cap"), llm.SpendUnknown("no cost")])
def test_spend_problems_stop_the_run(exc):
    def boom(f, qid, m, t, tc):
        raise exc

    with pytest.raises(type(exc)):
        asyncio.run(answer.answer_multi(FakeLLM(boom), [], {"id": "q1", "question": "Q?"}))


def test_a_missing_allowed_tool_is_a_route_error_that_stops_the_run(okg_like):
    ep = answer.Endpoint("okg", okg_like["url"], okg_like["token"], allow=["search", "not_served"])
    with pytest.raises(answer.RouteError, match="not_served"):
        asyncio.run(answer.answer_multi(FakeLLM(_always_tools), [ep], {"id": "q1", "question": "Q?"}))


def test_startup_is_retried_then_the_attempt_fails_and_is_recorded():
    dead = answer.Endpoint("okg", f"http://127.0.0.1:{_free_port()}/mcp", "t", allow=["search"])
    fake = FakeLLM(_always_tools)
    out = asyncio.run(answer.answer_multi(fake, [dead], {"id": "q1", "question": "Q?"}, setup_retries=2))
    assert (out["stopped"], out["failure"], out["setup_tries"]) == ("failed", "other", 3)
    assert out["limits"]["setup_retries"] == 2 and fake.calls == []  # no model call without tools


def test_startup_retry_recovers(okg_like, monkeypatch):
    real = answer.ClientSession.initialize
    seen = {"n": 0}

    async def flaky(self, *a, **k):
        seen["n"] += 1
        if seen["n"] == 1:
            raise ConnectionError("not up yet")
        return await real(self, *a, **k)

    monkeypatch.setattr(answer.ClientSession, "initialize", flaky)
    ep = answer.Endpoint("okg", okg_like["url"], okg_like["token"], allow=list(SIX))
    out = asyncio.run(answer.answer_multi(FakeLLM(lambda f, qid, m, t, tc: {"role": "assistant", "content": "ok"}),
                                          [ep], {"id": "q1", "question": "Q?"}))
    assert (out["stopped"], out["setup_tries"], out["answer"]) == ("answered", 2, "ok")


# --- 4-6. a whole run: attempts, failures scored 0, the run goes on, the headline ------------------------------

def _cases(monkeypatch, qs):
    monkeypatch.setattr(run.cases, "load_adapter", lambda _s: types.SimpleNamespace(load=lambda _p: qs))


def _q(qid, tier="golden"):
    return {"id": qid, "question": f"question {qid}?", "reference_answer": "", "category": "cat", "tier": tier,
            "atoms": [{"id": "a", "text": "t", "required": True, "answer_source": "ticket"},
                      {"id": "b", "text": "t", "required": True, "answer_source": "live_rucio"},
                      {"id": "c", "text": "t", "required": False, "answer_source": "doc"}]}


def _patch_run(monkeypatch, tmp_path, fake, *, server=True):
    monkeypatch.setattr(run.llm, "Client", lambda *a, **k: fake)
    monkeypatch.setattr(run.llm, "key_file_from_env", lambda: "unused")
    monkeypatch.setattr(run.trace_stats, "stats", lambda dsn, session: {"session": session})
    if server:
        monkeypatch.setenv("OKG_DSN", "postgresql://unused")
        monkeypatch.setattr(run.serve, "start", lambda **kw: _start_okg_like(tmp_path, kw["port"]))
    else:
        monkeypatch.delenv("OKG_DSN", raising=False)

        def no_server(**_kw):
            raise AssertionError("the no-tools arm started a server")

        monkeypatch.setattr(run.serve, "start", no_server)


RUN_ARGS = ["--bundle", "b", "--okg-bin", "/x/bin/okg", "--port", "PORT", "--mode", "off", "--run-id", "r1",
            "--code-rev", "c", "--generation", "g", "--private-dir", "PRIV", "--out", "OUT", "--ledger", "LEDGER"]


def _run(tmp_path, *extra, base=RUN_ARGS):
    out = tmp_path / "out.json"
    argv = [x.replace("PRIV", str(tmp_path / "priv")).replace("OUT", str(out))
            .replace("LEDGER", str(tmp_path / "ledger.jsonl")).replace("PORT", str(_free_port())) for x in base]
    asyncio.run(run._main(run._args(argv + list(extra))))
    return json.loads(out.read_text())


def _scripted_answers(f, qid, messages, tools, tc):
    """q1 answers; q2 never stops calling tools (step_limit); q3's first attempt overflows the context."""
    n = sum(1 for c in f.turns(qid=qid) if c is not None)  # turns so far for this question, including this one
    if qid == "q2":
        return _tool_msg("search")
    if qid == "q3" and n == 1:
        raise llm.APIError("http 400: maximum context length exceeded")
    return {"role": "assistant", "content": f"answer {qid}"}


def _scripted_judge(qid, n, ids):
    # q1: attempt 1 all entailed; attempt 2 half (b missing, optional c contradicted); attempt 3 none
    # q3 (attempts 2, 3 are judged): a only, then all
    table = {("q1", 1): ("entailed", "entailed", "entailed"), ("q1", 2): ("entailed", "not_mentioned", "contradicted"),
             ("q1", 3): ("not_mentioned", "not_mentioned", "not_mentioned"),
             ("q3", 1): ("entailed", "not_mentioned", "not_mentioned"), ("q3", 2): ("entailed", "entailed", "entailed")}
    return dict(zip(ids, table[(qid, n)]))


def test_run_with_attempts_scores_failures_zero_and_continues(tmp_path, monkeypatch):
    _cases(monkeypatch, [_q("q1"), _q("q2", "unit_test"), _q("q3")])
    fake = FakeLLM(_scripted_answers, _scripted_judge)
    _patch_run(monkeypatch, tmp_path, fake)
    res = _run(tmp_path, "--attempts", "3", "--max-calls", "2")
    assert res["stopped_early"] is None and len(res["questions"]) == 9
    # the default allow-list reached the model; the server also serves `query`, which was not offered
    assert "query" in res["server_tools"] and res["tools_offered"] == sorted(SIX)
    assert all(c["tools"] == SIX for c in fake.turns())
    # failed attempts are labelled and never judged
    assert fake.judged == {"q1": 3, "q3": 2}
    pq = {q["qid"]: q for q in res["per_question"]}
    assert pq["q2"]["failures"] == ["step_limit"] * 3 and pq["q2"]["correctness"] == 0.0
    assert pq["q3"]["failures"] == ["context_overflow"] and pq["q3"]["recall_by_attempt"] == [0.0, 0.5, 1.0]
    assert pq["q1"]["recall_by_attempt"] == [1.0, 0.5, 0.0] and pq["q1"]["correctness"] == 0.5
    assert pq["q1"]["unstable"] and pq["q3"]["unstable"] and not pq["q2"]["unstable"]
    h = res["aggregate"]["headline"]
    # correctness: mean over questions of per-question means (0.5, 0, 0.5)
    assert h["correctness"] == round((0.5 + 0.0 + 0.5) / 3, 4)
    # excluding the overflow attempt, q3 is (0.5 + 1) / 2
    assert h["correctness_excl_overflow"] == round((0.5 + 0.0 + 0.75) / 3, 4)
    # 5 answered attempts; one contradicted an (optional) atom
    assert (h["answered_attempts"], h["hallucination_rate"]) == (5, 0.2)
    # static recall: atom a only (b is live). q1: 1,1,0; q2: 0,0,0; q3: 0,1,1
    assert h["static_recall"] == round((2 / 3 + 0 + 2 / 3) / 3, 4)
    agg = res["aggregate"]
    assert agg["failures"] == {"context_overflow": 1, "answer_timeout": 0, "step_limit": 3, "api_error": 0,
                               "output_limit": 0, "empty_answer": 0, "other": 0,
                               "shell_setup": 0}
    assert agg["all_correct"] == {"attempts": 2, "questions_every_attempt": 0, "questions_any_attempt": 2}
    assert set(agg["headline_by_tier"]) == {"golden", "unit_test"}
    assert agg["headline_by_tier"]["unit_test"]["correctness"] == 0.0
    assert agg["recall_by_answer_source"]["live_rucio"] == {"entailed": 2, "atoms": 9, "recall": round(2 / 9, 4)}
    assert "doc" not in agg["recall_by_answer_source"] and "doc" in agg["recall_by_answer_source_all_atoms"]
    assert res["features"]["attempts"] == 3 and res["features"]["limits"]["max_calls"] == 2
    assert res["server_trace"] == {"session": "r1"}


def test_run_resumes_by_question_and_attempt(tmp_path, monkeypatch):
    _cases(monkeypatch, [_q("q1")])
    fake = FakeLLM(lambda f, qid, m, t, tc: {"role": "assistant", "content": "a"})
    _patch_run(monkeypatch, tmp_path, fake)
    _run(tmp_path, "--attempts", "1")
    res = _run(tmp_path, "--attempts", "2")  # same run id: attempt 1 is kept, attempt 2 is new
    assert len(fake.turns()) == 2 and [r["attempt"] for r in res["questions"]] == [1, 2]
    recs = run.load_records(tmp_path / "priv" / "r1" / "records.jsonl")
    assert set(recs) == {("q1", 1), ("q1", 2)}


def test_a_judge_failure_leaves_the_attempt_unscored_and_the_run_goes_on(tmp_path, monkeypatch):
    _cases(monkeypatch, [_q("q1"), _q("q2")])

    def judge_fn(qid, n, ids):
        if qid == "q1":
            return {i: "bogus" for i in ids}  # never valid: the judge gives up after its retries
        return {i: "entailed" for i in ids}

    fake = FakeLLM(lambda f, qid, m, t, tc: {"role": "assistant", "content": "a"}, judge_fn)
    _patch_run(monkeypatch, tmp_path, fake)
    res = _run(tmp_path)
    assert res["stopped_early"] is None and res["aggregate"]["unjudged_attempts"] == 1
    assert res["aggregate"]["evaluation_failed"] == {"judge_error": 1, "unjudgeable": 0}
    assert fake.judged["q1"] == 3 * run.JUDGE_TRIES  # judge.judge's 3 tries, re-judged once
    assert res["aggregate"]["headline"]["questions"] == 1 and res["aggregate"]["headline"]["correctness"] == 1.0
    assert {q["qid"]: q["evaluation_failed"] for q in res["per_question"]} == {"q1": ["judge_error"], "q2": []}


def test_an_unjudgeable_atom_fails_the_evaluation_not_the_answer(tmp_path, monkeypatch):
    _cases(monkeypatch, [_q("q1"), _q("q2")])

    def judge_fn(qid, n, ids):
        return dict(zip(ids, ("entailed", "unjudgeable", "entailed"))) if qid == "q1" else {i: "entailed" for i in ids}

    fake = FakeLLM(lambda f, qid, m, t, tc: {"role": "assistant", "content": "a"}, judge_fn)
    _patch_run(monkeypatch, tmp_path, fake)
    res = _run(tmp_path)
    agg = res["aggregate"]
    # as Archi: the attempt is evaluation_failed, out of correctness (not counted as not-entailed), and reported
    assert agg["evaluation_failed"] == {"judge_error": 0, "unjudgeable": 1}
    assert (agg["headline"]["questions"], agg["headline"]["correctness"]) == (1, 1.0)
    assert fake.judged["q1"] == 1


def test_run_record_and_result_field_allow_list(tmp_path, monkeypatch):
    _cases(monkeypatch, [_q("q1")])
    (tmp_path / "export_manifest.json").write_text('{"counts": 1}')
    (tmp_path / "frozen.md").write_text("frozen prompt")
    fake = FakeLLM(lambda f, qid, m, t, tc: {"role": "assistant", "content": "a"})
    _patch_run(monkeypatch, tmp_path, fake)
    res = _run(tmp_path, "--snapshot-sha256", "ab" * 32, "--export-manifest", str(tmp_path / "export_manifest.json"),
               "--system-prompt-file", str(tmp_path / "frozen.md"), "--arm-label", "smoke")
    rr = res["run_record"]
    assert rr["snapshot_sha256"] == "ab" * 32
    assert rr["export_manifest_sha256"] == hashlib.sha256(b'{"counts": 1}').hexdigest()
    assert rr["system_prompt"] == {"frozen_file": "frozen.md", "sha256": hashlib.sha256(b"frozen prompt").hexdigest()}
    assert rr["judge"]["prompt_version"] == judge.PROMPT_VERSION
    assert rr["judge"]["prompt_source_sha256"] == judge.PROMPT_SOURCE_SHA256
    assert len(rr["harness"]["content_sha256"]) == 64 and rr["arm"]["label"] == "smoke"
    assert rr["limits"]["max_calls"] == 50 and rr["features"]["arm"] == "okg"
    # the committed result passes the field allow-list; private fields and long text do not
    assert scan_private.check_result(res) == []
    leaked = json.loads(json.dumps(res))
    leaked["questions"][0]["answer"] = "x"
    leaked["questions"][0]["note"] = "y"
    leaked["per_question"][0]["group"] = "one two three four five six seven eight words"
    problems = scan_private.check_result(leaked)
    assert any("private-data key" in p for p in problems) and any("allow-list" in p for p in problems)
    assert any("8+ words" in p for p in problems)



# --- 7. the paired bootstrap -----------------------------------------------------------------------------------

def _result(run_id, recalls, overflow=()):
    rows = []
    for qid, vals in recalls.items():
        for n, v in enumerate(vals, 1):
            failed = (qid, n) in overflow
            rows.append({"qid": qid, "attempt": n, "scored": True, "required_recall": 0.0 if failed else v,
                         "failure": "context_overflow" if failed else None})
    return {"run_id": run_id, "questions": rows}


def test_compare_constant_shift_and_pairing():
    a = _result("A", {"q1": [0.5], "q2": [0.0, 1.0], "q3": [1.0], "q9": [1.0]})
    b = _result("B", {"q1": [0.75], "q2": [0.75], "q3": [1.0, 1.0], "q8": [0.0]})
    res = compare.compare(a, b, resamples=500, seed=1)
    # paired on q1..q3; per-question means A (0.5, 0.5, 1), B (0.75, 0.75, 1)
    assert res["questions"] == 3 and res["questions_in_one_run_only"] == ["q8", "q9"]
    assert res["difference"] == round((0.25 + 0.25 + 0) / 3, 4)
    lo, hi = res["ci95"]
    assert 0.0 <= lo <= res["difference"] <= hi <= 0.25
    assert (res["resamples"], res["seed"]) == (500, 1)
    assert compare.compare(a, b, resamples=500, seed=1) == res  # the seed fixes the interval


def test_compare_interval_bounds_and_overflow_drop():
    a = _result("A", {"q1": [0.0], "q2": [0.0]})
    b = _result("B", {"q1": [0.0], "q2": [1.0]})
    res = compare.compare(a, b, resamples=2000)
    assert res["ci95"] == [0.0, 1.0] and res["difference"] == 0.5
    same = compare.compare(a, a, resamples=100)
    assert (same["difference"], same["ci95"]) == (0.0, [0.0, 0.0])
    over = _result("B", {"q1": [0.0], "q2": [1.0, 1.0]}, overflow={("q2", 2)})
    assert compare.compare(a, over)["overflow_questions_dropped"] == ["q2"]
    assert compare.compare(a, over)["questions"] == 1
    assert compare.compare(a, over, keep_overflow=True)["mean_b"] == 0.25
    # an older result (no attempt, scored or failure fields) reads as one attempt per question
    old = {"run_id": "old", "questions": [{"qid": "q1", "required_recall": 0.5}, {"qid": "q2", "required_recall": 1}]}
    assert compare.compare(a, old)["mean_b"] == 0.75


# --- 8. the no-tools arm ---------------------------------------------------------------------------------------

NO_TOOLS_ARGS = ["--bundle", "b", "--run-id", "d1", "--code-rev", "c", "--private-dir", "PRIV", "--out", "OUT",
                 "--ledger", "LEDGER", "--arm", "no-tools"]


def test_no_tools_arm(tmp_path, monkeypatch):
    q = dict(_q("q1"), forbidden=["https://forum.example.org/t/x/1"])  # no graph is read: no guard is needed
    _cases(monkeypatch, [q])
    fake = FakeLLM(lambda f, qid, m, t, tc: {"role": "assistant", "content": "from memory"})
    _patch_run(monkeypatch, tmp_path, fake, server=False)
    res = _run(tmp_path, base=NO_TOOLS_ARGS)
    turn = fake.turns()[0]
    assert turn["tools_none"] and turn["tool_choice"] is None and turn["system"] == answer.BASE_PROMPT
    assert res["features"]["arm"] == "none" and res["features"]["mcp_sessions_per_question"] == 0
    assert res["arm"] == {"name": "none", "label": None, "toolset": {"none": True}, "corpus": None}
    assert (res["server_trace"], res["generation"], res["tools_offered"]) == (None, None, [])
    assert res["aggregate"]["headline"]["correctness"] == 1.0


@pytest.mark.parametrize("extra", [["--okg-tools", "search"], ["--fixture-tools", "t.json", "--fixture-port", "9"],
                                   ["--leakage-guard"]])
def test_no_tools_arm_refuses_tool_flags(tmp_path, extra):
    with pytest.raises(SystemExit):
        _args(tmp_path, *extra, base=[x for x in NO_TOOLS_ARGS])


def test_a_tools_arm_needs_its_server_args(tmp_path):
    with pytest.raises(SystemExit):
        _args(tmp_path, base=[x for x in NO_TOOLS_ARGS if x != "no-tools" and x != "--arm"])


# --- 9. rejudge -------------------------------------------------------------------------------------------------

def test_rejudge_keys_by_attempt_and_skips_failed_attempts(tmp_path, monkeypatch):
    priv = tmp_path / "priv" / "r1"
    priv.mkdir(parents=True)
    ans = {"answer": "x", "stopped": "answered", "wall_ms": 1, "calls": [], "llm_turns": []}
    old = {"qid": "q1", "answer": dict(ans, stopped="call_limit"), "score": None}  # an older record: no attempt
    a2 = {"qid": "q1", "attempt": 2, "answer": dict(ans, failure=None), "score": None}
    failed = {"qid": "q2", "attempt": 1, "answer": dict(ans, answer="", stopped="failed", failure="answer_timeout"),
              "score": judge.failed_score(_q("q2"))}
    (priv / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (old, a2, failed)))
    (tmp_path / "orig.json").write_text(json.dumps({"run_id": "r1", "server_trace": {"kept": True}}))
    monkeypatch.setattr(rejudge.cases, "load_adapter",
                        lambda _s: types.SimpleNamespace(load=lambda _p: [_q("q1"), _q("q2")]))
    fake = FakeLLM(None, lambda qid, n, ids: dict(zip(ids, ("entailed", "not_mentioned", "not_mentioned"))))
    monkeypatch.setattr(rejudge.llm, "Client", lambda *a, **k: fake)
    monkeypatch.setattr(rejudge.llm, "key_file_from_env", lambda: "unused")
    asyncio.run(rejudge.main(["--bundle", "b", "--loader", "x.json", "--private-dir", str(tmp_path / "priv"),
                              "--run-id", "r1", "--orig", str(tmp_path / "orig.json"), "--out",
                              str(tmp_path / "out.json"), "--ledger", str(tmp_path / "l.jsonl")]))
    assert fake.judged == {"q1": 2}  # the failed q2 attempt is not judged
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["server_trace"] == {"kept": True} and out["rejudged_from"] == "r1"
    assert [(r["qid"], r["attempt"], r["failure"]) for r in out["questions"]] == [
        ("q1", 1, None), ("q1", 2, None), ("q2", 1, "answer_timeout")]
    assert out["aggregate"]["headline"]["correctness"] == round((0.5 + 0.0) / 2, 4)
    # every rewritten record names the judge that rejudged it, not the source run's (run-judge-per-record)
    written = [json.loads(x) for f in priv.glob("records-*.jsonl") for x in f.read_text().splitlines()]
    judged = [r for r in written if r["qid"] == "q1"]
    assert judged and all(r["judge"] == run.judge_identity(types.SimpleNamespace(model=rejudge.llm.MODEL,
                                                                                  effort="medium"))
                          for r in judged)


def _rejudge_world(tmp_path, monkeypatch):
    """A source run (one answered, one failed attempt) whose result names its own judge; returns rejudge argv."""
    priv = tmp_path / "priv" / "r1"
    priv.mkdir(parents=True)
    ans = {"answer": "x", "stopped": "answered", "wall_ms": 1, "calls": [], "llm_turns": [], "failure": None}
    src_judge = {"model": "source/model", "reasoning_effort": "low", "prompt_version": judge.PROMPT_VERSION,
                 "prompt_source_sha256": judge.PROMPT_SOURCE_SHA256, "tries": run.JUDGE_TRIES}
    recs = [{"qid": "q1", "attempt": 1, "answer": ans, "score": None, "judge": run.judge_identity(
                types.SimpleNamespace(model="source/model", effort="low"))},
            {"qid": "q2", "attempt": 1, "answer": dict(ans, answer="", stopped="failed", failure="answer_timeout"),
             "score": judge.failed_score(_q("q2")), "judge": None}]
    (priv / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (tmp_path / "orig.json").write_text(json.dumps({"run_id": "r1", "run_record": {
        "run_id": "r1", "answerer": {"model": "source/model", "reasoning_effort": "low"}, "judge": src_judge}}))
    monkeypatch.setattr(rejudge.cases, "load_adapter",
                        lambda _s: types.SimpleNamespace(load=lambda _p: [_q("q1"), _q("q2")]))
    monkeypatch.setattr(rejudge.llm, "key_file_from_env", lambda: "unused")
    return priv, ["--bundle", "b", "--loader", "x.json", "--private-dir", str(tmp_path / "priv"), "--run-id", "r1",
                  "--orig", str(tmp_path / "orig.json"), "--out", str(tmp_path / "out.json"),
                  "--ledger", str(tmp_path / "l.jsonl"), "--tag", "t2"]


def _refuse_client(*_a, **_k):
    raise AssertionError("reached a model client")


def test_rejudge_result_names_the_judge_it_used(tmp_path, monkeypatch):
    _priv, argv = _rejudge_world(tmp_path, monkeypatch)
    fake = FakeLLM(None, lambda qid, n, ids: dict.fromkeys(ids, "entailed"))
    monkeypatch.setattr(rejudge.llm, "Client", lambda *a, **k: fake)
    asyncio.run(rejudge.main(argv + ["--model", "rejudge/model"]))
    rr = json.loads((tmp_path / "out.json").read_text())["run_record"]
    assert rr["judge"] == {"model": "rejudge/model", "reasoning_effort": "medium",
                           "prompt_source_sha256": judge.PROMPT_SOURCE_SHA256,
                           "prompt_version": judge.PROMPT_VERSION, "tries": run.JUDGE_TRIES}
    # the answers are the source run's, so its answerer stays
    assert rr["answerer"] == {"model": "source/model", "reasoning_effort": "low"}


@pytest.mark.parametrize("extra", [["--model", "other/model"], ["--effort", "high"]])
def test_rejudge_resume_with_another_judge_is_refused_before_any_call(tmp_path, monkeypatch, extra):
    priv, argv = _rejudge_world(tmp_path, monkeypatch)
    fake = FakeLLM(None, lambda qid, n, ids: dict.fromkeys(ids, "entailed"))
    monkeypatch.setattr(rejudge.llm, "Client", lambda *a, **k: fake)
    asyncio.run(rejudge.main(argv))
    stored = (priv / "records-t2.jsonl").read_bytes()
    # drop the last record so the rerun has work left; the refusal must come before any of it
    (priv / "records-t2.jsonl").write_bytes(stored.splitlines(keepends=True)[0])
    monkeypatch.setattr(rejudge.llm, "Client", _refuse_client)
    with pytest.raises(SystemExit, match=r"rejudge resume refused: q1#1 was judged with another judge .*another --tag"):
        asyncio.run(rejudge.main(argv + extra))
    # the same judge continues: only the dropped (failed, never judged) attempt is rewritten, with no judge call
    monkeypatch.setattr(rejudge.llm, "Client", lambda *a, **k: fake)
    calls = len(fake.calls)
    asyncio.run(rejudge.main(argv))
    assert [json.loads(x)["qid"] for x in (priv / "records-t2.jsonl").read_text().splitlines()] == ["q1", "q2"]
    assert len(fake.calls) == calls


def test_rejudge_resume_into_records_without_a_judge_is_refused(tmp_path, monkeypatch):
    priv, argv = _rejudge_world(tmp_path, monkeypatch)
    (priv / "records-t2.jsonl").write_text(json.dumps({"qid": "q1", "attempt": 1, "score": None}) + "\n")
    monkeypatch.setattr(rejudge.llm, "Client", _refuse_client)
    with pytest.raises(SystemExit, match=r"1 records in records-t2.jsonl name no judge"):
        asyncio.run(rejudge.main(argv))


# --- 11. scan_private's built-in negative control ------------------------------------------------------------

def _fake_private(monkeypatch):
    adapter = types.SimpleNamespace(
        load=lambda _p: [{"question": "alpha beta gamma delta epsilon zeta eta theta iota", "reference_answer": "",
                          "atoms": [{"text": "the private atom text is long enough"}]}])
    monkeypatch.setattr(scan_private.cases, "load_adapter", lambda _spec: adapter)


def test_scan_private_results_flag(tmp_path, monkeypatch):
    _fake_private(monkeypatch)
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"run_id": "r", "questions": [{"qid": "c1", "required_recall": 0.5}]}))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"run_id": "r", "questions": [{"qid": "c1", "judgments": []}]}))
    with pytest.raises(SystemExit) as e:
        scan_private.main(["--bundle", "unused", "--results", str(good)])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:
        scan_private.main(["--bundle", "unused", "--results", str(good), str(bad)])
    assert e.value.code == 1


def test_scan_private_self_test_passes_and_catches_a_broken_scan(monkeypatch, capsys):
    _fake_private(monkeypatch)
    scan_private.main(["--bundle", "unused", "--self-test"])
    out = capsys.readouterr().out
    assert "self-test passed" in out and "alpha" not in out  # the planted text is never printed
    private, whole = scan_private.private_sets("unused")
    monkeypatch.setattr(scan_private, "_shingles", lambda text: set())  # a scan that sees nothing
    with pytest.raises(SystemExit, match="self-test FAILED"):
        scan_private.self_test(private, whole)
    with pytest.raises(SystemExit) as e:
        scan_private.main(["--bundle", "unused", "--self-test"])
    assert e.value.code == 2


# --- the arm registry ------------------------------------------------------------------------------------------

def test_arm_registry_builtins_and_unknown_names(tmp_path):
    assert arms.resolve("no-tools") is arms.resolve("none") and arms.resolve("okg").starts_okg_server
    with pytest.raises(SystemExit):
        _args(tmp_path, "--arm", "okg-dataset-tools")  # a free-form name goes in --arm-label
    a = _args(tmp_path, "--arm", "okg", "--arm-label", "okg-dataset-tools")
    rec = arms.resolve("okg").record(a, arms.Toolset(record={"okg_tools": SIX}), a.arm_label)
    assert rec == {"name": "okg", "label": "okg-dataset-tools", "toolset": {"okg_tools": SIX},
                   "corpus": {"kind": "okg-generation", "deployment": "cms", "generation": "g", "code_rev": "c"}}
    with pytest.raises(ValueError, match="twice"):
        arms.register(arms.Arm("okg", lambda ctx: arms.Toolset()))


def test_a_registered_local_tool_arm_runs_without_editing_run_or_answer(tmp_path, monkeypatch):
    corpus = tmp_path / "snapshot"
    corpus.mkdir()
    (corpus / "a.txt").write_text("hello")
    built = {}

    def build(ctx):
        built["corpus"] = ctx.corpus
        root = Path(ctx.corpus)
        tools = [answer.LocalTool("list_dir", "list files", {"type": "object", "properties": {}},
                                  lambda args: "\n".join(sorted(p.name for p in root.iterdir()))),
                 answer.LocalTool("boom", "fails", {"type": "object", "properties": {}},
                                  lambda args: 1 / 0)]
        return arms.Toolset(local_tools=tools, record={"tools": ["list_dir", "boom"]},
                            close=lambda: built.setdefault("closed", True))

    monkeypatch.setitem(arms.REGISTRY, "dir-test", arms.Arm("dir-test", build, corpus_kind="directory"))
    _cases(monkeypatch, [_q("q1")])
    fake = FakeLLM(lambda f, qid, m, t, tc: _tool_msg("list_dir", "boom") if len(f.turns()) == 1
                   else {"role": "assistant", "content": "done"})
    _patch_run(monkeypatch, tmp_path, fake, server=False)
    base = [x for x in NO_TOOLS_ARGS if x != "no-tools"]
    base[base.index("--arm") + 1:base.index("--arm") + 1] = ["dir-test"]
    res = _run(tmp_path, "--corpus", str(corpus), base=base)
    assert built == {"corpus": str(corpus), "closed": True}
    assert fake.turns()[0]["tools"] == ["list_dir", "boom"]
    assert res["arm"] == {"name": "dir-test", "label": None, "toolset": {"tools": ["list_dir", "boom"]},
                          "corpus": {"kind": "directory", "path_name": "snapshot"}}
    assert res["questions"][0]["calls_by_endpoint"] == {"local": 2} and res["questions"][0]["tool_errors"] == 1
    with pytest.raises(SystemExit):  # a directory arm needs its corpus
        _args(tmp_path, base=base)


def test_local_tool_timeout_and_error():
    async def slow(args):
        await asyncio.sleep(30)

    out = asyncio.run(answer._call_local(answer.LocalTool("s", "", {}, slow), {}, 0.2))
    assert out == ("tool call timed out after 0.2 s", True, True)
    out = asyncio.run(answer._call_local(answer.LocalTool("e", "", {}, lambda a: {}["x"]), {}, 5))
    assert out[1:] == (True, False) and out[0].startswith("tool call failed: KeyError")


def test_judge_model_judges_with_its_own_client(tmp_path, monkeypatch):
    """--judge-model/--judge-effort (eval.toml's facts judge): answers from the answerer, verdicts from the judge."""
    _cases(monkeypatch, [_q("q1")])
    answerer = FakeLLM(lambda f, qid, m, t, tc: {"role": "assistant", "content": "from memory"})
    judge = FakeLLM(lambda *a: AssertionError("the judge client answered"))
    made = []

    def client(key, ledger, *, model, reasoning_effort, prompt_cache):
        made.append((model, reasoning_effort, prompt_cache))
        return judge if model == "openai/gpt-6-astra" else answerer
    _patch_run(monkeypatch, tmp_path, answerer, server=False)
    monkeypatch.setattr(run.llm, "Client", client)
    res = _run(tmp_path, "--judge-model", "openai/gpt-6-astra", "--judge-effort", "none", base=NO_TOOLS_ARGS)
    # the answerer's client may send a cache marker (anthropic/ models only); the judge's never does
    assert made == [(llm.MODEL, "medium", "auto-anthropic"), ("openai/gpt-6-astra", None, "off")]
    assert answerer.turns() and not answerer.turns("judge") and judge.judged == {"q1": 1}
    assert res["run_record"]["judge"]["model"] == "openai/gpt-6-astra"
    assert res["run_record"]["judge"]["reasoning_effort"] is None
    rec = json.loads((tmp_path / "priv" / "d1" / "records.jsonl").read_text().splitlines()[0])
    assert rec["judge"]["model"] == "openai/gpt-6-astra" and rec["answerer"]["model"] == llm.MODEL


def test_run_stores_each_distinct_system_text_and_tool_list_once(tmp_path, monkeypatch):
    _cases(monkeypatch, [_q("q1"), _q("q3")])
    fake = FakeLLM(lambda f, qid, m, t, tc: {"role": "assistant", "content": "done"})
    _patch_run(monkeypatch, tmp_path, fake)
    _run(tmp_path, "--attempts", "2")
    priv = tmp_path / "priv" / "r1"
    recs = [json.loads(x) for x in (priv / "records.jsonl").read_text().split("\n") if x.strip()]
    shas = {(r["answer"]["model_input"]["system_sha256"], r["answer"]["model_input"]["tools_sha256"]) for r in recs}
    assert len(recs) == 4 and len(shas) == 1  # one system text and one tool list for the whole run
    (sys_sha, tools_sha), = shas
    files = sorted(p.name for p in (priv / "prompts").iterdir())
    assert files == [f"system-{sys_sha}.txt", f"tools-{tools_sha}.json"]
    text = (priv / "prompts" / f"system-{sys_sha}.txt").read_text(encoding="utf-8")
    assert text == fake.calls[0]["system"]  # exactly what the model got
    tools = json.loads((priv / "prompts" / f"tools-{tools_sha}.json").read_text(encoding="utf-8"))
    assert [t["function"]["name"] for t in tools] == fake.calls[0]["tools"]
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == sys_sha
    assert oct((priv / "prompts" / f"system-{sys_sha}.txt").stat().st_mode & 0o777) == "0o600"
    assert all(r["answer"]["instructions_by_endpoint"]["okg"]["appended"] is True for r in recs)


def test_no_tools_arm_stores_the_system_text_and_no_tool_list(tmp_path, monkeypatch):
    _cases(monkeypatch, [_q("q1")])
    fake = FakeLLM(lambda f, qid, m, t, tc: {"role": "assistant", "content": "from memory"})
    _patch_run(monkeypatch, tmp_path, fake, server=False)
    _run(tmp_path, base=NO_TOOLS_ARGS)
    priv = tmp_path / "priv" / "d1"
    rec = json.loads((priv / "records.jsonl").read_text().split("\n")[0])
    assert rec["answer"]["model_input"]["tools_sha256"] is None
    assert [p.name.split("-")[0] for p in (priv / "prompts").iterdir()] == ["system"]
