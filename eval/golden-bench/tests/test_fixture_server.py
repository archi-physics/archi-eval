"""Fixture MCP server: matching, the miss error, case scoping, auth, the call log, and routing."""
from __future__ import annotations

import asyncio
import json
import socket

import httpx
import pytest

import answer
import fixtures
import serve

TOOLS = [
    {"name": "svc-a_task_status", "description": "status of a task",
     "inputSchema": {"type": "object", "properties": {"workflow": {"type": "string"}}, "required": ["workflow"]},
     "outputSchema": {"type": "object", "properties": {"status": {"type": "integer"}}, "required": ["status"]}},
    {"name": "svc-a_get_job_out", "description": "job log",
     "inputSchema": {"type": "object", "properties": {"workflow": {"type": "string"}, "job_id": {"type": "string"},
                                                      "retry": {"type": "integer"}}, "required": ["workflow"]}},
    {"name": "svc-b_site", "description": "site availability",
     "inputSchema": {"type": "object", "properties": {"site": {"type": "string"}, "window_hours": {"type": "integer"}}}},
]
FIXTURES = {
    "case-1": [
        {"tool": "svc-a_task_status", "match": {"workflow": "wf-1"}, "returns": {"status": "FAILED", "note": "x"}},
        {"tool": "svc-a_get_job_out", "match": {"workflow": "wf-1", "job_id": "2", "retry": 0},
         "returns": {"log_content": "line"}},
    ],
    "case-2": [],
}


def test_match_is_an_argument_subset():
    fx = FIXTURES["case-1"]
    assert fixtures.match(fx, "svc-a_task_status", {"workflow": "wf-1"}) == (0, {"status": "FAILED", "note": "x"})
    # extra arguments are allowed
    assert fixtures.match(fx, "svc-a_task_status", {"workflow": "wf-1", "verbose": True})[0] == 0
    hit = fixtures.match(fx, "svc-a_get_job_out", {"workflow": "wf-1", "job_id": "2", "retry": 0})
    assert hit is not None and hit[0] == 1


@pytest.mark.parametrize("tool,args", [
    ("svc-a_task_status", {"workflow": "wf-2"}),          # other value
    ("svc-a_task_status", {}),                             # matched key missing
    ("svc-a_get_job_out", {"workflow": "wf-1", "job_id": "2"}),  # retry missing
    ("svc-a_get_job_out", {"workflow": "wf-1", "job_id": 2, "retry": 0}),  # "2" is not 2
    ("svc-a_get_job_out", {"workflow": "wf-1", "job_id": "2", "retry": False}),  # 0 is not False
    ("svc-b_site", {"site": "T2_X"}),                      # no fixture for the tool
])
def test_match_misses(tool, args):
    assert fixtures.match(FIXTURES["case-1"], tool, args) is None


def test_load_fixtures_refuses_unknown_tool(tmp_path):
    p = tmp_path / "fx.json"
    p.write_text(json.dumps({"c": [{"tool": "crab_mcp.task_status", "match": {}, "returns": {}}]}))
    with pytest.raises(SystemExit, match="not in the tool list"):
        fixtures.load_fixtures(p, {t["name"] for t in TOOLS})


def test_load_tools_refuses_duplicates(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps([TOOLS[0], TOOLS[0]]))
    with pytest.raises(SystemExit, match="duplicate"):
        fixtures.load_tools(p)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def server(tmp_path):
    tools_p = tmp_path / "tools.json"
    tools_p.write_text(json.dumps(TOOLS))
    fx_p = tmp_path / "fixtures.json"
    fx_p.write_text(json.dumps(FIXTURES))
    port = _free_port()
    proc, token = fixtures.start(tools=tools_p, fixtures=fx_p, port=port, log=tmp_path / "serve.log",
                                 call_log=tmp_path / "calls.jsonl")
    try:
        yield {"url": f"http://127.0.0.1:{port}/mcp", "token": token, "calls": tmp_path / "calls.jsonl"}
    finally:
        serve.stop(proc)


async def _call(url, token, case, tool, args):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    headers = {"Authorization": f"Bearer {token}"}
    if case is not None:
        headers[fixtures.CASE_HEADER] = case
    async with httpx.AsyncClient(headers=headers) as http, \
            streamable_http_client(url, http_client=http) as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = (await s.list_tools()).tools
            res = await s.call_tool(tool, args)
    return tools, res


def test_server_hit_miss_scope_and_log(server):
    tools, res = asyncio.run(_call(server["url"], server["token"], "case-1", "svc-a_task_status", {"workflow": "wf-1"}))
    assert [t.name for t in tools] == [t["name"] for t in TOOLS]
    assert all(t.outputSchema is None for t in tools)  # recorded responses are free-form
    assert not res.isError and json.loads(res.content[0].text) == {"status": "FAILED", "note": "x"}

    _, miss = asyncio.run(_call(server["url"], server["token"], "case-1", "svc-a_task_status", {"workflow": "wf-9"}))
    assert miss.isError and miss.content[0].text == fixtures.NO_RECORD

    # case-2 has no fixtures: the same call that hit for case-1 misses
    _, other = asyncio.run(_call(server["url"], server["token"], "case-2", "svc-a_task_status", {"workflow": "wf-1"}))
    assert other.isError and other.content[0].text == fixtures.NO_RECORD

    _, nocase = asyncio.run(_call(server["url"], server["token"], None, "svc-a_task_status", {"workflow": "wf-1"}))
    assert nocase.isError and nocase.content[0].text == fixtures.NO_CASE

    _, unknown = asyncio.run(_call(server["url"], server["token"], "case-9", "svc-a_task_status", {"workflow": "wf-1"}))
    assert unknown.isError and unknown.content[0].text == fixtures.NO_CASE

    # input is validated against the tool's schema
    _, bad = asyncio.run(_call(server["url"], server["token"], "case-1", "svc-a_task_status", {}))
    assert bad.isError and "validation" in bad.content[0].text.lower()

    rows = [json.loads(x) for x in server["calls"].read_text().splitlines()]
    assert [r["outcome"] for r in rows] == ["hit", "miss", "miss", "no_case", "no_case"]
    assert rows[0]["fixture"] == 0 and rows[0]["case"] == "case-1" and rows[0]["args"] == {"workflow": "wf-1"}


def test_server_refuses_a_wrong_token(server):
    r = httpx.post(server["url"], json={}, headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401
    r = httpx.post(server["url"], json={})
    assert r.status_code == 401


class _FakeLLM:
    """Calls a fixture tool, then an okg-side tool, then answers."""

    def __init__(self, script):
        self.script = list(script)
        self.seen_tools = None

    async def chat(self, messages, *, purpose, qid, tools=None, tool_choice=None, **_):
        self.seen_tools = [t["function"]["name"] for t in tools or []]
        step = self.script.pop(0)
        if step is None:
            return {"role": "assistant", "content": "final"}, {"cost": 0.0, "prompt_tokens": 1, "completion_tokens": 1}
        calls = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                 for i, (n, a) in enumerate(step)]
        return {"role": "assistant", "content": None, "tool_calls": calls}, {"cost": 0.0, "prompt_tokens": 1,
                                                                            "completion_tokens": 1}


def test_answer_multi_routes_catalog_and_fixture_calls(server):
    # Two endpoints on the same test server: one shown through a prefixed catalog
    # (like the okg tools), one as-is (like the fixture tools).
    catalog = [{"name": "gw_" + TOOLS[2]["name"], "description": "d", "inputSchema": TOOLS[2]["inputSchema"],
                "target": TOOLS[2]["name"]}]
    eps = [answer.Endpoint(name="okg", url=server["url"], token=server["token"], catalog=catalog,
                           headers={fixtures.CASE_HEADER: "case-1"}),
           answer.Endpoint(name="fixtures", url=server["url"], token=server["token"], instructions=False,
                           headers={fixtures.CASE_HEADER: "case-1"})]
    # the second endpoint would also offer svc-b_site under its own name: no collision with gw_svc-b_site
    llm = _FakeLLM([[("svc-a_task_status", {"workflow": "wf-1"}), ("gw_svc-b_site", {"site": "T2_X"}),
                     ("not_a_tool", {})], None])
    out = asyncio.run(answer.answer_multi(llm, eps, {"id": "case-1", "question": "q"}, max_calls=5,
                                          base_prompt="p"))
    assert out["answer"] == "final"
    assert "gw_svc-b_site" in llm.seen_tools and "svc-b_site" in llm.seen_tools
    c = out["calls"]
    assert (c[0]["endpoint"], c[0]["target"], c[0]["error"]) == ("fixtures", "svc-a_task_status", False)
    assert (c[1]["endpoint"], c[1]["target"], c[1]["error"]) == ("okg", "svc-b_site", True)
    assert c[1]["result_head"] == fixtures.NO_RECORD
    assert (c[2]["endpoint"], c[2]["error"]) == (None, True)
    assert set(out["instructions_by_endpoint"]) == {"okg", "fixtures"}


def test_answer_multi_returns_the_exact_system_text_and_tool_list(server):
    eps = [answer.Endpoint(name="okg", url=server["url"], token=server["token"], allow=[TOOLS[2]["name"]],
                           expose_prefix="gw_", headers={fixtures.CASE_HEADER: "case-1"}),
           answer.Endpoint(name="fixtures", url=server["url"], token=server["token"], instructions=False,
                           headers={fixtures.CASE_HEADER: "case-1"})]
    llm = _FakeLLM([None])
    out = asyncio.run(answer.answer_multi(llm, eps, {"id": "case-1", "question": "q"}, max_calls=5,
                                          base_prompt="the base"))
    mi = out[answer.PROMPT_KEY]
    assert mi["system"].startswith("the base")
    assert [t["function"]["name"] for t in mi["tools"]] == llm.seen_tools
    by = out["instructions_by_endpoint"]
    # the fixture endpoint's instructions are never appended, whatever the server serves
    assert by["fixtures"]["appended"] is False
    assert by["okg"]["appended"] is (by["okg"]["bytes"] > 0)
    shas = answer.prompt_sha256(mi["system"], mi["tools"])
    assert len(shas["system_sha256"]) == len(shas["tools_sha256"]) == 64
