"""Routing, scoring, aggregation, the leakage guard and the private-text scanner (no network, no dataset)."""
from __future__ import annotations

import json
import types

import pytest

import answer
import judge
import leakage
import run
import scan_private


def _tool(name):
    return types.SimpleNamespace(name=name, description="", inputSchema={"type": "object"})


def test_build_routes_maps_catalog_names_to_server_names():
    eps = [answer.Endpoint("okg", "u", "t", catalog=[{"name": "gw_search", "target": "search", "inputSchema": {}}]),
           answer.Endpoint("fixtures", "u", "t")]
    specs, routes = answer.build_routes(eps, {"okg": [_tool("search"), _tool("query")], "fixtures": [_tool("x_a")]})
    assert routes == {"gw_search": ("okg", "search"), "x_a": ("fixtures", "x_a")}
    # a server tool missing from the catalog (query) is not offered
    assert [s["function"]["name"] for s in specs] == ["gw_search", "x_a"]


def test_build_routes_refuses_missing_target_and_collision():
    ep = answer.Endpoint("okg", "u", "t", catalog=[{"name": "gw_map", "target": "map"}])
    with pytest.raises(RuntimeError, match="does not offer"):
        answer.build_routes([ep], {"okg": [_tool("search")]})
    a, b = answer.Endpoint("a", "u", "t"), answer.Endpoint("b", "u", "t")
    with pytest.raises(RuntimeError, match="two endpoints"):
        answer.build_routes([a, b], {"a": [_tool("same")], "b": [_tool("same")]})


Q = {"id": "c1", "category": "cat", "group": "g1", "time_sensitive": False,
     "atoms": [{"id": "a", "text": "t", "required": True, "answer_source": "unknown"},
               {"id": "b", "text": "t", "required": True, "answer_source": "unknown"},
               {"id": "c", "text": "t", "required": True, "answer_source": "unknown"}]}


def _js(*outcomes):
    return [{"atom_id": i, "outcome": o, "rationale": "r"} for i, o in zip("abc", outcomes)]


def test_score_correct_only_when_all_required_atoms_entailed():
    s = judge.score(Q, _js("entailed", "entailed", "entailed"))
    assert s["correct"] and s["required_recall"] == 1.0
    s = judge.score(Q, _js("entailed", "not_mentioned", "entailed"))
    assert not s["correct"] and s["required_recall"] == pytest.approx(2 / 3)
    s = judge.score(Q, _js("entailed", "contradicted", "unjudgeable"))
    assert (s["contradicted"], s["unjudgeable"], s["correct"]) == (1, 1, False)
    # atoms without a source label land in `unlabelled`, not a reach class
    assert set(s["by_reach"]) == {"unlabelled"}


def test_required_outcomes_and_group_aggregate():
    recs = []
    for qid, group, outs in (("c1", "g1", ("entailed",) * 3), ("c2", "g1", ("entailed", "not_mentioned", "contradicted")),
                             ("c3", "g2", ("unjudgeable", "not_mentioned", "not_mentioned"))):
        q = dict(Q, id=qid, group=group)
        js = _js(*outs)
        rec = {"answer": {"stopped": "answered", "wall_ms": 1, "llm_turns": [{"prompt_tokens": 1, "completion_tokens": 1,
                                                                            "cost": 0.01}],
                          "calls": [{"tool": "x", "endpoint": "fixtures", "ms": 1, "bytes": 1, "error": True,
                                     "result_head": "no recorded response for this call"},
                                    {"tool": "y", "endpoint": "okg", "ms": 1, "bytes": 1, "error": False}]},
               "score": judge.score(q, js), "required_outcomes": run.required_outcomes(q, js), "judge_cost": 0.001}
        recs.append(run._summarize_question(q, rec, "group"))
    agg = run._aggregate(recs)
    assert agg["required_outcomes"] == {"entailed": 4, "not_mentioned": 3, "contradicted": 1, "unjudgeable": 1}
    assert agg["correct"] == 1 and agg["required_atoms"] == 9
    assert agg["required_recall_pooled"] == round(4 / 9, 4)
    assert agg["tool_calls_by_endpoint"] == {"fixtures": 3, "okg": 3}
    assert agg["fixture_misses"] == 3 and agg["fixture_other_errors"] == 0
    by = run.aggregate_by(recs, "group")
    assert by["g1"]["questions"] == 2 and by["g2"]["required_outcomes"]["not_mentioned"] == 2


def test_leakage_literal_and_id_hits():
    cases = [{"id": "c1", "forbidden": ["https://forum.example.org/t/some-thread/123"], "forbidden_ids": ["123"]},
             {"id": "c2", "forbidden_ids": ["456"]}]
    n = leakage.build(cases, r"forum\.example\.org/t/(?:[^/\s]*[^/\s0-9][^/\s]*/)?(?P<id>[0-9]+)")
    rows = [("n1", "doc", "see HTTP://Forum.Example.org/t/some-thread/123 for details"),
            ("n2", "doc", "forum.example.org/t/456/7"),
            ("n3", "doc", "forum.example.org/t/other/4567 and 123 alone"),
            ("n4", "doc", "nothing here")]
    res = leakage.scan_rows(rows, n)
    assert res["cases_leaked"] == ["c1", "c2"]
    assert {(h["case"], h["node_id"], h["kind"]) for h in res["hits"]} == {
        ("c1", "n1", "literal"), ("c1", "n1", "id"), ("c2", "n2", "id")}
    assert res["rows_scanned"] == 4 and res["pattern_urls_seen"] == 3


def test_leakage_clean_and_refusals():
    n = leakage.build([{"id": "c1", "forbidden": ["https://forum.example.org/t/x/1"]}])
    assert leakage.scan_rows([("n", "s", "forum.example.org/t/x/2")], n)["hits"] == []
    with pytest.raises(ValueError, match="too short"):
        leakage.build([{"id": "c1", "forbidden": ["abc"]}])
    with pytest.raises(ValueError, match="id_pattern"):
        leakage.build([{"id": "c1", "forbidden_ids": ["1"]}])


def test_leakage_prefilter_must_be_implied_by_the_id_pattern():
    n = leakage.build([{"id": "c1", "forbidden_ids": ["1"]}], r"other\.example\.org/t/(?P<id>[0-9]+)")
    with pytest.raises(SystemExit, match="not implied by the id pattern"):
        leakage.check_prefilter(n, ["forum.example.org"])
    leakage.check_prefilter(leakage.build([{"id": "c1", "forbidden_ids": ["1"]}],
                                          r"forum\.example\.org/t/(?P<id>[0-9]+)"), ["forum.example.org"])


def test_leakage_prefilter_must_cover_every_literal():
    n = leakage.build([{"id": "c1", "forbidden": ["https://other.example.org/t/x/1"]}])
    with pytest.raises(SystemExit, match="would skip"):
        leakage.scan_generation("unused-dsn", "gen", n, ["forum.example.org"])


def test_scan_private_negative_control(tmp_path, monkeypatch):
    """A planted 8-word run and a planted whole atom are caught; clean text passes."""
    adapter = types.SimpleNamespace(
        load=lambda _p: [{"question": "alpha beta gamma delta epsilon zeta eta theta iota", "reference_answer": "",
                          "atoms": [{"text": "the private atom text is long enough"}]}],
        private_texts=lambda _p: ["raw thread words one two three four five six seven eight"])
    monkeypatch.setattr(scan_private.cases, "load_adapter", lambda _spec: adapter)
    private, whole = scan_private.private_sets("unused", "x.py")
    clean = tmp_path / "clean.json"
    clean.write_text(json.dumps({"qid": "c1", "recall": 0.5, "note": "alpha beta gamma delta"}))
    planted_q = tmp_path / "q.md"
    planted_q.write_text("x Alpha, beta; gamma delta epsilon zeta eta theta y")
    planted_atom = tmp_path / "a.md"
    planted_atom.write_text("prefix The private atom text is long enough suffix")
    planted_raw = tmp_path / "r.md"
    planted_raw.write_text("one two three four five six seven eight")
    assert scan_private.scan([clean], private, whole) == 0
    assert scan_private.scan([planted_q], private, whole) == 1
    assert scan_private.scan([planted_atom], private, whole) == 1
    assert scan_private.scan([planted_raw], private, whole) == 1
