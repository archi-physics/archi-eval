"""corpus_index.py and build_index.py on a tiny synthetic corpus, with a fake embeddings provider (httpx mock
transport): documents and chunks per source, the corpus digest, charging and the cap, resume without paying twice,
the finished index and the `search` tool. No network, no spend."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import httpx
import pytest

import build_index
import corpus_index as ci
import llm

DIMS = 8


def _corpus(root: Path) -> Path:
    c = root / "corpus"
    (c / "jira" / "PRJ").mkdir(parents=True)
    (c / "jira" / "PRJ" / "PRJ-1.json").write_text(json.dumps({
        "key": "PRJ-1", "summary": "Transfers stuck at SITE_A", "status": "Closed", "labels": ["dm"],
        "description": "The synthetic transfer queue is stuck. " * 40,
        "recent_comments": [{"author": "ann", "created": "2026-01-01", "body": "Restarted the synthetic agent."}]}))
    (c / "jira" / "meta.json").write_text('{"projects": ["PRJ"]}')
    (c / "git-log").mkdir()
    (c / "git-log" / "repo.txt").write_text(
        "commit " + "a" * 40 + "\nAuthor: x\n\n    fix synthetic bug\n\nM\tsrc/a.py\n\n"
        "commit " + "b" * 40 + "\nAuthor: y\n\n    add synthetic feature\n\nA\tsrc/b.py\n")
    (c / "docsite" / "site").mkdir(parents=True)
    (c / "docsite" / "site" / "page.txt").write_text("Title: P\nURL: u\n\n\n\n\n\nBody text of the synthetic page.\n")
    (c / "repos" / "r").mkdir(parents=True)
    (c / "repos" / "r" / "code.py").write_text("x = 1\n" * 300)
    (c / "repos" / "r" / "blob.bin").write_bytes(b"\0\1\2binary")
    (c / "README.md").write_text("# synthetic corpus\n")
    return c


def test_documents_one_per_issue_commit_or_file(tmp_path):
    c = _corpus(tmp_path)
    jira = list(ci.documents(c, "jira/PRJ/PRJ-1.json"))
    assert len(jira) == 1 and jira[0][1].startswith("PRJ-1: Transfers stuck at SITE_A")
    assert "status: Closed" in jira[0][1] and "comment by ann (2026-01-01):" in jira[0][1]
    commits = list(ci.documents(c, "git-log/repo.txt"))
    assert [u for u, _ in commits] == ["commit " + "a" * 40, "commit " + "b" * 40]
    assert commits[1][1].startswith("commit " + "b" * 40)
    (page,) = ci.documents(c, "docsite/site/page.txt")
    assert "\n\n\n" not in page[1]  # blank-line runs collapsed
    assert list(ci.documents(c, "repos/r/blob.bin")) == []  # not text


def test_chunks_are_1000_characters_with_no_overlap_inside_one_document():
    text = "a" * 2500 + " " * 1000 + "b"
    got = list(ci.chunks(text))
    assert [(a, b) for a, b, _ in got] == [(0, 1000), (1000, 2000), (2000, 3000), (3000, 3501)]
    assert all(len(t) <= ci.CHUNK_CHARS for _a, _b, t in got)
    assert list(ci.chunks(" " * 1500)) == []  # white space only: skipped


def test_corpus_digest_names_every_file_and_changes_with_one_byte(tmp_path):
    c = _corpus(tmp_path)
    d1 = ci.corpus_digest(c)
    assert d1["files"] == 7 and len(d1["sha256"]) == 64 and str(tmp_path) not in json.dumps(d1)
    (c / "README.md").write_text("# synthetic corpus!\n")
    assert ci.corpus_digest(c)["sha256"] != d1["sha256"]


class FakeProvider:
    """The embeddings API: a deterministic vector per input (not unit length, so normalising is exercised),
    with a configurable usage block."""

    def __init__(self, usage="cost", dims=DIMS):
        self.calls, self.usage, self.dims = [], usage, dims

    def vec(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode()).digest()
        return [(b - 128) / 64 for b in h[: self.dims]]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(body)
        assert request.headers["authorization"] == "Bearer test-key"
        assert body["model"] == ci.EMBED_MODEL and body["dimensions"] == DIMS
        usage = {"prompt_tokens": sum(len(t) for t in body["input"]) // 4}
        if self.usage == "cost":
            usage["cost"] = usage["prompt_tokens"] * 0.2 / 1e6
        elif self.usage == "none":
            usage = {}
        data = [{"index": i, "embedding": self.vec(t)} for i, t in enumerate(body["input"])]
        return httpx.Response(200, json={"data": data[::-1], "usage": usage})  # out of order: sorted by index


def _embedder(tmp_path, provider, cap=1.0):
    key = tmp_path / "key"
    key.write_text("test-key")
    ledger = llm.Ledger(tmp_path / "embed-ledger.jsonl", cap, 0.0, "t")
    return ci.Embedder(str(key), ledger, dimensions=DIMS, transport=httpx.MockTransport(provider))


@pytest.mark.parametrize("usage, source", [("cost", "provider usage.cost"), ("tokens", "tokens x list price")])
def test_each_call_is_charged_to_the_embeddings_ledger(tmp_path, usage, source):
    e = _embedder(tmp_path, FakeProvider(usage))
    res = e.embed(["alpha " * 50, "beta"], purpose="index")
    assert len(res.vectors) == 2 and res.cost_source == source
    (row,) = [json.loads(x) for x in (tmp_path / "embed-ledger.jsonl").read_text().splitlines()]
    assert row["purpose"] == "index" and row["cost_source"] == source and row["cost"] == pytest.approx(res.cost)
    assert row["model"] == ci.EMBED_MODEL and row["inputs"] == 2


def test_a_response_with_no_cost_and_no_tokens_stops(tmp_path):
    with pytest.raises(llm.SpendUnknown):
        _embedder(tmp_path, FakeProvider("none")).embed(["x"], purpose="index")


def test_wrong_dimensions_stop(tmp_path):
    with pytest.raises(llm.APIError, match="vectors of 8 numbers"):
        _embedder(tmp_path, FakeProvider(dims=4)).embed(["x"], purpose="index")


def test_the_cap_refuses_a_call_before_it_is_made(tmp_path):
    p = FakeProvider()
    e = _embedder(tmp_path, p, cap=0.0)
    with pytest.raises(llm.BudgetExceeded, match="would pass the cap"):
        e.embed(["x" * 10_000], purpose="index")
    assert p.calls == []


def _build(tmp_path, provider, cap=1.0, batch=3):
    c = tmp_path / "corpus" if (tmp_path / "corpus").exists() else _corpus(tmp_path)
    out = tmp_path / "index"
    settings = build_index.build_settings(ci.EMBED_MODEL, DIMS)
    con, digest = build_index.prepare(c, out, settings)
    e = _embedder(tmp_path, provider, cap=cap)
    try:
        counts = build_index.embed_all(con, e, batch=batch, workers=2, log=lambda *a, **k: None)
    finally:
        e.close()
    return con, digest, settings, out, counts, e


def test_a_build_stopped_by_the_cap_resumes_without_paying_twice(tmp_path):
    p = FakeProvider()
    c = _corpus(tmp_path)
    out = tmp_path / "index"
    settings = build_index.build_settings(ci.EMBED_MODEL, DIMS)
    con, digest = build_index.prepare(c, out, settings)
    n = build_index.estimate(con)["chunks"]
    assert n >= 8
    e = _embedder(tmp_path, p, cap=1.0)
    real_embed = e.embed
    calls = {"n": 0}

    def capped(texts, **kw):  # the third call finds the cap reached
        calls["n"] += 1
        if calls["n"] == 3:
            raise llm.BudgetExceeded("synthetic cap")
        return real_embed(texts, **kw)
    e.embed = capped
    with pytest.raises(llm.BudgetExceeded):
        build_index.embed_all(con, e, batch=2, workers=1, log=lambda *a, **k: None)
    have = con.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
    assert have == 4 and len(p.calls) == 2
    with pytest.raises(SystemExit, match="not complete"):
        build_index.finish(con, out, digest, settings, 0.0)
    e.embed = real_embed
    build_index.embed_all(con, e, batch=2, workers=2, log=lambda *a, **k: None)
    embedded = [t for call in p.calls for t in call["input"]]
    assert len(embedded) == n and len(set(embedded)) == n  # every chunk once, none twice
    meta = build_index.finish(con, out, digest, settings, e.ledger.total())
    assert meta["complete"] and meta["chunks"] == n and meta["corpus"] == digest
    assert set(meta["files_sha256"]) == {"chunks.sqlite", "vectors.f32.npy"} and str(tmp_path) not in json.dumps(meta)
    e.close()


def test_a_build_folder_of_another_corpus_or_settings_is_refused(tmp_path):
    c = _corpus(tmp_path)
    s = build_index.build_settings(ci.EMBED_MODEL, DIMS)
    build_index.prepare(c, tmp_path / "index", s)
    with pytest.raises(SystemExit, match="other chunk or embedding settings"):
        build_index.prepare(c, tmp_path / "index", build_index.build_settings(ci.EMBED_MODEL, 16))
    (c / "README.md").write_text("changed\n")
    with pytest.raises(SystemExit, match="another corpus"):
        build_index.prepare(c, tmp_path / "index", s)


def _built(tmp_path):
    p = FakeProvider()
    con, digest, settings, out, _counts, e = _build(tmp_path, p)
    build_index.finish(con, out, digest, settings, e.ledger.total())
    return out, p


def test_the_index_opens_checks_its_files_and_ranks_exactly(tmp_path):
    import numpy as np
    out, p = _built(tmp_path)
    idx = ci.Index(out)
    assert idx.vectors.shape[1] == DIMS
    norms = np.linalg.norm(np.asarray(idx.vectors), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    path, unit, a, b, text = idx.chunk(0)
    target = p.vec(ci.embed_input(path, unit, text))
    (best, score), *_ = idx.top(target, 3)
    assert best == 0 and math.isclose(score, 1.0, rel_tol=1e-5)
    rec = idx.record()
    assert rec["chunks"] == idx.meta["chunks"] and rec["embedding"]["dimensions"] == DIMS
    with (out / "chunks.sqlite").open("ab") as f:
        f.write(b"x")
    with pytest.raises(SystemExit, match="differs from index.json"):
        ci.Index(out)


def test_the_search_tool_returns_paths_text_and_scores_under_its_cap(tmp_path):
    out, p = _built(tmp_path)
    idx = ci.Index(out)
    tool = ci.search_tool(idx, lambda q: p.vec(q))
    assert tool.name == "search" and "/corpus" in tool.description and tool.input_schema["required"] == ["query"]
    path, unit, a, b, text = idx.chunk(2)
    reply = tool.call({"query": ci.embed_input(path, unit, text), "k": 2})
    assert reply.startswith(f"[1] /corpus/{path}") and text in reply and reply.count("\n\n[") == 1
    _p, _u, _a, _b, _t, n, m = idx.passage(2)
    assert f", passage {n} of {m}, score " in reply.split("\n")[0] and 1 <= n <= m
    with pytest.raises(ValueError, match="`k` must be"):
        tool.call({"query": "x", "k": 99})
    with pytest.raises(ValueError, match="non-empty"):
        tool.call({"query": " "})
    long = ci.format_hits([("p", "", 0, 1, "z" * 30_000, 0.5)])
    assert "\n[reply cut at 20 KB of " in long and len(long.encode()) < ci.SEARCH_REPLY_BYTES + 100


def test_build_index_estimate_makes_no_call(tmp_path, capsys, monkeypatch):
    c = _corpus(tmp_path)
    monkeypatch.delenv("EMBED_KEY_FILE", raising=False)
    assert build_index.main(["--corpus", str(c), "--out", str(tmp_path / "idx"), "--estimate"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["chunks"] >= 8 and out["est_cost_usd"][0] >= 0 and out["corpus"]["files"] == 7
    with pytest.raises(SystemExit):
        build_index.main(["--corpus", str(c), "--out", str(c / "inside"), "--estimate"])


def test_corpus_root_lists_named_underscore_are_not_chunked_but_count_in_the_digest(tmp_path):
    c = _corpus(tmp_path)
    before = ci.corpus_digest(c)["sha256"]
    (c / "_index.tsv").write_text("path\turl\ttitle\nrepos/r/code.py\tu\tt\n" * 50)
    (c / "repos" / "r" / "_kept.txt").write_text("a document below the root keeps its leading underscore\n")
    assert ci.corpus_digest(c)["sha256"] != before
    con, _digest = build_index.prepare(c, tmp_path / "index", build_index.build_settings(ci.EMBED_MODEL, DIMS))
    paths = {r[0] for r in con.execute("SELECT DISTINCT path FROM chunks")}
    assert "_index.tsv" not in paths and "repos/r/_kept.txt" in paths
    assert build_index.build_settings(ci.EMBED_MODEL, DIMS)["chunker"]["skipped"] == build_index.SKIPPED
