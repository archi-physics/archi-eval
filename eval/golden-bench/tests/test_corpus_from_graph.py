"""corpus_from_graph: the corpus folder spec on a made-up graph.

The fake graph answers the MCP read calls the exporter makes (inspect graph and texts, filter, expand) from a few
records held in memory, as okg 0.4.0 shapes its JSON replies. Every text here is made up for the test.
"""
from __future__ import annotations

import hashlib
import json
import re
import stat
import sys
import textwrap
from pathlib import Path

import corpus_from_graph as cg
import pytest

GEN = "okg:fake:branch:default:gen:20261112T000000000000Z:abc"


def _seg(chunk, text, off=None, end=None, **kw):
    d = {"chunk_id": chunk, "text": text, "provenance": {"source": kw.pop("source", "s"), "trust": "trusted"}}
    if off is not None:
        d["char_offset"], d["char_end"] = off, end
    d.update(kw)
    return d


class FakeGraph:
    """Records: node_id -> {kind, source, attrs, segments (served pieces), links (out-links)}."""

    def __init__(self, records: dict, page_bytes: int = 10**9, query: bool = True):
        self.records = records
        self.query = query  # serves okg's `query` tool (commit links); else the exporter falls back to expand
        self.page_bytes = page_bytes  # a texts page serves at most this many characters (tests `next`)
        self.calls: list[str] = []
        self.tokens: dict[str, list] = {}

    def __call__(self, tool: str, args: dict) -> dict:
        self.calls.append(tool)
        if "generation_id" in args:
            assert args["generation_id"] == GEN
        if tool == "inspect" and args.get("target", {}).get("kind") == "graph":
            counts: dict = {}
            for r in self.records.values():
                counts[r["kind"]] = counts.get(r["kind"], 0) + 1
            return {"deployment_name": "fake", "pinned_generation_id": GEN, "subtype_counts": counts}
        if tool == "filter":
            w = args["where"]
            assert args["order_by"] == "node_id"
            ids = sorted(n for n, r in self.records.items() if r["kind"] == w["type"])
            if "node_id" in w:
                ids = [n for n in ids if n > w["node_id"]["value"]]
            ids = ids[:min(args["limit"], 3)]  # small pages: the keyset walk is exercised
            items = []
            for n in ids:
                r = self.records[n]
                row = {"node_id": n, "subtype": r["kind"], "provenance": {"source": r["source"], "trust": "trusted"}}
                for f in args["select"]:
                    if f.startswith("attrs."):
                        row["attrs_" + f[6:]] = r["attrs"].get(f[6:])
                items.append(row)
            return {"items": items, "pinned_generation_id": GEN}
        if tool == "inspect" and "next" in args:
            return self._texts_page(*self.tokens.pop(args["next"]))
        if tool == "inspect" and args["target"]["kind"] == "texts":
            work = []
            for it in args["target"]["items"]:
                r = self.records.get(it["node_id"], {})
                served = r.get("twin_of", it["node_id"])
                segs = [dict(s) for s in self.records.get(served, {}).get("segments", [])]
                work.append([it["key"], served, segs, 0])
            return self._texts_page(work)
        if tool == "query":
            if not self.query:
                raise cg.ToolRefused("query", "unknown_tool", "no such tool")
            assert "okg.v_edges" in args["sql"] and args["generation_id"] == GEN
            ids = [x.replace("''", "'") for x in re.findall(r"'((?:[^']|'')*)'", args["sql"].split(" IN (", 1)[1])]
            ids = [i for i in ids if i.startswith("commit:")]
            rows = []
            for nid in sorted(ids):
                for ln in sorted(self.records[nid].get("links", []), key=lambda l: (l["link"]["edge_type"], l["node_id"])):
                    la = ln["link"]["attrs"]
                    pi = la.get("parent_index")
                    rows.append([nid, ln["node_id"], ln["link"]["edge_type"], la.get("change_type"),
                                 None if pi is None else str(pi), ln.get("title")])
            return {"columns": ["src", "dst", "edge_type", "change_type", "parent_index", "path"], "rows": rows,
                    "truncated": False, "pinned_generation_id": GEN}
        if tool == "expand":
            r = self.records[args["input"]]
            return {"neighbors": r.get("links", []), "truncated": False, "pinned_generation_id": GEN}
        raise AssertionError(f"unexpected call {tool} {args}")

    def _texts_page(self, work):
        """Serve pieces up to page_bytes characters; a cut piece gets text_range and the rest follows on `next`."""
        budget, items, left = self.page_bytes, [], []
        for key, served, segs, pos in work:
            out = []
            while segs and budget > 0:
                s = segs[0]
                full = s["text"]
                start = s.get("_start", 0)
                take = full[start:start + budget]
                piece = {k: v for k, v in s.items() if k != "_start"}
                piece["text"] = take
                if start or start + len(take) < len(full):
                    piece["text_range"] = [start, start + len(take)]
                budget -= len(take)
                out.append(piece)
                if start + len(take) < len(full):
                    s["_start"] = start + len(take)
                    break
                segs.pop(0)
            state = "partial" if segs else "delivered"
            items.append({"key": key, "node_id": served, "state": state, "segments": out})
            if segs:
                left.append([key, served, segs, pos])
        payload = {"items": items, "pinned_generation_id": GEN, "complete": not left}
        if left:
            tok = f"t{len(self.tokens) + 1}"
            self.tokens[tok] = [left]
            payload["continuation_token"] = tok
        return payload


def ticket(nid, text, source="fake.jira", **attrs):
    return nid, {"kind": "jira_issue", "source": source, "attrs": {"url": f"https://t/{nid}", "summary": "S\tx", **attrs},
                 "segments": [_seg("c-" + nid, text)]}


def graph_records():
    recs = dict([
        ticket("T-1", "Title line  \r\nbody\r\n\n\n"),
        ticket("T-2", "  \n\t\n"),  # whitespace only: no file
        ticket("T-3", "x", source="other.jira"),
    ])
    # a document in 3 window chunks: exact spans, overlap trimmed (runs on), then a gap (new line)
    recs["doc:repo:src/a.py"] = {"kind": "document", "source": "repo.doc-corpus",
                                 "attrs": {"title": "a.py", "citation_url": "https://g/a.py"},
                                 "segments": [_seg("k1", "abcdef", 0, 6, lines=[1, 1]),
                                              _seg("k2", "ghi", 4, 9, trimmed_chars=2, lines=[1, 1]),
                                              _seg("k3", "jkl", 20, 23, lines=[2, 2])]}
    recs["doc:repo:bad name/../x?.md"] = {"kind": "document", "source": "repo.doc-corpus", "attrs": {},
                                          "segments": [_seg("k4", "unsafe id\n")]}
    recs["doc:repo:" + "L" * 300] = {"kind": "document", "source": "repo.doc-corpus", "attrs": {},
                                     "segments": [_seg("k5", "long id\n")]}
    recs["file:repo:src/a.py"] = {"kind": "source_file", "source": "repo.git-files", "attrs": {},
                                  "twin_of": "doc:repo:src/a.py"}
    recs["chunk:1"] = {"kind": "document_chunk", "source": "repo.doc-corpus", "attrs": {}, "segments": []}
    recs["CMSSW_1_0_0"] = {"kind": "cmssw_release", "source": "cmssw", "attrs": {"text": "CMSSW_1_0_0 prod  ",
                                                                                   "name": "CMSSW_1_0_0"}}
    recs["tag:repo:v1"] = {"kind": "git_tag", "source": "repo.git-history", "attrs": {}}
    recs["author:a@x"] = {"kind": "git_author", "source": "repo.git-history",
                          "attrs": {"display_name": "Ann Example", "email": "a@x"}}
    recs["commit:repo:" + "b" * 40] = {
        "kind": "git_commit", "source": "repo.git-history",
        "attrs": {"repo": "repo", "commit_sha": "b" * 40, "author": "author:a@x", "authored_at": "2026-01-01T00:00:00+00:00",
                  "committed_at": "2026-01-02T00:00:00+00:00", "message_subject": "Fix it", "message_body": "Why.\n\nMore."},
        "links": [
            {"node_id": "file:repo:z.py", "title": "z.py", "link": {"edge_type": "affects", "attrs": {"change_type": "modified"}}},
            {"node_id": "file:repo:a.py", "title": "a.py", "link": {"edge_type": "affects", "attrs": {"change_type": "added"}}},
            {"node_id": "commit:repo:" + "2" * 40, "link": {"edge_type": "derives_from", "attrs": {"parent_index": 1}}},
            {"node_id": "commit:repo:" + "1" * 40, "link": {"edge_type": "derives_from", "attrs": {"parent_index": 0}}},
        ]}
    return recs


class FakeMcp(cg._Mcp):
    def __init__(self, fake):
        self.fake = fake
        self.server_version = "0.0-fake"

    def open(self):
        return self

    def call(self, tool, args):
        return self.fake(tool, json.loads(json.dumps(args)))


def run_export(tmp_path, recs=None, **kw):
    fake = FakeGraph(recs or graph_records(), page_bytes=kw.pop("page_bytes", 10**9), query=kw.pop("query", True))
    out = tmp_path / "corpus"
    result = cg.export(cg.Session(lambda: FakeMcp(fake)), out=out, workers=kw.pop("workers", 2), **kw)
    return out, result, fake


def read_index(out):
    lines = (out / cg.INDEX_NAME).read_text(encoding="utf-8").split("\n")
    assert lines[-1] == ""
    rows = [l.split("\t") for l in lines[:-1]]
    assert tuple(rows[0]) == cg.INDEX_COLUMNS
    return [dict(zip(cg.INDEX_COLUMNS, r)) for r in rows[1:]]


# ---- the folder ------------------------------------------------------------------------------------------------

def test_export_writes_spec_folder(tmp_path):
    out, result, _ = run_export(tmp_path)
    rows = read_index(out)
    by_id = {r["node_id"]: r for r in rows}
    # kinds: tickets, documents (text), commits (card), cmssw (node text); not chunks, twins, tags or authors
    assert set(result["kinds"]) == {"jira_issue", "document", "git_commit", "cmssw_release"}
    assert {k: v["mode"] for k, v in result["kinds"].items()} == {
        "jira_issue": "text", "document": "text", "git_commit": "commit", "cmssw_release": "node_text"}
    assert set(result["skipped_kinds"]) == {"document_chunk", "source_file", "git_tag", "git_author"}
    assert result["skipped_kinds"]["source_file"]["why"] == "its text read serves another record"
    assert by_id["T-1"]["path"] == "jira_issue/fake.jira/T-1.txt"
    assert by_id["T-3"]["path"] == "jira_issue/other.jira/T-3.txt"
    assert by_id["doc:repo:src/a.py"]["path"] == "document/repo.doc-corpus/doc/repo/src/a.py.txt"
    assert by_id["CMSSW_1_0_0"]["path"] == "cmssw_release/cmssw/CMSSW_1_0_0.txt"
    assert "T-2" not in by_id  # whitespace only: no file, counted
    assert result["kinds"]["jira_issue"]["empty"] == 1
    assert result["kinds"]["jira_issue"]["sources"]["fake.jira"] == {"records": 2, "files": 1, "empty": 1,
                                                                    "bytes": len("Title line\nbody\n")}
    # url and title from the attributes; a tab inside a value becomes a space
    assert by_id["T-1"]["url"] == "https://t/T-1" and by_id["T-1"]["title"] == "S x"
    assert by_id["doc:repo:src/a.py"]["url"] == "https://g/a.py"
    # every row: the file exists, sha256 of its bytes, normalized form; rows sorted by path; every file listed
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    assert files == sorted([r["path"] for r in rows] + [cg.INDEX_NAME, cg.EXPORT_NAME])
    assert [r["path"] for r in rows] == sorted(r["path"] for r in rows)
    for r in rows:
        data = (out / r["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == r["sha256"]
        text = data.decode("utf-8")
        assert cg.normalize(text) == text and text.endswith("\n") and not text.endswith("\n\n")
        assert "\r" not in text
    assert (out / by_id["T-1"]["path"]).read_text() == "Title line\nbody\n"
    assert (out / by_id["CMSSW_1_0_0"]["path"]).read_text() == "CMSSW_1_0_0 prod\n"
    meta = json.loads((out / cg.EXPORT_NAME).read_text())
    assert meta["complete"] is True and meta["generation_id"] == GEN and meta["okg_version"] == "0.0-fake"
    assert meta["spec"] == cg.SPEC and meta["tool_version"] == cg.TOOL_VERSION and meta["files"] == len(rows)
    assert meta["deployment"] == "fake"
    # private: folder 700, files 600
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert stat.S_IMODE((out / by_id["T-1"]["path"]).stat().st_mode) == 0o600


def test_text_join_follows_okg_chain_rule(tmp_path):
    out, _, _ = run_export(tmp_path)
    # k2 starts where k1's span ends after the trim: runs on; k3 is on a new line after a gap: a line feed
    assert (out / "document/repo.doc-corpus/doc/repo/src/a.py.txt").read_text() == "abcdefghi\njkl\n"


def test_pages_cut_inside_a_chunk_are_joined(tmp_path):
    recs = graph_records()
    long = "".join(f"line {i}\n" for i in range(50))
    recs["T-9"] = ticket("T-9", long)[1]
    small, _, fake = run_export(tmp_path, recs, page_bytes=37)
    assert fake.tokens == {} and fake.calls.count("inspect") > 10  # many `next` pages were read
    assert (small / "jira_issue/fake.jira/T-9.txt").read_text() == long
    assert (small / "document/repo.doc-corpus/doc/repo/src/a.py.txt").read_text() == "abcdefghi\njkl\n"


def test_commit_card(tmp_path):
    out, _, _ = run_export(tmp_path)
    text = (out / f"git_commit/repo.git-history/commit/repo/{'b' * 40}.txt").read_text()
    assert text == textwrap.dedent(f"""\
        Repository: repo
        Commit: {'b' * 40}
        Parents: {'1' * 40} {'2' * 40}
        Author: Ann Example <a@x>
        Authored: 2026-01-01T00:00:00+00:00
        Committed: 2026-01-02T00:00:00+00:00
        Subject: Fix it
        Message:
        Why.

        More.
        Changed files:
        A\ta.py
        M\tz.py
        """)


def test_commit_links_without_query_tool_use_expand(tmp_path):
    with_query, result, fake = run_export(tmp_path / "a")
    assert "query" in fake.calls and "expand" not in fake.calls
    assert result["commit_links_read_with"] == "query over okg.v_edges"
    recs = graph_records()
    fake2 = FakeGraph(recs, query=False)
    out2 = tmp_path / "b" / "corpus"
    result2 = cg.export(cg.Session(lambda: FakeMcp(fake2)), out=out2)
    assert "expand" in fake2.calls and result2["commit_links_read_with"] == "expand"
    rel = f"git_commit/repo.git-history/commit/repo/{'b' * 40}.txt"
    assert (out2 / rel).read_text() == (with_query / rel).read_text()


def test_commit_without_author_node_or_body():
    links = [{"node_id": "file:r:p", "title": None, "link": {"edge_type": "affects", "attrs": {"change_type": "deleted"}}}]
    card = cg.render_commit({"repo": "r", "commit_sha": "c", "message_subject": "s"}, links, {})
    assert card == "Repository: r\nCommit: c\nParents: \nAuthor:  <>\nAuthored: \nCommitted: \nSubject: s\n" \
                   "Changed files:\nD\tp\n"


def test_limit_sources_and_dry_run(tmp_path):
    out, result, _ = run_export(tmp_path, limit=1, sources=["fake.*", "repo.*", "cmssw"])
    rows = read_index(out)
    assert sorted(r["node_id"] for r in rows if r["kind"] == "jira_issue") == ["T-1"]
    assert sum(1 for r in rows if r["kind"] == "document") == 1
    assert result["limit_per_kind"] == 1
    fake = FakeGraph(graph_records())
    dry = cg.export(cg.Session(lambda: FakeMcp(fake)), out=None, dry_run=True)
    assert dry["dry_run"] and dry["kinds"]["jira_issue"]["records"] == 3
    assert "expand" not in fake.calls
    assert "T-1" not in cg.summary(dry) and "jira_issue" in cg.summary(dry)


def test_summary_prints_no_text(tmp_path):
    _, result, _ = run_export(tmp_path)
    s = cg.summary(result)
    for private in ("Title line", "Ann Example", "a@x", "Fix it", "abcdef", "S x"):
        assert private not in s


# ---- the out folder --------------------------------------------------------------------------------------------

def test_refuses_non_empty_out(tmp_path):
    out = tmp_path / "corpus"
    out.mkdir()
    (out / "keep.txt").write_text("not ours")
    with pytest.raises(cg.ExportError, match="not empty"):
        run_export(tmp_path)
    with pytest.raises(cg.ExportError, match="no _export.json"):
        run_export(tmp_path, force=True)
    assert (out / "keep.txt").read_text() == "not ours"


def test_force_replaces_an_earlier_export(tmp_path):
    out, _, _ = run_export(tmp_path)
    (out / "jira_issue/fake.jira/stale.txt").write_text("old")
    with pytest.raises(cg.ExportError, match="not empty"):
        run_export(tmp_path)
    out, _, _ = run_export(tmp_path, force=True)
    assert not (out / "jira_issue/fake.jira/stale.txt").exists()
    assert (out / "jira_issue/fake.jira/T-1.txt").exists()


def test_refuses_out_inside_git_tree(tmp_path):
    (tmp_path / ".git").mkdir()
    with pytest.raises(cg.ExportError, match="git work tree"):
        run_export(tmp_path)


# ---- path safety -----------------------------------------------------------------------------------------------

def _h(nid):
    return hashlib.sha256(nid.encode()).hexdigest()[:cg.HASH_CHARS]


def test_safe_path_rules():
    assert cg.safe_path("document", "repo.doc-corpus", "doc:repo:src/a.py") == "document/repo.doc-corpus/doc/repo/src/a.py.txt"
    p = cg.safe_path("document", "s", "doc:repo:bad name/../x?.md")
    assert p == f"document/s/doc/repo/bad_name/_../x_.md-{_h('doc:repo:bad name/../x?.md')}.txt"
    for nid in ("/abs/path", "a::b", "..", "./x", "a/./b", "ü:é", "a\\b", "x\0y", "tab\there", "C:\\win"):
        rel = cg.safe_path("k", "s", nid)
        cg.check_rel_path(rel)
        assert not rel.startswith("/") and ".." not in rel.split("/") and "." not in rel.split("/")
        assert rel.endswith(f"-{_h(nid)}.txt")
    long = cg.safe_path("k", "s", "x:" + "L" * 500)
    cg.check_rel_path(long)
    assert all(len(part) <= cg.SEGMENT_MAX for part in long.split("/")) and long.endswith(f"-{_h('x:' + 'L' * 500)}.txt")
    # an unsafe kind or source is cleaned and hashed too
    assert cg.safe_path("we ird", "s/x", "a") == f"we_ird-{_h('we ird')}/s_x-{_h('s/x')}/a.txt"
    # stable: the same id gives the same path on every run
    assert cg.safe_path("k", "s", "doc:r:é") == cg.safe_path("k", "s", "doc:r:é")


def test_check_rel_path_refuses():
    for bad in ("/etc/x.txt", "a/../b.txt", "a//b.txt", "./a.txt", "a/b c.txt", "a/" + "x" * 201, "ä.txt", ""):
        with pytest.raises(cg.ExportError):
            cg.check_rel_path(bad)


def test_collisions_get_hash_and_never_collide():
    recs = [{"node_id": n, "kind": "k", "source": "s"} for n in ("a:b", "a/b", "c", "c.txt/d", "e")]
    paths = cg.assign_paths(recs)
    assert len(set(paths.values())) == len(recs)
    assert paths["a:b"] == f"k/s/a/b-{_h('a:b')}.txt" and paths["a/b"] == f"k/s/a/b-{_h('a/b')}.txt"
    # a file whose path is another id's folder (c.txt vs c.txt/d) is renamed with the hash
    assert paths["c"] == f"k/s/c-{_h('c')}.txt" and paths["c.txt/d"] == "k/s/c.txt/d.txt"
    assert paths["e"] == "k/s/e.txt"
    with pytest.raises(cg.ExportError, match="listed twice"):
        cg.assign_paths(recs + recs[:1])


def test_paths_in_export_are_safe(tmp_path):
    out, _, _ = run_export(tmp_path)
    for r in read_index(out):
        cg.check_rel_path(r["path"])
        assert (out / r["path"]).resolve().is_relative_to(out.resolve())
    rows = {r["node_id"]: r["path"] for r in read_index(out)}
    assert rows["doc:repo:" + "L" * 300].endswith(f"-{_h('doc:repo:' + 'L' * 300)}.txt")


# ---- small rules -----------------------------------------------------------------------------------------------

def test_normalize():
    assert cg.normalize("a \r\nb\t\rc  \n\n\n") == "a\nb\nc\n"
    assert cg.normalize("x") == "x\n"
    assert cg.normalize(" \n\t\r\n") == ""
    assert cg.normalize("\n\nlead") == "\n\nlead\n"


def test_unfence():
    fenced = "⟦UNTRUSTED_DATA source=web⟧\nhello ⟦ESCAPED_/UNTRUSTED_DATA⟧ x\n⟦/UNTRUSTED_DATA⟧"
    assert cg.unfence(fenced) == ("hello ⟦/UNTRUSTED_DATA⟧ x", True)
    assert cg.unfence("plain") == ("plain", False)


def test_fenced_record_is_unwrapped_and_counted(tmp_path):
    recs = graph_records()
    recs["T-1"]["segments"] = [_seg("c", "⟦UNTRUSTED_DATA source=x⟧\nsecret body\n⟦/UNTRUSTED_DATA⟧")]
    out, result, _ = run_export(tmp_path, recs)
    assert (out / "jira_issue/fake.jira/T-1.txt").read_text() == "secret body\n"
    assert result["kinds"]["jira_issue"]["fenced"] == 1


# ---- the stdio transport ---------------------------------------------------------------------------------------

FAKE_SERVER = r'''
import json, sys
sys.path[:0] = sys.argv[1:3]
from test_corpus_from_graph import FakeGraph, graph_records
fake = FakeGraph(graph_records())
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    if msg["method"] == "initialize":
        res = {"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {"name": "fake", "version": "9.9"}}
    else:
        p = msg["params"]
        assert p["_meta"] == {"okg/result_format": "json"}
        res = {"content": [{"type": "text", "text": json.dumps(fake(p["name"], p["arguments"]))}]}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": res}) + "\n")
    sys.stdout.flush()
'''


def test_stdio_transport_end_to_end(tmp_path):
    script = tmp_path / "fake_okg_server.py"
    script.write_text(FAKE_SERVER)
    here = Path(__file__).resolve().parent
    factory = lambda: cg.StdioMcp("unused", "fake", argv=[sys.executable, str(script), str(here), str(here.parent)])
    session = cg.Session(factory)
    try:
        result = cg.export(session, out=tmp_path / "corpus", workers=2)
    finally:
        session.close()
    assert result["okg_version"] == "9.9" and result["files"] == 7
    assert (tmp_path / "corpus/jira_issue/fake.jira/T-1.txt").read_text() == "Title line\nbody\n"


def test_stdio_server_failure_is_reported_without_secrets(tmp_path):
    script = tmp_path / "dies.py"
    script.write_text("import sys; sys.stderr.write('bad postgresql://u:pw@h/db password=hunter2\\n'); sys.exit(3)\n")
    mcp = cg.StdioMcp("unused", "fake", argv=[sys.executable, str(script)])
    with pytest.raises(cg.ExportError) as e:
        mcp.open()
    assert "hunter2" not in str(e.value) and "u:pw" not in str(e.value)
    mcp.close()
