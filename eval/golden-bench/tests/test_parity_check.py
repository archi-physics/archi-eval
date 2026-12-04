"""parity_check.py on a tiny synthetic graph (a JSONL file), corpus folder and vector index (hand-built, no
embeddings): the equal case, a missing, extra, changed and wrapped file, an orphan chunk, a chunk that is not the
file's, a corpus digest mismatch, a non-paper embedding model, the forbid table, normalization, the hand-made
CompOps natural-key layout (--layout compops-v6) and the saved-graph round trip. No network, no database."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

import corpus_index as ci
import parity_check as pc
import qwen3_embed

SECRET = "Zyxwvut-synthetic-person"  # stands for a name or ticket text that must never be printed
RECORDS = [
    ("jira:PRJ-1", "jira_issue", "acme.jira", f"PRJ-1: transfers stuck\nreporter: {SECRET}\n\n" + "queue log\n" * 150),
    ("jira:PRJ-2", "jira_issue", "acme.jira", "PRJ-2: tape recall slow\nSee https://tickets.example/PRJ-12 too.\n"),
    ("doc:repo:src/a.py", "document", "repo.doc-corpus", "def f():\n    return 1\n" * 120),
    ("documentation_page:p1", "documentation_page", "acme.docsite", "Title: page one\n\nBody of the page.\n"),
]
VIEWLESS = [("commit:repo:" + "a" * 40, "git_commit", "repo.git-history")]


def card(files: str) -> str:
    return ("Repository: repo\nCommit: " + "b" * 40 + "\nParents: \nAuthor:  <>\nAuthored: 2026-01-01T00:00:00+00:00\n"
            "Committed: 2026-01-01T00:00:00+00:00\nSubject: fix it\nChanged files:\n" + files + "\n")


def _safe(node_id: str) -> str:
    return node_id.replace(":", "_").replace("/", "_")


def make_graph(root: Path, records=RECORDS, viewless=VIEWLESS) -> Path:
    g = root / "graph.jsonl"
    with g.open("w") as f:
        for nid, kind, source, text in records:
            f.write(json.dumps({"node_id": nid, "kind": kind, "source": source, "text": text}) + "\n")
        for nid, kind, source in viewless:
            f.write(json.dumps({"node_id": nid, "kind": kind, "source": source, "has_text": False}) + "\n")
    return g


def make_folder(root: Path, records=RECORDS) -> Path:
    """A folder as the spec says: <kind>/<source>/<safe id>.txt, normalized text, _index.tsv, _export.json."""
    c = root / "corpus"
    rows = ["\t".join(pc.SPEC_TSV_COLUMNS)]
    counts: dict[str, dict[str, int]] = {}
    for nid, kind, source, text in records:
        rel = f"{kind}/{source}/{_safe(nid)}.txt"
        (c / rel).parent.mkdir(parents=True, exist_ok=True)
        (c / rel).write_text(pc.normalize(text))
        rows.append("\t".join([rel, nid, kind, source, "", "a title", pc.text_sha256(text)]))
        counts.setdefault(kind, {})[source] = counts.get(kind, {}).get(source, 0) + 1
    (c / "_index.tsv").write_text("\n".join(rows) + "\n")
    (c / "_export.json").write_text(json.dumps({"generation": None, "complete": True, "counts": counts}))
    return c


def make_index(root: Path, corpus: Path, *, model: str = qwen3_embed.MODEL, extra_chunks=()) -> Path:
    """An index folder as build_index.py writes it, with zero vectors (nothing here embeds)."""
    ix = root / "index"
    ix.mkdir()
    rows = []
    for rel in ci.corpus_files(corpus):
        if rel in pc.META_FILES:
            continue
        for unit, text in ci.documents(corpus, rel):
            for a, b, piece in ci.chunks(text):
                rows.append((rel, unit, a, b, piece))
    rows += list(extra_chunks)
    con = sqlite3.connect(ix / "chunks.sqlite")
    con.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, path TEXT NOT NULL, unit TEXT NOT NULL, "
                "start INTEGER NOT NULL, end INTEGER NOT NULL, text TEXT NOT NULL)")
    con.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)", ((i, *r) for i, r in enumerate(rows)))
    con.commit()
    con.close()
    np.save(ix / "vectors.f32.npy", np.zeros((len(rows), qwen3_embed.DIMENSIONS), dtype=np.float32))
    meta = {"schema": ci.SCHEMA, "complete": True, "corpus": ci.corpus_digest(corpus),
            "chunker": {"version": ci.CHUNKER_VERSION, "chunk_chars": 1000, "overlap": 0},
            "embedding": {"model": model, "revision": qwen3_embed.REVISION, "dimensions": qwen3_embed.DIMENSIONS},
            "chunks": len(rows),
            "files_sha256": {n: ci.file_sha256(ix / n) for n in ("chunks.sqlite", "vectors.f32.npy")}}
    (ix / "index.json").write_text(json.dumps(meta))
    return ix


def run(capsys, tmp_path: Path, *args: str) -> tuple[int, str, dict]:
    out_json = tmp_path / "out.json"
    rc = pc.main([*args, "--json", str(out_json), "--quiet"])
    out = capsys.readouterr().out
    return rc, out, json.loads(out_json.read_text())


def row(report: dict, kind: str, source: str) -> dict:
    return next(r for r in report["rows"] if r["kind"] == kind and r["source"] == source)


@pytest.fixture
def stores(tmp_path):
    g = make_graph(tmp_path)
    c = make_folder(tmp_path)
    ix = make_index(tmp_path, c)
    return g, c, ix


def test_normalize_line_ends_and_trailing_space():
    assert pc.normalize("a  \r\nb\t\rc\n\n\n") == "a\nb\nc\n"
    assert pc.normalize("") == "" and pc.normalize(" \r\n\t\n") == ""  # no text: no file
    assert pc.text_sha256("x \r\ny") == pc.text_sha256("x\ny\n\n")
    assert pc.text_sha256("x\ny") != pc.text_sha256("x\n y")  # leading white space is text


def test_equal_case_is_ok(capsys, tmp_path, stores):
    g, c, ix = stores
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c), "--index", str(ix))
    assert rc == 0, out
    assert "**parity OK**" in out and "FAILED" not in out
    r = row(rep, "jira_issue", "acme.jira")
    assert (r["graph"], r["folder"], r["equal"], r["missing"], r["extra"]) == (2, 2, 2, 0, 0)
    assert (r["indexed"], r["no_chunks"], r["chunk_differs"], r["orphan_chunks"]) == (2, 0, 0, 0)
    assert rep["index"]["corpus_digest"]["equal"] and rep["index"]["files_sha256_verified"]
    assert rep["verdict"]["ok"]
    # the commit has no text view: a note, not a failure, and not a row of its own
    assert rep["graph"]["nodes_without_text_view"] == {"git_commit": 1}
    assert SECRET not in out and SECRET not in json.dumps(rep)


def test_folder_without_index(capsys, tmp_path, stores):
    g, c, _ = stores
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c))
    assert rc == 0 and "indexed" not in out.split("\n")[2]
    assert "no --index" in out


def test_line_ends_and_trailing_spaces_are_equal(capsys, tmp_path, stores):
    g, c, ix = stores
    f = c / "jira_issue/acme.jira/jira_PRJ-2.txt"
    f.write_bytes(f.read_bytes().replace(b"\n", b"  \r\n"))
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c))
    assert rc == 0, out
    assert row(rep, "jira_issue", "acme.jira")["equal"] == 2


def test_missing_file(capsys, tmp_path, stores):
    g, c, _ = stores
    (c / "document/repo.doc-corpus/doc_repo_src_a.py.txt").unlink()
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c))
    assert rc == 1 and "**parity NOT OK**" in out
    r = row(rep, "document", "repo.doc-corpus")
    assert (r["graph"], r["folder"], r["missing"]) == (1, 0, 1)
    assert r["lists"]["missing"] == ["doc:repo:src/a.py"]
    assert rep["folder"]["tsv_listed_not_in_folder"] == 1
    assert any("counts differ: document/repo.doc-corpus" in f for f in rep["verdict"]["failed"])


def test_extra_and_view_less_files(capsys, tmp_path, stores):
    g, c, _ = stores
    (c / "document/repo.doc-corpus/stray.txt").write_text("not from the graph\n")
    commit = "commit:repo:" + "a" * 40
    (c / "git_commit/repo.git-history").mkdir(parents=True)
    (c / "git_commit/repo.git-history/c.txt").write_text("a commit message\n")
    with (c / "_index.tsv").open("a") as f:
        f.write("\t".join(["git_commit/repo.git-history/c.txt", commit, "git_commit", "repo.git-history", "", "",
                           pc.text_sha256("a commit message\n")]) + "\n")
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c))
    assert rc == 1
    r = row(rep, "document", "repo.doc-corpus")
    assert (r["graph"], r["folder"], r["extra"], r["no_view"]) == (1, 2, 1, 0)
    assert r["lists"]["extra"] == ["document/repo.doc-corpus/stray.txt"]
    r = row(rep, "git_commit", "repo.git-history")
    assert (r["graph"], r["folder"], r["extra"], r["no_view"]) == (0, 1, 1, 1)
    assert rep["folder"]["files_not_in_tsv"] == 1


def test_changed_and_wrapped_text(capsys, tmp_path, stores):
    g, c, _ = stores
    f1 = c / "jira_issue/acme.jira/jira_PRJ-2.txt"
    f1.write_text("key: PRJ-2\n" + f1.read_text())  # a header around the graph's text
    f2 = c / "documentation_page/acme.docsite/documentation_page_p1.txt"
    f2.write_text("Title: page one\n\nAnother body.\n")
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c))
    assert rc == 1
    assert any(f.startswith("text equal: 2 of 4 records") for f in rep["verdict"]["failed"])
    r = row(rep, "jira_issue", "acme.jira")
    assert (r["equal"], r["in_file"], r["missing"], r["extra"]) == (1, 1, 0, 0)
    r = row(rep, "documentation_page", "acme.docsite")
    assert r["equal"] == 0 and r["differ_detail"] == {"1 line differs": 1}
    assert rep["folder"]["tsv_sha_differs"] == 2


def test_orphan_chunk(capsys, tmp_path):
    g, c = make_graph(tmp_path), make_folder(tmp_path)
    ix = make_index(tmp_path, c, extra_chunks=[("jira_issue/acme.jira/gone.txt", "", 0, 5, "ghost")])
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c), "--index", str(ix))
    assert rc == 1
    assert row(rep, "jira_issue", "acme.jira")["orphan_chunks"] == 1
    assert any(f.startswith("orphan chunks: 1 ") for f in rep["verdict"]["failed"])


def test_chunk_not_from_its_file(capsys, tmp_path, stores):
    g, c, ix = stores
    con = sqlite3.connect(ix / "chunks.sqlite")
    con.execute("UPDATE chunks SET text = 'other text entirely' WHERE path LIKE 'documentation_page/%'")
    con.commit()
    con.close()
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c), "--index", str(ix),
                       "--no-index-sha")
    assert rc == 1
    r = row(rep, "documentation_page", "acme.docsite")
    assert r["chunk_differs"] == 1 and r["lists"]["chunk_not_in_file"]
    assert any("chunks spell their file: 3 of 4" in f for f in rep["verdict"]["failed"])


def test_files_without_chunks_warn_only(capsys, tmp_path, stores):
    g, c, ix = stores
    con = sqlite3.connect(ix / "chunks.sqlite")
    con.execute("DELETE FROM chunks WHERE path LIKE 'documentation_page/%'")
    con.commit()
    n = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
    con.close()
    meta = json.loads((ix / "index.json").read_text())
    meta["chunks"] = n
    (ix / "index.json").write_text(json.dumps(meta))
    np.save(ix / "vectors.f32.npy", np.zeros((n, qwen3_embed.DIMENSIONS), dtype=np.float32))
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c), "--index", str(ix),
                       "--no-index-sha")
    assert rc == 0, out
    assert row(rep, "documentation_page", "acme.docsite")["no_chunks"] == 1
    assert "1 folder files have no chunk" in out


def test_digest_mismatch(capsys, tmp_path, stores):
    g, c, ix = stores
    (c / "_export.json").write_text("{}")  # meta files count in the corpus digest, as in corpus_index
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c), "--index", str(ix))
    assert rc == 1
    assert not rep["index"]["corpus_digest"]["equal"]
    assert any(f.startswith("corpus digest:") for f in rep["verdict"]["failed"])


def test_non_paper_embedding_is_flagged(capsys, tmp_path):
    g, c = make_graph(tmp_path), make_folder(tmp_path)
    ix = make_index(tmp_path, c, model="google/gemini-embedding-2")
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c), "--index", str(ix))
    assert rc == 1
    assert any("embedding model 'google/gemini-embedding-2'" in f for f in rep["verdict"]["failed"])


def test_forbid_counts_and_labels(capsys, tmp_path, stores):
    g, c, ix = stores
    forbid = tmp_path / "forbid.txt"
    forbid.write_text("PRJ-1\nhttps://tickets.example/PRJ-12\ntape recall slow\nPRJ-99\nsrc_a.py\n")
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c), "--index", str(ix),
                       "--forbid", str(forbid))
    assert rc == 3, out  # parity OK, a term hit
    by = {f["term"]: f for f in rep["forbid"]}
    assert list(by) == ["PRJ-1", "https://tickets.example/PRJ-12", "#3", "PRJ-99", "#5"]
    # a term only in a file's name: found in the folder and the index, by path
    t5 = by["#5"]
    assert (t5["graph_records_text"], t5["folder_files"], t5["folder_files_by_path_only"]) == (0, 1, 1)
    assert t5["index_chunks"] == 3  # every chunk of that 2,640-character file
    # PRJ-1 is in one record, not inside PRJ-12's URL (an alphanumeric end may not run on)
    # (its file is named after the key, so both of its chunks count)
    assert (by["PRJ-1"]["graph_records_text"], by["PRJ-1"]["folder_files"], by["PRJ-1"]["index_chunks"]) == (1, 1, 2)
    assert by["PRJ-1"]["graph_record_ids"] == ["jira:PRJ-1"]
    assert (by["https://tickets.example/PRJ-12"]["folder_files"], by["#3"]["folder_files"]) == (1, 1)
    assert by["PRJ-99"]["folder_files"] == 0 and by["PRJ-99"]["index_chunks"] == 0
    assert by["PRJ-1"]["graph_nodes"] is None  # no database: the attrs scan is not done
    assert "tape recall slow" not in out and "tape recall slow" not in json.dumps(rep)
    assert "| PRJ-1 | 1 | - | 1 | 2 |" in out
    assert "forbid: 4 term(s) found" in out


def test_saved_graph_round_trip(capsys, tmp_path, stores):
    g, c, ix = stores
    forbid = tmp_path / "forbid.txt"
    forbid.write_text("PRJ-1\n")
    saved = tmp_path / "saved.jsonl"
    rc1, _, rep1 = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c), "--forbid", str(forbid),
                       "--save-graph", str(saved))
    assert SECRET not in saved.read_text() and "queue log" not in saved.read_text()
    rc2, out2, rep2 = run(capsys, tmp_path, "--graph", str(saved), "--corpus", str(c), "--forbid", str(forbid))
    assert rc1 == rc2 == 3
    assert [(r["kind"], r["equal"], r["graph"]) for r in rep1["rows"]] == \
        [(r["kind"], r["equal"], r["graph"]) for r in rep2["rows"]]
    assert rep2["forbid"][0]["graph_records_text"] == 1
    assert rep2["rows"][0]["in_file"] is None or rep2["rows"][0]["in_file"] == 0
    # a saved graph without its texts cannot say "in file": the column shows "-"
    assert "| - |" in out2


def test_compops_v6_layout(capsys, tmp_path):
    sha = "b" * 40
    recs = [("jira:PROJ-1", "jira_issue", "cms-compops.jira", "ticket body\n"),
            ("doc:repo:src/a.py", "document", "repo.doc-corpus", "x = 1\n"),
            ("doc:repo:guide.pdf", "document", "repo.doc-corpus", "pdf text\n"),
            ("documentation_page:w1", "documentation_page", "cms-compops.docsite", "page text\n")]
    g = tmp_path / "graph.jsonl"
    with g.open("w") as f:
        for nid, kind, source, text in recs:
            url = "https://docs.example/p" if kind == "documentation_page" else None
            f.write(json.dumps({"node_id": nid, "kind": kind, "source": source, "text": text, "url": url}) + "\n")
        f.write(json.dumps({"node_id": f"commit:repo:{sha}", "kind": "git_commit", "source": "repo.git-history",
                            "text": card("A\tb.py\nM\ta.py")}) + "\n")
        for rel in ("CMSSW_1_0_0", "CMSSW_1_0_1"):
            f.write(json.dumps({"node_id": f"cmssw_release:{rel}", "kind": "cmssw_release",
                                "source": "cms-compops.cmssw", "text": rel}) + "\n")
        f.write(json.dumps({"node_id": "repo:repo", "kind": "repo", "source": "x", "has_text": False}) + "\n")
    c = tmp_path / "corpus_handmade"
    files = {"tickets/ticket_PROJ-1.txt": "header: PROJ-1\nticket body\r\n", "code/repo/src/a.py": "x = 1\n",
             "code/repo/guide.pdf.txt": "pdf text\n", "commits/repo/" + sha + ".txt": card("M\ta.py\nA\tb.py"),
             "cmssw/releases.map.txt": "CMSSW_1_0_0\n", "web/docs.example/p.txt": "page text\n"}
    for rel, text in files.items():
        (c / rel).parent.mkdir(parents=True, exist_ok=True)
        (c / rel).write_bytes(text.encode())
    tsv = ["path\turl\ttitle\ttype"] + [f"{rel}\t{'https://docs.example/p' if rel.startswith('web') else ''}\tt\tx"
                                        for rel in files]
    (c / "_index.tsv").write_text("\n".join(tsv) + "\n")
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c), "--layout", "compops-v6")
    assert rc == 1  # the CMSSW list is one file for two records; the ticket file wraps its text
    assert row(rep, "jira_issue", "cms-compops.jira")["in_file"] == 1
    assert row(rep, "document", "repo.doc-corpus")["equal"] == 2
    assert row(rep, "documentation_page", "cms-compops.docsite")["equal"] == 1
    r = row(rep, "git_commit", "repo.git-history")  # the same card, changed files in another order
    assert (r["graph"], r["folder"], r["equal"]) == (1, 1, 1)
    assert r["equal_detail"] == {"equal but for the order of changed files": 1}
    r = row(rep, "cmssw_release", "cms-compops.cmssw")
    assert (r["graph"], r["folder"], r["missing"], r["extra"]) == (2, 1, 2, 1)
    assert rep["folder"]["lines_files"]["cmssw/releases.map.txt"]["records_that_are_lines_of_the_file"] == 1
    assert "holds the whole kind cmssw_release: 1 of 2" in out
    with pytest.raises(SystemExit, match="--layout compops-v6"):
        pc.main(["--graph", str(g), "--corpus", str(c), "--quiet"])


def test_npy_shape_reads_the_header_only(tmp_path):
    p = tmp_path / "v.npy"
    np.save(p, np.zeros((3, 7), dtype=np.float32))
    assert pc.npy_shape(p) == ((3, 7), "<f4")


def test_term_rules():
    assert pc.term_pattern("PROJ-12").search("see proj-12.") is not None
    assert pc.term_pattern("PROJ-12").search("see PROJ-123") is None
    assert pc.term_pattern("https://x.example/a/").search("at https://x.example/a/b") is not None
    assert pc.term_label("PROJ-12", 1) == "PROJ-12"
    assert pc.term_label("Transfers stuck at a site", 4) == "#4"


def test_commit_card_layout():
    c = {"repo": "repo", "sha": "c" * 40, "authored_at": "2026-01-02", "committed_at": "2026-01-03",
         "subject": "fix it", "body": "why\n\nmore"}
    text = pc.commit_card(c, ("Ann", "a@example.org"), [(1, "p2"), (0, "p1")],
                          [("z.py", "modified"), ("a.py", "added"), ("a.py", "deleted"), ("q.py", "renamed")])
    assert text.split("\n") == [
        "Repository: repo", "Commit: " + "c" * 40, "Parents: p1 p2", "Author: Ann <a@example.org>",
        "Authored: 2026-01-02", "Committed: 2026-01-03", "Subject: fix it", "Message:", "why", "", "more",
        "Changed files:", "A\ta.py", "D\ta.py", "M\tz.py", "R\tq.py", ""]
    bare = pc.commit_card({"sha": "d" * 40, "subject": None}, ("", ""), [], [])
    assert "Message:" not in bare and "Author:  <>" in bare and "Subject: \n" in bare
    # the order of changed-file lines is not compared; everything else is
    swapped = text.replace("A\ta.py\nD", "D\ta.py\nA")
    a, b = pc.canonical(pc.normalize(text), "git_commit"), pc.canonical(pc.normalize(swapped), "git_commit")
    assert a == b and pc.canonical("x\n", "document") == "x\n"


def test_record_with_empty_text_is_not_a_record(capsys, tmp_path):
    recs = RECORDS + [("doc:repo:src/__init__.py", "document", "repo.doc-corpus", " \n\n")]
    g = make_graph(tmp_path, recs)
    c = make_folder(tmp_path)  # the exporter writes no file for it
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c))
    assert rc == 0, out
    assert row(rep, "document", "repo.doc-corpus")["graph"] == 1
    assert rep["graph"]["nodes_without_text_view"] == {"document": 1, "git_commit": 1}


def test_lines_differ_buckets():
    assert pc.lines_differ("a\nb\n", "a\nc\n") == "1 line differs"
    assert pc.lines_differ("a\n", "a\nb\nc\n") == "2-10 lines differ"
    assert pc.lines_differ("\n".join(map(str, range(20))), "x") == "more than 10 lines differ"


def test_long_chunks_warn(capsys, tmp_path, stores):
    g, c, ix = stores
    con = sqlite3.connect(ix / "chunks.sqlite")
    con.execute("UPDATE chunks SET text = text || text WHERE id = 0")  # now longer than 1,000 characters
    con.commit()
    con.close()
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c), "--index", str(ix), "--no-index-sha")
    assert rep["index"]["chunks"]["longer_than_chunk_chars"] == 1
    assert "1 of " in out and "chunks are longer than the index's 1000 characters" in out


def test_export_json_of_corpus_from_graph(capsys, tmp_path, stores):
    g, c, _ = stores
    kinds = {"jira_issue": {"sources": {"acme.jira": {"records": 2, "files": 2}}},
             "document": {"sources": {"repo.doc-corpus": {"records": 1, "files": 1}}},
             "documentation_page": {"sources": {"acme.docsite": {"records": 1, "files": 2}}}}
    (c / "_export.json").write_text(json.dumps({"generation_id": "g1", "complete": False, "kinds": kinds,
                                                "tool": "corpus_from_graph.py", "tool_version": "1"}))
    rc, out, rep = run(capsys, tmp_path, "--graph", str(g), "--corpus", str(c))
    assert rc == 0  # warnings only
    probs = rep["folder"]["export_json_problems"]
    assert "the export did not say it is complete" in probs
    assert any("1 kind/source pairs (e.g. documentation_page/acme.docsite)" in p for p in probs)
    assert rep["folder"]["export_json"]["tool"] == "corpus_from_graph.py"
