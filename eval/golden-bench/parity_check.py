"""Parity check: does the corpus folder hold exactly the graph's text, does the vector index hold exactly the folder,
and does any store hold a forbidden source?

    python3 parity_check.py --graph okg:DEPLOYMENT[@GENERATION] --corpus DIR [--index DIR] [--forbid FILE] [--json OUT]
    python3 parity_check.py --graph GRAPH.jsonl --corpus DIR ...       # a graph saved with --save-graph (or a test's)

Prints one markdown table (kind x source), a second one with --forbid, and a short verdict. Never prints document
text, names, emails or ticket contents: counts, kinds, sources, ids and paths only (every id list is cut at
ID_CAP, also in --json). A --forbid term that is not a ticket key or a URL is shown as `#<line>`, never as text.

The three stores (the corpus folder spec, shared with corpus_from_graph.py)
--------------------------------------------------------------------------
* Graph: every record with text, by three rules (the exporter's):
  - view: a record a document_chunk reaches (member_of / contains): OKG's whole-record text, as
    inspect(target={"kind":"text"}) serves it. Read in this process with OKG's own functions (`open_session`,
    `record_text._read_document`, `record_text.chain_segments`: chunk order, overlap trim, separators, and a line
    break before a piece that does not run on), about 500 records a second; the fallback `--text-read cli` reads
    `okg inspect texts -` (about 20 a second; it joins pieces without those line breaks: 4 of 200 sampled
    documents differed).
  - node_text: the kinds of --node-text-kinds (default cmssw_release): the node's own `text` attribute.
  - commit_card: every git_commit as its card (`commit_card`, the layout of the paper's CompOps corpus): attrs,
    author node, parents, changed files. Changed-file lines are compared as a set (`canonical`).
  A record whose text is empty after normalizing has no text. Listings, node texts, cards and the forbid scan of
  node attrs are SQL on okg's Chronos checkout of one generation (`ChronosGraphStore.checkout_generation(...).query`,
  the read path leakage.py uses): one query each, where paged `okg filter` calls would take hours. Needs the okg
  package: run with the okg venv's Python, or pass --okg-python (or set OKG_PYTHON) and this script runs itself
  there. The database comes from OKG_DSN (never printed).
* Corpus folder: one UTF-8 `.txt` file per graph record with text, at `<kind>/<source>/<safe id>.txt`, and at the
  root `_index.tsv` (path, node_id, kind, source, url, title, sha256; tab-separated) and `_export.json`. Files are
  matched to graph records by `_index.tsv`'s node_id. `--layout compops-v6` matches a folder not made by the
  exporter (the paper's hand-made CompOps corpus: tickets/ticket_<KEY>.txt, code/<repo>/<path>,
  commits/<repo>/<sha>.txt, cmssw/releases.map.txt, web|sso/<host>/<path>.txt with an `_index.tsv` of path, url, title, type) by natural key:
  ticket key, repo + path, repo + sha, URL; its one CMSSW file for a whole kind is checked line by line (a note).
* Vector index: an index folder of corpus_index.py (index.json, chunks.sqlite, vectors.f32.npy), read-only.

Text is compared normalized (the spec's sha256 rule): \\r\\n and \\r become \\n, trailing white space is stripped per
line, and the text ends in exactly one \\n. Index chunks are compared to their file with all white space removed
(chunkers drop white space at chunk edges): a file's chunks, in order, must spell the file.

Table columns (one row per kind x source; files are put on the row of the graph record they match, else on the row
their path or _index.tsv says)
-------------
graph          records with text in the graph
folder         files in the folder
equal          files whose text equals their record's text
in file        not equal, but the record's whole text is inside the file (a header or wrapper around it)
missing        records with text and no file
extra          files with no record with text (also a second file for one record)
no view        of `extra`: files whose record is in the graph but has no text by these rules
indexed        files with at least one chunk in the index
no chunks      files with no chunk
chunk!=file    indexed files whose chunks (white space removed, in order) do not spell the file
orphan chunks  chunks whose path is not a file of the folder

Verdict: "parity OK" only when, for every row, graph = folder with nothing missing or extra, at least 99.9% of the
records are text-equal, no orphan chunks, the index's recorded corpus digest equals the folder's
(corpus_index.corpus_digest), at least 99.9% of the indexed files are chunk-equal, and the index is the paper's
(Qwen/Qwen3-Embedding-4B at the pinned revision and dimensions, 1,000-character chunks, no overlap). Anything else
is listed. Warnings (files without chunks, _index.tsv disagreements, unread texts) do not fail it.
`--forbid FILE`: one string per line (ticket keys, URLs, subjects); each is searched case-insensitively as a fixed
string whose alphanumeric ends do not run on into a letter or digit (PROJ-12 does not hit PROJ-123), in the
graph's record texts, in the graph's node ids and attrs (as leakage.py scans them), in the folder's files and in the
index's chunks (their text or their path: a shell finds a ticket's file by its name); the table counts records, nodes,
files and chunks hit.

Exit code: 0 parity OK and no forbid hit, 1 parity not OK, 3 parity OK but a forbid term hit, 2 usage error.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import queue
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

#: What the paper's vector index must be (qwen3_embed.py holds the model pin).
EXPECTED_CHUNK_CHARS = 1000
EXPECTED_OVERLAP = 0
#: Share of records (text) and of indexed files (chunks) that must be equal.
EQUAL_MIN = 0.999
#: Most ids or paths in any one list, on stdout and in --json.
ID_CAP = 20
#: Root files of a corpus folder that are about the folder, not records (still in the corpus digest).
META_FILES = ("_index.tsv", "_export.json")
SPEC_TSV_COLUMNS = ("path", "node_id", "kind", "source", "url", "title", "sha256")
GRAPH_SCHEMA = "okg-parity-graph/1"
#: `okg inspect texts -` takes at most 10,000 ids per command (okg's MAX_TEXTS_STDIN_IDS); smaller batches spread
#: the work over the workers and show progress.
TEXT_BATCH_IDS = 2000
#: The text view's page budget: okg takes 4,096 to 262,144.
TEXT_MAX_BYTES = 262144
LOOKUP_BATCH = 5000
CHUNK_SUBTYPE = "document_chunk"
#: Records without chunk text that the exporter writes all the same (corpus_from_graph.py, as the paper's CompOps
#: corpus does): a commit as its card (`commit_card`), and the kinds whose own `text` attribute is what an agent reads.
COMMIT_KIND = "git_commit"
AUTHOR_KIND = "git_author"
DEFAULT_NODE_TEXT_KINDS = ("cmssw_release",)
CHANGE_LETTER = {"added": "A", "modified": "M", "deleted": "D", "renamed": "R", "copied": "C", "type_changed": "T"}
#: How a record's text is made, per rule (printed in the verdict's notes).
RULES = {"view": "OKG text view (chain_segments)", "node_text": "node text attribute", "commit_card": "commit card",
         "given": "as given"}
LAYOUTS = ("spec", "compops-v6")
_WS = re.compile(r"\s+")
_KEY_TERM = re.compile(r"^[A-Za-z][A-Za-z0-9_]*-\d+$")
_URL_TERM = re.compile(r"^[a-z][a-z0-9+.-]*://\S+$", re.I)
_SECRETS = re.compile(r"(postgres(?:ql)?://\S+|password\s*=\s*\S+)", re.I)

COLUMNS = (("graph", "graph"), ("folder", "folder"), ("equal", "equal"), ("in_file", "in file"),
           ("missing", "missing"), ("extra", "extra"), ("no_view", "no view"), ("indexed", "indexed"),
           ("no_chunks", "no chunks"), ("chunk_differs", "chunk!=file"), ("orphan_chunks", "orphan chunks"))


# ---- text rules ---------------------------------------------------------------------------------------------

def normalize(text: str) -> str:
    """The spec's normal form: \\r\\n and \\r -> \\n, trailing white space (str.rstrip) stripped per line, exactly one
    final \\n; "" when nothing is left (such a record has no text, and the exporter writes no file for it)."""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    out = "\n".join(line.rstrip() for line in t.split("\n")).rstrip("\n")
    return out + "\n" if out else ""


def text_sha256(text: str) -> str:
    """sha256 of the normalized text's UTF-8 bytes (the `sha256` column of the spec's _index.tsv)."""
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def canonical(norm: str, kind: str) -> str:
    """What is compared for a kind: the normalized text, except that a commit card's changed-file lines are compared
    as a set (their order is a rendering choice: by path in the exporter, by git in the CompOps corpus)."""
    if kind != COMMIT_KIND or "\nChanged files:\n" not in norm:
        return norm
    head, files = norm.split("\nChanged files:\n", 1)
    return head + "\nChanged files:\n" + "\n".join(sorted(x for x in files.split("\n") if x)) + "\n"


def compared_sha(text: str, kind: str) -> tuple[str, str]:
    """(sha256 of the compared form, sha256 of the normalized text)."""
    norm = normalize(text)
    return _sha(canonical(norm, kind)), _sha(norm)


def commit_card(c: dict[str, Any], author: tuple[str, str], parents: list[tuple[int, str]],
                changes: list[tuple[str, str]]) -> str:
    """A commit as the corpus holds it (the CompOps corpus, corpus_from_graph.COMMIT_LAYOUT), from the graph: the
    commit's attrs, its author node (attrs.author), its parents (derives_from, parent_index order) and its changed
    files (affects: change type, path)."""
    def v(k: str) -> str:
        return "" if c.get(k) is None else str(c[k])

    lines = [f"Repository: {v('repo')}", f"Commit: {v('sha')}",
             "Parents: " + " ".join(sha for _, sha in sorted(parents)), f"Author: {author[0]} <{author[1]}>",
             f"Authored: {v('authored_at')}", f"Committed: {v('committed_at')}", f"Subject: {v('subject')}"]
    if v("body"):
        lines += ["Message:", v("body")]
    lines.append("Changed files:")
    lines += sorted(f"{CHANGE_LETTER.get(t, t or '?')}\t{p}" for p, t in changes)
    return "\n".join(lines) + "\n"


def squash(text: str) -> str:
    """The text without any white space: what a file's chunks must spell."""
    return _WS.sub("", text)


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _decode(raw: bytes) -> tuple[str, bool]:
    try:
        return raw.decode("utf-8"), True
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace"), False


def _mask(s: str) -> str:
    return _SECRETS.sub("<masked>", s)


def _cap(items: Iterable[str]) -> list[str]:
    return sorted(items)[:ID_CAP]


# ---- forbid terms -------------------------------------------------------------------------------------------

@dataclass
class Forbid:
    terms: list[str]
    labels: list[str]
    patterns: list[re.Pattern]
    sha256: str

    def hits(self, text: str) -> set[int]:
        return {i for i, p in enumerate(self.patterns) if p.search(text)}


def term_pattern(term: str) -> re.Pattern:
    """Case-insensitive fixed string; an alphanumeric end may not run on into a letter or digit."""
    head = r"(?<![0-9A-Za-z])" if term[:1].isalnum() else ""
    tail = r"(?![0-9A-Za-z])" if term[-1:].isalnum() else ""
    return re.compile(head + re.escape(term) + tail, re.I)


def term_label(term: str, line: int) -> str:
    """The term itself when it is a ticket key or a URL; else only its line number (a subject is ticket content)."""
    if (_KEY_TERM.match(term) or _URL_TERM.match(term)) and "|" not in term:
        return term
    return f"#{line}"


def load_forbid(path: str | None) -> Forbid | None:
    if not path:
        return None
    raw = Path(path).read_bytes()
    terms, labels = [], []
    for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        t = line.strip()
        if t and not t.startswith("#"):
            terms.append(t)
            labels.append(term_label(t, n))
    if not terms:
        raise SystemExit(f"--forbid {path}: no terms")
    return Forbid(terms, labels, [term_pattern(t) for t in terms], hashlib.sha256(raw).hexdigest())


# ---- the corpus folder --------------------------------------------------------------------------------------

@dataclass(slots=True)
class FileEntry:
    rel: str
    keys: list[tuple[str, str]]  # candidates, first match wins: ("node", id) | ("url", url) | ("subtype", name)
    kind: str  # declared (path or _index.tsv); the matched record's kind wins
    source: str
    tsv_sha: str | None = None
    sha: str = ""  # compared form (`canonical`, by the declared kind)
    sha_plain: str = ""  # normalized text (the _index.tsv sha256)
    squashed: str = ""  # text without white space
    chars: int = 0
    utf8: bool = True
    node: str | None = None  # the record with text it matches
    view_less: tuple[str, str] | None = None  # (kind, source) of a matched record without text
    view_less_id: str | None = None
    status: str = ""  # equal | in_file | differ | extra
    detail: str = ""
    chunks: int = 0
    chunk_status: str = ""  # equal | not_in_file | differs | unchecked
    duplicate: bool = False
    lines_kind: str | None = None  # this file holds every record of a kind, one per line


def _read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    csv.field_size_limit(1 << 30)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def spec_declared(rel: str) -> tuple[str, str]:
    parts = rel.split("/")
    return (parts[0], parts[1]) if len(parts) >= 3 else ("?", "?")


def compops_v6_declared(rel: str, url: str | None = None) -> tuple[list[tuple[str, str]], str, str]:
    """The paper's hand-made CompOps corpus (the shell setup's files): natural keys of one path, and its kind and
    source by layout."""
    parts = rel.split("/")
    top = parts[0]
    if top == "tickets" and len(parts) == 2 and parts[1].startswith("ticket_") and parts[1].endswith(".txt"):
        return [("node", "jira:" + parts[1][len("ticket_"):-len(".txt")])], "jira_issue", "cms-compops.jira"
    if top == "code" and len(parts) >= 3:
        repo, path = parts[1], "/".join(parts[2:])
        keys = [("node", f"doc:{repo}:{path}")]
        if path.endswith(".txt"):  # a PDF's text is code/<repo>/<path>.pdf.txt
            keys.append(("node", f"doc:{repo}:{path[:-4]}"))
        return keys, "document", f"{repo}.doc-corpus"
    if top == "commits" and len(parts) == 3 and parts[2].endswith(".txt"):
        return [("node", f"commit:{parts[1]}:{parts[2][:-4]}")], "git_commit", "?"
    if top == "cmssw":
        return [("subtype", "cmssw_release")], "cmssw_release", "?"
    if top in ("web", "sso"):
        return ([("url", url)] if url else []), "documentation_page", "cms-compops.docsite"
    return [], "?", top


def load_folder(root: Path, layout: str) -> tuple[list[FileEntry], dict[str, Any]]:
    """Every file of the folder (meta files aside) with its match keys; problems of _index.tsv by count."""
    import corpus_index as ci

    files = [f for f in ci.corpus_files(root) if f not in META_FILES]
    tsv = root / "_index.tsv"
    info: dict[str, Any] = {"layout": layout, "files": len(files), "index_tsv": tsv.is_file(),
                            "export_json": (root / "_export.json").is_file()}
    rows: dict[str, dict[str, str]] = {}
    if tsv.is_file():
        cols, listed = _read_tsv(tsv)
        info["index_tsv_columns"] = cols
        if layout == "spec" and "node_id" not in cols:
            raise SystemExit(f"{tsv}: no node_id column (columns {cols}); a folder not made by the exporter needs "
                             f"--layout {LAYOUTS[1]}")
        for r in listed:
            rows[r.get("path", "")] = r
    elif layout == "spec":
        raise SystemExit(f"{root}: no _index.tsv; a folder not made by the exporter needs --layout {LAYOUTS[1]}")
    present = set(files)
    info["tsv_rows"] = len(rows)
    info["tsv_listed_not_in_folder"] = len([p for p in rows if p not in present])
    info["tsv_listed_not_in_folder_paths"] = _cap(p for p in rows if p not in present)
    unlisted = [f for f in files if f not in rows]
    info["files_not_in_tsv"] = len(unlisted)
    info["files_not_in_tsv_paths"] = _cap(unlisted)
    entries = []
    for rel in files:
        r = rows.get(rel)
        if layout == "spec":
            kind, source = spec_declared(rel)
            keys: list[tuple[str, str]] = []
            if r is not None:
                kind, source = r.get("kind") or kind, r.get("source") or source
                if r.get("node_id"):
                    keys = [("node", r["node_id"])]
            entries.append(FileEntry(rel, keys, kind, source, tsv_sha=(r or {}).get("sha256") or None))
        else:
            keys, kind, source = compops_v6_declared(rel, (r or {}).get("url"))
            entries.append(FileEntry(rel, keys, kind, source))
    return entries, info


def scan_files(root: Path, entries: list[FileEntry], forbid: Forbid | None,
               progress: Callable[[str], None]) -> tuple[dict[int, list[str]], dict[int, int]]:
    """Pass 1: each file's normalized and squashed sha256, and the forbid terms in its text or its path (a shell
    finds a ticket's file by its name). Returns the hits per term, and how many of them are by path alone."""
    hits: dict[int, list[str]] = {}
    by_path_only: dict[int, int] = {}
    t0 = time.time()
    for n, e in enumerate(entries, 1):
        text, e.utf8 = _decode((root / e.rel).read_bytes())
        e.chars = len(text)
        e.sha, e.sha_plain = compared_sha(text, e.kind)
        e.squashed = _sha(squash(text))
        if forbid is not None:
            in_text = forbid.hits(text)
            for i in in_text | forbid.hits(e.rel):
                hits.setdefault(i, []).append(e.rel)
                if i not in in_text:
                    by_path_only[i] = by_path_only.get(i, 0) + 1
        if n % 20000 == 0:
            progress(f"folder: {n:,} of {len(entries):,} files read ({time.time() - t0:.0f} s)")
    return hits, by_path_only


# ---- the graph ----------------------------------------------------------------------------------------------

@dataclass(slots=True)
class GraphRecord:
    node_id: str
    kind: str
    source: str
    url: str | None = None
    has_text: bool = True
    sha: str | None = None  # compared form (`canonical`)
    sha_plain: str | None = None
    chars: int = 0
    rule: str = "view"  # view | node_text | commit_card | given (a test's text)
    coverage: str | None = None
    state: str = ""  # delivered | refused | cut | not_delivered (a live read); "" before it is read
    forbid: set[int] = field(default_factory=set)


class JsonlGraph:
    """A graph saved by --save-graph, or a test's: one JSON object per line. A record line holds node_id, kind,
    source, optional url and rule, and `text` (its text) or `sha256` (compared form) and `sha256_plain` (normalized);
    `has_text: false` marks a node without text. An optional first line {"_meta": {...}} carries generation,
    `inventory` ([kind, source, count] of every node) and the forbid file's sha256 its records' `forbid` lists were
    made with."""

    def __init__(self, path: Path):
        self.label = f"file {path.name}"
        self.path = path
        self.meta: dict[str, Any] = {}
        self.records: dict[str, GraphRecord] = {}
        self.view_less: dict[str, tuple[str, str]] = {}
        self.texts: dict[str, str] = {}
        self.inventory: dict[tuple[str, str], int] = {}
        self.forbid_ok = False

    @property
    def generation(self) -> str | None:
        return self.meta.get("generation")

    def enumerate(self, forbid: Forbid | None) -> None:
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                o = json.loads(line)
                if "_meta" in o:
                    self.meta = o["_meta"]
                    continue
                kind, source = o.get("kind") or "?", o.get("source") or "?"
                if o.get("has_text", True) is False:
                    self.view_less[o["node_id"]] = (kind, source)
                    continue
                r = GraphRecord(o["node_id"], kind, source, url=o.get("url"), coverage=o.get("coverage"),
                                state=o.get("state", "delivered"),
                                rule=o.get("rule") or ("given" if "text" in o else "view"))
                if isinstance(o.get("text"), str):
                    self.texts[r.node_id] = o["text"]
                else:
                    r.sha, r.sha_plain, r.chars = o.get("sha256"), o.get("sha256_plain"), int(o.get("chars") or 0)
                    r.forbid = set(o.get("forbid") or [])
                self.records[r.node_id] = r
        inv = self.meta.get("inventory")
        if inv:
            self.inventory = {(k, s): int(n) for k, s, n in inv}
        else:  # a test's graph: its own lines are every node
            for r in self.records.values():
                self.inventory[(r.kind, r.source)] = self.inventory.get((r.kind, r.source), 0) + 1
            for kind, source in self.view_less.values():
                self.inventory[(kind, source)] = self.inventory.get((kind, source), 0) + 1
        # stored forbid hits are only valid for the forbid file they were made with
        self.forbid_ok = forbid is not None and (bool(self.texts) or self.meta.get("forbid_sha256") == forbid.sha256)

    def lookup(self, ids: Iterable[str]) -> dict[str, tuple[str, str]]:
        return {i: self.view_less[i] for i in ids if i in self.view_less}

    def read_texts(self, on_text: Callable[[GraphRecord, str | None], None], progress) -> None:
        for r in self.records.values():
            on_text(r, self.texts.get(r.node_id))

    def forbid_nodes(self, forbid: Forbid) -> list[dict[str, Any]] | None:
        return None


class OkgGraph:
    """A live OKG deployment, read-only. Listings, commit cards, node texts and the forbid scan: SQL on the Chronos
    checkout of one generation (as leakage.py reads). Record texts: OKG's own whole-record read in this process
    (`open_session`, `record_text._read_document`, `record_text.chain_segments`: the text `inspect` kind text
    serves, about 500 records a second), or `okg inspect texts -` (`--text-read cli`, the fallback when this okg
    build lacks those functions: about 20 a second, and it joins a record's pieces without OKG's line breaks)."""

    def __init__(self, deployment: str, generation: str | None, *, node_text_kinds: Iterable[str] = (),
                 commit_cards: bool = True, text_read: str = "auto", okg_bin: str = "okg", workers: int = 2,
                 max_bytes: int = TEXT_MAX_BYTES):
        if not os.environ.get("OKG_DSN"):
            raise SystemExit("--graph okg:...: set OKG_DSN (it is never printed)")
        self.deployment, self._generation = deployment, generation
        self.node_text_kinds = tuple(k for k in node_text_kinds if k)
        self.commit_cards, self.text_read = commit_cards, text_read
        self.okg_bin, self.workers, self.max_bytes = okg_bin, max(1, workers), max_bytes
        self.label = f"okg {deployment}"
        self.records: dict[str, GraphRecord] = {}
        self.inventory: dict[tuple[str, str], int] = {}
        self.forbid_ok = True
        self.meta: dict[str, Any] = {}
        #: Failed reads (masked, cut); their records count as not delivered.
        self.read_errors: list[str] = []
        self._attr_texts: dict[str, str] = {}
        self._api: tuple | None = None

    # -- OKG access

    def _open_api(self):
        """The in-process read (conn, session, checkout, record_text module), or None for the CLI read."""
        if self._api is not None or self.text_read == "cli":
            return self._api
        try:
            import inspect as _inspect

            import psycopg
            from okg.substrate.mcp import record_text as rt
            from okg.substrate.mcp.session import open_session

            want = {"location", "given_node_id", "classify_trust", "graph"}
            if not want <= set(_inspect.signature(rt._read_document).parameters) or not hasattr(rt, "chain_segments"):
                raise ImportError("this okg build's record_text has no _read_document(..., graph) / chain_segments")
        except ImportError as exc:
            if self.text_read == "okg-api":
                raise SystemExit(f"--text-read okg-api: {exc}")
            self.text_read = "cli"
            return None
        conn = psycopg.connect(os.environ["OKG_DSN"], autocommit=True)
        session = open_session(conn, deployment_name=self.deployment, requested_generation=self._generation)
        self._generation = session.generation_id
        self._api = (conn, session, rt._checkout(conn, session), rt)
        self.text_read = "okg-api"
        return self._api

    def close(self) -> None:
        if self._api is not None:
            self._api[0].close()
            self._api = None

    @property
    def generation(self) -> str:
        if self._generation is None:
            self._open_api()
        if self._generation is None:
            out = self._okg(["inspect", "--json", "--deployment", self.deployment, "--args",
                             json.dumps({"target": {"kind": "graph"}})])
            payload = json.loads(out)
            self._generation = payload.get("pinned_generation_id") or payload.get("generation_id")
            if not self._generation:
                raise SystemExit("okg inspect graph: no generation in the reply")
        return self._generation

    def _okg(self, argv: list[str], stdin: str | None = None) -> str:
        p = subprocess.run([self.okg_bin, *argv], input=stdin, capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            raise SystemExit(f"okg {argv[0]} failed (rc {p.returncode}): {_mask(p.stderr[-600:] or p.stdout[-600:])}")
        return p.stdout

    def _query(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        from okg.substrate.graph_store import ChronosGraphStore

        store = ChronosGraphStore.connect(os.environ["OKG_DSN"], ensure_schema=False)
        try:
            return store.checkout_generation(self.generation).query(sql, params)
        finally:
            store.close()

    # -- what has text

    def enumerate(self, forbid: Forbid | None) -> None:
        for r in self._query("SELECT subtype, source, count(*) AS n FROM okg.graph_nodes GROUP BY 1, 2", {}):
            self.inventory[(r["subtype"], r["source"] or "?")] = int(r["n"])
        url = "coalesce(p.attrs->>'citation_url', p.attrs->>'url')"
        for r in self._query(
                f"SELECT p.node_id, p.subtype, p.source, {url} AS url FROM okg.graph_nodes p "
                "WHERE p.subtype <> %(chunk)s AND p.node_id IN ("
                " SELECT e.src FROM okg.graph_edges e JOIN okg.graph_nodes c ON c.node_id = e.dst"
                "  WHERE e.edge_type = 'contains' AND c.subtype = %(chunk)s"
                " UNION SELECT e.dst FROM okg.graph_edges e JOIN okg.graph_nodes c ON c.node_id = e.src"
                "  WHERE e.edge_type = 'member_of' AND c.subtype = %(chunk)s)", {"chunk": CHUNK_SUBTYPE}):
            self.records[r["node_id"]] = GraphRecord(r["node_id"], r["subtype"], r["source"] or "?", url=r["url"])
        if self.node_text_kinds:
            for r in self._query(f"SELECT p.node_id, p.subtype, p.source, {url} AS url, p.attrs->>'text' AS t "
                                 "FROM okg.graph_nodes p WHERE p.subtype = ANY(%(k)s)",
                                 {"k": list(self.node_text_kinds)}):
                if r["node_id"] not in self.records:
                    self.records[r["node_id"]] = GraphRecord(r["node_id"], r["subtype"], r["source"] or "?",
                                                             url=r["url"], rule="node_text")
                    self._attr_texts[r["node_id"]] = r["t"] or ""
        if self.commit_cards:
            self._commit_cards(url)
        self.meta = {"deployment": self.deployment, "generation": self.generation}

    def _commit_cards(self, url: str) -> None:
        k = {"k": COMMIT_KIND, "a": AUTHOR_KIND}
        authors = {r["node_id"]: (r["n"] or "", r["e"] or "") for r in self._query(
            "SELECT node_id, attrs->>'display_name' AS n, attrs->>'email' AS e FROM okg.graph_nodes "
            "WHERE subtype = %(a)s", k)}
        parents: dict[str, list[tuple[int, str]]] = {}
        for r in self._query("SELECT e.src, e.dst, e.attrs->>'parent_index' AS i FROM okg.graph_edges e "
                             "JOIN okg.graph_nodes c ON c.node_id = e.src "
                             "WHERE e.edge_type = 'derives_from' AND c.subtype = %(k)s", k):
            i = int(r["i"]) if str(r["i"] or "").isdigit() else 1 << 30
            parents.setdefault(r["src"], []).append((i, r["dst"].rsplit(":", 1)[-1]))
        changes: dict[str, list[tuple[str, str]]] = {}
        for r in self._query("SELECT e.src, e.dst, e.attrs->>'change_type' AS t FROM okg.graph_edges e "
                             "JOIN okg.graph_nodes c ON c.node_id = e.src "
                             "WHERE e.edge_type = 'affects' AND c.subtype = %(k)s", k):
            parts = r["dst"].split(":", 2)  # file:<repo>:<path>
            changes.setdefault(r["src"], []).append((parts[2] if len(parts) == 3 else r["dst"], r["t"]))
        for r in self._query(
                f"SELECT p.node_id, p.source, {url} AS url, p.attrs->>'repo' AS repo, p.attrs->>'commit_sha' AS sha, "
                "p.attrs->>'author' AS author, p.attrs->>'authored_at' AS authored_at, "
                "p.attrs->>'committed_at' AS committed_at, p.attrs->>'message_subject' AS subject, "
                "p.attrs->>'message_body' AS body FROM okg.graph_nodes p WHERE p.subtype = %(k)s", k):
            nid = r["node_id"]
            if nid in self.records:
                continue
            self.records[nid] = GraphRecord(nid, COMMIT_KIND, r["source"] or "?", url=r["url"], rule="commit_card")
            self._attr_texts[nid] = commit_card(r, authors.get(r["author"] or "", ("", "")), parents.get(nid, []),
                                                changes.get(nid, []))

    def lookup(self, ids: Iterable[str]) -> dict[str, tuple[str, str]]:
        ids = sorted(set(ids))
        out: dict[str, tuple[str, str]] = {}
        for a in range(0, len(ids), LOOKUP_BATCH):
            for r in self._query("SELECT node_id, subtype, source FROM okg.graph_nodes WHERE node_id = ANY(%(ids)s)",
                                 {"ids": ids[a:a + LOOKUP_BATCH]}):
                out[r["node_id"]] = (r["subtype"], r["source"] or "?")
        return out

    # -- the texts

    def read_texts(self, on_text: Callable[[GraphRecord, str | None], None], progress) -> None:
        for nid in list(self._attr_texts):
            r = self.records[nid]
            r.state = "delivered"
            on_text(r, self._attr_texts.pop(nid))
        view = sorted(nid for nid, r in self.records.items() if r.rule == "view")
        if self._open_api() is not None:
            self._read_api(view, on_text, progress)
        else:
            progress("graph: okg's in-process read is not available here; reading through `okg inspect texts -`")
            self._read_cli(view, on_text, progress)
        if self.read_errors:
            progress(f"graph: {len(self.read_errors)} read error(s); those records count as not delivered")

    def _read_api(self, ids: list[str], on_text, progress) -> None:
        from okg.substrate.errors import NodeNotFound

        t0 = time.time()
        for n, nid in enumerate(ids, 1):
            conn, session, checkout, rt = self._api
            r = self.records[nid]
            try:
                doc, _ = rt._read_document(conn, session, nid, location=None, given_node_id=None,
                                           classify_trust=False, graph=checkout)
                text = rt.chain_segments(doc.segments).text
                r.state, r.coverage = "delivered", doc.coverage
            except NodeNotFound:
                r.state, text = "not_delivered", None
            except Exception as exc:  # noqa: BLE001 - counted and reported, never the text
                r.state, text = "refused", None
                if len(self.read_errors) < ID_CAP:
                    self.read_errors.append(f"{nid}: {type(exc).__name__}: {_mask(str(exc))[:200]}")
                if conn.closed:  # reopen once per broken connection
                    self._api = None
                    self._open_api()
            on_text(r, text)
            if n % 20000 == 0:
                progress(f"graph: {n:,} of {len(ids):,} texts read ({time.time() - t0:.0f} s)")

    def _texts_worker(self, batches: "queue.Queue[list[str] | None]", out: "queue.Queue", failures: list[str]) -> None:
        while True:
            batch = batches.get()
            if batch is None:
                out.put(None)
                return
            argv = [self.okg_bin, "inspect", "texts", "-", "--deployment", self.deployment,
                    "--generation-id", self.generation, "--max-bytes", str(self.max_bytes)]
            try:
                p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, encoding="utf-8")
                err: list[str] = []
                t = threading.Thread(target=lambda: err.append(p.stderr.read()), daemon=True)
                t.start()
                p.stdin.write("\n".join(batch) + "\n")
                p.stdin.close()
                for line in p.stdout:
                    if line.strip():
                        out.put(json.loads(line))
                rc = p.wait()
                t.join()
                if rc not in (0, 2):  # 2: a text was refused (its line says so)
                    failures.append(f"okg inspect texts rc {rc}: {_mask(''.join(err)[-400:])}")
            except Exception as exc:  # noqa: BLE001 - reported; the batch's ids count as not delivered
                failures.append(f"okg inspect texts: {type(exc).__name__}: {_mask(str(exc))[:300]}")
            out.put(("done", batch))

    def _read_cli(self, ids: list[str], on_text, progress) -> None:
        batches: "queue.Queue[list[str] | None]" = queue.Queue()
        for a in range(0, len(ids), TEXT_BATCH_IDS):
            batches.put(ids[a:a + TEXT_BATCH_IDS])
        for _ in range(self.workers):
            batches.put(None)
        out: queue.Queue = queue.Queue(maxsize=4000)
        failures: list[str] = []
        for _ in range(self.workers):
            threading.Thread(target=self._texts_worker, args=(batches, out, failures), daemon=True).start()
        running, seen, t0 = self.workers, set(), time.time()
        while running:
            item = out.get()
            if item is None:
                running -= 1
                continue
            if isinstance(item, tuple):  # a batch ended: ids it never printed were not delivered
                for nid in item[1]:
                    if nid not in seen and self.records[nid].state == "":
                        self.records[nid].state = "not_delivered"
                        on_text(self.records[nid], None)
                continue
            nid = item.get("requested_node_id") or item.get("node_id")
            r = self.records.get(nid)
            if r is None or nid in seen:
                continue
            seen.add(nid)
            r.state, r.coverage = item.get("state") or "", item.get("coverage")
            text = item.get("text") if r.state == "delivered" and isinstance(item.get("text"), str) else None
            on_text(r, text)
            if len(seen) % 5000 == 0:
                progress(f"graph: {len(seen):,} of {len(ids):,} texts read ({time.time() - t0:.0f} s)")
        self.read_errors.extend(failures[:ID_CAP])

    def forbid_nodes(self, forbid: Forbid) -> list[dict[str, Any]]:
        """Every node whose id or attrs hold a term (as leakage.py scans them): one scan, then the exact rule."""
        def like(t: str) -> str:
            return "%" + t.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"

        rows = self._query("SELECT node_id, subtype, node_id || ' ' || coalesce(attrs::text, '') AS t "
                           "FROM okg.graph_nodes WHERE lower(node_id || ' ' || coalesce(attrs::text, '')) "
                           "LIKE ANY(%(p)s)", {"p": [like(t) for t in forbid.terms]})
        res = [{"nodes": 0, "chunk_nodes": 0, "ids": set()} for _ in forbid.terms]
        for r in rows:
            for i in forbid.hits(r["t"]):
                res[i]["nodes"] += 1
                res[i]["chunk_nodes"] += r["subtype"] == CHUNK_SUBTYPE
                res[i]["ids"].add(r["node_id"])
        return res


def open_graph(spec: str, a: argparse.Namespace):
    if spec.startswith("okg:"):
        dep, _, gen = spec[4:].partition("@")
        if not dep:
            raise SystemExit("--graph okg:DEPLOYMENT[@GENERATION]")
        return OkgGraph(dep, gen or None, node_text_kinds=a.node_text_kinds.split(","),
                        commit_cards=not a.no_commit_cards, text_read=a.text_read,
                        okg_bin=a.okg_bin or _default_okg_bin(), workers=a.workers, max_bytes=a.max_bytes)
    path = Path(spec)
    if not path.is_file():
        raise SystemExit(f"--graph {spec}: not okg:DEPLOYMENT and not a file")
    return JsonlGraph(path)


def _default_okg_bin() -> str:
    near = Path(sys.executable).with_name("okg")
    return str(near) if near.is_file() else (shutil.which("okg") or "okg")


# ---- matching and comparing ---------------------------------------------------------------------------------

def match_files(entries: list[FileEntry], graph) -> dict[str, Any]:
    """Each file to the record with text it names; else to a node without a text view; else extra."""
    by_url: dict[str, list[str]] = {}
    for r in graph.records.values():
        if r.url:
            by_url.setdefault(r.url, []).append(r.node_id)
    taken: dict[str, str] = {}
    pending: dict[str, list[FileEntry]] = {}
    ambiguous_url = 0
    for e in entries:
        for kind, value in e.keys:
            nid = None
            if kind == "node" and value in graph.records:
                nid = value
            elif kind == "url":
                hit = by_url.get(value) or []
                ambiguous_url += len(hit) > 1
                nid = hit[0] if len(hit) == 1 else None
            if nid is not None:
                if nid in taken:
                    e.duplicate = True
                else:
                    taken[nid], e.node = e.rel, nid
                break
        if e.node is None and not e.duplicate:
            for kind, value in e.keys:
                if kind == "node":
                    pending.setdefault(value, []).append(e)
    found = graph.lookup(pending) if pending else {}
    for nid, kind_source in found.items():
        for e in pending[nid]:
            if e.view_less is None:
                e.view_less, e.view_less_id = kind_source, nid
    subtype_sources: dict[str, list[str]] = {}
    for (kind, source), n in graph.inventory.items():
        if n:
            subtype_sources.setdefault(kind, []).append(source)
    sources_with_text: dict[str, set[str]] = {}
    for r in graph.records.values():
        sources_with_text.setdefault(r.kind, set()).add(r.source)
    for e in entries:  # one file for a whole kind (CompOps' CMSSW release list): it is extra on that kind's row
        if e.node is None and e.view_less is None:
            for kind, value in e.keys:
                if kind != "subtype" or value not in subtype_sources:
                    continue
                if value in sources_with_text:  # the kind's records have text: compared line by line, as a note
                    srcs = sorted(sources_with_text[value])
                    e.lines_kind, e.kind, e.source = value, value, srcs[0] if len(srcs) == 1 else "*"
                else:
                    srcs = subtype_sources[value]
                    e.view_less = (value, srcs[0] if len(srcs) == 1 else "*")
                break
    return {"ambiguous_url_keys": ambiguous_url}


def lines_differ(a: str, b: str) -> str:
    """How many lines two texts differ in (as multisets of lines): a bucket name, never the lines."""
    ca, cb = Counter(a.split("\n")), Counter(b.split("\n"))
    n = max(sum((ca - cb).values()), sum((cb - ca).values()))
    return "1 line differs" if n <= 1 else "2-10 lines differ" if n <= 10 else "more than 10 lines differ"


def compare_texts(root: Path, entries: list[FileEntry], graph, forbid: Forbid | None,
                  progress: Callable[[str], None]) -> dict[str, Any]:
    """Pass 2: read every record's text; equal, or how it differs from its file. Returns, for a file that holds a
    whole kind one record per line (CompOps' CMSSW release list), how many of the kind's records are its lines."""
    by_node = {e.node: e for e in entries if e.node is not None}
    want_forbid = forbid is not None
    lines_files = {e.lines_kind: (e, set(normalize(_decode((root / e.rel).read_bytes())[0]).split("\n")))
                   for e in entries if e.lines_kind}
    lines_count: dict[str, list[int]] = {k: [0, 0] for k in lines_files}

    def on_text(r: GraphRecord, text: str | None) -> None:
        if text is not None:
            r.sha, r.sha_plain = compared_sha(text, r.kind)
            r.chars, r.has_text = len(text), bool(normalize(text))
            if want_forbid:
                r.forbid = forbid.hits(text)
            if r.kind in lines_count and r.has_text:
                lines_count[r.kind][0] += 1
                lines_count[r.kind][1] += all(x in lines_files[r.kind][1] for x in normalize(text).split("\n") if x)
        elif r.state in ("refused", "cut", "not_delivered"):
            r.sha = None
        elif r.sha is None and r.state == "delivered":  # served, but no text
            r.has_text = False
        e = by_node.get(r.node_id)
        if e is None or not r.has_text:
            return
        if r.sha is None:
            e.status, e.detail = "differ", f"graph text {r.state or 'unread'}"
            return
        file_text = None
        file_sha = e.sha
        if e.kind != r.kind:  # declared otherwise: compare in the record's kind's form
            file_text = _decode((root / e.rel).read_bytes())[0]
            file_sha = compared_sha(file_text, r.kind)[0]
        if r.sha == file_sha:
            e.status = "equal"
            if r.sha_plain and r.sha_plain != e.sha_plain:
                e.detail = "equal but for the order of changed files"
        elif text is None:
            e.status, e.detail = "differ", "differs (graph text not at hand)"
        else:
            g = normalize(text)
            f = normalize(file_text if file_text is not None else _decode((root / e.rel).read_bytes())[0])
            if g.strip() and g.strip() in f:
                e.status, e.detail = "in_file", "graph text inside the file"
            elif f.strip() and f.strip() in g:
                e.status, e.detail = "differ", "file inside the graph text"
            elif squash(g) == squash(f):
                e.status, e.detail = "differ", "equal but for white space"
            else:
                e.status, e.detail = "differ", lines_differ(canonical(g, r.kind), canonical(f, r.kind))

    graph.read_texts(on_text, progress)
    for e in entries:  # a record whose text came back empty is a record without text
        if e.node is not None:
            r = graph.records[e.node]
            if not r.has_text:
                e.view_less, e.view_less_id, e.node, e.status = (r.kind, r.source), r.node_id, None, ""
        if e.node is None:
            e.status = "extra"
    return {e.rel: {"kind": k, "records": lines_count[k][0], "records_that_are_lines_of_the_file": lines_count[k][1]}
            for k, (e, _) in lines_files.items()}


# ---- the index ----------------------------------------------------------------------------------------------

def npy_shape(path: Path) -> tuple[tuple[int, ...], str]:
    """Shape and dtype from a .npy header, without reading the array."""
    with path.open("rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError("not a .npy file")
        major = f.read(2)[0]
        n = int.from_bytes(f.read(2 if major == 1 else 4), "little")
        head = ast.literal_eval(f.read(n).decode("latin1"))
    return tuple(head["shape"]), str(head["descr"])


def check_index(index_dir: Path, corpus: Path, entries: list[FileEntry], forbid: Forbid | None, verify_sha: bool,
                declared: Callable[[str], tuple[str, str]], progress: Callable[[str], None]) -> dict[str, Any]:
    import corpus_index as ci
    import qwen3_embed

    meta = json.loads((index_dir / "index.json").read_text())
    res: dict[str, Any] = {"schema": meta.get("schema"), "complete": meta.get("complete"), "problems": [],
                           "flags": []}
    emb, chunker = meta.get("embedding") or {}, meta.get("chunker") or {}
    res["embedding"] = {k: emb.get(k) for k in ("model", "revision", "dimensions")}
    res["chunker"] = {k: chunker.get(k) for k in ("version", "chunk_chars", "overlap", "units", "embedded_text",
                                                   "offsets")}
    if emb.get("model") != qwen3_embed.MODEL:
        res["flags"].append(f"embedding model {emb.get('model')!r}: the paper's is {qwen3_embed.MODEL}")
    if emb.get("revision") != qwen3_embed.REVISION:
        res["flags"].append(f"embedding revision {str(emb.get('revision'))[:12]!r}: the paper pins "
                            f"{qwen3_embed.REVISION[:12]}")
    if emb.get("dimensions") != qwen3_embed.DIMENSIONS:
        res["flags"].append(f"embedding dimensions {emb.get('dimensions')}: the paper's are {qwen3_embed.DIMENSIONS}")
    if chunker.get("chunk_chars") != EXPECTED_CHUNK_CHARS or chunker.get("overlap") != EXPECTED_OVERLAP:
        res["flags"].append(f"chunker {chunker.get('chunk_chars')} characters, overlap {chunker.get('overlap')}: "
                            f"expected {EXPECTED_CHUNK_CHARS}, overlap {EXPECTED_OVERLAP}")
    if meta.get("schema") != ci.SCHEMA or not meta.get("complete"):
        res["problems"].append(f"index.json is not a complete {ci.SCHEMA} index")

    digest = ci.corpus_digest(corpus)
    rec = meta.get("corpus") or {}
    res["corpus_digest"] = {"index": rec.get("sha256"), "folder": digest["sha256"], "index_files": rec.get("files"),
                            "folder_files": digest["files"], "equal": rec.get("sha256") == digest["sha256"]}

    shape, dtype = npy_shape(index_dir / "vectors.f32.npy")
    res["vectors"] = {"shape": list(shape), "dtype": dtype}
    if verify_sha:
        bad = [name for name, want in (meta.get("files_sha256") or {}).items()
               if ci.file_sha256(index_dir / name) != want]
        res["files_sha256_verified"] = not bad
        if bad:
            res["problems"].append(f"{', '.join(bad)} differ from index.json's sha256")

    con = sqlite3.connect(f"file:{index_dir / 'chunks.sqlite'}?mode=ro", uri=True)
    try:
        n_chunks = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
        res["chunks"] = {"sqlite": n_chunks, "index_json": meta.get("chunks"),
                         "longest": con.execute("SELECT max(length(text)) FROM chunks").fetchone()[0],
                         "longer_than_chunk_chars": con.execute(
                             "SELECT count(*) FROM chunks WHERE length(text) > ?",
                             (chunker.get("chunk_chars") or EXPECTED_CHUNK_CHARS,)).fetchone()[0],
                         "overlapping_previous": con.execute(
                             "SELECT count(*) FROM (SELECT start, lag(end) OVER (PARTITION BY path, unit "
                             "ORDER BY start, id) AS pe FROM chunks) WHERE pe IS NOT NULL AND start < pe"
                         ).fetchone()[0]}
        if n_chunks != meta.get("chunks"):
            res["problems"].append(f"chunks.sqlite holds {n_chunks:,} chunks, index.json says {meta.get('chunks')}")
        if shape != (n_chunks, emb.get("dimensions")):
            res["problems"].append(f"vectors {shape} do not match {n_chunks:,} chunks x {emb.get('dimensions')}")
        if res["chunks"]["overlapping_previous"]:
            res["flags"].append(f"{res['chunks']['overlapping_previous']:,} chunks overlap the chunk before them")

        by_rel = {e.rel: e for e in entries}
        orphan: dict[tuple[str, str], list[int]] = {}
        orphan_paths: dict[tuple[str, str], set[str]] = {}
        forbid_chunks: dict[int, int] = {}
        forbid_paths: dict[int, set[str]] = {}
        forbid_path: list[Any] = [None, set()]  # the current path and the terms it holds
        cur_path, units, pieces, t0, n = None, set(), [], time.time(), 0

        def close(path: str | None) -> None:
            e = by_rel.get(path) if path is not None else None
            if e is None:
                return
            if units != {""}:
                e.chunk_status = "unchecked"  # a file of several documents (git-log, Jira JSON): not one text
            elif _sha("".join(pieces)) == e.squashed:
                e.chunk_status = "equal"
            else:
                body = squash(_decode((corpus / e.rel).read_bytes())[0])
                e.chunk_status = "not_in_file" if any(p and p not in body for p in pieces) else "differs"

        for path, unit, text in con.execute("SELECT path, unit, text FROM chunks ORDER BY path, unit, start, id"):
            n += 1
            if path != cur_path:
                close(cur_path)
                cur_path, units, pieces = path, set(), []
            e = by_rel.get(path)
            if e is None:
                key = declared(path)
                orphan.setdefault(key, [0])[0] += 1
                orphan_paths.setdefault(key, set()).add(path)
            else:
                e.chunks += 1
                units.add(unit)
                pieces.append(squash(text))
            if forbid is not None:
                if path != forbid_path[0]:
                    forbid_path[:] = [path, forbid.hits(path)]
                for i in forbid.hits(text) | forbid_path[1]:
                    forbid_chunks[i] = forbid_chunks.get(i, 0) + 1
                    forbid_paths.setdefault(i, set()).add(path)
            if n % 50000 == 0:
                progress(f"index: {n:,} of {n_chunks:,} chunks read ({time.time() - t0:.0f} s)")
        close(cur_path)
    finally:
        con.close()
    res["orphan_chunks"] = {f"{k}/{s}": {"chunks": v[0], "paths": len(orphan_paths[(k, s)]),
                                         "path_examples": _cap(orphan_paths[(k, s)])} for (k, s), v in orphan.items()}
    res["_orphan_rows"] = {k: v[0] for k, v in orphan.items()}
    res["_forbid"] = (forbid_chunks, forbid_paths)
    return res


# ---- the report ---------------------------------------------------------------------------------------------

def build_rows(entries: list[FileEntry], graph, orphan_rows: dict[tuple[str, str], int] | None,
               indexed: bool, texts_known: bool) -> dict[tuple[str, str], dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}

    def row(key: tuple[str, str]) -> dict[str, Any]:
        if key not in rows:
            rows[key] = {c: 0 for c, _ in COLUMNS} | {"lists": {}, "differ_detail": {}, "equal_detail": {}}
        return rows[key]

    def note(rw: dict[str, Any], name: str, item: str) -> None:
        lst = rw["lists"].setdefault(name, [])
        if len(lst) < ID_CAP:
            lst.append(item)

    matched = {e.node for e in entries if e.node is not None}
    for r in graph.records.values():
        if r.has_text:
            rw = row((r.kind, r.source))
            rw["graph"] += 1
            if r.node_id not in matched:
                rw["missing"] += 1
                note(rw, "missing", r.node_id)
    for e in entries:
        if e.node is not None:
            r = graph.records[e.node]
            key = (r.kind, r.source)
        elif e.view_less is not None:
            key = e.view_less
        else:
            key = (e.kind, e.source)
        rw = row(key)
        rw["folder"] += 1
        if e.status == "equal":
            rw["equal"] += 1
            if e.detail:
                rw["equal_detail"][e.detail] = rw["equal_detail"].get(e.detail, 0) + 1
        elif e.status == "in_file":
            rw["in_file"] += 1
            note(rw, "in_file", e.rel)
        elif e.status == "differ":
            rw["differ_detail"][e.detail] = rw["differ_detail"].get(e.detail, 0) + 1
            note(rw, "differ", e.rel)
        elif e.status == "extra":
            rw["extra"] += 1
            note(rw, "duplicate" if e.duplicate else "no_view" if e.view_less else "extra", e.rel)
            if e.view_less is not None:
                rw["no_view"] += 1
        if indexed:
            if e.chunks:
                rw["indexed"] += 1
                if e.chunk_status in ("not_in_file", "differs"):
                    rw["chunk_differs"] += 1
                    note(rw, "chunk_" + e.chunk_status, e.rel)
                elif e.chunk_status == "unchecked":
                    note(rw, "chunk_unchecked", e.rel)
            else:
                rw["no_chunks"] += 1
                note(rw, "no_chunks", e.rel)
    for key, n in (orphan_rows or {}).items():
        row(key)["orphan_chunks"] += n
    if not texts_known:
        for rw in rows.values():
            rw["in_file"] = None
    return dict(sorted(rows.items()))


def _fmt(v: Any) -> str:
    return "-" if v is None else f"{v:,}" if isinstance(v, int) else str(v)


def markdown_table(rows: dict[tuple[str, str], dict[str, Any]], indexed: bool) -> str:
    cols = [(c, h) for c, h in COLUMNS if indexed or c not in ("indexed", "no_chunks", "chunk_differs",
                                                               "orphan_chunks")]
    out = ["| kind | source | " + " | ".join(h for _, h in cols) + " |",
           "|---|---|" + "---:|" * len(cols)]
    total = {c: 0 for c, _ in cols}
    for (kind, source), rw in rows.items():
        out.append(f"| {kind} | {source} | " + " | ".join(_fmt(rw[c]) for c, _ in cols) + " |")
        for c, _ in cols:
            total[c] = None if rw[c] is None or total[c] is None else total[c] + rw[c]
    out.append("| **total** | | " + " | ".join(f"**{_fmt(total[c])}**" for c, _ in cols) + " |")
    return "\n".join(out)


def forbid_table(forbid: Forbid, graph_text: dict[int, int] | None, graph_nodes: list[dict] | None,
                 folder: dict[int, list[str]], chunks: dict[int, int] | None) -> str:
    out = ["| term | graph records (text) | graph nodes (ids, attrs) | folder files (text, path) | "
           "index chunks (text, path) |",
           "|---|---:|---:|---:|---:|"]
    for i, label in enumerate(forbid.labels):
        gt = "-" if graph_text is None else _fmt(graph_text.get(i, 0))
        gn = "-" if graph_nodes is None else _fmt(graph_nodes[i]["nodes"])
        ch = "-" if chunks is None else _fmt(chunks.get(i, 0))
        out.append(f"| {label} | {gt} | {gn} | {_fmt(len(folder.get(i, [])))} | {ch} |")
    return "\n".join(out)


def verdict(rows, graph, folder_info, idx, entries, forbid_hit_terms: int | None,
            graph_read_failures: dict[str, int]) -> tuple[bool, list[str], list[str], list[str]]:
    failed, warnings, notes = [], [], []
    bad_rows = [(k, rw) for k, rw in rows.items() if rw["graph"] != rw["folder"] or rw["missing"] or rw["extra"]]
    for (kind, source), rw in bad_rows[:ID_CAP]:
        failed.append(f"counts differ: {kind}/{source}: graph {rw['graph']:,}, folder {rw['folder']:,} "
                      f"(missing {rw['missing']:,}, extra {rw['extra']:,}"
                      + (f", of which {rw['no_view']:,} have no text view" if rw["no_view"] else "") + ")")
    if len(bad_rows) > ID_CAP:
        failed.append(f"... and {len(bad_rows) - ID_CAP} more rows whose counts differ")
    g_total = sum(rw["graph"] for rw in rows.values())
    equal = sum(rw["equal"] for rw in rows.values())
    share = equal / g_total if g_total else 0.0
    line = f"text equal: {equal:,} of {g_total:,} records ({100 * share:.2f}%)"
    (notes if share >= EQUAL_MIN and g_total else failed).append(line + ("" if share >= EQUAL_MIN and g_total else
                                                                          f", below {100 * EQUAL_MIN:.1f}%"))
    for state, n in sorted(graph_read_failures.items()):
        warnings.append(f"{n:,} graph texts {state} (counted as not equal)")
    for err in getattr(graph, "read_errors", [])[:3]:
        warnings.append(err[:300])
    if idx is not None:
        cd = idx["corpus_digest"]
        if not cd["equal"]:
            failed.append(f"corpus digest: index {str(cd['index'])[:12]} ({_fmt(cd['index_files'])} files) != folder "
                          f"{cd['folder'][:12]} ({cd['folder_files']:,} files)")
        n_orphan = sum(idx["_orphan_rows"].values())
        if n_orphan:
            failed.append(f"orphan chunks: {n_orphan:,} chunks name a path that is not in the folder")
        n_indexed = sum(1 for e in entries if e.chunks)
        n_ck = sum(1 for e in entries if e.chunks and e.chunk_status in ("not_in_file", "differs"))
        n_not_in = sum(1 for e in entries if e.chunks and e.chunk_status == "not_in_file")
        line = (f"chunks spell their file: {n_indexed - n_ck:,} of {n_indexed:,} indexed files"
                + (f" ({n_not_in:,} hold a chunk whose text is not in the file)" if n_not_in else ""))
        (failed if n_indexed and n_ck > (1 - EQUAL_MIN) * n_indexed else notes).append(line)
        failed.extend(idx["problems"])
        failed.extend("index: " + f for f in idx["flags"])
        n_none = sum(1 for e in entries if not e.chunks)
        if n_none:
            warnings.append(f"{n_none:,} folder files have no chunk in the index")
        long_n = idx["chunks"]["longer_than_chunk_chars"]
        if long_n:
            warnings.append(f"{long_n:,} of {idx['chunks']['sqlite']:,} chunks are longer than the index's "
                            f"{idx['chunker'].get('chunk_chars')} characters (longest {idx['chunks']['longest']:,})")
        n_unchecked = sum(1 for e in entries if e.chunk_status == "unchecked")
        if n_unchecked:
            warnings.append(f"{n_unchecked:,} indexed files hold several documents: chunks not compared")
    else:
        notes.append("no --index: the vector index was not checked")
    if folder_info.get("tsv_listed_not_in_folder"):
        warnings.append(f"_index.tsv lists {folder_info['tsv_listed_not_in_folder']:,} paths that are not files")
    if folder_info.get("files_not_in_tsv") and folder_info.get("index_tsv"):
        warnings.append(f"{folder_info['files_not_in_tsv']:,} files are not in _index.tsv")
    if folder_info.get("tsv_sha_differs"):
        warnings.append(f"_index.tsv sha256 differs from the file's normalized text for "
                        f"{folder_info['tsv_sha_differs']:,} files")
    if folder_info.get("declared_differs"):
        warnings.append(f"_index.tsv kind/source differs from the graph record's for "
                        f"{folder_info['declared_differs']:,} files")
    if folder_info.get("not_utf8"):
        warnings.append(f"{folder_info['not_utf8']:,} files are not valid UTF-8")
    for k in ("export_json_problems",):
        for p in folder_info.get(k) or []:
            warnings.append("_export.json: " + p)
    view_less = graph_view_less(graph)
    if view_less:
        top = ", ".join(f"{k} {n:,}" for k, n in sorted(view_less.items(), key=lambda x: -x[1])[:6])
        notes.append(f"graph nodes without text (not compared): {top}"
                     + (" ..." if len(view_less) > 6 else ""))
    if forbid_hit_terms is not None:
        notes.append("forbid: no term found in any store" if not forbid_hit_terms else
                     f"forbid: {forbid_hit_terms} term(s) found in at least one store (table above)")
    return not failed, failed, warnings, notes


def text_rules(graph) -> dict[str, list[str]]:
    """Which rule made the text of each kind's records (RULES)."""
    out: dict[str, set[str]] = {}
    for r in graph.records.values():
        if r.has_text:
            out.setdefault(r.rule, set()).add(r.kind)
    return {rule: sorted(kinds) for rule, kinds in sorted(out.items())}


def graph_view_less(graph) -> dict[str, int]:
    """Nodes per kind without text (document chunks aside): what the comparison does not see."""
    with_text: dict[str, int] = {}
    for r in graph.records.values():
        if r.has_text:
            with_text[r.kind] = with_text.get(r.kind, 0) + 1
    per_kind: dict[str, int] = {}
    for (kind, _source), n in graph.inventory.items():
        per_kind[kind] = per_kind.get(kind, 0) + n
    return {k: n - with_text.get(k, 0) for k, n in per_kind.items()
            if k != CHUNK_SUBTYPE and n - with_text.get(k, 0) > 0}


def check_export_json(root: Path, entries: list[FileEntry], graph) -> list[str]:
    """_export.json's generation and per kind/source counts against the graph and the folder (best effort: the
    exporter's field names are read loosely)."""
    p = root / "_export.json"
    if not p.is_file():
        return []
    try:
        ex = json.loads(p.read_text())
    except ValueError:
        return ["not valid JSON"]
    out = []
    gen = ex.get("generation") or ex.get("generation_id")
    if gen and graph.generation and gen != graph.generation:
        out.append(f"exported from generation {str(gen)[-25:]}, the graph read is {str(graph.generation)[-25:]}")
    if ex.get("complete") is not True:
        out.append("the export did not say it is complete")
    counts = ex.get("counts")
    flat: dict[str, int] = {}
    kinds = ex.get("kinds")
    if counts is None and isinstance(kinds, dict):  # corpus_from_graph.py: {kind: {sources: {source: {files}}}}
        for kind, v in kinds.items():
            for source, c in ((v or {}).get("sources") or {}).items() if isinstance(v, dict) else ():
                if isinstance(c, dict) and isinstance(c.get("files"), int):
                    flat[f"{kind}/{source}"] = c["files"]
    elif isinstance(counts, dict):  # {kind: {source: n}} or {"kind/source": n}
        for k, v in counts.items():
            if isinstance(v, dict):
                flat.update({f"{k}/{s}": n for s, n in v.items() if isinstance(n, int)})
            elif isinstance(v, int) and "/" in k:
                flat[k] = v
    elif isinstance(counts, list):  # [{kind, source, files|count|n}]
        for c in counts:
            if isinstance(c, dict) and "kind" in c and "source" in c:
                n = next((c[k] for k in ("files", "count", "n", "records") if isinstance(c.get(k), int)), None)
                if n is not None:
                    flat[f"{c['kind']}/{c['source']}"] = n
    if flat:
        folder: dict[str, int] = {}
        for e in entries:
            folder[f"{e.kind}/{e.source}"] = folder.get(f"{e.kind}/{e.source}", 0) + 1
        diff = sorted(k for k in set(flat) | set(folder) if flat.get(k, 0) != folder.get(k, 0))
        if diff:
            out.append(f"its counts differ from the folder's files for {len(diff)} kind/source pairs "
                       f"(e.g. {', '.join(diff[:3])})")
    elif counts is not None or kinds is not None:
        out.append("its counts per kind/source were not read (unknown shape)")
    return out


def export_meta(root: Path) -> dict[str, Any] | None:
    """What _export.json says about itself (versions, generation, complete), for --json."""
    p = root / "_export.json"
    try:
        ex = json.loads(p.read_text()) if p.is_file() else None
    except ValueError:
        return None
    if not isinstance(ex, dict):
        return None
    return {k: ex.get(k) for k in ("tool", "tool_version", "okg_version", "deployment", "generation_id",
                                   "generation", "exported_at", "complete") if k in ex}


# ---- main ---------------------------------------------------------------------------------------------------

def _okg_importable() -> bool:
    try:
        import okg.substrate.graph_store  # noqa: F401
        return True
    except ImportError:
        return False


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--graph", required=True, help="okg:DEPLOYMENT[@GENERATION] (OKG_DSN in the environment), or a "
                                                  "graph JSONL file (--save-graph's, or a test's)")
    p.add_argument("--corpus", required=True, help="the corpus folder")
    p.add_argument("--index", help="the vector index folder (corpus_index.py format)")
    p.add_argument("--forbid", help="one forbidden string per line (ticket keys, URLs, subjects)")
    p.add_argument("--json", help="write the details here (counts, ids and paths; no text)")
    p.add_argument("--layout", choices=LAYOUTS, default="spec",
                   help="spec: _index.tsv with node_id (default); compops-v6: the paper's CompOps corpus layout, "
                        "by natural key")
    p.add_argument("--save-graph", help="also write what was read of the graph (hashes, no text) as JSONL, to "
                                        "reuse with --graph FILE")
    p.add_argument("--node-text-kinds", default=",".join(DEFAULT_NODE_TEXT_KINDS),
                   help="kinds whose own `text` attribute is their text (comma-separated; default %(default)s, as "
                        "corpus_from_graph.py; '' for none)")
    p.add_argument("--no-commit-cards", action="store_true",
                   help="do not compare commits (by default each git_commit is its card, as corpus_from_graph.py)")
    p.add_argument("--text-read", choices=("auto", "okg-api", "cli"), default="auto",
                   help="how record texts are read: okg's in-process read (auto when available) or `okg inspect "
                        "texts -`")
    p.add_argument("--okg-bin", help="the okg command (default: next to this Python, else on PATH)")
    p.add_argument("--okg-python", default=os.environ.get("OKG_PYTHON"),
                   help="Python of the okg install, used when this one cannot import okg (default $OKG_PYTHON)")
    p.add_argument("--workers", type=int, default=2, help="`okg inspect texts` commands at once (default 2)")
    p.add_argument("--max-bytes", type=int, default=TEXT_MAX_BYTES, help="text view page size (4096..262144)")
    p.add_argument("--no-index-sha", action="store_true", help="skip hashing chunks.sqlite and vectors.f32.npy")
    p.add_argument("--quiet", action="store_true", help="no progress lines on stderr")
    a = p.parse_args(argv)

    if a.graph.startswith("okg:") and not _okg_importable():
        if not a.okg_python:
            raise SystemExit("--graph okg:...: this Python cannot import okg; run with the okg venv's Python or "
                             "pass --okg-python")
        if os.environ.get("PARITY_CHECK_REEXEC"):
            raise SystemExit(f"--okg-python {a.okg_python} cannot import okg either")
        env = dict(os.environ, PARITY_CHECK_REEXEC="1")
        return subprocess.run([a.okg_python, str(Path(__file__).resolve()), *(argv if argv is not None
                                                                                else sys.argv[1:])], env=env).returncode

    def progress(msg: str) -> None:
        if not a.quiet:
            print(f"[parity {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)

    corpus = Path(a.corpus)
    if not corpus.is_dir():
        raise SystemExit(f"--corpus {a.corpus}: not a folder")
    index_dir = Path(a.index) if a.index else None
    if index_dir is not None and not (index_dir / "index.json").is_file():
        raise SystemExit(f"--index {a.index}: no index.json")
    forbid = load_forbid(a.forbid)
    t0 = time.time()

    entries, folder_info = load_folder(corpus, a.layout)
    progress(f"folder: {len(entries):,} files ({a.layout} layout)")
    folder_forbid, folder_forbid_path_only = scan_files(corpus, entries, forbid, progress)
    folder_info["not_utf8"] = sum(1 for e in entries if not e.utf8)
    folder_info["tsv_sha_differs"] = sum(1 for e in entries if e.tsv_sha and e.tsv_sha != e.sha_plain)
    folder_info["tsv_sha_differs_paths"] = _cap(e.rel for e in entries if e.tsv_sha and e.tsv_sha != e.sha_plain)

    graph = open_graph(a.graph, a)
    graph.enumerate(forbid)
    progress(f"graph: {len(graph.records):,} records ({graph.label}, generation {graph.generation})")
    match_info = match_files(entries, graph)
    progress(f"matched {sum(1 for e in entries if e.node):,} files to records; reading the graph's texts")
    texts_known = isinstance(graph, OkgGraph) or bool(getattr(graph, "texts", None))
    lines_files = compare_texts(corpus, entries, graph, forbid, progress)
    if hasattr(graph, "close"):
        graph.close()
    folder_info["lines_files"] = lines_files
    folder_info["declared_differs"] = sum(
        1 for e in entries if a.layout == "spec" and e.node
        and (graph.records[e.node].kind, graph.records[e.node].source) != (e.kind, e.source))
    folder_info["export_json_problems"] = check_export_json(corpus, entries, graph)
    folder_info["export_json"] = export_meta(corpus)
    read_failures: dict[str, int] = {}
    for r in graph.records.values():
        if r.state in ("refused", "cut", "not_delivered"):
            read_failures[r.state] = read_failures.get(r.state, 0) + 1

    graph_nodes = None
    if forbid is not None and isinstance(graph, OkgGraph):
        progress("forbid: scanning the graph's node ids and attrs")
        graph_nodes = graph.forbid_nodes(forbid)
    graph_text_hits = None
    if forbid is not None and graph.forbid_ok:
        graph_text_hits = {}
        for r in graph.records.values():
            for i in r.forbid:
                graph_text_hits[i] = graph_text_hits.get(i, 0) + 1

    idx = None
    declared = spec_declared if a.layout == "spec" else (lambda rel: compops_v6_declared(rel)[1:])
    if index_dir is not None:
        progress("index: checking")
        idx = check_index(index_dir, corpus, entries, forbid, not a.no_index_sha, declared, progress)

    rows = build_rows(entries, graph, idx["_orphan_rows"] if idx else None, idx is not None, texts_known)
    forbid_chunks = idx["_forbid"][0] if idx else None
    hit_terms = None
    if forbid is not None:
        hit_terms = sum(1 for i in range(len(forbid.terms))
                        if folder_forbid.get(i) or (graph_text_hits or {}).get(i)
                        or (graph_nodes and graph_nodes[i]["nodes"]) or (forbid_chunks or {}).get(i))
    ok, failed, warnings, notes = verdict(rows, graph, folder_info, idx, entries, hit_terms, read_failures)
    rules = text_rules(graph)
    notes.insert(0, "graph text: " + "; ".join(f"{RULES.get(rule, rule)} for {', '.join(kinds)}"
                                               for rule, kinds in rules.items())
                 + ("" if getattr(graph, "text_read", "okg-api") != "cli" else
                    " (read through `okg inspect texts -`: pieces joined without OKG's line breaks)"))
    for rel, lf in lines_files.items():
        notes.append(f"{rel} holds the whole kind {lf['kind']}: {lf['records_that_are_lines_of_the_file']:,} of "
                     f"{lf['records']:,} records' texts are lines of it")

    print(f"## Parity: {graph.label} (generation {graph.generation or '?'}) vs {corpus.name}"
          + (f" vs index {index_dir.name}" if index_dir else ""))
    print()
    print(markdown_table(rows, idx is not None))
    if forbid is not None:
        print()
        print(forbid_table(forbid, graph_text_hits, graph_nodes, folder_forbid, forbid_chunks))
    print()
    print("**parity OK**" if ok else "**parity NOT OK**")
    for line in failed:
        print(f"- FAILED: {line}")
    for line in warnings:
        print(f"- warning: {line}")
    for line in notes:
        print(f"- note: {line}")

    if a.json:
        out = {"tool": "parity_check.py", "schema": "okg-parity-check/1",
               "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0),
               "graph": {"source": graph.label, "generation": graph.generation,
                         "records_with_text": sum(1 for r in graph.records.values() if r.has_text),
                         "inventory": {f"{k}/{s}": n for (k, s), n in sorted(graph.inventory.items())},
                         "nodes_without_text_view": graph_view_less(graph), "read_failures": read_failures,
                         "read_errors": getattr(graph, "read_errors", []), "text_rules": rules,
                         "text_read": getattr(graph, "text_read", None)},
               "folder": folder_info | match_info, "layout": a.layout,
               "rows": [{"kind": k, "source": s} | rw for (k, s), rw in rows.items()],
               "index": None if idx is None else {k: v for k, v in idx.items() if not k.startswith("_")},
               "verdict": {"ok": ok, "failed": failed, "warnings": warnings, "notes": notes}}
        if forbid is not None:
            out["forbid"] = [{"term": label,
                              "graph_records_text": None if graph_text_hits is None else graph_text_hits.get(i, 0),
                              "graph_record_ids": None if graph_text_hits is None else
                              _cap(r.node_id for r in graph.records.values() if i in r.forbid),
                              "graph_nodes": None if graph_nodes is None else graph_nodes[i]["nodes"],
                              "graph_chunk_nodes": None if graph_nodes is None else graph_nodes[i]["chunk_nodes"],
                              "graph_node_ids": None if graph_nodes is None else _cap(graph_nodes[i]["ids"]),
                              "folder_files": len(folder_forbid.get(i, [])),
                              "folder_files_by_path_only": folder_forbid_path_only.get(i, 0),
                              "folder_paths": _cap(folder_forbid.get(i, [])),
                              "index_chunks": None if idx is None else forbid_chunks.get(i, 0),
                              "index_paths": None if idx is None else _cap(idx["_forbid"][1].get(i, set()))}
                             for i, label in enumerate(forbid.labels)]
        Path(a.json).write_text(json.dumps(out, indent=1, sort_keys=False) + "\n")
    if a.save_graph:
        with open(a.save_graph, "w", encoding="utf-8") as f:
            f.write(json.dumps({"_meta": {"schema": GRAPH_SCHEMA, "source": graph.label,
                                          "generation": graph.generation,
                                          "forbid_sha256": forbid.sha256 if forbid and graph.forbid_ok else None,
                                          "inventory": [[k, s, n] for (k, s), n in sorted(graph.inventory.items())]}})
                    + "\n")
            for r in graph.records.values():
                f.write(json.dumps({"node_id": r.node_id, "kind": r.kind, "source": r.source, "url": r.url,
                                    "rule": r.rule, "has_text": r.has_text, "sha256": r.sha,
                                    "sha256_plain": r.sha_plain, "chars": r.chars, "coverage": r.coverage,
                                    "state": r.state or "delivered", "forbid": sorted(r.forbid)}) + "\n")
            for e in entries:
                if e.view_less is not None and e.view_less_id:
                    f.write(json.dumps({"node_id": e.view_less_id, "kind": e.view_less[0],
                                        "source": e.view_less[1], "has_text": False}) + "\n")
    progress(f"done in {time.time() - t0:.0f} s")
    if not ok:
        return 1
    return 3 if hit_terms else 0


if __name__ == "__main__":
    sys.exit(main())
