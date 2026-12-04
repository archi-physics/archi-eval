#!/usr/bin/env python3
"""Export the text of an OKG graph as a corpus folder (one `.txt` per record) for corpus_index.py and our `bash`.

    python3 corpus_from_graph.py --okg-bin <okg venv>/bin/okg --deployment NAME --env-file ENV.sh --out DIR
    python3 corpus_from_graph.py ... --dry-run                 # records per kind and source; nothing written
    python3 corpus_from_graph.py ... --limit 20 --out DIR      # the first 20 records of each kind (a test)
    python3 corpus_from_graph.py --okg-url http://127.0.0.1:PORT/mcp --okg-token-file FILE --out DIR

Standard library only; any Python 3.9 or later runs it (the harness venv, the OKG venv or the system Python).

**How it reads the graph: through okg's own MCP read tools, never its tables.** By default it starts ONE
`okg mcp-serve --deployment NAME` (stdio) from the OKG venv, under `--env-file` (sourced by bash, for OKG_DSN and the
deployment folder; nothing of it is printed), and keeps `--workers` requests in flight on it (each okg server
claims a share of the host's Postgres connection budget, 37 connections for okg 0.4.0, so a second one may not
fit beside the servers of a run). With `--okg-url` it talks to a running server over streamable HTTP instead, as
the harness's graph setups do (`--okg-token-file`: the bearer token). Why not SQL: the
tables are named per generation and their layout changes between OKG versions, and the whole-record text is a rule
of its own (chunk order, overlap trim, separators, read filter); the MCP tools are the contract agents read, so the
folder holds exactly what the graph serves an agent, on any OKG version that serves these tools. The calls:

- `inspect(target={"kind":"graph"})`: the generation, the record kinds and their counts. Every later call names
  that generation (`generation_id`), so one export reads one graph version even if a new one is published.
- `filter` per kind, `order_by` node_id, 1,000 ids a page, the next page from the last id (`node_id` > last): a
  keyset walk, because `offset` stops at 10,000.
- Text kinds: `inspect(target={"kind":"texts"})`, 8 records a call, following `next` until each text is whole: the
  same read as `okg inspect texts -` and `inspect(target={"kind":"text"})`, OKG's whole-record text (a ticket is its
  fields, description and dated comments; a document its chunks in reading order, overlaps cut, separators put
  back). The pieces are joined as OKG's own `chain_segments` joins them: a piece that OKG puts on a new line (the
  `lines` the read reports) gets a line feed before it, unless its stored span starts exactly where the one before
  ends. An untrusted-source fence (`⟦UNTRUSTED_DATA ...⟧`) is taken off; the record is counted as `fenced`.
- `git_commit` (OKG's text read has no chunks for a commit; an agent reads its attributes and links) is written as
  the record card of the paper's CompOps corpus: `COMMIT_LAYOUT`, from the node's attributes, its author node
  (`git_author`, display name and e-mail), its parents (`derives_from`, in `parent_index` order) and its changed files
  (`affects`, change type and path, sorted by path). The links come from okg's `query` tool over its documented read
  views (`okg.v_edges`, `okg.v_nodes`; COMMIT_LINKS_SQL), 100 commits a call: the same rows as one `expand` per
  commit (checked on the paper's CompOps graph), 50 times faster. A server that serves no `query` gets one `expand`
  per commit.
- `--node-text-kinds` (default: cmssw_release): kinds whose records carry no chunk text but whose own `text`
  attribute is what an agent reads; the file is that attribute.
- Every other kind is left out and listed in the summary with its count: chunks (`document_chunk`, read through
  their record), derived records (symbols, references, mentions), and records whose text read serves another
  record (a `file:` node reads its `doc:` twin, which is exported under its own kind).

The folder (the CORPUS FOLDER SPEC shared with parity_check.py):

    <kind>/<source>/<safe id>.txt   one UTF-8 file per record with text, normalized (`normalize`): line ends
                                    \\r\\n and \\r -> \\n, trailing white space cut on every line, exactly one final
                                    \\n. A record whose text is empty after that gets no file (counted as `empty`).
    _index.tsv                      header row, then one row per file: path, node_id, kind, source, url, title,
                                    sha256 (of the file's bytes); tabs and line ends in a value become spaces.
    _export.json                    OKG version, generation id, deployment, counts per kind and source, export time,
                                    tool version; `complete: false` until the export ended.

`<safe id>` (`safe_path`): the node id, split at `:` and `/` into folders, each character outside
`[A-Za-z0-9._-]` replaced by `_`; an empty, `.` or `..` part becomes `_`, `_.`, `_..`. An id that needed a
replacement, or a part over 200 bytes (cut), gets `-<10 hex of sha256(node id)>` before `.txt`, and so does every id
whose path would collide with another's (or with another's folder). A collision left after that stops the export
before any text is read. Kind and source are cleaned the same way.

Privacy: the texts are private (names, tickets). Nothing here prints a text, a title or a name; the summary has
counts, kinds, sources and paths of folders only. `--out` inside a git work tree is refused; the folder is mode 700
and its files 600. A non-empty `--out` is refused; `--force` replaces it only when it holds `_export.json` (an
earlier export of this tool).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as _dt
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

TOOL_VERSION = "1"
SPEC = "okg-corpus-folder/1"
INDEX_NAME = "_index.tsv"
EXPORT_NAME = "_export.json"
INDEX_COLUMNS = ("path", "node_id", "kind", "source", "url", "title", "sha256")
#: Bytes of one path part, ".txt" and a hash suffix included.
SEGMENT_MAX = 200
HASH_CHARS = 10
SAFE_CHAR = re.compile(r"[^A-Za-z0-9._-]")
PAGE_LIMIT = 1000
MAX_BYTES = 262144
TEXTS_BATCH = 8
MAX_TEXT_PAGES = 1000
PROTOCOL = "2025-06-18"
RESULT_FORMAT_META = {"okg/result_format": "json"}
CALL_TIMEOUT_S = 600.0

#: Kinds never exported: a chunk is part of a record and is read through it.
SKIP_KINDS = frozenset({"document_chunk"})
COMMIT_KIND = "git_commit"
AUTHOR_KIND = "git_author"
DEFAULT_NODE_TEXT_KINDS = ("cmssw_release",)
#: A record's url and title in _index.tsv: the first of these attributes it has.
URL_KEYS = ("citation_url", "url", "html_url", "web_url")
TITLE_KEYS = ("title", "summary", "message_subject", "name", "label")
COMMIT_KEYS = ("repo", "commit_sha", "author", "authored_at", "committed_at", "message_subject", "message_body")
#: The commit card, line by line (as in the paper's CompOps vector store and shell corpus); `Message:` only with a
#: body.
COMMIT_LAYOUT = ("Repository: <repo>", "Commit: <sha>", "Parents: <parent shas, parent_index order>",
                 "Author: <author node display_name> <<e-mail>>", "Authored: <authored_at>",
                 "Committed: <committed_at>", "Subject: <message_subject>", "Message:", "<message_body>",
                 "Changed files:", "<A|M|D>\\t<path>, sorted by path")
#: Per-source counters in _export.json (`twin`, `refused`, `cut`: no file; the others mark a written file).
FLAG_NAMES = ("files", "empty", "bytes", "twin", "refused", "cut", "fenced", "redacted", "nul", "unencodable")
#: A commit's parents and changed files, many commits a call (okg's `query` views: one pinned generation, the
#: read filter applied). The same rows `expand` gives (checked on 60 commits of the CompOps graph); `path` is the file
#: record's own path, as expand's title.
COMMIT_LINKS_SQL = (
    "SELECT e.src, e.dst, e.edge_type, e.attrs->>'change_type' AS change_type, "
    "e.attrs->>'parent_index' AS parent_index, d.attrs->>'path' AS path "
    "FROM okg.v_edges e LEFT JOIN okg.v_nodes d ON d.node_id = e.dst "
    "WHERE e.src IN ({ids}) AND e.edge_type IN ('affects', 'derives_from') ORDER BY e.src, e.edge_type, e.dst")
COMMIT_BATCH = 100
CHANGE_LETTER = {"added": "A", "modified": "M", "deleted": "D", "renamed": "R", "copied": "C", "type_changed": "T"}
FENCE_PREFIX = "⟦UNTRUSTED_DATA"
FENCE_CLOSE = "⟦/UNTRUSTED_DATA⟧"
_FENCE_OPEN = re.compile(r"^⟦UNTRUSTED_DATA source=[^\r\n⟧]+⟧\n")
_SECRET = re.compile(r"(postgres(?:ql)?://)[^\s'\"]+|(password|passwd|token|secret)=\S+", re.I)


class ExportError(Exception):
    """The export cannot go on; the message names what and never holds a text."""


class ToolRefused(ExportError):
    def __init__(self, tool: str, code: str, message: str):
        super().__init__(f"{tool} refused: {code}: {message}"[:600])
        self.code = code


# ---- the folder's rules (shared with parity_check.py) ---------------------------------------------------------

def normalize(text: str) -> str:
    """The spec's normal form: \\r\\n and \\r -> \\n, trailing white space (str.rstrip) cut per line, exactly one
    final \\n; "" when nothing is left."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out = "\n".join(line.rstrip() for line in lines).rstrip("\n")
    return out + "\n" if out else ""


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean(part: str) -> tuple[str, bool]:
    c = SAFE_CHAR.sub("_", part)
    if c in ("", ".", ".."):
        c = "_" + c
    return c, c != part


def _cut(part: str, room: int) -> tuple[str, bool]:
    return (part, False) if len(part) <= room else (part[:room], True)


def clean_part(name: str) -> str:
    """A kind or source as one path part: cleaned, and with a hash when cleaning changed it or it is too long."""
    c, changed = _clean(name)
    if changed or len(c) > SEGMENT_MAX:
        tail = "-" + sha256_hex(name.encode("utf-8"))[:HASH_CHARS]
        c = c[:SEGMENT_MAX - len(tail)] + tail
    return c


def safe_path(kind: str, source: str, node_id: str, *, force_hash: bool = False) -> str:
    """`<kind>/<source>/<safe id>.txt` for one record (module docstring)."""
    parts, changed = [], force_hash
    for raw in re.split(r"[:/]", node_id):
        c, ch = _clean(raw)
        c, cut = _cut(c, SEGMENT_MAX)
        parts.append(c)
        changed = changed or ch or cut
    suffix = ".txt"
    if changed:
        suffix = "-" + sha256_hex(node_id.encode("utf-8"))[:HASH_CHARS] + ".txt"
    last, cut = _cut(parts[-1], SEGMENT_MAX - len(suffix))
    if cut and not changed:
        suffix = "-" + sha256_hex(node_id.encode("utf-8"))[:HASH_CHARS] + ".txt"
        last, _ = _cut(parts[-1], SEGMENT_MAX - len(suffix))
    parts[-1] = last + suffix
    return "/".join([clean_part(kind), clean_part(source)] + parts)


def check_rel_path(rel: str) -> None:
    """Refuse a path that is not relative, safe ASCII, or has a part over SEGMENT_MAX bytes."""
    if not rel or rel.startswith("/") or "\\" in rel:
        raise ExportError(f"unsafe path {rel!r}")
    for part in rel.split("/"):
        if part in ("", ".", "..") or SAFE_CHAR.search(part) or len(part.encode("ascii")) > SEGMENT_MAX:
            raise ExportError(f"unsafe path part in {rel!r}")


def assign_paths(records: list[dict]) -> dict[str, str]:
    """node_id -> path for every record; colliding ids (path vs path, or a file vs a folder) get the hash suffix.
    ExportError when a collision is left."""
    def build(hashed: set[str]) -> dict[str, str]:
        return {r["node_id"]: safe_path(r["kind"], r["source"], r["node_id"], force_hash=r["node_id"] in hashed)
                for r in records}

    def clashes(paths: dict[str, str]) -> set[str]:
        by_path = collections.defaultdict(list)
        for nid, p in paths.items():
            by_path[p].append(nid)
        bad = {nid for ids in by_path.values() if len(ids) > 1 for nid in ids}
        folders = {p.rsplit("/", i)[0] for p in paths.values() for i in range(1, p.count("/") + 1)}
        bad |= {nid for nid, p in paths.items() if p in folders}
        return bad

    seen = set()
    for r in records:
        if r["node_id"] in seen:
            raise ExportError(f"record listed twice: a {r['kind']} id")
        seen.add(r["node_id"])
    hashed: set[str] = set()
    paths = build(hashed)
    for _ in range(3):
        bad = clashes(paths)
        if not bad:
            for p in paths.values():
                check_rel_path(p)
            return paths
        if bad <= hashed:
            break
        hashed |= bad
        paths = build(hashed)
    raise ExportError(f"{len(clashes(paths))} records still collide after the hash suffix")


def unfence(text: str) -> tuple[str, bool]:
    """A served piece without OKG's untrusted-data fence (and its marker escapes), and whether it had one."""
    stripped = text.rstrip()
    if stripped.endswith(FENCE_CLOSE) and stripped.count(FENCE_CLOSE) == 1:
        m = _FENCE_OPEN.match(stripped)
        if m:
            body = stripped[m.end():-len(FENCE_CLOSE)]
            if body.endswith("\n"):
                body = body[:-1]
            body = body.replace("⟦ESCAPED_/UNTRUSTED_DATA⟧", FENCE_CLOSE).replace("⟦ESCAPED_UNTRUSTED_DATA",
                                                                                   FENCE_PREFIX)
            return body, True
    return text, False


def _exact(p: dict) -> bool:
    off, end = p.get("char_offset"), p.get("char_end")
    if not isinstance(off, int) or not isinstance(end, int):
        return False
    stored = len(p["text"]) + p.get("trimmed_chars", 0) - p.get("separator_before_chars", 0) \
        - p.get("separator_after_chars", 0)
    return end - off == stored


def _runs_on(prev: Optional[dict], cur: dict) -> bool:
    """OKG's `_runs_on`: `cur`'s stored span starts exactly where `prev`'s ends."""
    if prev is None or prev.get("redacted") or cur.get("redacted") or not (_exact(prev) and _exact(cur)):
        return False
    return cur["char_offset"] + cur.get("trimmed_chars", 0) == prev["char_end"]


def join_pieces(pieces: list[dict]) -> str:
    """One record's text from its served pieces, as OKG's chain_segments joins them (module docstring)."""
    out: list[str] = []
    prev: Optional[dict] = None
    ends_open = False
    for p in pieces:
        t = p["text"]
        if prev is not None and ends_open:
            pl, cl = prev.get("lines"), p.get("lines")
            if isinstance(pl, list) and isinstance(cl, list) and len(pl) == 2 and len(cl) == 2:
                new_line = cl[0] > pl[1]
            else:
                new_line = p.get("separator_before_chars", 0) == 0
            if new_line and not _runs_on(prev, p):
                out.append("\n")
        out.append(t)
        if t:
            ends_open = not t.endswith("\n")
        prev = p
    return "".join(out)


class TextAcc:
    """One record's text from the pages of a `texts` read (OKG's `_Text.take`: a piece that goes on where the
    piece before it was cut, in the same chunk, is one piece)."""

    def __init__(self, requested: str):
        self.requested = requested
        self.node_id = requested
        self.state = "deferred"
        self.pieces: list[dict] = []
        self.cut_open = False
        self.error: Optional[dict] = None
        self.redacted = False
        self.fenced = False

    def take(self, entry: dict) -> None:
        cut_before = self.cut_open
        if entry.get("segments"):
            self.cut_open = entry.get("state") == "partial"
        if isinstance(entry.get("state"), str):
            self.state = entry["state"]
        if isinstance(entry.get("node_id"), str):
            self.node_id = entry["node_id"]
        if isinstance(entry.get("error"), dict):
            self.error = entry["error"]
        for index, seg in enumerate(entry.get("segments") or []):
            if not isinstance(seg, dict):
                continue
            text, fenced = unfence(seg.get("text") if isinstance(seg.get("text"), str) else "")
            self.fenced = self.fenced or fenced
            self.redacted = self.redacted or bool(seg.get("redacted"))
            span = seg.get("text_range")
            start, end = (span[0], span[1]) if isinstance(span, list) and len(span) == 2 else (None, None)
            last = self.pieces[-1] if self.pieces else None
            if ((index > 0 or cut_before) and last is not None and seg.get("chunk_id") is not None
                    and last["chunk_id"] == seg.get("chunk_id") and last["_end"] is not None and start == last["_end"]):
                last["text"] += text
                last["_end"] = end
                for k in ("separator_after_chars",):
                    if k in seg:
                        last[k] = seg[k]
                if isinstance(seg.get("lines"), list) and isinstance(last.get("lines"), list):
                    last["lines"] = [last["lines"][0], seg["lines"][-1]]
                continue
            piece = {k: seg[k] for k in ("chunk_id", "char_offset", "char_end", "trimmed_chars",
                                          "separator_before_chars", "separator_after_chars", "lines", "redacted")
                     if k in seg}
            piece["text"], piece["_end"] = text, end
            self.pieces.append(piece)

    def text(self) -> str:
        return join_pieces(self.pieces)


def render_commit(attrs: dict, links: list[dict], authors: dict[str, tuple[str, str]]) -> str:
    """A commit's card (COMMIT_LAYOUT) from its attributes, its out-links and the author nodes."""
    def a(k: str) -> str:
        v = attrs.get(k)
        return "" if v is None else unfence(str(v))[0]

    parents = []
    changes = []
    for row in links:
        link = row.get("link") or {}
        la = link.get("attrs") or {}
        if link.get("edge_type") == "derives_from":
            idx = la.get("parent_index")
            parents.append((idx if isinstance(idx, int) else 1 << 30, row["node_id"].rsplit(":", 1)[-1]))
        elif link.get("edge_type") == "affects":
            path = row.get("title") or row["node_id"].split(":", 2)[-1]
            ct = la.get("change_type")
            changes.append((str(path), CHANGE_LETTER.get(ct, str(ct or "?"))))
    name, email = authors.get(a("author"), ("", ""))
    body = a("message_body")
    lines = [f"Repository: {a('repo')}", f"Commit: {a('commit_sha')}",
             "Parents: " + " ".join(sha for _, sha in sorted(parents)),
             f"Author: {name} <{email}>", f"Authored: {a('authored_at')}", f"Committed: {a('committed_at')}",
             f"Subject: {a('message_subject')}"]
    if body:
        lines += ["Message:", body]
    lines.append("Changed files:")
    order = "DAMRCT"
    lines += [f"{letter}\t{path}" for path, letter in
              sorted(changes, key=lambda c: (c[0], order.index(c[1]) if c[1] in order else 99, c[1]))]
    return "\n".join(lines) + "\n"


def tsv_value(v: Any) -> str:
    return "" if v is None else re.sub(r"[\t\r\n]", " ", str(v))


# ---- MCP transports -------------------------------------------------------------------------------------------

def _scrub(line: str) -> str:
    return _SECRET.sub(lambda m: (m.group(1) or (m.group(2) + "=")) + "<hidden>", line)


class _Mcp:
    """One MCP session; `call(tool, args)` returns the tool's JSON reply (dict) or raises ToolRefused."""
    server_version: str = ""

    def _request(self, method: str, params: dict) -> dict:
        raise NotImplementedError

    def _notify(self, method: str, params: dict) -> None:
        raise NotImplementedError

    def open(self) -> "_Mcp":
        res = self._request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                           "clientInfo": {"name": "corpus_from_graph", "version": TOOL_VERSION}})
        self.server_version = str((res.get("serverInfo") or {}).get("version") or "")
        self._notify("notifications/initialized", {})
        return self

    def call(self, tool: str, args: dict) -> dict:
        res = self._request("tools/call", {"name": tool, "arguments": args, "_meta": RESULT_FORMAT_META})
        payload = None
        for block in res.get("content") or []:
            if block.get("type") == "text":
                try:
                    payload = json.loads(block.get("text") or "")
                except ValueError:
                    payload = None
                break
        if payload is None and isinstance(res.get("structuredContent"), dict):
            payload = res["structuredContent"]
        if not isinstance(payload, dict):
            raise ExportError(f"{tool}: the server did not answer in JSON (okg/result_format)")
        if res.get("isError") or payload.get("status") == "refused":
            err = payload.get("error") if isinstance(payload.get("error"), dict) else {}
            raise ToolRefused(tool, str(err.get("code") or "error"), str(err.get("message") or payload)[:400])
        return payload

    def close(self) -> None:
        pass


class StdioMcp(_Mcp):
    """`okg mcp-serve --deployment NAME` on stdio, started under bash with the env file sourced. Thread-safe:
    requests from several threads are in flight at once (JSON-RPC ids), and the server runs them concurrently."""

    SCRIPT = (
        'if [ -n "$CFG_ENV_FILE" ]; then . "$CFG_ENV_FILE" || exit 97; fi\n'
        'if [ -n "$CFG_DSN_FILE" ]; then OKG_DSN="$(cat "$CFG_DSN_FILE")" || exit 97; export OKG_DSN; fi\n'
        'if [ -n "$CFG_CACHE" ]; then export XDG_CACHE_HOME="$CFG_CACHE"; fi\n'
        'if [ -n "$CFG_CWD" ]; then cd "$CFG_CWD" || exit 96;\n'
        'elif [ -n "$OKG_DEPLOYMENTS_DIR" ] && [ -d "$OKG_DEPLOYMENTS_DIR/$CFG_DEPLOYMENT" ]; then\n'
        '  cd "$OKG_DEPLOYMENTS_DIR/$CFG_DEPLOYMENT"; fi\n'
        'exec "$CFG_OKG" mcp-serve --deployment "$CFG_DEPLOYMENT"\n')

    def __init__(self, okg_bin: str, deployment: str, *, env_file: str = "", dsn_file: str = "", cwd: str = "",
                 cache_dir: str = "", timeout_s: float = CALL_TIMEOUT_S, argv: Optional[list[str]] = None):
        env = dict(os.environ, CFG_OKG=okg_bin, CFG_DEPLOYMENT=deployment, CFG_ENV_FILE=env_file,
                   CFG_DSN_FILE=dsn_file, CFG_CWD=cwd, CFG_CACHE=cache_dir)
        self.timeout_s = timeout_s
        self.p = subprocess.Popen(argv or ["bash", "-c", self.SCRIPT], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, env=env, cwd=tempfile.gettempdir())
        self.n = 0
        self.pending: dict[int, list] = {}
        self.ended = False
        self.tail: collections.deque = collections.deque(maxlen=20)
        self.wlock = threading.Lock()
        threading.Thread(target=self._drain, daemon=True).start()
        threading.Thread(target=self._read, daemon=True).start()

    def _drain(self) -> None:
        for raw in iter(self.p.stderr.readline, b""):
            self.tail.append(_scrub(raw.decode("utf-8", "replace").rstrip()[:300]))

    def _read(self) -> None:
        for line in iter(self.p.stdout.readline, b""):
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            slot = self.pending.get(msg.get("id")) if isinstance(msg, dict) else None
            if slot is not None:
                slot[1] = msg
                slot[0].set()
        self.ended = True
        for slot in list(self.pending.values()):
            slot[0].set()

    def _died(self, what: str) -> ExportError:
        try:
            self.p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        time.sleep(0.2)
        last = " | ".join(list(self.tail)[-5:])
        return ExportError(f"okg mcp-serve {what} (exit {self.p.poll()}); last stderr lines: {last}")

    def _send(self, msg: dict) -> None:
        try:
            self.p.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
            self.p.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            raise self._died("stopped") from None

    def _notify(self, method: str, params: dict) -> None:
        with self.wlock:
            self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _request(self, method: str, params: dict) -> dict:
        slot: list = [threading.Event(), None]
        with self.wlock:
            if self.ended:
                raise self._died("closed its output")
            self.n += 1
            rid = self.n
            self.pending[rid] = slot
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        try:
            if not slot[0].wait(self.timeout_s):
                raise ExportError(f"{method}: no answer in {self.timeout_s:.0f} s")
        finally:
            self.pending.pop(rid, None)
        msg = slot[1]
        if msg is None:
            raise self._died("closed its output")
        if "error" in msg:
            raise ExportError(f"{method}: JSON-RPC error {json.dumps(msg['error'])[:300]}")
        return msg.get("result") or {}

    def close(self) -> None:
        try:
            self.p.stdin.close()
            self.p.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()
            self.p.wait()


class HttpMcp(_Mcp):
    """A running okg server over streamable HTTP (the harness's --okg-url, --okg-token-file)."""

    def __init__(self, url: str, token: str, timeout_s: float = CALL_TIMEOUT_S):
        self.url, self.token, self.sid, self.n, self.timeout_s = url, token, None, 0, timeout_s

    def _post(self, msg: dict) -> list[dict]:
        headers = {"content-type": "application/json", "accept": "application/json, text/event-stream",
                   "mcp-protocol-version": PROTOCOL}
        if self.token:
            headers["authorization"] = "Bearer " + self.token
        if self.sid:
            headers["mcp-session-id"] = self.sid
        req = urllib.request.Request(self.url, data=json.dumps(msg).encode(), headers=headers, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout_s)
        except urllib.error.HTTPError as e:
            raise ExportError(f"the okg server answered HTTP {e.code}") from None
        except (urllib.error.URLError, OSError) as e:
            raise ExportError(f"cannot reach the okg server: {type(e).__name__}") from None
        self.sid = resp.headers.get("mcp-session-id") or self.sid
        body = resp.read().decode("utf-8", "replace")
        if "text/event-stream" in (resp.headers.get("content-type") or ""):
            out = []
            for line in body.splitlines():
                if line.startswith("data:"):
                    try:
                        out.append(json.loads(line[5:].strip()))
                    except ValueError:
                        pass
            return out
        return [json.loads(body)] if body.strip() else []

    def _notify(self, method: str, params: dict) -> None:
        self._post({"jsonrpc": "2.0", "method": method, "params": params})

    def _request(self, method: str, params: dict) -> dict:
        self.n += 1
        rid = self.n
        for m in self._post({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}):
            if m.get("id") == rid:
                if "error" in m:
                    raise ExportError(f"{method}: JSON-RPC error {json.dumps(m['error'])[:300]}")
                return m.get("result") or {}
        raise ExportError(f"no reply to {method}")


# ---- reading the graph ----------------------------------------------------------------------------------------

def _row_attr(row: dict, key: str) -> Any:
    if f"attrs_{key}" in row:
        return row[f"attrs_{key}"]
    attrs = row.get("attrs")
    return attrs.get(key) if isinstance(attrs, dict) else None


def _source(row: dict) -> Optional[str]:
    prov = row.get("provenance")
    if isinstance(prov, dict) and isinstance(prov.get("source"), str):
        return prov["source"]
    return row.get("source") if isinstance(row.get("source"), str) else None


class Graph:
    """The read calls of one export over one session (`call`), all at one generation."""

    def __init__(self, call: Callable[[str, dict], dict], generation: Optional[str] = None):
        self._call = call
        self.generation = generation
        self.use_lines = True
        self.use_query = True
        self.use_query_checked = False

    def call(self, tool: str, args: dict) -> dict:
        if self.generation and "next" not in args:
            args = dict(args, generation_id=self.generation)
        payload = self._call(tool, args)
        got = payload.get("pinned_generation_id") or payload.get("generation_id")
        if self.generation and got and got != self.generation:
            raise ExportError(f"{tool} read generation {got}, not {self.generation}")
        return payload

    def overview(self) -> dict:
        g = self._call("inspect", {"target": {"kind": "graph"}})
        self.generation = g.get("pinned_generation_id") or g.get("generation_id") or self.generation
        return g

    def list_kind(self, kind: str, fields: Iterable[str], *, limit: Optional[int] = None,
                  sources: Optional[list[str]] = None) -> Iterator[dict]:
        """Rows of one kind in node_id order: node_id, source and the attributes asked for (keyset pages)."""
        select = ["node_id", "subtype"] + [f"attrs.{f}" for f in fields]
        last, kept = None, 0
        while True:
            where: dict[str, Any] = {"type": kind}
            if last is not None:
                where["node_id"] = {"op": "gt", "value": last}
            page = self.call("filter", {"where": where, "order_by": "node_id", "limit": PAGE_LIMIT,
                                        "select": select, "max_bytes": MAX_BYTES})
            items = page.get("items") or []
            if not items:
                return
            for row in items:
                nid = row.get("node_id")
                if not isinstance(nid, str):
                    raise ExportError(f"filter served a {kind} row without node_id")
                src = _source(row) or "_"
                if sources and not any(fnmatch.fnmatchcase(src, pat) for pat in sources):
                    continue
                yield {"node_id": nid, "kind": kind, "source": src,
                       "attrs": {f: _row_attr(row, f) for f in fields}}
                kept += 1
                if limit is not None and kept >= limit:
                    return
            last = items[-1]["node_id"]

    def texts(self, ids: list[str]) -> list[TextAcc]:
        """The whole text of up to TEXTS_BATCH records, following `next` until the batch is complete."""
        accs = {str(i): TextAcc(nid) for i, nid in enumerate(ids, 1)}

        def first() -> dict:
            items = [{"key": k, "node_id": a.requested, **({"lines": [[1, None]]} if self.use_lines else {})}
                     for k, a in accs.items()]
            return {"target": {"kind": "texts", "items": items}, "max_bytes": MAX_BYTES}

        args = first()
        for page in range(MAX_TEXT_PAGES):
            try:
                payload = self.call("inspect", args)
            except ToolRefused as e:
                if page or not self.use_lines or e.code != "invalid_operator_arguments":
                    raise
                self.use_lines = False  # an okg without line reads on texts: pieces joined without line numbers
                args = first()
                payload = self.call("inspect", args)
            for entry in payload.get("items") or []:
                if isinstance(entry, dict) and entry.get("key") in accs:
                    accs[entry["key"]].take(entry)
            token = payload.get("continuation_token")
            if isinstance(token, str) and token:
                args = {"next": token}
                continue
            if payload.get("complete") is not True:
                raise ExportError("a texts read said it goes on and gave no next page")
            return list(accs.values())
        raise ExportError(f"a texts read needed more than {MAX_TEXT_PAGES} pages")

    def commit_links(self, ids: list[str]) -> dict[str, list[dict]]:
        """Parents and changed files of commits: `query` over okg.v_edges (COMMIT_LINKS_SQL), many commits a call;
        `expand` per commit when the server serves no `query` (then `use_query` turns off) or a batch is too big."""
        out: dict[str, list[dict]] = {nid: [] for nid in ids}
        if not self.use_query:
            return {nid: self.out_links(nid) for nid in ids}
        quoted = ",".join("'" + nid.replace("'", "''") + "'" for nid in ids)
        try:
            payload = self.call("query", {"sql": COMMIT_LINKS_SQL.format(ids=quoted), "row_cap": 10000,
                                          "max_bytes": MAX_BYTES, "timeout_ms": 60000})
        except ExportError:
            if not self.use_query_checked:
                self.use_query = False
                return {nid: self.out_links(nid) for nid in ids}
            raise
        self.use_query_checked = True
        if payload.get("truncated") or payload.get("payload_truncated"):
            if len(ids) == 1:
                return {ids[0]: self.out_links(ids[0])}
            half = len(ids) // 2
            return {**self.commit_links(ids[:half]), **self.commit_links(ids[half:])}
        cols = payload.get("columns") or []
        for raw in payload.get("rows") or []:
            row = dict(zip(cols, raw)) if isinstance(raw, list) else raw
            idx = row.get("parent_index")
            la = {"change_type": row.get("change_type")}
            if idx is not None:
                la["parent_index"] = int(idx)
            out[row["src"]].append({"node_id": row["dst"], "title": row.get("path"),
                                    "link": {"edge_type": row["edge_type"], "attrs": la}})
        return out

    def out_links(self, node_id: str) -> list[dict]:
        rows: list[dict] = []
        args: dict = {"input": node_id, "direction": "out", "limit": PAGE_LIMIT, "max_bytes": MAX_BYTES,
                      "select": ["node_id", "subtype", "title", "link", "link.attrs"]}
        for _ in range(10_000):
            page = self.call("expand", args)
            rows += page.get("neighbors") or []
            nxt = page.get("next") or page.get("continuation_token")
            if isinstance(nxt, str) and nxt:
                args = {"next": nxt}
            elif isinstance(page.get("next_offset"), int) and page.get("truncated"):
                args = dict(args, offset=page["next_offset"])
            else:
                return rows
        raise ExportError("expand did not end")


# ---- the export -----------------------------------------------------------------------------------------------

class Session:
    """Graph sessions for the worker threads. `shared`: one transport for all threads (one okg mcp-serve: each
    server claims a share of the host's Postgres connection budget, so one is started and the threads' requests
    run on it at once); else one transport per thread (HTTP)."""

    def __init__(self, factory: Callable[[], _Mcp], shared: bool = True):
        self.factory = factory
        self.shared = shared
        self.local = threading.local()
        self.all: list[_Mcp] = []
        self.lock = threading.Lock()
        self.generation: Optional[str] = None
        self.use_lines = True
        self.use_query = True

    def _transport(self) -> _Mcp:
        with self.lock:
            if self.shared and self.all:
                return self.all[0]
            mcp = self.factory().open()
            self.all.append(mcp)
            return mcp

    def graph(self) -> Graph:
        g = getattr(self.local, "graph", None)
        if g is None:
            mcp = self._transport()
            g = Graph(mcp.call, self.generation)
            g.use_lines, g.use_query = self.use_lines, self.use_query
            g.server_version = mcp.server_version  # type: ignore[attr-defined]
            self.local.graph = g
        return g

    def close(self) -> None:
        for m in self.all:
            m.close()


def probe_kind(g: Graph, kind: str) -> tuple[str, int]:
    """How a kind's records read: `text` (chunk text), `twin` (the read serves another record), `none`, or
    `empty` (no record); and how many records were probed."""
    ids = [r["node_id"] for r in g.list_kind(kind, (), limit=32)]
    if not ids:
        return "empty", 0
    twin = False
    for at in range(0, len(ids), TEXTS_BATCH):
        for acc in g.texts(ids[at:at + TEXTS_BATCH]):
            if acc.node_id != acc.requested:
                twin = True
            elif acc.pieces and any(p["text"].strip() for p in acc.pieces):
                return "text", at + TEXTS_BATCH
    return ("twin" if twin else "none"), len(ids)


def _meta(rec: dict, path: str, digest: str) -> list[str]:
    attrs = rec["attrs"]
    url = next((attrs[k] for k in URL_KEYS if attrs.get(k)), "")
    title = next((attrs[k] for k in TITLE_KEYS if attrs.get(k)), "")
    return [path, rec["node_id"], rec["kind"], rec["source"], tsv_value(unfence(str(url))[0]),
            tsv_value(unfence(str(title))[0]), digest]


def _write(out: Path, rel: str, text: str) -> tuple[str, int, bool]:
    try:
        data, replaced = text.encode("utf-8"), False
    except UnicodeEncodeError:  # a lone surrogate: written as "?" and counted (`unencodable`)
        data, replaced = text.encode("utf-8", "replace"), True
    dst = out / rel
    dst.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return sha256_hex(data), len(data), replaced


def prepare_out(out: Path, force: bool) -> None:
    for parent in [out.resolve(), *out.resolve().parents]:
        if (parent / ".git").exists():
            raise ExportError("--out is inside a git work tree; the texts are private: write them elsewhere")
    if out.exists() and any(out.iterdir()):
        if not force:
            raise ExportError("--out is not empty (add --force to replace an earlier export)")
        if not (out / EXPORT_NAME).is_file():
            raise ExportError("--out is not empty and holds no _export.json: not an export of this tool, not touched")
        for child in out.iterdir():
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)


def export(session: Session, *, out: Optional[Path], kinds: Optional[list[str]] = None,
           node_text_kinds: Iterable[str] = DEFAULT_NODE_TEXT_KINDS, sources: Optional[list[str]] = None,
           limit: Optional[int] = None, dry_run: bool = False, force: bool = False, workers: int = 4,
           log: Callable[[str], None] = lambda s: None) -> dict:
    """Run one export; returns the _export.json record (also for a dry run)."""
    started = _dt.datetime.now(_dt.timezone.utc)
    g = session.graph()
    overview = g.overview()
    session.generation = g.generation
    counts = overview.get("subtype_counts") or {}
    if not isinstance(counts, dict) or not counts:
        raise ExportError("inspect(graph) listed no record kinds")
    node_text = set(node_text_kinds)
    plan: dict[str, str] = {}
    skipped: dict[str, dict] = {}
    for kind in sorted(counts):
        if kinds is not None and kind not in kinds:
            continue
        if kind in SKIP_KINDS:
            skipped[kind] = {"records": counts[kind], "why": "chunk: read through its record"}
            continue
        how, _ = probe_kind(g, kind)
        if how == "text":
            plan[kind] = "text"
        elif kind == COMMIT_KIND:
            plan[kind] = "commit"
        elif kind in node_text:
            plan[kind] = "node_text"
        else:
            skipped[kind] = {"records": counts[kind],
                             "why": {"twin": "its text read serves another record", "empty": "no records",
                                     "none": "no chunk text"}[how]}
    if kinds is not None:
        missing = [k for k in kinds if k not in plan]
        if missing:
            raise ExportError(f"kinds with nothing to export: {', '.join(missing)}")
    session.use_lines = g.use_lines
    log(f"plan: {', '.join(f'{k}={m}' for k, m in plan.items()) or 'nothing'}")
    records: list[dict] = []
    fields_of = {"text": URL_KEYS + TITLE_KEYS, "node_text": URL_KEYS + TITLE_KEYS + ("text",),
                 "commit": URL_KEYS + TITLE_KEYS + COMMIT_KEYS}
    for kind, mode in plan.items():
        n0 = len(records)
        records += g.list_kind(kind, tuple(dict.fromkeys(fields_of[mode])), limit=limit, sources=sources)
        log(f"listed {kind}: {len(records) - n0}")
    by_ks = collections.Counter((r["kind"], r["source"]) for r in records)
    result: dict[str, Any] = {
        "spec": SPEC, "tool": "corpus_from_graph.py", "tool_version": TOOL_VERSION,
        "okg_version": getattr(g, "server_version", ""), "deployment": overview.get("deployment_name"),
        "generation_id": g.generation,
        "graph_counts": counts, "exported_at": started.isoformat(timespec="seconds"),
        "sources_filter": sources, "limit_per_kind": limit, "dry_run": dry_run,
        "kinds": {k: {"mode": m} for k, m in plan.items()}, "skipped_kinds": skipped,
        "normalization": "\\r\\n and \\r -> \\n; str.rstrip() per line; exactly one final \\n",
        "text_join": "OKG chain_segments rule: pieces joined; \\n before a piece OKG starts on a new line unless its "
                     "stored span runs on", "commit_layout": list(COMMIT_LAYOUT), "complete": False,
    }
    for kind in plan:
        result["kinds"][kind]["records"] = sum(n for (k, _s), n in by_ks.items() if k == kind)
        result["kinds"][kind]["sources"] = {s: {"records": n} for (k, s), n in sorted(by_ks.items()) if k == kind}
    if dry_run:
        result["complete"] = True
        return result
    assert out is not None
    paths = assign_paths(records)
    prepare_out(out, force)
    _write(out, EXPORT_NAME, json.dumps(result, indent=1, sort_keys=True) + "\n")
    authors: dict[str, tuple[str, str]] = {}
    if "commit" in plan.values():
        for r in g.list_kind(AUTHOR_KIND, ("display_name", "email")):
            authors[r["node_id"]] = (unfence(str(r["attrs"].get("display_name") or ""))[0],
                                     unfence(str(r["attrs"].get("email") or ""))[0])
        result["authors"] = len(authors)
        first = next((r["node_id"] for r in records if r["kind"] == COMMIT_KIND), None)
        if first:
            g.commit_links([first])
        session.use_query = g.use_query
        result["commit_links_read_with"] = "query over okg.v_edges" if g.use_query else "expand"
    rows: list[list[str]] = []
    stats: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
    lock = threading.Lock()
    done = [0]

    def finish(rec: dict, text: Optional[str], flags: Iterable[str] = ()) -> None:
        flags = list(flags)
        norm = normalize(text) if text is not None else None
        if norm:
            if "\0" in norm:
                flags.append("nul")
            digest, size, replaced = _write(out, paths[rec["node_id"]], norm)
            if replaced:
                flags.append("unencodable")
        with lock:
            st = stats[(rec["kind"], rec["source"])]
            for f in flags:
                st[f] += 1
            if norm is None:
                return
            if not norm:
                st["empty"] += 1
                return
            st["files"] += 1
            st["bytes"] += size
            rows.append(_meta(rec, paths[rec["node_id"]], digest))

    def do_texts(batch: list[dict]) -> int:
        accs = session.graph().texts([r["node_id"] for r in batch])
        for rec, acc in zip(batch, accs):
            if acc.node_id != acc.requested:
                finish(rec, None, ["twin"])
            elif acc.state == "refused" or acc.error:
                finish(rec, None, ["refused"])
            elif acc.state != "delivered":
                finish(rec, None, ["cut"])
            else:
                flags = [f for f, on in (("fenced", acc.fenced), ("redacted", acc.redacted)) if on]
                finish(rec, acc.text(), flags)
        return len(batch)

    def do_commits(batch: list[dict]) -> int:
        links = session.graph().commit_links([r["node_id"] for r in batch])
        for rec in batch:
            finish(rec, render_commit(rec["attrs"], links[rec["node_id"]], authors))
        return len(batch)

    def do_node_text(batch: list[dict]) -> int:
        for rec in batch:
            t, fenced = unfence(str(rec["attrs"].get("text") or ""))
            finish(rec, t, ["fenced"] if fenced else [])
        return len(batch)

    jobs: list[tuple[Callable[[list[dict]], int], list[dict]]] = []
    for kind, mode in plan.items():
        recs = [r for r in records if r["kind"] == kind]
        size = {"text": TEXTS_BATCH, "commit": COMMIT_BATCH, "node_text": 1000}[mode]
        fn = {"text": do_texts, "commit": do_commits, "node_text": do_node_text}[mode]
        jobs += [(fn, recs[i:i + size]) for i in range(0, len(recs), size)]
    total, t0, next_log = len(records), time.monotonic(), 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(fn, batch) for fn, batch in jobs]
        try:
            for fut in concurrent.futures.as_completed(futures):
                done[0] += fut.result()
                if done[0] >= next_log:
                    rate = done[0] / max(1e-6, time.monotonic() - t0)
                    log(f"{done[0]}/{total} records ({rate:.0f}/s)")
                    next_log += max(1000, total // 50)
        except BaseException:
            for fut in futures:
                fut.cancel()  # the first error stops the export; _export.json keeps complete: false
            raise
    rows.sort(key=lambda r: r[0])
    with open(out / INDEX_NAME, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(INDEX_COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    os.chmod(out / INDEX_NAME, 0o600)
    errors = collections.Counter()
    for (kind, src), st in sorted(stats.items()):
        k = result["kinds"][kind]
        s = k["sources"].setdefault(src, {"records": 0})
        s.update({name: st[name] for name in FLAG_NAMES if st[name]})
        for name in FLAG_NAMES:
            if st[name]:
                k[name] = k.get(name, 0) + st[name]
        errors.update({name: st[name] for name in ("refused", "cut") if st[name]})
    result["files"] = len(rows)
    result["bytes"] = sum(k.get("bytes", 0) for k in result["kinds"].values())
    result["errors"] = dict(errors)
    result["finished_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    result["complete"] = True
    _write(out, EXPORT_NAME, json.dumps(result, indent=1, sort_keys=True) + "\n")
    return result


def summary(result: dict) -> str:
    """Counts only: kinds, sources, files, bytes."""
    lines = [f"corpus_from_graph {result['tool_version']}: okg {result.get('okg_version') or '?'}, generation "
             f"{result.get('generation_id')}{' (dry run)' if result.get('dry_run') else ''}"]
    head = f"{'kind':<22} {'mode':<10} {'source':<36} {'records':>8} {'files':>8} {'empty':>6} {'bytes':>13}"
    lines += [head, "-" * len(head)]
    for kind, k in result["kinds"].items():
        for src, s in k.get("sources", {}).items():
            lines.append(f"{kind:<22} {k['mode']:<10} {src[:36]:<36} {s.get('records', 0):>8} {s.get('files', 0):>8} "
                         f"{s.get('empty', 0):>6} {s.get('bytes', 0):>13,}")
    rec = sum(k.get("records", 0) for k in result["kinds"].values())
    lines.append(f"{'total':<70} {rec:>8} {result.get('files', 0):>8} "
                 f"{sum(k.get('empty', 0) for k in result['kinds'].values()):>6} {result.get('bytes', 0):>13,}")
    flags = {f: sum(k.get(f, 0) for k in result["kinds"].values()) for f in FLAG_NAMES[3:] if f not in ("refused", "cut")}
    if any(flags.values()):
        lines.append("flags: " + ", ".join(f"{f} {n}" for f, n in flags.items() if n))
    if result.get("errors"):
        lines.append("ERRORS (no file written): " + ", ".join(f"{k} {n}" for k, n in result["errors"].items()))
    if result.get("skipped_kinds"):
        lines.append("not exported: " + ", ".join(f"{k} {v['records']} ({v['why']})"
                                                  for k, v in result["skipped_kinds"].items()))
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    conn = ap.add_argument_group("the graph (stdio: --okg-bin and --deployment; or HTTP: --okg-url)")
    conn.add_argument("--okg-bin", help="the okg program of the graph's OKG venv (started as okg mcp-serve)")
    conn.add_argument("--deployment", help="the OKG deployment name")
    conn.add_argument("--env-file", default="", help="a shell file sourced before okg starts (OKG_DSN, ...)")
    conn.add_argument("--dsn-file", default="", help="a file holding the read DSN (exported as OKG_DSN)")
    conn.add_argument("--deployment-dir", default="",
                      help="okg's working folder (default: $OKG_DEPLOYMENTS_DIR/<deployment> when it exists)")
    conn.add_argument("--cache-dir", default="", help="XDG_CACHE_HOME for okg (keep it off AFS)")
    conn.add_argument("--okg-url", help="a running okg MCP server (streamable HTTP), e.g. http://127.0.0.1:8772/mcp")
    conn.add_argument("--okg-token-file", help="the bearer token of --okg-url (mode-600 file)")
    ap.add_argument("--out", help="the corpus folder to write (new or empty)")
    ap.add_argument("--force", action="store_true", help="replace an earlier export in --out")
    ap.add_argument("--sources", help="comma-separated source names or globs (e.g. 'wmcore.*,*.jira')")
    ap.add_argument("--kinds", help="comma-separated record kinds (default: every kind with text)")
    ap.add_argument("--node-text-kinds", default=",".join(DEFAULT_NODE_TEXT_KINDS),
                    help="kinds written from their own `text` attribute (default: %(default)s)")
    ap.add_argument("--limit", type=int, help="at most N records of each kind (a test export)")
    ap.add_argument("--dry-run", action="store_true",
                    help="count records per kind and source; no file, no text beyond the kind probe")
    ap.add_argument("--workers", type=int, default=4,
                    help="requests in flight at once (on the one okg server; default: %(default)s)")
    ap.add_argument("--quiet", action="store_true", help="no progress lines on stderr")
    a = ap.parse_args(argv)
    if not a.dry_run and not a.out:
        ap.error("--out is required (or --dry-run)")
    if a.okg_url:
        token = Path(a.okg_token_file).read_text().strip() if a.okg_token_file else ""
        factory: Callable[[], _Mcp] = lambda: HttpMcp(a.okg_url, token)
    elif a.okg_bin and a.deployment:
        cache = a.cache_dir and str(Path(a.cache_dir).resolve())
        factory = lambda: StdioMcp(a.okg_bin, a.deployment, env_file=a.env_file and str(Path(a.env_file).resolve()),
                                   dsn_file=a.dsn_file and str(Path(a.dsn_file).resolve()),
                                   cwd=a.deployment_dir and str(Path(a.deployment_dir).resolve()), cache_dir=cache)
    else:
        ap.error("give --okg-bin and --deployment, or --okg-url")
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()] if s else None
    log = (lambda s: None) if a.quiet else (lambda s: sys.stderr.write(f"[corpus_from_graph] {s}\n"))
    session = Session(factory, shared=not a.okg_url)
    try:
        result = export(session, out=Path(a.out) if a.out else None, kinds=split(a.kinds),
                        node_text_kinds=split(a.node_text_kinds) or (), sources=split(a.sources), limit=a.limit,
                        dry_run=a.dry_run, force=a.force, workers=a.workers, log=log)
    except ExportError as e:
        sys.stderr.write(f"corpus_from_graph: {e}\n")
        return 2
    finally:
        session.close()
    print(summary(result))
    return 1 if result.get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
