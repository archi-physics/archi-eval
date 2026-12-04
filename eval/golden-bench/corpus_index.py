"""A vector index over the raw-source corpus, and the `search` tool our agent loop offers over it.

The corpus is a read-only folder of plain files (CMS v1: repos/, git-log/, jira/, docsite/, twiki/, cmssst/,
cmssw-releases/). The index follows the A2rchi baseline: 1,000-character chunks with no overlap, top 5 by
default. A chunk never crosses a document: one Jira issue (its fields and comments as text), one git commit (one
`commit <sha>` block of git-log/<repo>.txt), and one file of any other kind is one document.

Embeddings: OpenRouter `/api/v1/embeddings`, `google/gemini-embedding-2` with `dimensions: 768` (a probe on
2026-10-09 returned 768-dimension unit vectors at $0.20 per million tokens). Every embedding call (index build and
query) is charged to its own ledger (llm.Ledger) with its own cap, from the response's `usage.cost`; a response
with no cost but a token count is charged at EMBED_PRICE_PER_M and the ledger row says so; a response with neither
stops the work (llm.SpendUnknown). Vectors are L2-normalised before they are stored or compared; the largest
correction is recorded.

Index folder (build_index.py writes it; nothing in it is a secret, and no host path is in index.json):

    index.json        schema, corpus digest and file count, chunker settings, embedding model and dimensions,
                      chunk count, build cost, sha256 of the two files below, `complete: true`
    chunks.sqlite     chunks(id, path, unit, start, end, text): `path` relative to the corpus, `unit` the
                      document inside it (a commit sha, else ""), start/end the chunk's characters in the unit text
    vectors.f32.npy   float32 [chunks x dimensions], row i = chunk id i

`search_tool(index, embedder)` is an answer.LocalTool `search` (query, k): the query is embedded, every chunk is
scored by dot product (exact; a fraction of a second for 400,000 chunks), and the top k come back as
`/corpus/<path>` plus the unit, "passage n of m" (its place among its document's chunks), score and chunk text,
cut at SEARCH_REPLY_BYTES.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx

import llm

SCHEMA = "okg-corpus-index/1"
EMBED_URL = "https://openrouter.ai/api/v1/embeddings"
EMBED_MODEL = "google/gemini-embedding-2"
EMBED_DIMENSIONS = 768
#: OpenRouter's list price for EMBED_MODEL, USD per million input tokens (read 2026-10-09), used only when a
#: response reports tokens but no cost (the ledger row then says `cost_source: "tokens x list price"`).
EMBED_PRICE_PER_M = 0.20
#: The spend guard's price list for embeddings, USD per million input tokens (a model priced here may be called on any
#: endpoint; its calls are capped by the ledger).
EMBED_PRICES: dict[str, float] = {EMBED_MODEL: EMBED_PRICE_PER_M}
#: Embedding models that cost nothing because they run on this host (a server on a loopback address, e.g.
#: qwen3_embed.py serve), with the reason; their calls go to the ledger at $0. On a non-loopback URL they are refused,
#: so a free label can never cover a call that leaves the host.
LOCAL_FREE_EMBED_MODELS: dict[str, str] = {
    "Qwen/Qwen3-Embedding-4B": "local embedder on this host, $0",
    # Archi's production embedder, for the MiniLM vs Qwen3 vector-search comparison
    "sentence-transformers/all-MiniLM-L6-v2": "local embedder on this host, $0",
}
#: The A2rchi baseline's chunking and top k.
CHUNK_CHARS = 1000
CHUNK_OVERLAP = 0
DEFAULT_K = 5
MAX_K = 20
#: The search reply is cut here, as the harness's bash output (sandbox.SHELL_OUTPUT_BYTES).
SEARCH_REPLY_BYTES = 20 * 1024
#: Bump when the way documents become chunks changes (an index of another version is another index).
CHUNKER_VERSION = "1"
MOUNT = "/corpus"
_COMMIT = re.compile(r"^commit ([0-9a-f]{40})\b", re.M)
_BLANK_RUN = re.compile(r"\n[ \t]*(?:\n[ \t]*){2,}")


# ---- the corpus ---------------------------------------------------------------------------------------------

def corpus_files(root: Path) -> list[str]:
    """Every regular file under `root`, relative, sorted (symlinks are not followed)."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for f in filenames:
            p = Path(dirpath) / f
            if p.is_file() and not p.is_symlink():
                out.append(str(p.relative_to(root)))
    return sorted(out)


def corpus_digest(root: str | Path) -> dict[str, Any]:
    """sha256 over every file's relative path and sha256, in path order: the corpus's identity (no host path)."""
    root = Path(root)
    files = corpus_files(root)
    h = hashlib.sha256()
    size = 0
    for rel in files:
        data = (root / rel).read_bytes()
        size += len(data)
        h.update(rel.encode("utf-8") + b"\0" + hashlib.sha256(data).hexdigest().encode() + b"\n")
    return {"sha256": h.hexdigest(), "files": len(files), "bytes": size}


def _jira_text(d: dict) -> str:
    """One Jira issue as text: its key and summary, its fields, its description and its comments."""
    lines = [f"{d.get('key', '')}: {d.get('summary') or ''}".strip()]
    for k in ("project", "issue_type", "status", "priority", "resolution", "created", "updated", "duedate",
              "assignee", "reporter", "parent_key"):
        if d.get(k):
            lines.append(f"{k}: {d[k]}")
    for k in ("labels", "components", "fix_versions", "subtasks"):
        if d.get(k):
            lines.append(f"{k}: {', '.join(map(str, d[k]))}")
    for link in d.get("issue_links") or []:
        lines.append(f"link: {json.dumps(link, ensure_ascii=False, sort_keys=True)}")
    for k in ("environment", "description"):
        if d.get(k):
            lines += ["", f"{k}:", str(d[k])]
    for c in d.get("recent_comments") or []:
        if isinstance(c, dict):
            lines += ["", f"comment by {c.get('author') or 'unknown'} ({c.get('created') or ''}):",
                      str(c.get("body") or "")]
        else:
            lines += ["", "comment:", str(c)]
    return "\n".join(lines)


def documents(root: Path, rel: str) -> Iterator[tuple[str, str]]:
    """(unit, text) for each document in one corpus file (module docstring)."""
    raw = (root / rel).read_bytes()
    if b"\0" in raw:
        return  # not text
    text = raw.decode("utf-8", errors="replace")
    parts = rel.split("/")
    if parts[0] == "jira" and len(parts) == 3 and rel.endswith(".json"):
        try:
            d = json.loads(text)
        except ValueError:
            d = None
        if isinstance(d, dict) and "key" in d:
            yield "", _jira_text(d)
            return
    if parts[0] == "git-log" and len(parts) == 2:
        starts = [m.start() for m in _COMMIT.finditer(text)]
        if starts:
            if starts[0] > 0 and text[:starts[0]].strip():
                yield "", text[:starts[0]]
            for i, a in enumerate(starts):
                b = starts[i + 1] if i + 1 < len(starts) else len(text)
                yield f"commit {text[a + 7:a + 47]}", text[a:b]
            return
    if parts[0] == "docsite":
        text = _BLANK_RUN.sub("\n\n", text)  # the scraped pages hold long runs of blank lines from the HTML layout
    yield "", text


def chunks(text: str, size: int = CHUNK_CHARS) -> Iterator[tuple[int, int, str]]:
    """(start, end, text) of each `size`-character piece, no overlap; pieces of only white space are skipped."""
    for a in range(0, len(text), size):
        piece = text[a:a + size]
        if piece.strip():
            yield a, a + len(piece), piece


def embed_input(path: str, unit: str, text: str) -> str:
    """What is embedded for a chunk: its corpus path (and unit), then its text, so a match knows its source."""
    return f"{MOUNT}/{path}" + (f" ({unit})" if unit else "") + "\n" + text


# ---- embeddings ---------------------------------------------------------------------------------------------

@dataclass
class EmbedResult:
    vectors: list[list[float]]
    cost: float
    tokens: int | None
    cost_source: str


def is_loopback_url(url: str) -> bool:
    """The URL names this host (localhost or a loopback address)."""
    import ipaddress
    from urllib.parse import urlsplit

    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def embed_price(model: str, url: str) -> tuple[float, str | None]:
    """(USD per million tokens, the free reason or None) for `model` on `url`; SystemExit when the guard cannot price
    it (an unlisted model, or a local-only free model on a URL that leaves this host)."""
    if model in LOCAL_FREE_EMBED_MODELS:
        if not is_loopback_url(url):
            raise SystemExit(f"embeddings: {model} is free only from a server on this host; {url} is not a loopback "
                             "address (the spend guard refuses it)")
        return 0.0, LOCAL_FREE_EMBED_MODELS[model]
    if model in EMBED_PRICES:
        return EMBED_PRICES[model], None
    raise SystemExit(f"embeddings: no price for {model} (EMBED_PRICES, LOCAL_FREE_EMBED_MODELS); the spend guard "
                     "refuses it")


class Embedder:
    """Embeddings from `url` (OpenRouter's by default), charged to `ledger` before the caller sees a vector. The
    reserve checked against the cap before each call is an upper bound: one token per two characters at the model's
    price. A local free model (LOCAL_FREE_EMBED_MODELS) needs no key and is charged $0. `query_prefix`, when set, is
    put before every text embedded for a search query (the index's query instruction)."""

    def __init__(self, key_file: str | None, ledger: llm.Ledger, *, model: str = EMBED_MODEL,
                 dimensions: int = EMBED_DIMENSIONS, transport: httpx.BaseTransport | None = None,
                 url: str | None = None, query_prefix: str | None = None):
        self.url = url or EMBED_URL
        self.price_per_m, self.free_reason = embed_price(model, self.url)
        self.ledger, self.model, self.dimensions = ledger, model, dimensions
        self.query_prefix = query_prefix or ""
        self._headers = {"Content-Type": "application/json", "X-Title": "okg eval harness (corpus index)"}
        if key_file:
            key = Path(key_file).read_text().strip()
            if not key:
                raise SystemExit(f"empty key file {key_file}")
            self._headers["Authorization"] = f"Bearer {key}"
        elif self.free_reason is None:
            raise SystemExit(f"embeddings: {model} on {self.url} needs a key file (EMBED_KEY_FILE)")
        self._http = httpx.Client(timeout=httpx.Timeout(120.0, connect=20.0), transport=transport)

    def record(self) -> dict[str, Any]:
        """What a run records about the query embedder (no key, no key path)."""
        from urllib.parse import urlsplit

        u = urlsplit(self.url)
        return {"model": self.model, "endpoint": f"{u.scheme}://{u.netloc}{u.path}",
                "price_usd_per_m_tokens": self.price_per_m, "free": self.free_reason,
                "query_prefix_sha256": hashlib.sha256(self.query_prefix.encode("utf-8")).hexdigest()
                if self.query_prefix else None}

    def close(self) -> None:
        self._http.close()

    def check_cap(self, texts: list[str]) -> None:
        """Refuse (llm.BudgetExceeded) when the ledger's total plus this call's worst case would pass the cap."""
        worst = sum(len(t) for t in texts) / 2 * self.price_per_m / 1e6
        spent = self.ledger.total()
        if spent + max(worst, self.ledger.reserve) > self.ledger.cap:
            raise llm.BudgetExceeded(f"embeddings: spent ${spent:.4f}; this call's worst case ${worst:.4f} would "
                                     f"pass the cap ${self.ledger.cap}")

    def embed(self, texts: list[str], *, purpose: str, qid: str = "") -> EmbedResult:
        if purpose == "search-query" and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        self.check_cap(texts)
        body = {"model": self.model, "input": texts, "dimensions": self.dimensions}
        last = None
        for _attempt in range(4):
            try:
                r = self._http.post(self.url, headers=self._headers, json=body)
            except httpx.TransportError as e:
                last = f"transport: {e!r}"
                continue
            if r.status_code in (408, 429, 500, 502, 503, 504):
                last = f"http {r.status_code}: {r.text[:200]}"
                continue
            if r.status_code != 200:
                raise llm.APIError(f"embeddings: http {r.status_code}: {r.text[:300]}")
            return self._charge(r.json(), texts, purpose, qid)
        raise llm.APIError(f"embeddings: gave up after retries: {last}")

    def _charge(self, data: dict, texts: list[str], purpose: str, qid: str) -> EmbedResult:
        usage = data.get("usage") or {}
        tokens = usage.get("prompt_tokens", usage.get("total_tokens"))
        cost = usage.get("cost")
        if self.free_reason is not None:  # a local free model: $0 whatever the server says
            cost, source = 0.0, f"free ({self.free_reason})"
        elif isinstance(cost, (int, float)) and not isinstance(cost, bool):
            source = "provider usage.cost"
        elif isinstance(tokens, int):
            cost, source = tokens * self.price_per_m / 1e6, "tokens x list price"
        else:
            raise llm.SpendUnknown("embeddings: the response carried no cost and no token count; cannot cap spend")
        self.ledger.add(float(cost), purpose, qid, {"prompt_tokens": tokens},
                        extra={"model": self.model, "inputs": len(texts), "cost_source": source})
        rows = sorted(data.get("data") or [], key=lambda x: x.get("index", 0))
        vecs = [r.get("embedding") for r in rows]
        if len(vecs) != len(texts) or any(not isinstance(v, list) or len(v) != self.dimensions for v in vecs):
            raise llm.APIError(f"embeddings: expected {len(texts)} vectors of {self.dimensions} numbers, got "
                               f"{[len(v) if isinstance(v, list) else None for v in vecs][:5]}")
        return EmbedResult(vecs, float(cost), tokens, source)


# ---- the built index ----------------------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Index:
    """A built index folder (module docstring), opened read-only. SystemExit when it is incomplete or changed."""

    def __init__(self, folder: str | Path, *, verify: bool = True):
        import numpy as np

        self.folder = Path(folder)
        meta_path = self.folder / "index.json"
        if not meta_path.is_file():
            raise SystemExit(f"corpus index: no index.json in {self.folder}")
        self.meta = json.loads(meta_path.read_text())
        if self.meta.get("schema") != SCHEMA or not self.meta.get("complete"):
            raise SystemExit(f"corpus index {self.folder.name}: not a complete {SCHEMA} index")
        if verify:
            for name, want in self.meta["files_sha256"].items():
                if file_sha256(self.folder / name) != want:
                    raise SystemExit(f"corpus index {self.folder.name}: {name} differs from index.json")
        self.vectors = np.load(self.folder / "vectors.f32.npy", mmap_mode="r")
        n, dims = self.vectors.shape
        if n != self.meta["chunks"] or dims != self.meta["embedding"]["dimensions"]:
            raise SystemExit(f"corpus index {self.folder.name}: vectors {n}x{dims} do not match index.json")
        self.sha256 = file_sha256(meta_path)
        self._db_path = self.folder / "chunks.sqlite"

    def record(self) -> dict[str, Any]:
        """What a run records: the index's own digest and settings (no host path)."""
        m = self.meta
        return {"index_sha256": self.sha256, "corpus_sha256": m["corpus"]["sha256"], "chunks": m["chunks"],
                "embedding": m["embedding"], "chunker": m["chunker"]}

    def top(self, query_vec, k: int) -> list[tuple[int, float]]:
        import numpy as np

        q = np.asarray(query_vec, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        scores = np.asarray(self.vectors @ q)
        k = min(k, len(scores))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        return [(int(i), float(scores[i])) for i in idx]

    def chunk(self, cid: int) -> tuple[str, str, int, int, str]:
        return self.passage(cid)[:5]

    def passage(self, cid: int) -> tuple[str, str, int, int, str, int, int]:
        """(path, unit, start, end, text, n, m): the chunk, and that it is passage n of the m of its document."""
        con = sqlite3.connect(f"file:{self._db_path}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT path, unit, start, end, text FROM chunks WHERE id = ?", (cid,)).fetchone()
            if row is None:
                raise RuntimeError(f"corpus index: no chunk {cid}")
            n, m = con.execute("SELECT SUM(start <= ?), COUNT(*) FROM chunks WHERE path = ? AND unit = ?",
                               (row[2], row[0], row[1])).fetchone()
        finally:
            con.close()
        return (*row, int(n), int(m))


SEARCH_DESCRIPTION = (f"Find passages in {MOUNT} most similar in meaning to the query. Returns up to k passages of "
                      f"about {CHUNK_CHARS:,} characters (default {DEFAULT_K}, at most {MAX_K}), each with its file "
                      "path and score; read the file with bash for more.")
#: The search description's last clause when the setup has no shell but the file tools.
SEARCH_READ_HINT_FILE_TOOLS = "read the whole document with read_document for more."
#: ... when the setup has neither a shell nor read_document (vector search alone: the passages are all it gets).
SEARCH_READ_HINT_NONE = "there is no tool to open the whole file."
SEARCH_SCHEMA = {"type": "object", "properties": {
    "query": {"type": "string", "description": "What to look for, in words."},
    "k": {"type": "integer", "minimum": 1, "maximum": MAX_K, "description": f"How many passages (default {DEFAULT_K})."}},
    "required": ["query"], "additionalProperties": False}


def format_hits(hits: list[tuple[str, str, int, int, str, float]], limit: int = SEARCH_REPLY_BYTES) -> str:
    """The reply the model sees: one block per passage (`n`/`m`: passage n of the m its document was cut into; the
    character offsets of a Jira issue are in its rendered text, not the JSON file, so they are not shown), cut at
    `limit` bytes with a note."""
    blocks = []
    for i, (path, unit, n, m, text, score) in enumerate(hits, 1):
        where = f"{MOUNT}/{path}" + (f" ({unit})" if unit else "")
        blocks.append(f"[{i}] {where}, passage {n} of {m}, score {score:.3f}\n{text}")
    out = "\n\n".join(blocks) if blocks else "no passages"
    raw = out.encode("utf-8")
    if len(raw) > limit:
        out = raw[:limit].decode("utf-8", errors="ignore") + f"\n[reply cut at {limit // 1024} KB of {len(raw)} bytes]"
    return out


def search_tool(index: Index, embed: Callable[[str], list[float]], read_hint: str | None = None):
    """The `search` LocalTool: `embed(query) -> vector` (charged by the caller's Embedder). `read_hint` replaces the
    description's "read the file with bash for more." (a setup without a shell)."""
    import answer as answer_mod

    description = SEARCH_DESCRIPTION if read_hint is None else \
        SEARCH_DESCRIPTION.replace("read the file with bash for more.", read_hint)

    def call(args: dict) -> str:
        query = args.get("query") if isinstance(args, dict) else None
        if not isinstance(query, str) or not query.strip():
            raise ValueError("give a non-empty `query` string")
        k = args.get("k", DEFAULT_K)
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= MAX_K:
            raise ValueError(f"`k` must be an integer from 1 to {MAX_K}")
        hits = []
        for cid, score in index.top(embed(query), k):
            path, unit, _a, _b, text, n, m = index.passage(cid)
            hits.append((path, unit, n, m, text, score))
        return format_hits(hits)

    return answer_mod.LocalTool(name="search", description=description, input_schema=SEARCH_SCHEMA, call=call)


# ---- file tools for a setup without a shell -----------------------------------------------------------------------

#: grep_files: matching files listed at most, matching lines shown per file, characters kept per line.
GREP_MAX_FILES = 100
GREP_DEFAULT_FILES = 20
GREP_LINES_PER_FILE = 3
GREP_LINE_CHARS = 300
#: grep_files stops counting matching files here (the reply says "at least").
GREP_COUNT_CAP = 5000
GREP_TIMEOUT_S = 60.0
GREP_PATTERN_MAX = 500
GREP_BIN = "/usr/bin/grep"
#: read_document: characters returned per call (the rest by `offset`), as the bash setups' 64 KiB output cut.
READ_CHARS = 60_000
#: Every file tool reply is cut here (bytes), with a note; the harness's tool-reply cap applies after it.
FILE_TOOL_REPLY_BYTES = 64 * 1024


def _cut(text: str, limit: int = FILE_TOOL_REPLY_BYTES) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text
    return raw[:limit].decode("utf-8", errors="ignore") + f"\n[reply cut at {limit // 1024} KB of {len(raw)} bytes]"


def corpus_rel(root: Path, given: str, *, folder: bool = False) -> str:
    """A path the model gave (`/corpus/x`, `x` or `./x`) as a path relative to `root`; ValueError when it leaves the
    corpus, names no such file (or folder, with `folder`), or goes through a symlink."""
    if not isinstance(given, str) or not given.strip() or "\0" in given:
        raise ValueError("give a path inside /corpus, e.g. /corpus/tickets/ticket_KEY.txt")
    rel = given.strip()
    if rel == MOUNT or rel.startswith(MOUNT + "/"):
        rel = rel[len(MOUNT):]
    rel = rel.lstrip("/")
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError("the path may not contain ..")
    rel = "/".join(parts)
    target = root.joinpath(*parts) if parts else root
    cur = root
    for p in parts:  # no symlink anywhere on the way (the corpus holds none; one would lead out of it)
        cur = cur / p
        if cur.is_symlink():
            raise ValueError(f"{MOUNT}/{rel} is not a regular file of the corpus")
    if folder:
        if not target.is_dir():
            raise ValueError(f"no folder {MOUNT}/{rel}")
    elif not target.is_file():
        raise ValueError(f"no file {MOUNT}/{rel}" + (" (it is a folder)" if target.is_dir() else ""))
    return rel


GREP_DESCRIPTION = (f"File search: find the files in {MOUNT} whose text matches a pattern (GNU grep, extended "
                    "regular expression; case-insensitive unless `case_sensitive`; `fixed` for a plain string). "
                    f"Returns the matching file paths (up to `max_files`, default {GREP_DEFAULT_FILES}, at most "
                    f"{GREP_MAX_FILES}) with up to {GREP_LINES_PER_FILE} matching lines each and their line numbers. "
                    f"`folder` limits the search to one folder (e.g. tickets, code/rucio-flux). Read a whole file "
                    "with read_document.")
GREP_SCHEMA = {"type": "object", "properties": {
    "pattern": {"type": "string", "description": "What to find: an extended regular expression, or a plain string "
                                                 "with `fixed`."},
    "fixed": {"type": "boolean", "description": "Treat the pattern as a plain string (default false)."},
    "case_sensitive": {"type": "boolean", "description": "Match case (default false)."},
    "folder": {"type": "string", "description": f"A folder of {MOUNT} to search in (default: all of it)."},
    "max_files": {"type": "integer", "minimum": 1, "maximum": GREP_MAX_FILES,
                  "description": f"How many matching files to list (default {GREP_DEFAULT_FILES})."}},
    "required": ["pattern"], "additionalProperties": False}
READ_DESCRIPTION = (f"Read one document of {MOUNT} as text: the whole file, {READ_CHARS:,} characters per call; "
                    "`offset` (characters) reads further into a longer file. Give the path as the other tools "
                    f"return it (e.g. {MOUNT}/tickets/ticket_<KEY>.txt).")
READ_SCHEMA = {"type": "object", "properties": {
    "path": {"type": "string", "description": f"The file, e.g. {MOUNT}/code/<repo>/<path>."},
    "offset": {"type": "integer", "minimum": 0, "description": "Start at this character (default 0)."}},
    "required": ["path"], "additionalProperties": False}


def grep_files(root: Path, args: dict, *, grep_bin: str = GREP_BIN, timeout_s: float = GREP_TIMEOUT_S) -> str:
    """The grep_files reply (module section above). grep runs with an argument list (no shell), `-e PATTERN`, on the
    corpus folder only, and is killed at `timeout_s`."""
    import subprocess

    if not isinstance(args, dict):
        raise ValueError("give the arguments as an object")
    pattern = args.get("pattern")
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("give a non-empty `pattern`")
    if len(pattern) > GREP_PATTERN_MAX or "\n" in pattern or "\0" in pattern:
        raise ValueError(f"`pattern` must be one line of at most {GREP_PATTERN_MAX} characters")
    for k in ("fixed", "case_sensitive"):
        if k in args and not isinstance(args[k], bool):
            raise ValueError(f"`{k}` must be true or false")
    max_files = args.get("max_files", GREP_DEFAULT_FILES)
    if not isinstance(max_files, int) or isinstance(max_files, bool) or not 1 <= max_files <= GREP_MAX_FILES:
        raise ValueError(f"`max_files` must be an integer from 1 to {GREP_MAX_FILES}")
    where = corpus_rel(root, args["folder"], folder=True) if args.get("folder") else ""
    argv = [grep_bin, "-r", "-I", "-n", "-m", str(GREP_LINES_PER_FILE), "--no-messages",
            "-F" if args.get("fixed") else "-E"]
    if not args.get("case_sensitive"):
        argv.append("-i")
    argv += ["-e", pattern, "--", where or "."]
    proc = subprocess.Popen(argv, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env={"LC_ALL": "C.UTF-8"})
    files: dict[str, list[str]] = {}
    capped = timed_out = False
    import threading

    timer = threading.Timer(timeout_s, proc.kill)
    timer.start()
    try:
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip("\n")
            path, sep, rest = line.partition(":")
            if not sep:
                continue
            path = path[2:] if path.startswith("./") else path
            if path not in files:
                if len(files) >= GREP_COUNT_CAP:
                    capped = True
                    proc.kill()
                    break
                files[path] = []
            files[path].append(rest)
    finally:
        timer.cancel()
        proc.stdout.close()
        rc = proc.wait()
    timed_out = rc in (-9, 137) and not capped
    if rc == 2 and not files:
        raise ValueError("grep refused the pattern (an invalid regular expression?); try `fixed`: true")
    names = sorted(files)
    count = f"at least {len(names):,}" if capped else f"{len(names):,}"
    head = (f"{count} files match" + (f" in {MOUNT}/{where}" if where else "")
            + (f" (search stopped after {timeout_s:.0f} s: incomplete)" if timed_out else "")
            + (f"; showing {min(max_files, len(names))}" if names else ""))
    blocks = [head]
    for path in names[:max_files]:
        shown = []
        for entry in files[path][:GREP_LINES_PER_FILE]:
            num, _, text = entry.partition(":")
            text = text if len(text) <= GREP_LINE_CHARS else text[:GREP_LINE_CHARS] + " …"
            shown.append(f"  {num}: {text}")
        blocks.append(f"{MOUNT}/{path}\n" + "\n".join(shown))
    if len(names) > max_files:
        blocks.append(f"[{len(names) - max_files:,} more files not shown: narrow the pattern or the folder]")
    return _cut("\n".join(blocks))


def read_document(root: Path, args: dict) -> str:
    """The read_document reply: the file's text from `offset`, READ_CHARS characters, with where it is in the file."""
    if not isinstance(args, dict):
        raise ValueError("give the arguments as an object")
    rel = corpus_rel(root, args.get("path"))
    offset = args.get("offset", 0)
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError("`offset` must be a whole number of characters, 0 or more")
    raw = (root / rel).read_bytes()
    if b"\0" in raw[:8192]:
        return f"{MOUNT}/{rel}: not a text file ({len(raw):,} bytes)"
    text = raw.decode("utf-8", errors="replace")
    n = len(text)
    if offset >= n and n:
        raise ValueError(f"`offset` {offset:,} is past the end of {MOUNT}/{rel} ({n:,} characters)")
    end = min(n, offset + READ_CHARS)
    head = f"{MOUNT}/{rel}, characters {offset:,} to {end:,} of {n:,}"
    tail = f"\n[the document continues: read_document with offset {end}]" if end < n else ""
    return _cut(f"{head}\n{text[offset:end]}{tail}")


def file_tools(root: str | Path, *, grep: bool = True, read: bool = True) -> list:
    """The LocalTools over the corpus folder `root`: grep_files (unless grep=False) and read_document (unless
    read=False); at least one of them."""
    import answer as answer_mod

    if not (grep or read):
        raise ValueError("file_tools: grep and read both off leaves no tool")
    root = Path(root).resolve()
    tools = []
    if grep:
        tools.append(answer_mod.LocalTool(name="grep_files", description=GREP_DESCRIPTION, input_schema=GREP_SCHEMA,
                                          call=lambda args: grep_files(root, args)))
    if read:
        tools.append(answer_mod.LocalTool(name="read_document", description=READ_DESCRIPTION,
                                          input_schema=READ_SCHEMA, call=lambda args: read_document(root, args)))
    return tools


def file_tools_record(*, grep: bool = True, read: bool = True) -> dict[str, Any]:
    """What a run records about the file tools (their limits; no host path)."""
    out: dict[str, Any] = {"tools": [n for n, on in (("grep_files", grep), ("read_document", read)) if on]}
    if grep:
        out.update(grep="GNU grep -r -I -n -E|-F [-i]", grep_max_files=GREP_MAX_FILES,
                   grep_lines_per_file=GREP_LINES_PER_FILE, grep_timeout_s=GREP_TIMEOUT_S)
    else:
        out["grep"] = None
    if read:
        out["read_chars"] = READ_CHARS
    out["reply_cap_bytes"] = FILE_TOOL_REPLY_BYTES
    return out
