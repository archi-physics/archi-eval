"""Build the vector index of a raw-source corpus (corpus_index.py) for our agent's `search` tool.

    EMBED_KEY_FILE=<mode-600 OpenRouter key file> python build_index.py --corpus DIR --out DIR \\
        --ledger LEDGER.jsonl --cap-usd 100 [--batch 100] [--workers 4]
    python build_index.py --corpus DIR --out DIR --estimate      # chunk only: counts and cost estimate, no call

Steps, each resumable (the work folder is <out>/build.sqlite):

1. The corpus digest (corpus_index.corpus_digest). A build folder made from another corpus, or with other chunk or
   embedding settings, is refused.
2. Chunks: every document of every file (but the corpus root's _* lists), cut into CHUNK_CHARS pieces, numbered in
   path order. Done once.
3. Embeddings: batches of chunks without a vector, `--workers` at a time. Each call is charged to `--ledger` before
   its vectors are kept, and refused when the ledger's total plus its worst case would pass `--cap-usd`
   (llm.BudgetExceeded): the build stops there and a rerun goes on from the first chunk without a vector, so no
   chunk is paid for twice. Vectors are L2-normalised; the largest correction is recorded.
4. When every chunk has a vector: chunks.sqlite, vectors.f32.npy and index.json (`complete: true`).

The ledger is this work's own: embeddings and query embeddings are capped on a ledger of their own.

A Qwen3-Embedding-4B index on local GPUs, one server per GPU:

    for g in 0 1 2 3; do python qwen3_embed.py serve --port 881$g --device cuda:$g --dtype fp16 & done
    python build_index.py --corpus DIR --out DIR --ledger LEDGER.jsonl --cap-usd 0 \
        --model Qwen/Qwen3-Embedding-4B --dimensions 2560 --embedded-text chunk --query-prefix qwen3 \
        --embed-url http://127.0.0.1:8810/v1/embeddings --embed-url http://127.0.0.1:8811/v1/embeddings \
        --embed-url http://127.0.0.1:8812/v1/embeddings --embed-url http://127.0.0.1:8813/v1/embeddings \
        --batch 64 --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import corpus_index as ci
import llm

#: --embedded-text: what is embedded for a chunk (the recorded words are the index's `chunker.embedded_text`).
EMBEDDED_TEXT = {"path+chunk": "corpus path, then chunk", "chunk": "chunk"}


#: Files at the corpus root whose names start with "_" are the corpus's own lists (_index.tsv: path, URL, title;
#: _export.json), not documents: the agents still read them, vector search does not return them.
SKIPPED = "files at the corpus root named _*"


def skipped(rel: str) -> bool:
    return "/" not in rel and rel.startswith("_")


#: Settings that make an index what it is; a build folder holding other ones is refused.
def build_settings(model: str, dims: int, *, embedded_text: str = "path+chunk", endpoint: str | None = None,
                   query_prefix: str | None = None) -> dict:
    emb = {"model": model, "dimensions": dims, "endpoint": endpoint or "openrouter /api/v1/embeddings"}
    if query_prefix:
        emb["query_prefix"] = query_prefix
    return {"chunker": {"version": ci.CHUNKER_VERSION, "chunk_chars": ci.CHUNK_CHARS, "overlap": ci.CHUNK_OVERLAP,
                        "units": "Jira issue, git commit or file", "embedded_text": EMBEDDED_TEXT[embedded_text],
                        "skipped": SKIPPED},
            "embedding": emb}


class RoundRobin:
    """Several Embedders (one per local GPU server) used in turn, with one ledger: `embed` as Embedder's."""

    def __init__(self, embedders: list):
        import itertools
        import threading

        self.embedders, self.ledger = embedders, embedders[0].ledger
        self._next, self._lock = itertools.cycle(embedders), threading.Lock()

    def embed(self, texts, *, purpose, qid=""):
        with self._lock:
            e = next(self._next)
        return e.embed(texts, purpose=purpose, qid=qid)

    def close(self):
        for e in self.embedders:
            e.close()


def _db(out: Path) -> sqlite3.Connection:
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    con = sqlite3.connect(out / "build.sqlite")
    con.executescript("""
        CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, path TEXT NOT NULL, unit TEXT NOT NULL,
                                           start INTEGER NOT NULL, end INTEGER NOT NULL, text TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS vectors (id INTEGER PRIMARY KEY, v BLOB NOT NULL);""")
    return con


def _meta(con: sqlite3.Connection, k: str):
    row = con.execute("SELECT v FROM meta WHERE k = ?", (k,)).fetchone()
    return None if row is None else json.loads(row[0])


def _set_meta(con: sqlite3.Connection, k: str, v) -> None:
    con.execute("INSERT OR REPLACE INTO meta (k, v) VALUES (?, ?)", (k, json.dumps(v)))


def prepare(corpus: Path, out: Path, settings: dict) -> tuple[sqlite3.Connection, dict]:
    """Steps 1 and 2: the corpus digest (checked against an earlier build) and the chunks (made once)."""
    digest = ci.corpus_digest(corpus)
    con = _db(out)
    have = _meta(con, "corpus")
    if have is not None and have != digest:
        raise SystemExit(f"build folder {out} was made from another corpus ({have['sha256'][:12]} != "
                         f"{digest['sha256'][:12]}); use a new --out")
    if _meta(con, "settings") not in (None, settings):
        raise SystemExit(f"build folder {out} was made with other chunk or embedding settings; use a new --out")
    _set_meta(con, "corpus", digest)
    _set_meta(con, "settings", settings)
    if not _meta(con, "chunked"):
        con.execute("DELETE FROM chunks")
        n = 0
        for rel in ci.corpus_files(corpus):
            if skipped(rel):
                continue
            for unit, text in ci.documents(corpus, rel):
                for a, b, piece in ci.chunks(text):
                    con.execute("INSERT INTO chunks (id, path, unit, start, end, text) VALUES (?, ?, ?, ?, ?, ?)",
                                (n, rel, unit, a, b, piece))
                    n += 1
        _set_meta(con, "chunked", True)
    con.commit()
    return con, digest


def estimate(con: sqlite3.Connection) -> dict:
    n, chars = con.execute("SELECT COUNT(*), COALESCE(SUM(LENGTH(text)), 0) FROM chunks").fetchone()
    paths = con.execute("SELECT COUNT(DISTINCT path) FROM chunks").fetchone()[0]
    by_top = dict(con.execute("SELECT substr(path, 1, instr(path || '/', '/') - 1), COUNT(*) FROM chunks GROUP BY 1"))
    # tokens: about 3 to 4 characters each for this mix of prose, code and logs
    return {"chunks": n, "chunk_chars": chars, "files_with_chunks": paths, "chunks_by_folder": by_top,
            "est_tokens": [round(chars / 4), round(chars / 3)],
            "est_cost_usd": [round(chars / 4 * ci.EMBED_PRICE_PER_M / 1e6, 2),
                             round(chars / 3 * ci.EMBED_PRICE_PER_M / 1e6, 2)]}


def embed_all(con: sqlite3.Connection, embedder, *, batch: int, workers: int, log=print,
              chunk_only: bool = False) -> dict:
    """Step 3. Returns counts; llm.BudgetExceeded / SpendUnknown / APIError stop it (what was paid is kept)."""
    import numpy as np

    todo = [r[0] for r in con.execute(
        "SELECT c.id FROM chunks c LEFT JOIN vectors v ON v.id = c.id WHERE v.id IS NULL ORDER BY c.id")]
    batches = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    max_fix = float(_meta(con, "max_norm_correction") or 0.0)
    done = 0

    def texts(ids):
        rows = con.execute(f"SELECT path, unit, text FROM chunks WHERE id IN ({','.join('?' * len(ids))}) "
                           "ORDER BY id", ids).fetchall()
        return [t if chunk_only else ci.embed_input(p, u, t) for p, u, t in rows]

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        it = iter(batches)
        stop = None

        def submit():
            ids = next(it, None)
            if ids is not None:
                pending[pool.submit(embedder.embed, texts(ids), purpose="index")] = ids
        for _ in range(workers):
            submit()
        while pending:
            fut = next(concurrent.futures.as_completed(pending))
            ids = pending.pop(fut)
            try:
                res = fut.result()
            except (llm.BudgetExceeded, llm.SpendUnknown, llm.APIError) as e:
                stop = stop or e  # let the calls in flight finish (they are charged); start no new one
                continue
            for cid, v in zip(ids, res.vectors):
                arr = np.asarray(v, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm == 0.0:
                    raise llm.APIError(f"embeddings: chunk {cid} came back as a zero vector")
                max_fix = max(max_fix, abs(norm - 1.0))
                con.execute("INSERT OR REPLACE INTO vectors (id, v) VALUES (?, ?)", (cid, (arr / norm).tobytes()))
            _set_meta(con, "max_norm_correction", max_fix)
            con.commit()
            done += len(ids)
            if stop is None:
                submit()
            if done % (batch * 50) < batch:
                log(f"{done}/{len(todo)} chunks embedded, ledger ${embedder.ledger.total():.4f}, "
                    f"{time.time() - t0:.0f} s", flush=True)
        if stop is not None:
            raise stop
    return {"embedded_now": done, "max_norm_correction": max_fix}


def finish(con: sqlite3.Connection, out: Path, digest: dict, settings: dict, ledger_total: float) -> dict:
    """Step 4: the index files, once every chunk has a vector."""
    import numpy as np

    n = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    have = con.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
    if n == 0 or have != n:
        raise SystemExit(f"index not complete: {have} of {n} chunks have a vector")
    dims = settings["embedding"]["dimensions"]
    vecs = np.lib.format.open_memmap(out / "vectors.f32.npy.tmp", mode="w+", dtype=np.float32, shape=(n, dims))
    for cid, blob in con.execute("SELECT id, v FROM vectors ORDER BY id"):
        vecs[cid] = np.frombuffer(blob, dtype=np.float32)
    vecs.flush()
    del vecs
    os.replace(out / "vectors.f32.npy.tmp", out / "vectors.f32.npy")
    dest = out / "chunks.sqlite"
    dest.unlink(missing_ok=True)
    con.execute("ATTACH DATABASE ? AS dest", (str(dest),))
    con.execute("CREATE TABLE dest.chunks (id INTEGER PRIMARY KEY, path TEXT NOT NULL, unit TEXT NOT NULL, "
                "start INTEGER NOT NULL, end INTEGER NOT NULL, text TEXT NOT NULL)")
    con.execute("INSERT INTO dest.chunks SELECT id, path, unit, start, end, text FROM chunks ORDER BY id")
    con.execute("CREATE INDEX dest.chunks_by_document ON chunks (path, unit, start)")  # "passage n of m" lookups
    con.commit()
    con.execute("DETACH DATABASE dest")
    meta = {"schema": ci.SCHEMA, "complete": True, "corpus": digest, **settings, "chunks": n,
            "max_norm_correction": _meta(con, "max_norm_correction"),
            "ledger_total_usd_at_finish": round(ledger_total, 6),
            "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files_sha256": {"chunks.sqlite": ci.file_sha256(dest),
                             "vectors.f32.npy": ci.file_sha256(out / "vectors.f32.npy")}}
    (out / "index.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n\n")[0])
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--estimate", action="store_true", help="chunk only; print counts and a cost estimate; no call")
    p.add_argument("--ledger", help="this work's spend ledger (JSONL)")
    p.add_argument("--cap-usd", type=float, help="the ledger's cap")
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--model", default=ci.EMBED_MODEL)
    p.add_argument("--dimensions", type=int, default=ci.EMBED_DIMENSIONS)
    p.add_argument("--embed-url", action="append", default=[],
                   help="the embeddings endpoint (default OpenRouter's); repeat for several local servers")
    p.add_argument("--embedded-text", choices=sorted(EMBEDDED_TEXT), default="path+chunk",
                   help="what is embedded per chunk: the corpus path then the chunk (default), or the chunk alone")
    p.add_argument("--query-prefix", help="the query instruction the index names: `qwen3` (qwen3_embed.QUERY_PREFIX) "
                                          "or the text itself")
    a = p.parse_args(argv)
    corpus, out = Path(a.corpus).resolve(), Path(a.out).resolve()
    if not corpus.is_dir():
        p.error(f"--corpus {corpus} is not a folder")
    if out == corpus or corpus in out.parents:
        p.error("--out must not be inside the corpus")
    qp = a.query_prefix
    if qp == "qwen3":
        import qwen3_embed  # no torch at import
        qp = qwen3_embed.QUERY_PREFIX
    urls = a.embed_url or [ci.EMBED_URL]
    endpoint = None
    if a.embed_url:
        from urllib.parse import urlsplit
        endpoint = ", ".join(sorted({f"{urlsplit(u).scheme}://{urlsplit(u).netloc}{urlsplit(u).path}" for u in urls}))
        if all(ci.is_loopback_url(u) for u in urls):
            endpoint = "local server(s) on this host " + urlsplit(urls[0]).path
    settings = build_settings(a.model, a.dimensions, embedded_text=a.embedded_text, endpoint=endpoint,
                              query_prefix=qp)
    con, digest = prepare(corpus, out, settings)
    est = estimate(con)
    print(json.dumps({"corpus": digest, **est}, indent=1), flush=True)
    if a.estimate:
        return 0
    if not a.ledger or a.cap_usd is None:
        p.error("--ledger and --cap-usd are required to embed")
    if a.batch < 1 or a.workers < 1:
        p.error("--batch and --workers must be positive")
    key = os.environ.get("EMBED_KEY_FILE")
    frees = [ci.embed_price(a.model, u)[1] for u in urls]  # SystemExit when the guard cannot price one
    if not key and any(f is None for f in frees):
        p.error("set EMBED_KEY_FILE to the mode-600 OpenRouter key file")
    ledger = llm.Ledger(a.ledger, a.cap_usd, 0.0, f"corpus-index-{digest['sha256'][:12]}")
    embs = [ci.Embedder(key, ledger, model=a.model, dimensions=a.dimensions, url=u) for u in urls]
    embedder = embs[0] if len(embs) == 1 else RoundRobin(embs)
    try:
        counts = embed_all(con, embedder, batch=a.batch, workers=a.workers, chunk_only=a.embedded_text == "chunk")
    except (llm.BudgetExceeded, llm.SpendUnknown, llm.APIError) as e:
        have = con.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
        print(f"STOP {type(e).__name__}: {e} ({have} of {est['chunks']} chunks have a vector; rerun to go on)",
              file=sys.stderr)
        return 3
    finally:
        embedder.close()
    meta = finish(con, out, digest, settings, ledger.total())
    print(json.dumps({**counts, "chunks": meta["chunks"], "index_files_sha256": meta["files_sha256"],
                      "ledger_total_usd": round(ledger.total(), 6)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
