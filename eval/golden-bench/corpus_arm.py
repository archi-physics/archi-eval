"""The `corpus-live` setup: the raw-source corpus read-only at /corpus in the sandbox, plus the live MCP servers.
No okg server, no okg tool and no okgq.

- **Corpus.** `--corpus` (a folder in this run's own work folder) is mounted read-only at /corpus in every sandbox of
  the run (sandbox.SandboxConfig.corpus); the agent reads it with its shell. Before any question the setup computes
  the corpus digest (corpus_index.corpus_digest); it is in the run record and in every record's setup, so a resume
  never mixes corpora.
- **Live servers.** Every `[[endpoints]]` entry of the live-tools file, as in `okg-live` (live_tools.live_endpoints,
  check_live). The file must name no okg server (live_tools refuses the name `okg` already).
- **search** (`--corpus-search`, our agent only): the vector `search` tool over `--corpus-index`
  (corpus_index.Index). The index must have been built from this very corpus (same digest), or the run is refused.
  Query embeddings go to OpenRouter with the key in $EMBED_KEY_FILE and are charged to `--embed-ledger`, capped
  at `--embed-cap`.
"""
from __future__ import annotations

import asyncio
import os
from typing import Any

import corpus_index
import live_tools
import llm


def build(ctx) -> Any:
    import arms  # here: arms imports this module to register the setup

    a = ctx.args
    # no live-tools file: the `corpus` arm (run.py lets only that arm come without one)
    spec = live_tools.load(a.live_tools) if getattr(a, "live_tools", None) else None
    endpoints, toks = live_tools.live_endpoints(spec) if spec is not None else ([], {})
    if any(ep.name == "okg" for ep in endpoints):
        raise SystemExit("corpus-live: the live-tools file names an okg server; this setup has none")
    record: dict[str, Any] = {"okg_server": None, "okgq": False, "corpus_mount": corpus_index.MOUNT,
                              **(spec.record() if spec is not None else {})}
    local_tools = []
    embedder = None
    index = None
    file_tools = bool(getattr(a, "corpus_file_tools", False))
    no_shell = getattr(a, "shell", "off") == "off"
    if getattr(a, "corpus_search", False):
        index = corpus_index.Index(a.corpus_index)
        ledger = llm.Ledger(a.embed_ledger, a.embed_cap, 0.0, a.run_id)
        emb = index.meta["embedding"]
        url = getattr(a, "embed_url", None) or corpus_index.EMBED_URL
        _price, free = corpus_index.embed_price(emb["model"], url)  # SystemExit when the guard cannot price it
        key = os.environ.get("EMBED_KEY_FILE")
        if not key and free is None:
            raise SystemExit("--corpus-search: set EMBED_KEY_FILE to the mode-600 OpenRouter key file for query "
                             "embeddings")
        embedder = corpus_index.Embedder(key, ledger, model=emb["model"], dimensions=emb["dimensions"], url=url,
                                         query_prefix=emb.get("query_prefix"))

        def embed(query: str) -> list[float]:
            return embedder.embed([query], purpose="search-query").vectors[0]
        reads = file_tools and not getattr(a, "corpus_no_read", False)
        hint = (corpus_index.SEARCH_READ_HINT_FILE_TOOLS if reads else corpus_index.SEARCH_READ_HINT_NONE) \
            if no_shell else None
        local_tools.append(corpus_index.search_tool(index, embed, read_hint=hint))
        record["search"] = {**index.record(), "embed_cap_usd": a.embed_cap, "top_k_default": corpus_index.DEFAULT_K,
                            "reply_cap_bytes": corpus_index.SEARCH_REPLY_BYTES, "query_embedder": embedder.record()}
    if file_tools:
        grep = not getattr(a, "corpus_no_grep", False)
        read = not getattr(a, "corpus_no_read", False)
        local_tools.extend(corpus_index.file_tools(a.corpus, grep=grep, read=read))
        record["file_tools"] = corpus_index.file_tools_record(grep=grep, read=read)

    async def prepare() -> dict[str, Any]:
        """Before any question: the corpus digest (and the index built from it), then every live server."""
        digest = await asyncio.to_thread(corpus_index.corpus_digest, a.corpus)
        if index is not None and index.meta["corpus"]["sha256"] != digest["sha256"]:
            raise SystemExit(f"corpus-live: the search index was built from another corpus "
                             f"({index.meta['corpus']['sha256'][:12]}, this corpus {digest['sha256'][:12]})")
        out = {"corpus": digest}
        if spec is not None:
            out.update(await live_tools.check_live(spec, toks, "corpus-live"))
        out.setdefault("setup", {})["corpus_sha256"] = digest["sha256"]
        if index is not None:
            out["setup"]["corpus_index_sha256"] = index.sha256
        return out

    def close() -> None:
        if embedder is not None:
            embedder.close()

    return arms.Toolset(endpoints=endpoints, local_tools=local_tools, record=record, prepare=prepare, close=close)
