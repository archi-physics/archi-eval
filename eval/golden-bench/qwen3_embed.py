"""Qwen/Qwen3-Embedding-4B on this host: one encoder, served as `/v1/embeddings` on a loopback address.

    python qwen3_embed.py serve --port 8811 [--device cpu --dtype bf16 --threads 16]      # CPU, query vectors
    python qwen3_embed.py serve --port 8811 --device cuda:0 --dtype fp16                  # a GPU, index builds

The recipe is the model card's, as the paper's CompOps index used it: revision
REVISION, last-token pooling with left padding, at most MAX_LEN tokens per text (longer texts are cut, and counted),
L2 normalisation in fp32, 2,560 dimensions. Documents are embedded as they are; search queries get QUERY_PREFIX, which
the index names (`embedding.query_prefix`) and the harness puts before each query (corpus_index.Embedder), so this
server never adds an instruction itself.

The server answers POST /v1/embeddings ({"model", "input": str or [str], "dimensions"?}) in OpenAI's shape, with
`usage.prompt_tokens` (tokens after the cut); GET /v1/models; GET /health. It binds a loopback address only (embedding
text is private and must stay on the host), takes at most MAX_INPUTS texts of at most MAX_TEXT_CHARS characters per
request, and encodes one request at a time. torch and transformers are imported only when the model loads.
"""
from __future__ import annotations

import argparse
import asyncio
import ipaddress
import os
import sys
import time
from typing import Any

MODEL = "Qwen/Qwen3-Embedding-4B"
REVISION = "5cf2132abc99cad020ac570b19d031efec650f2b"  # HF main on 2026-10-15 (lastModified 2025-06-20)
DIMENSIONS = 2560
MAX_LEN = 1024
TASK = "Given a web search query, retrieve relevant passages that answer the query"
QUERY_PREFIX = f"Instruct: {TASK}\nQuery:"
MAX_INPUTS = 256
MAX_TEXT_CHARS = 100_000


class Encoder:
    """Last-token pooled, L2-normalised Qwen3 embeddings (the model card's recipe)."""

    def __init__(self, model: str = MODEL, revision: str = REVISION, device: str = "cpu", dtype: str = "bf16",
                 max_len: int = MAX_LEN, threads: int | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        dtypes = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision, padding_side="left")
        self.model = AutoModel.from_pretrained(model, revision=revision, torch_dtype=dtypes[dtype])
        self.model.to(device).eval()
        self.device, self.max_len, self.dtype = device, max_len, dtype
        self.dim = int(self.model.config.hidden_size)

    def encode(self, texts: list[str], max_tokens: int = 16384, max_batch: int = 64):
        """-> (float32 array (n, dim), token counts after the cut, texts cut at max_len)."""
        import numpy as np
        import torch.nn.functional as F

        torch = self.torch
        n = len(texts)
        lens = np.asarray([len(x) for x in self.tok(texts, truncation=False)["input_ids"]], dtype=np.int64)
        capped = np.minimum(lens, self.max_len)
        order = np.argsort(-capped, kind="stable")
        out = np.zeros((n, self.dim), dtype=np.float32)
        i = 0
        with torch.inference_mode():
            while i < n:
                longest = max(int(capped[order[i]]), 1)
                bs = max(1, min(max_batch, max_tokens // longest))
                idx = order[i:i + bs]
                batch = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=self.max_len,
                                 return_tensors="pt").to(self.device)
                h = self.model(**batch).last_hidden_state[:, -1].float()  # left padding: last position = last token
                if not torch.isfinite(h).all():
                    raise RuntimeError("the model returned NaN or inf; rerun with --dtype fp32")
                out[idx] = F.normalize(h, p=2, dim=1).cpu().numpy()
                i += bs
        return out, capped, int((lens > self.max_len).sum())


def loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def make_app(encoder: Any, *, model_name: str = MODEL, dims: int = DIMENSIONS):
    """The Starlette app around `encoder` (anything with `encode(texts) -> (vectors, token counts, cut)`)."""
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    lock = asyncio.Lock()
    stats = {"requests": 0, "texts": 0, "tokens": 0, "cut": 0, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                          time.gmtime())}

    def err(status: int, msg: str) -> JSONResponse:
        return JSONResponse({"error": {"message": msg, "type": "invalid_request_error"}}, status_code=status)

    async def embeddings(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return err(400, "the body is not JSON")
        if not isinstance(body, dict):
            return err(400, "the body must be an object")
        if body.get("model") != model_name:
            return err(404, f"this server serves {model_name} only")
        if body.get("dimensions") not in (None, dims):
            return err(400, f"dimensions must be {dims} (or left out)")
        inp = body.get("input")
        texts = [inp] if isinstance(inp, str) else inp
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            return err(400, "input must be a string or a non-empty list of strings")
        if len(texts) > MAX_INPUTS or any(len(t) > MAX_TEXT_CHARS for t in texts):
            return err(413, f"at most {MAX_INPUTS} texts of at most {MAX_TEXT_CHARS} characters per request")
        async with lock:
            vecs, toks, cut = await asyncio.to_thread(encoder.encode, texts)
        n_tok = int(sum(int(t) for t in toks))
        stats.update(requests=stats["requests"] + 1, texts=stats["texts"] + len(texts),
                     tokens=stats["tokens"] + n_tok, cut=stats["cut"] + cut)
        return JSONResponse({"object": "list", "model": model_name,
                             "data": [{"object": "embedding", "index": i, "embedding": v.tolist()}
                                      for i, v in enumerate(vecs)],
                             "usage": {"prompt_tokens": n_tok, "total_tokens": n_tok}})

    async def models(_request: Request):
        return JSONResponse({"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "local",
                                                         "dimensions": dims, "max_len": MAX_LEN,
                                                         "revision": REVISION}]})

    async def health(_request: Request):
        return JSONResponse({"ok": True, **stats})

    return Starlette(routes=[Route("/v1/embeddings", embeddings, methods=["POST"]),
                             Route("/v1/models", models, methods=["GET"]),
                             Route("/health", health, methods=["GET"])])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="serve /v1/embeddings on a loopback address")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--device", default="cpu")
    s.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="bf16")
    s.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    s.add_argument("--revision", default=REVISION)
    a = p.parse_args(argv)
    if not loopback(a.host):
        p.error(f"--host {a.host}: the server binds a loopback address only (embedding text stays on this host)")
    import uvicorn

    t0 = time.time()
    enc = Encoder(revision=a.revision, device=a.device, dtype=a.dtype, threads=a.threads)
    if enc.dim != DIMENSIONS:
        raise SystemExit(f"the model has {enc.dim} dimensions, not {DIMENSIONS}")
    print(f"{MODEL} rev {a.revision[:8]} on {a.device} ({a.dtype}) loaded in {time.time() - t0:.0f} s; "
          f"serving http://{a.host}:{a.port}/v1/embeddings", flush=True)
    uvicorn.run(make_app(enc), host=a.host, port=a.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
