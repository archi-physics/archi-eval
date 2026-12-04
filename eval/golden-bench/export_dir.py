"""Load a golden set in the export format (benchmark.json + labels.json) from a folder.

The folder holds `benchmark.json` (the items: id, question, answer,
expected_atoms, category), `labels.json` (per item: tier, time_sensitive and
the other labels, and per atom: answer_source, implicit) and, when the export
wrote one, `export_manifest.json`. golden.py reads the same format from the
CMS bundle zip; this module reads it from a folder and is stricter: every atom
must say whether it is required (a missing flag stops the load, never read as
True), and an item or atom labels.json does not describe stops it too.

In an eval.toml: `golden_set.loader = "export_dir"` and `golden_set.path` the
folder (usually `${SOMETHING}` on the host; the set is private).

`digest(path)` is the sha256 over benchmark.json's and labels.json's sha256
(the run record's `bundle_sha256`, and what an expected-sources file and an
eval.toml pin).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import golden

FILES = ("benchmark.json", "labels.json")


def _read(path: str | Path, name: str) -> bytes:
    p = Path(path) / name
    if not p.is_file():
        raise SystemExit(f"export_dir: no {name} in {path}")
    return p.read_bytes()


def load(path: str | Path) -> list[dict[str, Any]]:
    try:
        bench = json.loads(_read(path, "benchmark.json"))
        labels = json.loads(_read(path, "labels.json"))
    except json.JSONDecodeError as e:
        raise SystemExit(f"export_dir: not JSON ({e})") from None
    if not isinstance(bench, list) or not isinstance(labels, dict):
        raise SystemExit("export_dir: benchmark.json must be a list and labels.json an object")
    if not bench:
        raise SystemExit(f"export_dir: benchmark.json in {path} holds no items")
    for n, q in enumerate(bench, 1):
        if not isinstance(q, dict) or not isinstance(q.get("id"), str) or not q["id"]:
            raise SystemExit(f"export_dir: benchmark.json item {n} has no string `id`")
        for key in ("question", "expected_atoms"):
            if key not in q:
                raise SystemExit(f"export_dir: item {q['id']} has no `{key}`")
    out = golden.merge(bench, labels, require_required=True)
    ids = [q["id"] for q in out]
    if len(set(ids)) != len(ids):
        raise SystemExit("export_dir: an item id occurs twice")
    return out


def digest(path: str | Path) -> str:
    h = hashlib.sha256()
    for name in FILES:
        h.update(f"{name}\t{hashlib.sha256(_read(path, name)).hexdigest()}\n".encode())
    return h.hexdigest()


def export_manifest_digest(path: str | Path) -> str | None:
    p = Path(path) / "export_manifest.json"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
