"""Load the CMS 42-question golden set from the CMS benchmark bundle (a zip in the export format).

The bundle is PRIVATE data and comes in two versions, answer key v0 and answer key v1. It is read from a host
path at run time and never copied into any repository. Nothing this module returns may be written to a committed
file except question ids and counts.

What identifies the bundle is private too, so it comes from the environment and not from this file:

  CMS_BUNDLE_ROOT          the folder inside the zip that holds benchmark.json, labels.json and
                           export_manifest.json. Unset: the zip's only folder with a benchmark.json.
  CMS_BUNDLE_ANSWER_KEYS   the answer keys, as `v0=<sha256 of the zip>,v1=<sha256 of the zip>`; any other file is
                           then refused. Unset: every bundle loads and no answer-key version is recorded.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any

ROOT_ENV = "CMS_BUNDLE_ROOT"
ANSWER_KEYS_ENV = "CMS_BUNDLE_ANSWER_KEYS"


def _answer_keys(spec: str) -> dict[str, str]:
    """ANSWER_KEYS_ENV's value as {version: sha256 of the zip}."""
    keys: dict[str, str] = {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        name, _, sha = (s.strip() for s in item.partition("="))
        if not name or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise SystemExit(f"{ANSWER_KEYS_ENV}: each entry is <version>=<sha256 of the zip, 64 lower-case hex>")
        keys[name] = sha
    return keys


#: The bundle's answer keys by version: the sha256 of each zip. v0 is the bundle as delivered; v1 is v0 with a
#: patch to some atoms applied. The questions are the same in both; only atoms differ. Empty: no file is refused.
ANSWER_KEYS = _answer_keys(os.environ.get(ANSWER_KEYS_ENV, ""))
#: The question set's folder inside the bundle, ending in "/" ("" looks for it: `_root`).
_ROOT = "".join(p + "/" for p in os.environ.get(ROOT_ENV, "").strip().split("/") if p)
EXPECTED_QUESTIONS = 42
#: Item labels set by hand or computed by the export, copied from labels.json into each question's `labels`.
ITEM_LABELS = ("tier", "time_sensitive", "provenance", "task_type", "domain", "multi_record", "implicit_ask",
               "multi_source", "changed_over_time", "paired_with")


def load(bundle: str | Path) -> list[dict[str, Any]]:
    """Return the 42 questions: id, question, reference answer, atoms, labels.

    Each atom carries id, text, required, and the bundle's label fields
    (answer_source, implicit). `time_sensitive` and `tier` are read from
    labels.json (in benchmark.json `time_sensitive` is always false), and
    every item label is kept under `labels`. Refuses a bundle whose sha256
    is not one of ANSWER_KEYS (when any are set), and a question or atom
    that labels.json does not describe.
    """
    answer_key(bundle)  # refuses a bundle that is not one of ANSWER_KEYS
    with zipfile.ZipFile(bundle) as z:
        root = _root(z)
        bench = json.loads(z.read(root + "benchmark.json"))
        labels = json.loads(z.read(root + "labels.json"))
    out = merge(bench, labels)
    if len(out) != EXPECTED_QUESTIONS:
        raise SystemExit(f"expected {EXPECTED_QUESTIONS} questions, found {len(out)}")
    return out


def merge(bench: list[dict], labels: dict, *, require_required: bool = False) -> list[dict[str, Any]]:
    """An export (benchmark.json items + labels.json) as harness cases.

    `require_required`: an atom must carry a boolean `required` (export_dir.py, the standard's rule); the CMS
    bundle keeps the older default of True for an atom without one.
    """
    out = []
    for q in bench:
        atoms = q["expected_atoms"]
        if isinstance(atoms, str):
            atoms = ast.literal_eval(atoms)
        lab = labels.get(q["id"])
        if lab is None:
            raise SystemExit(f"labels.json has no entry for {q['id']}")
        if "time_sensitive" not in lab or "tier" not in lab:
            raise SystemExit(f"labels.json entry {q['id']} lacks time_sensitive or tier")
        lab_atoms = {a["id"]: a for a in lab.get("atoms", [])}
        merged = []
        for a in atoms:
            la = lab_atoms.get(a["id"])
            if la is None:
                raise SystemExit(f"labels.json has no atom {a['id']} for {q['id']}")
            merged.append({
                "id": a["id"],
                "text": a["text"],
                "required": _required(a, q["id"], require_required),
                "answer_source": la.get("answer_source", "unknown"),
                "implicit": bool(la.get("implicit", False)),
            })
        out.append({
            "id": q["id"],
            "question": q["question"],
            "reference_answer": q.get("answer") or "",
            "category": q.get("category", "unknown"),
            "time_sensitive": bool(lab["time_sensitive"]),
            "tier": lab["tier"],
            "labels": {k: lab.get(k) for k in ITEM_LABELS},
            "atoms": merged,
        })
    return out


def _required(atom: dict, qid: str, strict: bool) -> bool:
    if strict:
        if not isinstance(atom.get("required"), bool):
            raise SystemExit(f"{qid}: atom {atom.get('id')!r} has no boolean `required`")
        return atom["required"]
    return bool(atom.get("required", True))


def _root(z: zipfile.ZipFile) -> str:
    """The question set's folder inside the bundle: _ROOT, else the zip's only folder with a benchmark.json."""
    names = z.namelist()
    if _ROOT:
        if _ROOT + "benchmark.json" not in names:
            raise SystemExit(f"the bundle has no {_ROOT}benchmark.json ({ROOT_ENV})")
        return _ROOT
    roots = sorted({n[:-len("benchmark.json")] for n in names if n.rsplit("/", 1)[-1] == "benchmark.json"})
    if len(roots) != 1:
        raise SystemExit(f"the bundle has {len(roots)} folders with a benchmark.json {roots}: name the question "
                         f"set's folder in {ROOT_ENV}")
    return roots[0]


def digest(bundle: str | Path) -> str:
    """sha256 of the bundle file (the run record's `bundle_sha256`); with ANSWER_KEYS set, refuses a bundle that
    is no answer key."""
    d = hashlib.sha256(Path(bundle).read_bytes()).hexdigest()
    if ANSWER_KEYS and d not in ANSWER_KEYS.values():
        raise SystemExit(f"bundle sha256 {d} is not a recorded answer key ({_known()})")
    return d


def answer_key(bundle: str | Path) -> str | None:
    """The answer-key version (`v0`, `v1`) of the bundle file, by its sha256. With ANSWER_KEYS set, any other
    file is refused; with none set, the version is None."""
    return answer_key_of(digest(bundle))


def answer_key_of(sha256: str | None) -> str | None:
    """The answer-key version a bundle sha256 belongs to, or None (not a CMS bundle)."""
    return next((k for k, v in ANSWER_KEYS.items() if v == sha256), None)


def _known() -> str:
    return ", ".join(f"{k} {v[:16]}..." for k, v in ANSWER_KEYS.items())


def export_manifest_digest(bundle: str | Path) -> str:
    """sha256 of the golden export's export_manifest.json inside the bundle (the run record)."""
    with zipfile.ZipFile(bundle) as z:
        return hashlib.sha256(z.read(_root(z) + "export_manifest.json")).hexdigest()
