"""Pick the case loader ("adapter") for a golden set.

`--loader` is either `golden` (the CMS bundle, golden.py, the default) or the
path to a JSON config for json_cases.py (one JSON file per case). A
deployment keeps only that config; the code is shared here.

An adapter offers:

- `load(path) -> list[dict]`: the cases. Each has `id`, `question`,
  `reference_answer`, `category`, `time_sensitive` and `atoms` (each `id`,
  `text`, `required`, `answer_source`), as `golden.load` returns them.
  Optional per-case keys the harness uses when present: `group` (reporting),
  `fixtures` (recorded external-tool responses for fixtures.py),
  `forbidden` and `forbidden_ids` (the leakage guard).
- optional `private_texts(path)`: more private text for scan_private.
- optional `ID_PATTERN` and `LEAK_PREFILTER`: the leakage guard's id pattern
  and SQL prefilter.
- optional `digest(path)`: an identity for the case set, recorded in results.
- optional `export_manifest_digest(path)`: the sha256 of the golden export's
  export_manifest.json, recorded in the run record.
- optional `answer_key_of(digest)`: the answer-key version (`v0`, `v1`) a digest
  belongs to, recorded in score.py's `judged_by`.
"""
from __future__ import annotations

import importlib


def load_adapter(spec: str = "golden"):
    if spec.endswith(".json"):
        from json_cases import JsonCases

        return JsonCases(spec)
    return importlib.import_module(spec)


def digest(adapter, path: str) -> str | None:
    if hasattr(adapter, "digest"):
        return adapter.digest(path)
    return getattr(adapter, "BUNDLE_SHA256", None)


def answer_key(adapter, digest: str | None) -> str | None:
    """The answer-key version of a golden set digest when the adapter has versioned keys (golden.py), else None."""
    f = getattr(adapter, "answer_key_of", None)
    return f(digest) if f else None


def export_manifest_digest(adapter, path: str) -> str | None:
    if hasattr(adapter, "export_manifest_digest"):
        return adapter.export_manifest_digest(path)
    return None
