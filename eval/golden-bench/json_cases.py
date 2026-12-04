"""Load a golden set stored as one JSON file per case, as a config file describes it.

A deployment keeps only a config (JSON) next to its data; the loading code is
shared. `cases.load_adapter("<config>.json")` returns an adapter bound to the
config. The case set itself is read from a host path at run time and never
copied into a repository.

Config keys (dotted paths address nested fields of a case file):

  glob                 case files under the root, e.g. "tier-1/*/*/*.json"
  expected_cases       stop the load unless exactly this many cases (optional)
  fields               id, question, reference_answer, category, time_sensitive,
                       atoms: where each lives in a case file
  group_path_part      the group is this part of the file's path under the root
                       (e.g. 1 for tier-1/<group>/...); optional
  subgroup_path_part   the same for a subgroup; optional
  status_from_filename_prefix  the file name up to the first "." is a status
  fixtures_field       recorded external-tool responses: [{tool, match, returns}]
  fixture_tool_map     {"<prefix in the data>": "<prefix of the tool schema name>"};
                       a fixture whose tool matches no prefix stops the load
  forbidden_url_field  the case's source URL, forbidden in the graph (leakage guard)
  forbidden_url_must_contain   stop the load unless the URL contains this
  forbidden_id_from_url        the URL's last path segment is a forbidden id
  id_pattern           regular expression with a group `id`: URLs carrying an id
  leak_prefilter       substrings every forbidden string and id_pattern match holds
  private_text_fields  more private text for scan_private (raw source text, notes)
  private_fixture_returns      also scan for the fixtures' recorded responses

Each atom keeps `id`, `text` and `required` (a boolean every atom must
carry; a missing one stops the load); atoms carry `answer_source`
`unknown` unless `fields.atom_answer_source` names a per-atom field.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def _get(d: Any, path: str | None, default: Any = None) -> Any:
    if not path:
        return default
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _required(atom: dict, f: Path) -> bool:
    """An atom must say whether it is required; a missing flag is not read as True."""
    if not isinstance(atom.get("required"), bool):
        raise SystemExit(f"{f.name}: atom {atom.get('id')!r} has no boolean `required`")
    return atom["required"]


class JsonCases:
    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        self.cfg: dict[str, Any] = json.loads(self.config_path.read_text())
        self.ID_PATTERN = self.cfg.get("id_pattern")
        self.LEAK_PREFILTER = self.cfg.get("leak_prefilter")

    def files(self, root: str | Path) -> list[Path]:
        files = sorted(Path(root).glob(self.cfg["glob"]))
        if not files:
            raise SystemExit(f"no case files match {self.cfg['glob']} under {root}")
        return files

    def digest(self, root: str | Path) -> str:
        """sha256 over each case file's path (relative to the root) and bytes, in sorted order."""
        h = hashlib.sha256()
        for f in self.files(root):
            h.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes() + b"\0")
        return h.hexdigest()

    def map_fixture_tool(self, name: str) -> str:
        for src, dst in (self.cfg.get("fixture_tool_map") or {}).items():
            if name.startswith(src):
                return dst + name[len(src):]
        raise SystemExit(f"fixture tool {name!r}: no schema-name mapping in {self.config_path.name}")

    def _case(self, f: Path, root: Path) -> dict[str, Any]:
        cfg, fields = self.cfg, self.cfg["fields"]
        d = json.loads(f.read_text())
        parts = f.relative_to(root).parts
        atoms = _get(d, fields["atoms"]) or []
        if not atoms:
            raise SystemExit(f"{f.name}: no atoms")
        q: dict[str, Any] = {
            "id": _get(d, fields["id"]),
            "question": _get(d, fields["question"]),
            "reference_answer": _get(d, fields.get("reference_answer"), "") or "",
            "category": _get(d, fields.get("category"), "unknown") or "unknown",
            "time_sensitive": bool(_get(d, fields.get("time_sensitive"), False)),
            "atoms": [{"id": a["id"], "text": a["text"], "required": _required(a, f),
                       "answer_source": (a.get(fields["atom_answer_source"]) if fields.get("atom_answer_source")
                                         else None) or "unknown",
                       "implicit": False} for a in atoms],
        }
        if not q["id"] or not q["question"]:
            raise SystemExit(f"{f.name}: no id or question")
        if cfg.get("group_path_part") is not None:
            q["group"] = parts[cfg["group_path_part"]]
        if cfg.get("subgroup_path_part") is not None:
            q["subgroup"] = parts[cfg["subgroup_path_part"]]
        if cfg.get("status_from_filename_prefix"):
            q["status"] = f.name.split(".", 1)[0]
        if cfg.get("fixtures_field"):
            q["fixtures"] = [{"tool": self.map_fixture_tool(x["tool"]), "match": x.get("match") or {},
                              "returns": x["returns"]} for x in _get(d, cfg["fixtures_field"]) or []]
        if cfg.get("forbidden_url_field"):
            url = _get(d, cfg["forbidden_url_field"]) or ""
            must = cfg.get("forbidden_url_must_contain")
            if not url or (must and must not in url):
                raise SystemExit(f"{q['id']}: source url missing or not under {must}")
            q["forbidden"] = [url]
            if cfg.get("forbidden_id_from_url"):
                tail = url.rstrip("/").rsplit("/", 1)[-1]
                if not tail.isdigit():
                    raise SystemExit(f"{q['id']}: source url does not end in a numeric id")
                q["forbidden_ids"] = [tail]
        return q

    def load(self, root: str | Path, *, expected: int | None | str = "config") -> list[dict[str, Any]]:
        root = Path(root)
        out = [self._case(f, root) for f in self.files(root)]
        ids = [q["id"] for q in out]
        if len(set(ids)) != len(ids):
            raise SystemExit("duplicate case ids")
        want = self.cfg.get("expected_cases") if expected == "config" else expected
        if want is not None and len(out) != want:
            raise SystemExit(f"expected {want} cases, found {len(out)}")
        return out

    def private_texts(self, root: str | Path) -> Iterable[str]:
        for f in self.files(root):
            d = json.loads(f.read_text())
            for path in self.cfg.get("private_text_fields") or []:
                v = _get(d, path)
                if isinstance(v, str) and v:
                    yield v
            if self.cfg.get("private_fixture_returns") and self.cfg.get("fixtures_field"):
                for x in _get(d, self.cfg["fixtures_field"]) or []:
                    yield json.dumps(x.get("returns"), ensure_ascii=False)
