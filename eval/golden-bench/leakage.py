"""Leakage guard: fail a run when the graph holds a case's source or answer.

A golden case is written from some source (a forum thread, a ticket). If that
source is in the graph, the agent can copy the reference answer and the run
measures lookup, not knowledge. Each case names what must not appear:

- `forbidden`: literal strings (for example the thread URL), matched
  case-insensitively, also without the URL scheme;
- `forbidden_ids`: ids that must not appear in a URL that `id_pattern`
  matches. `id_pattern` is a regular expression with one named group `id`,
  for example a forum URL followed by an optional slug and a topic number.

`scan_generation()` checks every node of one published generation (its id,
subtype and full attribute JSON, which carries the node's text and URLs) and
every edge (its endpoints, type and attribute JSON). It
reads through okg's Chronos checkout (`ChronosGraphStore.checkout_generation`),
the supported read path: bare SQL over `okg.v_nodes` is refused. It needs the
okg package, so run.py calls this file as a command with the okg venv's Python.
A `prefilter` (substrings every needle contains) narrows the rows in SQL;
the regular expressions then run on what is left. The DSN comes from OKG_DSN
only. The result holds case ids, node ids and counts, never node text.

Usage:
  OKG_DSN=... python leakage.py --needles NEEDLES.json --generation GEN --out OUT.json
  NEEDLES.json: {"cases": [{"id", "forbidden", "forbidden_ids"}], "id_pattern": ..., "prefilter": [...]}
Exit 0 when clean, 3 on any hit.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

@dataclass
class Needles:
    literals: dict[str, set[str]] = field(default_factory=dict)  # lower-cased literal -> case ids
    ids: dict[str, set[str]] = field(default_factory=dict)  # id -> case ids
    id_pattern: re.Pattern | None = None
    literal_re: re.Pattern | None = None


def _strip_scheme(s: str) -> str:
    return re.sub(r"^[a-z][a-z0-9+.-]*://", "", s, flags=re.I)


def build(cases: Iterable[dict[str, Any]], id_pattern: str | None = None) -> Needles:
    n = Needles(id_pattern=re.compile(id_pattern, re.I) if id_pattern else None)
    for q in cases:
        for lit in q.get("forbidden") or []:
            for form in {lit.strip().lower(), _strip_scheme(lit.strip()).lower()}:
                if len(form) < 12:
                    raise ValueError(f"case {q['id']}: forbidden string {form!r} is too short to scan for safely")
                n.literals.setdefault(form, set()).add(q["id"])
        for i in q.get("forbidden_ids") or []:
            n.ids.setdefault(str(i), set()).add(q["id"])
    if n.ids and n.id_pattern is None:
        raise ValueError("forbidden_ids need an id_pattern")
    if n.literals:
        n.literal_re = re.compile("|".join(re.escape(k) for k in sorted(n.literals, key=len, reverse=True)))
    return n


def scan_rows(rows: Iterable[tuple[str, str, str]], needles: Needles) -> dict[str, Any]:
    """rows: (node_id, subtype, text). Returns hits per case and the pattern's total URL count."""
    hits: list[dict[str, Any]] = []
    rows_scanned = 0
    pattern_urls = 0
    for node_id, subtype, text in rows:
        rows_scanned += 1
        low = (text or "").lower()
        if needles.literal_re is not None:
            for m in needles.literal_re.finditer(low):
                for case in sorted(needles.literals[m.group(0)]):
                    hits.append({"case": case, "node_id": node_id, "subtype": subtype, "kind": "literal"})
        if needles.id_pattern is not None:
            for m in needles.id_pattern.finditer(low):
                pattern_urls += 1
                for case in sorted(needles.ids.get(m.group("id"), ())):
                    hits.append({"case": case, "node_id": node_id, "subtype": subtype, "kind": "id"})
    uniq = {(h["case"], h["node_id"], h["kind"]): h for h in hits}
    return {"rows_scanned": rows_scanned, "pattern_urls_seen": pattern_urls,
            "hits": sorted(uniq.values(), key=lambda h: (h["case"], h["node_id"], h["kind"])),
            "cases_leaked": sorted({h["case"] for h in uniq.values()})}


_NODE_TEXT = "node_id || ' ' || coalesce(attrs::text, '')"
_EDGE_TEXT = "src || ' ' || edge_type || ' ' || dst || ' ' || coalesce(attrs::text, '')"


def check_prefilter(needles: Needles, prefilter: list[str] | None) -> None:
    """A prefilter may only narrow rows that cannot hold a needle.

    Every forbidden string must contain one of its substrings, and the id
    pattern must require one of them literally (checked on the pattern's text
    with escapes removed), or the scan could skip a hit.
    """
    if not prefilter:
        return
    pf = [p.lower() for p in prefilter]
    uncovered = [lit for lit in needles.literals if not any(p in lit for p in pf)]
    if uncovered:
        raise SystemExit(f"prefilter {prefilter} would skip forbidden strings {uncovered[:3]}")
    if needles.id_pattern is not None:
        literal = needles.id_pattern.pattern.replace("\\", "").lower()
        if not any(p in literal for p in pf):
            raise SystemExit(f"prefilter {prefilter} is not implied by the id pattern {needles.id_pattern.pattern!r}")


def scan_generation(dsn: str, generation: str, needles: Needles, prefilter: list[str] | None = None) -> dict[str, Any]:
    """Scan every node and every edge of one published generation (edges carry attrs, so a URL could sit there)."""
    check_prefilter(needles, prefilter)
    from okg.substrate.graph_store import ChronosGraphStore

    params: dict[str, Any] = {f"p{i}": f"%{p}%" for i, p in enumerate(prefilter or [])}

    def where(expr: str) -> str:
        if not prefilter:
            return ""
        return " WHERE " + " OR ".join(f"({expr}) ILIKE %(p{i})s" for i in range(len(prefilter)))

    store = ChronosGraphStore.connect(dsn, ensure_schema=False)
    try:
        graph = store.checkout_generation(generation)
        total = graph.query("SELECT count(*) AS n FROM okg.graph_nodes", {})[0]["n"]
        total_edges = graph.query("SELECT count(*) AS n FROM okg.graph_edges", {})[0]["n"]
        nodes = graph.query(f"SELECT node_id, subtype, {_NODE_TEXT} AS t FROM okg.graph_nodes{where(_NODE_TEXT)}",
                            params)
        edges = graph.query(f"SELECT edge_id, edge_type, {_EDGE_TEXT} AS t FROM okg.graph_edges{where(_EDGE_TEXT)}",
                            params)
    finally:
        store.close()
    if not total:
        raise SystemExit(f"generation {generation} has zero nodes: an empty corpus is a failed build, not a clean one")
    rows = [(r["node_id"], r["subtype"], r["t"]) for r in nodes]
    rows += [(f"edge:{r['edge_id']}", f"edge:{r['edge_type']}", r["t"]) for r in edges]
    res = scan_rows(rows, needles)
    res.update({"generation": generation, "nodes_in_generation": total, "edges_in_generation": total_edges,
                "rows_after_prefilter": res.pop("rows_scanned"), "node_rows_after_prefilter": len(nodes),
                "edge_rows_after_prefilter": len(edges), "prefilter": prefilter or [],
                "literals": len(needles.literals), "ids": len(needles.ids), "ok": not res["hits"]})
    return res


def main() -> None:
    import argparse
    import json
    import os
    import sys

    p = argparse.ArgumentParser()
    p.add_argument("--needles", required=True)
    p.add_argument("--generation", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dsn = os.environ.get("OKG_DSN")
    if not dsn:
        raise SystemExit("set OKG_DSN")
    spec = json.loads(open(a.needles).read())
    needles = build(spec["cases"], spec.get("id_pattern"))
    res = scan_generation(dsn, a.generation, needles, spec.get("prefilter"))
    with open(a.out, "w") as f:
        f.write(json.dumps(res, indent=1) + "\n")
    print(f"leakage: generation {a.generation}: {res['nodes_in_generation']} nodes, "
          f"{res['rows_after_prefilter']} after prefilter, {res['pattern_urls_seen']} pattern urls, "
          f"{len(res['hits'])} hits")
    sys.exit(0 if res["ok"] else 3)


if __name__ == "__main__":
    main()
