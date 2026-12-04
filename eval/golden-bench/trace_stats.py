"""Server-side latency and bytes per tool from `okg.mcp_call_log` (read-only).

`elapsed_ms` and `cost.response_bytes` are what the server measured and
served (src/okg/substrate/mcp/tracing.py). Select rows by session id (a run's
`OKG_MCP_SESSION_ID`) or by a time window.

Usage:
  OKG_DSN=... python trace_stats.py [--session RUN_ID] [--since ISO --until ISO] [--out OUT.json]
"""
from __future__ import annotations

import argparse
import json
import os

import psycopg


def dsn_from_env() -> str:
    """The DSN carries a password, so it comes from OKG_DSN, never from argv."""
    dsn = os.environ.get("OKG_DSN")
    if not dsn:
        raise SystemExit("set OKG_DSN")
    return dsn

SQL = """
SELECT tool_name,
       count(*) AS calls,
       count(*) FILTER (WHERE error_code IS NOT NULL) AS errors,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY elapsed_ms) AS p50_ms,
       percentile_cont(0.9) WITHIN GROUP (ORDER BY elapsed_ms) AS p90_ms,
       max(elapsed_ms) AS max_ms,
       count(*) FILTER (WHERE elapsed_ms > 10000) AS over_10s,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY (cost->>'response_bytes')::bigint) AS p50_bytes,
       percentile_cont(0.9) WITHIN GROUP (ORDER BY (cost->>'response_bytes')::bigint) AS p90_bytes,
       sum((cost->>'response_bytes')::bigint) AS total_bytes
FROM okg.mcp_call_log
WHERE {where}
GROUP BY tool_name ORDER BY calls DESC
"""

ERRORS = """
SELECT tool_name, error_code, count(*) FROM okg.mcp_call_log WHERE {where} AND error_code IS NOT NULL
GROUP BY 1, 2 ORDER BY 3 DESC
"""


def stats(dsn: str, *, session: str | None = None, since: str | None = None, until: str | None = None) -> dict:
    conds, params = [], []
    if session:
        conds.append("session_id = %s")
        params.append(session)
    if since:
        conds.append("ts >= %s")
        params.append(since)
    if until:
        conds.append("ts < %s")
        params.append(until)
    where = " AND ".join(conds) or "TRUE"
    with psycopg.connect(dsn, autocommit=True) as c:
        c.execute("SET default_transaction_read_only = on")
        cur = c.execute(SQL.format(where=where), params)
        cols = [d.name for d in cur.description]
        tools = [dict(zip(cols, r)) for r in cur.fetchall()]
        errors = [{"tool": r[0], "error_code": r[1], "count": r[2]}
                  for r in c.execute(ERRORS.format(where=where), params).fetchall()]
    for t in tools:
        for k, v in list(t.items()):
            if isinstance(v, float):
                t[k] = round(v)
            elif v is not None and not isinstance(v, (int, str)):
                t[k] = int(v)
    return {"filter": {"session": session, "since": since, "until": until}, "tools": tools, "errors": errors}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session")
    p.add_argument("--since")
    p.add_argument("--until")
    p.add_argument("--out")
    a = p.parse_args()
    res = stats(dsn_from_env(), session=a.session, since=a.since, until=a.until)
    text = json.dumps(res, indent=1, default=str)
    if a.out:
        open(a.out, "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
