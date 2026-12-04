"""Load an `archi eval qa` run folder's answers.jsonl as attempts.

The format is Archi's own (archi-physics/archi main): one JSON object per
attempt, as `AnswerAttempt` in src/evaluation/qa/schema.py: item_id,
attempt_id, ordinal (the attempt number), agent_config_sha256,
agent_spec_sha256, status, duration_ms, tool_calls, and `answer` (status
`answer_ready`) or `error` {type, message} (status `execution_failed`). Each
tool call is a ToolCallRecord (src/evaluation/qa/tool_traces.py): ordinal,
name, status `success` | `error` | `incomplete`, and optional query, response,
error and duration_ms. A call without `query` is Archi's legacy timing-only
record and carries no response. An attempt without `tool_calls` (missing or
null) loads with `tool_calls_recorded` false, so citation checks report it
unavailable; an empty list is a recorded empty trace (recall 0, as #663).

The load is strict, as Archi's own loader is: an unknown attempt status, call
status or field stops it (SystemExit) instead of being guessed. Archi stores
every response in full, so no call is `truncated`.

A failed attempt's `failure` is Archi's recorded exception type (for example
`GraphRecursionError`), not mapped to this harness's failure labels.
"""
from __future__ import annotations

import json
from pathlib import Path

from attempts import Attempt, ToolCall

#: Archi AnswerStatus (schema.py) -> the shared record's status.
ANSWER_STATUS = {"answer_ready": "answered", "execution_failed": "failed"}
#: Archi ToolCallStatus values (tool_traces.py); the shared record uses the same words.
CALL_STATUS = ("success", "error", "incomplete")
ATTEMPT_KEYS = frozenset({"item_id", "attempt_id", "ordinal", "agent_config_sha256", "agent_spec_sha256", "status",
                          "duration_ms", "tool_calls", "answer", "error"})
CALL_KEYS = frozenset({"ordinal", "name", "status", "query", "response", "error", "duration_ms"})


def _stop(where: str, why: str) -> SystemExit:
    return SystemExit(f"archi import: {where}: {why}")


def _call(raw: dict, where: str) -> ToolCall:
    if not isinstance(raw, dict):
        raise _stop(where, "a tool call is not an object")
    extra = sorted(set(raw) - CALL_KEYS)
    if extra:
        raise _stop(where, f"unknown tool-call fields {extra}")
    status = raw.get("status")
    if status not in CALL_STATUS:
        raise _stop(where, f"unknown tool-call status {status!r} (Archi's are {list(CALL_STATUS)})")
    return ToolCall(ordinal=raw["ordinal"], name=raw["name"], status=status, query=raw.get("query"),
                    response=raw.get("response"), error=raw.get("error"), duration_ms=raw.get("duration_ms"),
                    truncated=False)


def archi_attempt(raw: dict, *, eval: str, arm: str, run_id: str, where: str) -> Attempt:
    extra = sorted(set(raw) - ATTEMPT_KEYS)
    if extra:
        raise _stop(where, f"unknown attempt fields {extra}")
    status = raw.get("status")
    if status not in ANSWER_STATUS:
        raise _stop(where, f"unknown attempt status {status!r} (Archi's are {sorted(ANSWER_STATUS)})")
    raw_calls = raw.get("tool_calls")
    if raw_calls is not None and not isinstance(raw_calls, list):
        raise _stop(where, "tool_calls is not a list")
    calls = tuple(_call(c, f"{where} call {i}") for i, c in enumerate(raw_calls or [], 1))
    ordinals = [c.ordinal for c in calls]
    if ordinals != sorted(set(ordinals)):
        raise _stop(where, "tool-call ordinals are not unique and ordered")
    failed = ANSWER_STATUS[status] == "failed"
    if failed and not isinstance(raw.get("error"), dict):
        raise _stop(where, "a failed attempt has no error {type, message}")
    return Attempt(eval=eval, arm=arm, item_id=raw["item_id"], attempt=raw["ordinal"],
                   answer=None if failed else raw.get("answer"), status=ANSWER_STATUS[status],
                   failure=raw["error"]["type"] if failed else None, tool_calls=calls, source="archi",
                   run_id=run_id, tool_calls_recorded=raw_calls is not None)


def load_archi_run(run_dir: str | Path, *, eval: str, arm: str) -> list[Attempt]:
    """Every attempt in `<run_dir>/answers.jsonl`, in file order; the run id is the folder name."""
    run_dir = Path(run_dir)
    path = run_dir / "answers.jsonl"
    if not path.exists():
        raise SystemExit(f"archi import: no answers.jsonl in {run_dir}")
    out = []
    for n, line in enumerate(path.read_text().split("\n"), 1):
        if line.strip():
            out.append(archi_attempt(json.loads(line), eval=eval, arm=arm, run_id=run_dir.name,
                                     where=f"{path.name} line {n}"))
    return out
