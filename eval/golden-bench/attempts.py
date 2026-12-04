"""The shared attempt record: one answer and every tool call behind it.

A tool call follows Archi's ToolCallRecord (archi-physics/archi
src/evaluation/qa/tool_traces.py): ordinal, name, status (success, error or
incomplete), query, response, error and duration_ms. One field is ours:
`truncated`, true when only the first characters of the response were stored
(golden-bench records written before the full response was kept). No citation
check reads a truncated response as complete.

An attempt also says whether its tool-call list was recorded at all
(`tool_calls_recorded`). A record with no list (the key missing or null) is not
the same as a recorded empty list: citation checks report the first as
`unavailable` and score the second (expected-source recall 0, as Archi #663).

`load_golden_bench` reads this harness's private records
(`<private-dir>/<run-id>/records.jsonl`, written by run.py); archi_import.py
reads an Archi run folder and `load_external` a JSON-lines file of attempts
from any other system. `dump_jsonl` and `read_jsonl` carry attempts to the
scorer. Attempts hold private text (answers, tool responses): write them only
under a private directory, never into the repository.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

CALL_STATUSES = ("success", "error", "incomplete")
ATTEMPT_STATUSES = ("answered", "failed")
SOURCES = ("golden-bench", "archi", "external")
#: backends.SHELL_SETUP (not imported: backends pulls in the MCP client): a golden-bench try whose shell never
#: started a command, a setup failure that is no attempt (load_golden_bench drops it).
SHELL_SETUP = "shell_setup"


@dataclass(frozen=True)
class ToolCall:
    ordinal: int
    name: str
    status: str
    query: str | None
    response: str | None
    error: str | None
    duration_ms: int | None
    truncated: bool

    def __post_init__(self) -> None:
        if self.status not in CALL_STATUSES:
            raise ValueError(f"tool call {self.ordinal}: unknown status {self.status!r}")


@dataclass(frozen=True)
class Attempt:
    eval: str
    arm: str
    item_id: str
    attempt: int
    answer: str | None
    status: str
    failure: str | None
    tool_calls: tuple[ToolCall, ...]
    source: str
    run_id: str
    #: False when the record holds no tool-call list (key missing or null), as opposed to an empty one.
    tool_calls_recorded: bool = True
    #: The eval.toml experiment (variant) the answer came from; None for the eval's standard setup or unknown.
    variant: str | None = None
    #: The answer came from the forced final call at the call limit.
    forced_final: bool = False
    #: The try reached the call limit, whatever its label; None when the runner does not say (Archi, external
    #: attempts, golden-bench records from before the field).
    reached_call_limit: bool | None = None
    #: Why the answer was forced ("call_limit", "model_turn_limit", "tool_call_safety_cap"); None when not forced.
    forced_final_reason: str | None = None
    #: Under the model-call limit: the try reached it / hit the tool-call safety cap;
    #: None when the try ran under another rule or the runner does not say.
    reached_model_turn_limit: bool | None = None
    tool_call_safety_cap_hit: bool | None = None

    def __post_init__(self) -> None:
        if self.status not in ATTEMPT_STATUSES:
            raise ValueError(f"attempt {self.item_id}#{self.attempt}: unknown status {self.status!r}")
        if self.source not in SOURCES:
            raise ValueError(f"attempt {self.item_id}#{self.attempt}: unknown source {self.source!r}")

    @property
    def truncated(self) -> bool:
        """True when any tool call's stored response is only a prefix."""
        return any(c.truncated for c in self.tool_calls)


def _golden_call(ordinal: int, c: dict) -> ToolCall:
    """One call of answer.py's `calls` list as a ToolCall.

    answer.py records every call it makes after the model's response arrives,
    so a call is either a result (success) or an error result (`error` true:
    the server's isError, a transport failure, a timeout, an unknown tool or
    invalid arguments); it never records an incomplete call.
    """
    if "response" in c:
        text, truncated = c["response"], False
    else:  # a record from before answer.py kept the full response: the first 300 characters only
        text, truncated = c["result_head"], True
    failed = bool(c["error"])
    return ToolCall(ordinal=ordinal, name=c["tool"], status="error" if failed else "success",
                    query=None if c.get("args") is None else json.dumps(c["args"], sort_keys=True,
                                                                       ensure_ascii=False),
                    response=None if failed else text, error=text if failed else None,
                    duration_ms=c.get("ms"), truncated=truncated)


def golden_attempt(rec: dict, *, eval: str, arm: str, run_id: str) -> Attempt:
    """One run.py record (`{"qid", "attempt", "answer": answer_multi's dict, ...}`) as an Attempt."""
    ans = rec["answer"]
    stopped = ans.get("stopped")
    if stopped not in ATTEMPT_STATUSES:
        raise SystemExit(f"{run_id}: record {rec['qid']}#{rec.get('attempt', 1)} has unknown status {stopped!r}")
    calls = ans.get("calls")
    return Attempt(eval=eval, arm=arm, item_id=rec["qid"], attempt=rec.get("attempt", 1),
                   answer=ans.get("answer"), status=stopped, failure=ans.get("failure"),
                   tool_calls=tuple(_golden_call(i, c) for i, c in enumerate(calls or [], 1)),
                   source="golden-bench", run_id=run_id, tool_calls_recorded=calls is not None,
                   variant=(rec.get("setup") or {}).get("variant"),
                   forced_final=bool(ans.get("forced_final")) and stopped == "answered",
                   reached_call_limit=ans.get("reached_call_limit"),
                   forced_final_reason=ans.get("forced_final_reason") if stopped == "answered" else None,
                   reached_model_turn_limit=ans.get("reached_model_turn_limit"),
                   tool_call_safety_cap_hit=ans.get("tool_call_safety_cap_hit"))


def load_golden_bench(private_dir: str | Path, *, eval: str, arm: str, run_id: str) -> list[Attempt]:
    """Every attempt of one golden-bench run, in file order (the last record of an attempt wins, as run.py)."""
    path = Path(private_dir) / run_id / "records.jsonl"
    if not path.exists():
        raise SystemExit(f"no golden-bench records at {path}")
    # As run.load_records (not imported: it pulls in the MCP client): keyed by
    # (question id, attempt); a record from before attempts existed is attempt 1.
    done: dict[tuple[str, int], dict] = {}
    for line in path.read_text().split("\n"):
        if line.strip():
            r = json.loads(line)
            done[(r["qid"], r.get("attempt", 1))] = r
    # a try that failed as shell_setup (backends.SHELL_SETUP: its shell never started a command) is the setup's
    # failure, not an attempt: run.py leaves it unscored and a resume answers it again
    return [golden_attempt(r, eval=eval, arm=arm, run_id=run_id) for r in done.values()
            if (r.get("answer") or {}).get("failure") != SHELL_SETUP]


def attempt_from_dict(d: dict) -> Attempt:
    calls = tuple(ToolCall(**c) for c in d["tool_calls"])
    return Attempt(**{**d, "tool_calls": calls})


def dump_jsonl(attempts: Iterable[Attempt], path: str | Path) -> int:
    """Write attempts as JSON lines (private: answers and tool responses); returns the count."""
    n = 0
    with Path(path).open("w") as f:
        for a in attempts:
            f.write(json.dumps(asdict(a), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[Attempt]:
    return [attempt_from_dict(json.loads(line)) for line in Path(path).read_text().split("\n") if line.strip()]


#: The fields an external system writes per line (load_external); `tool_calls` may be null (not recorded).
EXTERNAL_KEYS = {"item_id", "attempt", "answer", "status", "failure", "tool_calls"}
EXTERNAL_CALL_KEYS = {"ordinal", "name", "status", "query", "response", "error", "duration_ms"}


def load_external(path: str | Path, *, eval: str, arm: str) -> list[Attempt]:
    """Attempts from any other system, in the shared record's own shape (one JSON object per line).

    Each line: `item_id` (the golden set's id), `attempt` (1, 2, ...), `answer` (text, or null when failed),
    `status` (`answered` or `failed`), `failure` (a label when failed, else null) and `tool_calls` (a list of
    {ordinal, name, status: success|error|incomplete, query, response, error, duration_ms}, [] when the system
    called no tool, or null when it does not record calls: citation checks then report `unavailable`). Every
    key is required and no other is allowed; full tool responses only (nothing is marked truncated). The run
    id is the file name without its extension.
    """
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"external attempts: no file at {p}")
    out = []
    for n, line in enumerate(p.read_text().split("\n"), 1):
        if not line.strip():
            continue
        where = f"{p.name} line {n}"
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            raise SystemExit(f"external attempts: {where}: not JSON ({e})") from None
        if not isinstance(d, dict) or set(d) != EXTERNAL_KEYS:
            got = sorted(d) if isinstance(d, dict) else type(d).__name__
            raise SystemExit(f"external attempts: {where}: wants exactly {sorted(EXTERNAL_KEYS)}, got {got}")
        if not (isinstance(d["item_id"], str) and d["item_id"]) or isinstance(d["attempt"], bool) \
                or not isinstance(d["attempt"], int) or d["attempt"] < 1:
            raise SystemExit(f"external attempts: {where}: item_id must be a non-empty string and attempt an "
                             "integer >= 1")
        if d["status"] == "answered" and not (isinstance(d["answer"], str) and d["failure"] is None):
            raise SystemExit(f"external attempts: {where}: an answered attempt needs a string answer and "
                             "failure null")
        if d["status"] == "failed" and not (isinstance(d["failure"], str) and d["failure"] and d["answer"] is None):
            raise SystemExit(f"external attempts: {where}: a failed attempt needs a failure label and answer null")
        calls = d["tool_calls"]
        if calls is not None and not isinstance(calls, list):
            raise SystemExit(f"external attempts: {where}: tool_calls must be a list or null")
        tcs = []
        for c in calls or []:
            if not isinstance(c, dict) or set(c) != EXTERNAL_CALL_KEYS:
                raise SystemExit(f"external attempts: {where}: a tool call wants exactly {sorted(EXTERNAL_CALL_KEYS)}")
            bad = [k for k, ok in (
                ("ordinal", isinstance(c["ordinal"], int) and not isinstance(c["ordinal"], bool) and c["ordinal"] >= 1),
                ("name", isinstance(c["name"], str) and bool(c["name"])),
                ("query", c["query"] is None or isinstance(c["query"], str)),
                ("response", c["response"] is None or isinstance(c["response"], str)),
                ("error", c["error"] is None or isinstance(c["error"], str)),
                ("duration_ms", c["duration_ms"] is None or (isinstance(c["duration_ms"], int)
                                                             and not isinstance(c["duration_ms"], bool)
                                                             and c["duration_ms"] >= 0))) if not ok]
            if bad:
                raise SystemExit(f"external attempts: {where}: tool call field(s) {bad} have the wrong type")
            try:
                tcs.append(ToolCall(**c, truncated=False))
            except (TypeError, ValueError) as e:
                raise SystemExit(f"external attempts: {where}: {e}") from None
        try:
            out.append(Attempt(eval=eval, arm=arm, item_id=d["item_id"], attempt=d["attempt"],
                               answer=d["answer"] if d["status"] == "answered" else None, status=d["status"],
                               failure=d["failure"] if d["status"] == "failed" else None, tool_calls=tuple(tcs),
                               source="external", run_id=p.stem, tool_calls_recorded=calls is not None))
        except ValueError as e:
            raise SystemExit(f"external attempts: {where}: {e}") from None
    if not out:
        raise SystemExit(f"external attempts: {p} holds no attempts")
    return out
