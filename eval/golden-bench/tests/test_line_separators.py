"""Every JSON-lines loader splits on "\\n" only. str.splitlines() also splits on Unicode line separators, which
JSON allows unescaped inside strings (run.py writes records with ensure_ascii=False), and would break the scoring
of a tool response holding U+2028."""
from __future__ import annotations

import json

import archi_import
import attempts
import llm
import run

ODD = "before middle after\u0085end"


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert " " in path.read_text(encoding="utf-8")  # written raw, as run.py writes it


def test_golden_bench_records_with_unicode_line_separators(tmp_path):
    rec = {"qid": "q1", "attempt": 1, "answer": {"stopped": "answered", "answer": ODD, "failure": None,
                                                  "calls": [{"tool": "search", "args": {"q": ODD}, "response": ODD,
                                                             "error": False, "ms": 1}]}}
    _write(tmp_path / "run1" / "records.jsonl", [rec])
    (a,) = attempts.load_golden_bench(tmp_path, eval="e", arm="a", run_id="run1")
    assert a.answer == ODD and a.tool_calls[0].response == ODD
    assert run.load_records(tmp_path / "run1" / "records.jsonl")[("q1", 1)]["answer"]["answer"] == ODD
    attempts.dump_jsonl([a], tmp_path / "out.jsonl")
    assert attempts.read_jsonl(tmp_path / "out.jsonl")[0].answer == ODD


def test_external_archi_and_ledger_with_unicode_line_separators(tmp_path):
    _write(tmp_path / "ext.jsonl", [{"item_id": "q1", "attempt": 1, "answer": ODD, "status": "answered",
                                     "failure": None, "tool_calls": []}])
    assert attempts.load_external(tmp_path / "ext.jsonl", eval="e", arm="a")[0].answer == ODD
    _write(tmp_path / "ar" / "answers.jsonl", [{
        "item_id": "q1", "attempt_id": "q1-1", "ordinal": 1, "agent_config_sha256": "c", "agent_spec_sha256": "s",
        "status": "answer_ready", "duration_ms": 1, "answer": ODD, "tool_calls": [
            {"ordinal": 1, "name": "search", "status": "success", "query": ODD, "response": ODD, "error": None,
             "duration_ms": 1}]}])
    assert archi_import.load_archi_run(tmp_path / "ar", eval="e", arm="a")[0].tool_calls[0].response == ODD
    _write(tmp_path / "ledger.jsonl", [{"cost": 0.25, "qid": ODD}, {"cost": 0.5, "qid": "x"}])
    assert llm.Ledger(tmp_path / "ledger.jsonl", 10, 0, "r").total() == 0.75
