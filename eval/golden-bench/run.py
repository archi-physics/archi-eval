"""Golden-set run: answer each golden question through MCP, judge, summarize.

One run = one okg code revision x one Nomos mode x a set of questions. It
starts a private `okg mcp-serve` (serve.py), has the answerer (answer.py) use
it over streamable HTTP, scores each answer (judge.py), then reads the
server's own per-tool latency and bytes for this run (trace_stats.py).

Two outputs:
  --private-dir  answers, judge rationales and tool arguments (PRIVATE data:
                 host-only, never committed). Resumable: questions already
                 answered there are skipped.
  --out          the committed summary: question ids, categories, groups and
                 metrics only. No question, answer or atom text.

Spend: every LLM call is charged to --ledger and refused past --cap (llm.py).

Usage (CMS):
  OKG_DSN=... OPENROUTER_KEY_FILE=... python run.py --bundle BUNDLE.zip --okg-bin OKG \
     --deployment cms --port 5861 --mode off --run-id RUN --code-rev REV \
     --generation GEN --private-dir DIR --out OUT.json --ledger LEDGER.jsonl [--ids a,b | --first N]
Another golden set adds --loader ADAPTER.py and, as it needs them,
--system-prompt-file and --fixture-tools/--fixture-port. Prefer --config
an eval config (eval_config.py), which sets all of these.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import signal
import subprocess
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import answer as answer_mod
import arms
import backends
import cases
import eval_config
import fixtures as fixtures_mod
import judge as judge_mod
import live_tools
import llm
import okg_cli as okg_cli_mod
import sandbox as sandbox_mod
import serve
import trace_stats


DEFAULT_OKG_TOOLS = arms.DEFAULT_OKG_TOOLS
#: Attempts per question for a run that informs a decision (the eval standard).
DECISION_ATTEMPTS = 5
#: A tool call this slow is counted as slow whatever the run's --tool-timeout (the standard counts every tool call
#: that reaches 120 s).
SLOW_CALL_MS = 120_000
#: The run stops once this many tries failed as backends.SHELL_SETUP (the agent's shell never started a command):
#: such a failure is the setup's, so every later try would fail the same way.
SHELL_SETUP_STOP = 3
#: run.py's exit status when tries the watchdog left behind were still running at the end: the process exits
#: without waiting for them.
LEFT_BEHIND_EXIT = 3


#: Failure labels that are the setup's, not the agent's: such a try is recorded and counted under `failures`, but it
#: has no score (null, never 0) and is excluded from every metric, as an answer the judge could not score; a resume
#: answers it again, and score.py never sees it (attempts.load_golden_bench drops it).
UNSCORED_FAILURES = frozenset({backends.SHELL_SETUP})


def shell_setup_stop(failed: list[str]) -> None:
    """Stop the run (ProtocolError) once SHELL_SETUP_STOP tries failed as backends.SHELL_SETUP."""
    if len(failed) >= SHELL_SETUP_STOP:
        raise backends.ProtocolError(f"{len(failed)} tries failed as {backends.SHELL_SETUP} (the agent's shell never "
                                     f"started a command): {failed[:SHELL_SETUP_STOP]}")


def pending_jobs(qs: list[dict], attempts: int, done: dict[tuple[str, int], dict]) -> list[tuple[dict, int]]:
    """The tries a run still has to answer: those not recorded yet, and those recorded as backends.SHELL_SETUP
    (a setup failure is no answer, so a resume answers it again; the newer record replaces it)."""
    return [(q, n) for q in qs for n in range(1, attempts + 1)
            if (q["id"], n) not in done or done[(q["id"], n)]["answer"].get("failure") == backends.SHELL_SETUP]


def corpus_reads(ans: dict) -> int | None:
    """How many times a try read the corpus, or None for a try with no corpus.

    A try has a corpus when its sandbox mounted one (backend record `sandbox.corpus_mount`) or it was offered the
    corpus search tool. A read is a corpus search call that returned without error, or a shell command that
    started (our `bash`: no tool error; an agent's native shell call: a command the agent reported, whatever its
    exit code) and names the corpus mount in its command text or ran in it (its cwd). A corpus try with 0 reads never looked at
    the corpus."""
    mount = (((ans.get("backend") or {}).get("sandbox") or {}).get("corpus_mount"))
    if not mount and "search" not in (ans.get("tools_offered") or []):
        return None
    mount = mount or sandbox_mod.CORPUS_MOUNT
    n = 0
    for c in ans.get("calls") or []:
        local = c.get("endpoint") == answer_mod.LOCAL
        if c["tool"] == "search" and local:
            n += not c["error"]
        elif (c["tool"] == "bash" and local and not c["error"]) or \
                (c.get("endpoint") == backends.SHELL and not c.get("not_started") and not c.get("turn_stopped")):
            args = c.get("args") or {}
            cwd = args.get("cwd") if isinstance(args.get("cwd"), str) else ""
            n += mount in json.dumps(args.get("command") or "", ensure_ascii=False) or cwd == mount \
                or cwd.startswith(mount + "/")
    return n
#: An item is `unstable` when its attempts in one arm differ by more than this.
UNSTABLE_GAP = 0.5


def _args(argv: list[str] | None = None) -> argparse.Namespace:
    # no abbreviations: `--max-c 40` must not slip past eval.toml's lock (eval_config.expand)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--bundle", required=True, help="the case set: the CMS zip, or the path the adapter reads")
    p.add_argument("--loader", default="golden",
                   help="case loader: `golden` (the CMS bundle), `export_dir` or a json_cases config (.json)")
    # The DSN carries a password: it comes from OKG_DSN (which the server also
    # reads), never from argv, where any user on a shared host can see it.
    # Required for an arm that starts the okg server (`okg`); other arms start none.
    p.add_argument("--okg-bin")
    p.add_argument("--deployment", default="cms")
    p.add_argument("--port", type=int)
    p.add_argument("--mode", choices=serve.MODES)
    p.add_argument("--run-id", required=True)
    p.add_argument("--code-rev", required=True)
    p.add_argument("--generation")
    p.add_argument("--private-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ledger", required=True)
    p.add_argument("--cap", type=float, default=50.0)
    p.add_argument("--reserve", type=float, default=1.0, help="refuse a call when spent + reserve > cap")
    p.add_argument("--max-calls", type=int, default=answer_mod.DEFAULT_MAX_CALLS,
                   help="tool calls per attempt; asking for more fails the attempt as step_limit")
    p.add_argument("--tool-timeout", type=float, default=answer_mod.DEFAULT_TOOL_TIMEOUT_S,
                   help="seconds per tool call; the model is told the call timed out")
    p.add_argument("--answer-timeout", type=float, default=answer_mod.DEFAULT_ANSWER_TIMEOUT_S,
                   help="seconds per attempt; past it the attempt fails as answer_timeout")
    p.add_argument("--setup-retries", type=int, default=answer_mod.DEFAULT_SETUP_RETRIES,
                   help="retries when an attempt's tools cannot be connected; then it fails as `other`")
    p.add_argument("--tool-reply-cap", type=int, default=answer_mod.DEFAULT_TOOL_REPLY_CAP_BYTES,
                   help="bytes of one tool reply the model is shown (harness backend); a longer reply is cut, with a "
                        "note to ask a narrower question; 0: no cap")
    p.add_argument("--max-output-tokens", type=int, default=answer_mod.DEFAULT_MAX_OUTPUT_TOKENS,
                   help="tokens one model call may write, reasoning included (harness backend; the request's "
                        "max_tokens); a final answer cut there fails as output_limit")
    p.add_argument("--final-answer-at-limit", choices=("on", "off"),
                   default="on" if answer_mod.DEFAULT_FINAL_ANSWER_AT_LIMIT else "off",
                   help="at the call limit, ask the model once more for an answer with no tool use (harness "
                        "backend); off: the try fails as step_limit")
    p.add_argument("--max-model-turns", type=int, default=answer_mod.DEFAULT_MAX_MODEL_TURNS,
                   help="model turns per attempt (harness backend; 0: off, --max-calls applies); when the last "
                        "allowed turn asks for tools they are not run and one forced final call answers")
    p.add_argument("--tool-call-safety-cap", type=int, default=answer_mod.DEFAULT_TOOL_CALL_SAFETY_CAP,
                   help="with --max-model-turns: the runaway cap on tool calls per attempt (recorded when hit)")
    p.add_argument("--snapshot-sha256", help="the case's frozen snapshot sha256, for the run record")
    p.add_argument("--export-manifest", help="the golden export's export_manifest.json, hashed into the run record "
                                             "(the CMS bundle's own manifest is hashed without this flag)")
    p.add_argument("--attempts", type=int, default=1,
                   help=f"attempts per question, each answered and judged; {DECISION_ATTEMPTS} for a decision")
    p.add_argument("--effort", default="medium")
    p.add_argument("--model", default=llm.MODEL)
    p.add_argument("--provider", default=None,
                   help="pin the answering model to one OpenRouter provider endpoint (e.g. deepinfra/bf16), fallbacks "
                        "off; recorded on every record")
    p.add_argument("--ids", default="")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--server-env", action="append", default=[], help="KEY=VALUE for the server process")
    p.add_argument("--system-prompt-file", help="base system prompt; default: the CMS prompt in answer.py")
    p.add_argument("--fixture-tools", help="JSON tool list for the fixture server; enables it")
    p.add_argument("--fixture-port", type=int, help="required with --fixture-tools")
    p.add_argument("--okg-tools", help="comma-separated okg tool names to offer, with the server's own definitions "
                                       "(its live list_tools filtered to these names); default: "
                                       + ",".join(DEFAULT_OKG_TOOLS))
    p.add_argument("--okg-allow-query", action="store_true",
                   help="also offer okg `query` (an arm built to test it; recorded)")
    p.add_argument("--okg-tool-prefix", default="", help="the prefix the model sees on each allowed okg tool name")
    p.add_argument("--dry-run", action="store_true",
                   help="load cases, run the leakage guard, start the servers and check every case's tool routes; "
                        "no model call, no spend")
    p.add_argument("--arm", default="okg", help=f"registered arm ({', '.join(arms.names())}); the run records it "
                                                "with its toolset and corpus pointer. `none` is the D arm")
    p.add_argument("--arm-label", default="", help="free-form label recorded next to the arm name")
    p.add_argument("--corpus", help="corpus pointer for an arm that reads a directory (arms.py corpus_kind)")
    guard = p.add_mutually_exclusive_group()
    guard.add_argument("--leakage-guard", action="store_true",
                       help="scan the generation for each case's forbidden sources before any spend; refuse on a hit")
    guard.add_argument("--no-leakage-guard", action="store_true",
                       help="run without the guard although cases name forbidden sources (recorded in the result)")
    p.add_argument("--report-by-group", action="store_true", help="add aggregates by group and by time sensitivity")
    p.add_argument("--group-key", default="group", help="case field to report by (falls back to category)")
    p.add_argument("--okg-python", help="Python of the okg install, for the leakage check (default: next to --okg-bin)")
    p.add_argument("--resume-legacy", action="store_true",
                   help="resume into records written before records named their judge and answerer (they are "
                        "taken as this run's; recorded in the run record as resume_legacy)")
    p.add_argument("--config", help="the eval's eval.toml (eval_config.py): sets the eval's and the standard's "
                                    "flags; those flags may then not be given here")
    p.add_argument("--variant", help="with --config: a [variants.<name>] of eval.toml (an exploratory configuration, "
                                     "recorded as such)")
    p.add_argument("--backend", default=backends.HARNESS,
                   help=f"the agent loop that answers ({', '.join(backends.names())}); default harness")
    p.add_argument("--backend-bin", help="the agent's program (default: $PI_BIN or $ARCHI_BIN; no PATH lookup)")
    p.add_argument("--judge-model", help="facts judge model (default: --model)")
    p.add_argument("--judge-effort", help="facts judge reasoning effort, or none (default: --effort)")
    p.add_argument("--judge-after", metavar="BACKEND:MODEL",
                   help="answer only: call no judge; every record names this facts judge as the one expected "
                        "(openrouter:MODEL or openai-direct:MODEL; with openai-direct, --judge-effort is "
                        "recorded too), and score.py judges the records later. Set by eval.toml's "
                        "answer.judge = \"after\"")
    p.add_argument("--okg-url", help="an arm that reads a running okg server (okg-live): its MCP URL")
    p.add_argument("--okg-token-file", help="with --okg-url: the mode-600 file holding that server's bearer token")
    p.add_argument("--live-tools", help="an arm that takes live MCP servers (okg-live): the live-tools file "
                                        "(live_tools.py); set by eval.toml's answer.live_tools")
    p.add_argument("--shell", choices=sandbox_mod.SHELL_MODES, default="off",
                   help="the answerer's own shell: off; with-tools (next to the MCP tools); "
                        "only (the MCP tools reachable through okgq alone). Set by eval.toml's answer.shell")
    p.add_argument("--agent-prompt", choices=sandbox_mod.AGENT_PROMPTS, default="as-is",
                   help="exact: remove an agent's own added text where a switch exists and stop on any other text in "
                        "its first model request (sandbox.guard_request). Set by eval.toml's answer.agent_prompt")
    p.add_argument("--sandbox-bind", action="append", default=[],
                   help="a host folder the sandbox mounts read-only at its own path (the agent's program and its "
                        "runtime, e.g. node); repeat. Setting one runs every try in the sandbox (sandbox.py)")
    p.add_argument("--sandbox-path", action="append", default=[],
                   help="harness bash: a folder inside a --sandbox-bind folder put in front of the sandbox's PATH "
                        "(e.g. a static ripgrep); repeat. Each program in it is hashed into the run setup")
    p.add_argument("--corpus-search", action="store_true",
                   help="corpus-live with the harness: offer the vector `search` tool over --corpus-index. Set by "
                        "eval.toml's answer.corpus_search")
    p.add_argument("--corpus-file-tools", action="store_true",
                   help="corpus-live/corpus with the harness: offer the file tools grep_files and read_document over "
                        "--corpus (so the setup needs no shell). Set by eval.toml's answer.corpus_file_tools")
    p.add_argument("--corpus-no-grep", action="store_true",
                   help="with --corpus-file-tools: offer read_document only, no grep_files (vector search + reads). Set "
                        "by eval.toml's answer.corpus_grep = false")
    p.add_argument("--corpus-no-read", action="store_true",
                   help="with --corpus-file-tools: offer grep_files only, no read_document (grep alone). Set by "
                        "eval.toml's answer.corpus_read = false")
    p.add_argument("--embed-url", help="with --corpus-search: the embeddings endpoint for query vectors (default: "
                        "OpenRouter's, corpus_index.EMBED_URL); a local server on 127.0.0.1 for a local index model")
    p.add_argument("--compat-base-url", help="a compat/ answerer: the OpenAI-compatible base URL (e.g. the CERN AI "
                        "gateway, or the relay's /aigw/v1 route); default $COMPAT_BASE_URL")
    p.add_argument("--compat-key-file", help="a compat/ answerer: the mode-600 key file; default $COMPAT_KEY_FILE")
    p.add_argument("--corpus-index", help="with --corpus-search: the index folder build_index.py wrote")
    p.add_argument("--embed-ledger", help="with --corpus-search: the embeddings' own spend ledger (JSONL)")
    p.add_argument("--embed-cap", type=float, help="with --corpus-search: that ledger's cap in USD")
    p.add_argument("--shell-timeout", type=float, default=sandbox_mod.SHELL_TIMEOUT_S,
                   help="the harness's own bash: seconds per command (default 30). Set by eval.toml's "
                        "answer.shell_timeout_s")
    p.add_argument("--shell-output-bytes", type=int, default=sandbox_mod.SHELL_OUTPUT_BYTES,
                   help="the harness's own bash: bytes of output kept per command, the rest cut (default 20480). Set "
                        "by eval.toml's answer.shell_output_bytes")
    p.add_argument("--okg-cli-python", help="--arm okg-cli: the Python of the okg build (its venv's interpreter)")
    p.add_argument("--okg-cli-src", help="--arm okg-cli: the okg source tree's import root (the folder holding the "
                                         "`okg` package, usually <tree>/src); --code-rev is its label")
    p.add_argument("--okg-cli-deployment-dir", help="--arm okg-cli: the deployment folder (--deployment names it); "
                                                    "okg runs with it as working folder")
    p.add_argument("--okg-cli-dsn-file", help="--arm okg-cli: the mode-600 file holding the read-only role's "
                                              "connection string (postgresql://role:password@host:port/database)")
    p.add_argument("--okg-cli-entry", help="--arm okg-cli: a launcher file run instead of okg's console entry point "
                                           "(for example one that narrows okg's connection pools first)")
    p.add_argument("--okg-cli-pythonpath", action="append", default=[],
                   help="--arm okg-cli: one more import folder the deployment needs; repeat")
    p.add_argument("--okg-cli-env", action="append", default=[], metavar="KEY=VALUE",
                   help="--arm okg-cli: one more variable for okg (a folder the deployment names); never a "
                        "credential or a write switch; repeat")
    p.add_argument("--okg-cli-timeout", type=float, default=okg_cli_mod.DEFAULT_TIMEOUT_S,
                   help="--arm okg-cli: seconds per okg command, then it is killed (default 120)")
    p.add_argument("--okg-cli-output-cap", type=int, default=okg_cli_mod.DEFAULT_OUTPUT_BYTES,
                   help="--arm okg-cli: bytes of each output stream of one okg command (default 512 KiB)")
    p.add_argument("--okg-cli-parallel", type=int, default=okg_cli_mod.DEFAULT_PARALLEL,
                   help="--arm okg-cli: okg commands running at once in the whole run, half of them (at least one) "
                        "for one try; others wait (default 8: each okg read command opens 2 database connections, "
                        "so 16 at most; recorded in the run record)")
    p.add_argument("--sandbox-python", default="/usr/bin/python3", help="the system Python inside the sandbox")
    p.add_argument("--sandbox-bwrap", default="/usr/bin/bwrap", help="bubblewrap")
    p.add_argument("--workers", type=int, default=1,
                   help="tries answered at once in this process (one ledger, one records file); default 1, the "
                        "sequential loop. The harness backend only")
    argv, cfg_rec = eval_config.expand(sys.argv[1:] if argv is None else argv, "run", arm_info=_arm_info)
    a = p.parse_args(argv)
    a.eval_config = cfg_rec
    if a.variant is not None:
        p.error("--variant needs --config (variants live in eval.toml)")
    check_args(a, p)
    if turn_limit_on(a) and a.eval_config is not None:
        a.eval_config = config_record_under_turn_limit(a.eval_config, a)
    return a


def config_record_under_turn_limit(rec: dict, a: argparse.Namespace) -> dict:
    """The eval config's record when --max-model-turns replaces the config's tool-call limit: its settings say the rule the tries ran under (max_calls None, the model-call limit and
    the safety cap), and `limits_from_command_line` says where they came from, so no field still claims the config's
    max_calls. The config file and its sha256 are unchanged."""
    out = json.loads(json.dumps(rec))
    lim = out.setdefault("settings", {}).setdefault("limits", {})
    replaced = lim.get("max_calls")
    lim.update(max_calls=None, max_model_turns=a.max_model_turns, tool_call_safety_cap=a.tool_call_safety_cap)
    out["limits_from_command_line"] = {"max_model_turns": a.max_model_turns,
                                       "tool_call_safety_cap": a.tool_call_safety_cap,
                                       "replaces": {"max_calls": replaced}}
    return out


def _arm_info(name: str) -> tuple:
    arm = arms.resolve(name)
    if arm.okg_cli:  # a fifth entry only for an arm that reads the graph through the okg command line
        return arm.name, arm.starts_okg_server, arm.has_tools, arm.external_okg, True
    return arm.name, arm.starts_okg_server, arm.has_tools, arm.external_okg


def _effort(v: str | None) -> str | None:
    return None if v is None or v == "none" else v


def _effort_for(model: str, v: str | None) -> str | None:
    """The effort a client for `model` gets: as `_effort`, except that an `openai-direct/` model keeps `none` (sent
    as an explicit `{"effort": "none"}`) and an unset effort (refused by openai_direct.Client), so that route never
    runs at OpenAI's unstated default."""
    return v if str(model).startswith("openai-direct/") else _effort(v)


def judge_settings(a: argparse.Namespace) -> tuple[str, str | None]:
    """(model, reasoning effort or None) of the facts judge: --judge-model/--judge-effort, else the answerer's."""
    model, effort = getattr(a, "judge_model", None), getattr(a, "judge_effort", None)  # rejudge.py passes neither
    return model or a.model, _effort_for(model or a.model, effort if effort is not None else a.effort)


def answer_prompt_cache(a: argparse.Namespace) -> str:
    """The answering client's prompt-cache setting: the harness's own agent loop repeats its prompt every turn, so
    it sends the marker (an anthropic/ model only); with an agent backend this client only judges, so it does not."""
    return llm.PROMPT_CACHE_AUTO if backends.resolve(getattr(a, "backend", backends.HARNESS)).run is None \
        else llm.PROMPT_CACHE_OFF


def prompt_cache_record(a: argparse.Namespace) -> dict:
    """run_record.prompt_cache: per client, its setting and whether its requests carry the cache marker. The
    answerer is null when an agent backend answers (its own loop, not ours, decides); the judge is null when the run
    judges nothing. The judge sends no marker: one call per answer would pay the cache write and never read it."""
    agent = backends.resolve(getattr(a, "backend", backends.HARNESS)).run is not None
    return {"answerer": None if agent else llm.cache_record(a.model, answer_prompt_cache(a)),
            "judge": None if judge_after_of(a) else llm.cache_record(judge_settings(a)[0], llm.PROMPT_CACHE_OFF)}


def arm_of(a: argparse.Namespace) -> arms.Arm:
    return arms.resolve(a.arm)


def no_tools(a: argparse.Namespace) -> bool:
    return not arm_of(a).has_tools


def check_args(a: argparse.Namespace, p: argparse.ArgumentParser) -> None:
    if a.arm not in arms.REGISTRY:
        p.error(f"unknown arm {a.arm!r}; registered: {', '.join(arms.names())} (use --arm-label for a free-form name)")
    arm = arm_of(a)
    if a.fixture_tools and not a.fixture_port:
        p.error("--fixture-tools needs --fixture-port")
    if a.okg_tools and "query" in a.okg_tools.split(",") and not a.okg_allow_query:
        p.error("`query` is offered only with --okg-allow-query")
    if a.attempts < 1 or a.max_calls < 1 or a.tool_timeout <= 0 or a.answer_timeout <= 0 or a.setup_retries < 0 \
            or a.workers < 1 or a.tool_reply_cap < 0 or a.max_output_tokens < 1:
        p.error("--attempts, --max-calls, --tool-timeout, --answer-timeout, --workers and --max-output-tokens must "
                "be positive, --setup-retries and --tool-reply-cap not negative")
    if a.max_model_turns < 0 or 0 < a.max_model_turns < answer_mod.MIN_MAX_MODEL_TURNS or a.tool_call_safety_cap < 1:
        p.error(f"--max-model-turns must be 0 (off) or at least {answer_mod.MIN_MAX_MODEL_TURNS} (the last call is the "
                "forced final answer), and --tool-call-safety-cap positive")
    if a.max_model_turns and getattr(a, "backend", backends.HARNESS) != backends.HARNESS:
        p.error("--max-model-turns applies to the harness backend's own loop only")
    if not arm.uses_okg:
        given = [f for f, v in (("--okg-tools", a.okg_tools), ("--okg-allow-query", a.okg_allow_query), ("--okg-tool-prefix", a.okg_tool_prefix),
                                ("--leakage-guard", a.leakage_guard)) if v]
        if not arm.has_tools and a.fixture_tools:
            given.append("--fixture-tools")
        if given:
            p.error(f"--arm {arm.name} does not use the okg server{'' if arm.has_tools else ' or any tool'}; "
                    f"drop {', '.join(given)}")
    elif arm.starts_okg_server:
        missing = [f for f, v in (("--okg-bin", a.okg_bin), ("--port", a.port), ("--mode", a.mode),
                                  ("--generation", a.generation)) if not v]
        if missing:
            p.error(f"--arm {arm.name} starts the okg server and needs {', '.join(missing)}")
    else:  # reads a running okg server
        missing = [f for f, v in (("--okg-url", a.okg_url), ("--okg-token-file", a.okg_token_file),
                                  ("--generation", a.generation)) if not v]
        if missing:
            p.error(f"--arm {arm.name} reads a running okg server and needs {', '.join(missing)}")
        given = [f for f, v in (("--okg-bin", a.okg_bin), ("--port", a.port), ("--mode", a.mode),
                                ("--leakage-guard", a.leakage_guard)) if v]
        if given:
            p.error(f"--arm {arm.name} reads a running okg server (it starts none and cannot run the leak check); "
                    f"drop {', '.join(given)}")
    if not arm.external_okg and (a.okg_url or a.okg_token_file):
        p.error(f"--arm {arm.name} does not read a running okg server; drop --okg-url and --okg-token-file")
    if arm.takes_live_tools and not a.live_tools and not arm.live_tools_optional:
        p.error(f"--arm {arm.name} needs --live-tools (eval.toml answer.live_tools)")
    if a.live_tools and not arm.takes_live_tools:
        p.error(f"--arm {arm.name} takes no live tools; drop --live-tools (answer.live_tools is for an arm such as "
                "okg-live)")
    a.live = live_tools.load(a.live_tools) if a.live_tools else None
    if arm.corpus_kind == "directory" and not a.corpus:
        p.error(f"--arm {arm.name} reads a directory: give --corpus")
    if arm.corpus_kind != "directory" and a.corpus:
        p.error(f"--arm {arm.name} takes no --corpus")
    if a.backend not in backends.REGISTRY:
        p.error(f"unknown backend {a.backend!r}; registered: {', '.join(backends.names())}")
    b = backends.REGISTRY[a.backend]
    if a.workers > 1 and b.run is not None:
        p.error(f"--workers {a.workers}: {a.backend} pays over OpenRouter and runs one try at a time per key, so "
                "the spending cap is checked before each try; use --workers 1")
    a.judge_after_spec = None
    if a.judge_after is not None:
        backend_, _, model_ = a.judge_after.partition(":")
        if backend_ not in JUDGE_AFTER_BACKENDS or not model_:
            p.error(f"--judge-after wants BACKEND:MODEL with BACKEND one of {', '.join(JUDGE_AFTER_BACKENDS)} (the "
                    f"facts judge score.py will use), got {a.judge_after!r}")
        if a.judge_model or (a.judge_effort and backend_ != "openai-direct"):
            p.error("--judge-after calls no judge in this run: drop --judge-model and --judge-effort (only an "
                    "openai-direct judge takes --judge-effort, which is recorded)")
        # an openai-direct judge refuses an unset effort, so its expected effort is recorded
        a.judge_after_spec = {"backend": backend_, "model": model_,
                              **({"reasoning_effort": a.judge_effort} if a.judge_effort else {})}
    if a.backend == backends.HARNESS and a.backend_bin:
        p.error("--backend-bin is for an agent backend, not harness")
    if a.shell != "off":
        if not b.shell_tools:
            p.error(f"--shell {a.shell}: backend {a.backend} has no native shell this harness runs")
        if not arm.has_tools:
            p.error(f"--shell {a.shell}: --arm {arm.name} has no tools for okgq to reach")
    if needs_sandbox(a) and not a.sandbox_bind:
        p.error(f"--shell {a.shell} / --agent-prompt {a.agent_prompt} with {a.backend} runs every try in the sandbox: "
                "give --sandbox-bind for the agent's program folders (sandbox.py)")
    try:
        backends.agent_model(a.backend, a.model)
    except SystemExit as e:
        p.error(str(e))
    cli_given = [f for f, v in (
        ("--okg-cli-python", a.okg_cli_python), ("--okg-cli-src", a.okg_cli_src),
        ("--okg-cli-deployment-dir", a.okg_cli_deployment_dir), ("--okg-cli-dsn-file", a.okg_cli_dsn_file),
        ("--okg-cli-entry", a.okg_cli_entry), ("--okg-cli-pythonpath", a.okg_cli_pythonpath),
        ("--okg-cli-env", a.okg_cli_env),
        ("--okg-cli-timeout", a.okg_cli_timeout != okg_cli_mod.DEFAULT_TIMEOUT_S),
        ("--okg-cli-output-cap", a.okg_cli_output_cap != okg_cli_mod.DEFAULT_OUTPUT_BYTES),
        ("--okg-cli-parallel", a.okg_cli_parallel != okg_cli_mod.DEFAULT_PARALLEL)) if v]
    if arm.okg_cli:
        if a.shell == "off":
            p.error(f"--arm {arm.name} gives okg as shell commands: give --shell with-tools or only")
        missing = [f for f in ("--okg-cli-python", "--okg-cli-src", "--okg-cli-deployment-dir", "--okg-cli-dsn-file")
                   if f not in cli_given] + ([] if a.generation else ["--generation"])
        if missing:
            p.error(f"--arm {arm.name} needs {', '.join(missing)}")
    elif cli_given:
        p.error(f"--arm {arm.name} runs no okg command line; drop {', '.join(cli_given)}")
    corpus_arm_ = arm.name in CORPUS_ARMS
    if a.corpus_file_tools and (not corpus_arm_ or a.backend != backends.HARNESS):
        p.error("--corpus-file-tools is for --arm corpus-live or corpus with the harness backend (an agent backend "
                "takes no in-process tool)")
    if (a.corpus_no_grep or a.corpus_no_read) and not a.corpus_file_tools:
        p.error("--corpus-no-grep / --corpus-no-read only narrow --corpus-file-tools; give --corpus-file-tools too")
    if a.corpus_no_grep and a.corpus_no_read:
        p.error("--corpus-no-grep with --corpus-no-read leaves no file tool; drop --corpus-file-tools instead")
    if corpus_arm_ and a.shell == "off" and not a.corpus_file_tools and not a.corpus_search:
        p.error(f"--arm {arm.name} reads its corpus with a shell, the file tools or vector search: give --shell "
                "with-tools or only, --corpus-file-tools or --corpus-search")
    if a.embed_url and not a.corpus_search:
        p.error("--embed-url goes with --corpus-search")
    if (a.compat_base_url or a.compat_key_file) and not a.model.startswith("compat/"):
        p.error("--compat-base-url and --compat-key-file are for a compat/ answerer")
    if a.model.startswith("compat/") and a.backend != backends.HARNESS:
        p.error(f"a compat/ model answers through the harness's own loop; backend {a.backend} cannot reach it")
    if a.corpus_search:
        if not corpus_arm_ or a.backend != backends.HARNESS:
            p.error("--corpus-search is for --arm corpus-live with the harness backend (an agent backend takes no "
                    "in-process tool)")
        missing = [f for f, v in (("--corpus-index", a.corpus_index), ("--embed-ledger", a.embed_ledger),
                                  ("--embed-cap", a.embed_cap)) if v is None]
        if missing:
            p.error(f"--corpus-search needs {', '.join(missing)}")
    elif a.corpus_index or a.embed_ledger or a.embed_cap is not None:
        p.error("--corpus-index, --embed-ledger and --embed-cap go with --corpus-search")
    if not 0 < a.shell_timeout <= 600:
        p.error("--shell-timeout must be above 0 and at most 600 seconds")
    if a.shell_timeout != sandbox_mod.SHELL_TIMEOUT_S and (a.backend != backends.HARNESS or a.shell == "off"):
        p.error("--shell-timeout is the harness's own bash limit: it needs the harness backend and --shell")
    if not 1024 <= a.shell_output_bytes <= (a.tool_reply_cap or 1 << 30):
        p.error("--shell-output-bytes must be at least 1024 and at most --tool-reply-cap (the harness cuts every tool "
                "reply there afterwards)")
    if a.shell_output_bytes != sandbox_mod.SHELL_OUTPUT_BYTES and (a.backend != backends.HARNESS or a.shell == "off"):
        p.error("--shell-output-bytes is the harness's own bash limit: it needs the harness backend and --shell")
    if a.sandbox_path and (a.backend != backends.HARNESS or a.shell == "off" or not a.sandbox_bind):
        p.error("--sandbox-path is for the harness's own bash: it needs the harness backend, --shell and "
                "--sandbox-bind")
    a.sandbox_tools = (sandbox_mod.sandbox_tools(sandbox_mod.SandboxConfig(path_dirs=tuple(a.sandbox_path)))
                       if a.sandbox_path else None)
    if a.model.startswith("openai-direct/") and a.backend != backends.HARNESS:
        p.error(f"an openai-direct/ model answers through the harness's own loop; backend {a.backend} takes an openai/ "
                "(OpenRouter) model")
    if a.provider is not None:
        if not a.provider.strip():
            p.error("--provider names an OpenRouter provider endpoint (e.g. deepinfra/bf16); it is empty")
        if a.backend != backends.HARNESS:
            p.error(f"--provider pins the harness's own OpenRouter client; backend {a.backend} answers through its "
                    "own model connection, which this flag does not reach")
        if a.model.startswith("openai-direct/"):
            p.error("--provider pins an OpenRouter endpoint; an openai-direct/ model answers on OpenAI's API")
def needs_sandbox(a: argparse.Namespace) -> bool:
    """A shell try always runs in the sandbox."""
    return a.shell != "off"


#: Judges score.py can run on records answered with --judge-after (score.py --judge NAME=BACKEND:MODEL).
JUDGE_AFTER_BACKENDS = ("openrouter", "openai-direct")  # openai-direct: score.py --judge NAME=openai-direct:MODEL
#: The arms that mount --corpus at /corpus and so need a shell (arms.py): with and without live servers.
CORPUS_ARMS = ("corpus-live", "corpus")
#: The arms with no live servers: a record's setup names the arm (setup_identity).
NO_LIVE_ARMS = ("okg-url", "corpus")
#: Setup keys known only after a toolset's `prepare` ran (check_resume_setup's `later`).
LATER_SETUP_KEYS = ("live_tool_list_sha256", "corpus_sha256", "corpus_index_sha256", "okg_cli_help_sha256",
                    "okg_cli_help_bytes", "okg_cli_guide_offered")


def judge_after_of(a: argparse.Namespace) -> dict | None:
    """The facts judge an answer-only run expects ({backend, model}), or None when this run judges each answer."""
    return getattr(a, "judge_after_spec", None)


def okg_allow(a: argparse.Namespace) -> list[str] | None:
    """The okg tools offered (arms.okg_allow); None for an arm without the okg server."""
    return arms.okg_allow(a) if arm_of(a).uses_okg else None


def features(a: argparse.Namespace) -> dict:
    """What a run used: the harness's extensions and the eval standard's rules; recorded in every result."""
    arm = arm_of(a)
    okg = arm.uses_okg
    allow = okg_allow(a)
    live = getattr(a, "live", None)
    return {"case_loader": a.loader if a.loader == "golden" else Path(a.loader).name,
            "custom_system_prompt": bool(a.system_prompt_file),
            "arm": arm.name,
            "backend": getattr(a, "backend", backends.HARNESS),
            "okg_tools_allow_list": allow,
            "okg_query_offered": bool(allow and "query" in allow),
            "okg_tool_schemas": "server (live list_tools)" if okg else None,
            "fixture_server": bool(a.fixture_tools),
            "live_tools": live.path.name if live else None,
            "mcp_sessions_per_question": int(okg) + int(bool(a.fixture_tools)) + (len(live.endpoints) if live else 0),
            "workers": getattr(a, "workers", 1),
            **({"shell": a.shell, "agent_prompt": a.agent_prompt, "sandbox": bool(a.sandbox_bind)}
               if getattr(a, "shell", "off") != "off" or getattr(a, "agent_prompt", "as-is") != "as-is"
               or getattr(a, "sandbox_bind", None) else {}),
            # with the model-turn limit on, max_calls limits nothing (None) and the two turn limits are named;
            # absent otherwise
            "limits": {"max_calls": None if turn_limit_on(a) else a.max_calls,
                       **({"max_model_turns": a.max_model_turns, "tool_call_safety_cap": a.tool_call_safety_cap}
                          if turn_limit_on(a) else {}),
                       "tool_timeout_s": a.tool_timeout,
                       "answer_timeout_s": a.answer_timeout, "setup_retries": a.setup_retries,
                       # the harness's own loop cuts long tool replies; another agent's loop is not ours (None)
                       "tool_reply_cap_bytes": (a.tool_reply_cap if getattr(a, "backend", backends.HARNESS)
                                                == backends.HARNESS else None),
                       # likewise the output limit of each model call: another agent sets its own
                       "max_output_tokens": (a.max_output_tokens if getattr(a, "backend", backends.HARNESS)
                                             == backends.HARNESS else None),
                       # the harness bash's limit per command, when it is not the default
                       **({"shell_timeout_s": a.shell_timeout}
                          if getattr(a, "shell_timeout", sandbox_mod.SHELL_TIMEOUT_S) != sandbox_mod.SHELL_TIMEOUT_S
                          else {}),
                       # the harness bash's output cut per command, when it is not the default
                       **({"shell_output_bytes": a.shell_output_bytes}
                          if getattr(a, "shell_output_bytes", sandbox_mod.SHELL_OUTPUT_BYTES)
                          != sandbox_mod.SHELL_OUTPUT_BYTES else {}),
                       # one forced final answer at the call limit (None: the backend is stopped at the limit
                       # with no final answer)
                       "forced_answer_at_limit": final_answer_at_limit(a),
                       "parallel_calls_each_count": True},
            # the harness bash's output cut and the programs --sandbox-path added; the cut only when it is not the
            # default
            **({"bash_output_cut_bytes": a.shell_output_bytes}
               if getattr(a, "backend", backends.HARNESS) == backends.HARNESS and getattr(a, "shell", "off") != "off"
               and getattr(a, "shell_output_bytes", sandbox_mod.SHELL_OUTPUT_BYTES) != sandbox_mod.SHELL_OUTPUT_BYTES
               else {}),
            **({"sandbox_tools": a.sandbox_tools} if getattr(a, "sandbox_tools", None) else {}),
            "failed_attempts": "labelled, scored 0, run continues",
            "judge_failures": "evaluation_failed, excluded and counted",
            **({"judge_after": judge_after_of(a)} if judge_after_of(a) else {}),
            "attempts": a.attempts,
            "smoke": a.attempts < DECISION_ATTEMPTS,
            "headline": "correctness (per-question mean over attempts) + hallucination_rate",
            "source_pools": "required atoms",
            "leakage_guard": a.leakage_guard,
            "leakage_guard_waived": a.no_leakage_guard,
            "report_by_group": a.report_by_group,
            "dry_run": a.dry_run}


def run_leakage(qs: list[dict], adapter, *, generation: str, priv: Path, okg_python: str) -> dict:
    """Run leakage.py with the okg venv's Python (it reads through okg's Chronos checkout)."""
    spec = {"cases": [{"id": q["id"], "forbidden": q.get("forbidden") or [], "forbidden_ids": q.get("forbidden_ids") or []}
                      for q in qs],
            "id_pattern": getattr(adapter, "ID_PATTERN", None), "prefilter": getattr(adapter, "LEAK_PREFILTER", None)}
    needles_path, out_path = priv / "leakage-needles.json", priv / "leakage.json"
    needles_path.write_text(json.dumps(spec))
    out_path.unlink(missing_ok=True)
    proc = subprocess.run([okg_python, str(Path(__file__).resolve().parent / "leakage.py"), "--needles", str(needles_path),
                           "--generation", generation, "--out", str(out_path)], capture_output=True, text=True)
    if proc.returncode not in (0, 3) or not out_path.exists():
        raise SystemExit(f"leakage check failed to run (rc={proc.returncode}): {proc.stderr[-800:]}")
    res = json.loads(out_path.read_text())
    if res["ok"] != (proc.returncode == 0):
        raise SystemExit("leakage check exit code and result disagree")
    return res


def required_outcomes(q: dict, judgments: list[dict]) -> dict[str, int]:
    by_id = {j["atom_id"]: j["outcome"] for j in judgments}
    c = Counter(by_id[a["id"]] for a in q["atoms"] if a["required"])
    return {o: c.get(o, 0) for o in judge_mod.OUTCOMES}


#: Score fields of an attempt the judge could not score (excluded from every metric).
_UNSCORED = {k: None for k in judge_mod.failed_score({"atoms": []})}


def _summarize_question(q: dict, rec: dict, group_key: str = "group") -> dict:
    """One attempt's committed row: ids, labels and metrics only."""
    calls = rec["answer"]["calls"]
    turns = rec["answer"]["llm_turns"]
    fx = [c for c in calls if c.get("endpoint") == "fixtures"]
    failure = rec["answer"].get("failure")
    return {
        "qid": q["id"],
        "attempt": rec.get("attempt", 1),
        "category": q["category"],
        "group": q.get(group_key, q["category"]),
        "tier": q.get("tier"),
        "time_sensitive": bool(q.get("time_sensitive")),
        "has_fixtures": bool(q.get("fixtures")),
        "stopped": rec["answer"]["stopped"],
        "failure": failure,
        # failed attempts are scored (0); an answer the judge could not score is not
        "scored": rec.get("score") is not None,
        # answered by an answer-only run (--judge-after): not judged yet, so it has no score
        **({"judge_pending": True} if rec.get("judge_after") and failure is None else {}),
        "evaluation_failed": rec.get("evaluation_failed"),
        "setup_tries": rec["answer"].get("setup_tries"),
        "wall_ms": rec["answer"]["wall_ms"],
        "tool_calls": len(calls),
        "tool_errors": sum(c["error"] for c in calls),
        "tool_timeouts": sum(bool(c.get("timed_out")) for c in calls),
        "tool_replies_cut": sum(c.get("cut_from_bytes") is not None for c in calls),
        # the answer came from the forced final call at the call limit
        "forced_final": bool(rec["answer"].get("forced_final")),
        "forced_final_reason": rec["answer"].get("forced_final_reason"),
        # the try reached the call limit, whatever its label (False on records from before the field)
        "reached_call_limit": bool(rec["answer"].get("reached_call_limit")),
        # on rows of tries answered under the model-turn limit only
        **({k: rec["answer"][k] for k in ("model_turns", "reached_model_turn_limit", "tool_call_safety_cap_hit")}
           if "model_turns" in rec["answer"] else {}),
        # the step a try was in when the whole-try watchdog ended it (those rows only)
        **({"watchdog_step": rec["answer"]["watchdog"]["step"]} if rec["answer"].get("watchdog") else {}),
        # commands the try's end killed (those rows only)
        **({"sandbox_killed": len(rec["answer"]["sandbox_killed"])} if rec["answer"].get("sandbox_killed") else {}),
        # the corpus search tool: its calls and failures, on rows of runs that offered it
        **({"search_calls": sum(c["tool"] == "search" and c.get("endpoint") == answer_mod.LOCAL for c in calls),
            "search_failures": sum(c["tool"] == "search" and c.get("endpoint") == answer_mod.LOCAL and c["error"]
                                   for c in calls)}
           if "search" in rec["answer"].get("tools_offered", []) else {}),
        # a try with a corpus: how often it read it (corpus_reads; absent on rows of tries with no corpus)
        **({"corpus_reads": n} if (n := corpus_reads(rec["answer"])) is not None else {}),
        **({"shell_calls_not_started": sum(bool(c.get("not_started")) for c in calls)}
           if {"bash", "exec_command"} & set(rec["answer"].get("tools_offered", [])) else {}),
        # the okg-cli arm: the try's okg commands as its runner logged them (absent on every other arm's rows)
        **({"okg_cli": {k: v for k, v in oc.items() if k != "session"}}
           if (oc := (rec["answer"].get("backend") or {}).get("okg_cli")) else {}),
        "slow_tool_calls": sum(bool(c.get("timed_out")) or c["ms"] >= SLOW_CALL_MS for c in calls),
        "tool_ms": sum(c["ms"] for c in calls),
        # calls an agent backend reported with no time (their ms is 0), and the model's own
        # time, the sum of the llm turns' ms; null when a turn has no time (agent backends), never 0
        "tool_ms_unknown_calls": sum(bool(c.get("ms_unknown")) for c in calls),
        "model_ms": (sum(t["ms"] for t in turns)
                     if turns and all(isinstance(t.get("ms"), (int, float)) for t in turns) else None),
        "tool_bytes": sum(c["bytes"] for c in calls),
        "calls_by_tool": dict(Counter(c["tool"] for c in calls)),
        "calls_by_endpoint": dict(Counter(str(c.get("endpoint")) for c in calls)),
        "fixture_calls": len(fx),
        "fixture_misses": sum(c["error"] and c.get("result_head", "").startswith(fixtures_mod.NO_RECORD) for c in fx),
        "fixture_other_errors": sum(c["error"] and not c.get("result_head", "").startswith(fixtures_mod.NO_RECORD)
                                    for c in fx),
        "llm_turns": len(turns),
        **_token_totals(rec["answer"], turns),
        "answer_cost_usd": round(sum(t["cost"] or 0 for t in turns), 5),
        "judge_cost_usd": round(rec.get("judge_cost", 0.0), 5),
        "required_outcomes": rec.get("required_outcomes") or {},
        **(rec.get("score") or _UNSCORED),
    }


def _token_totals(ans: dict, turns: list[dict]) -> dict:
    """A try's prompt, cached and completion tokens: the agent's own whole-try totals when it reports them
    (backend.usage_total; an agent's per-turn figures may be start-of-message snapshots that undercount output),
    else the sum over llm_turns. cached_tokens is None when no turn says."""
    total = (ans.get("backend") or {}).get("usage_total")
    if isinstance(total, dict):
        return {"prompt_tokens": total.get("prompt_tokens") or 0,
                "completion_tokens": total.get("completion_tokens") or 0, "cached_tokens": total.get("cached_tokens")}
    cached = [t.get("cached_tokens") for t in turns if t.get("cached_tokens") is not None]
    return {"prompt_tokens": sum(t["prompt_tokens"] or 0 for t in turns),
            "completion_tokens": sum(t["completion_tokens"] or 0 for t in turns),
            "cached_tokens": sum(cached) if cached else None}


def per_question(rows: list[dict], key: str = "required_recall", *, drop_overflow: bool = False) -> dict[str, float]:
    """Per question, the mean over its scored attempts of `key` (a failed attempt counts 0).

    Attempts with no value (unscored, or
    no atoms of that kind) are skipped, and a question with none is absent.
    With `drop_overflow`, context_overflow attempts are dropped first.
    """
    byq: dict[str, list[float]] = {}
    for r in rows:
        if drop_overflow and r.get("failure") == "context_overflow":
            continue
        v = r.get(key) if r.get("scored", True) else None
        if v is not None:
            byq.setdefault(r["qid"], []).append(v)
    return {q: sum(v) / len(v) for q, v in byq.items()}


def _mean(vals) -> float | None:
    vals = list(vals)
    return round(sum(vals) / len(vals), 4) if vals else None


def headline(rows: list[dict]) -> dict:
    """The standard's headline: correctness and the hallucination rate, never combined, with static recall
    and correctness excluding context overflows next to them.

    Rows of an answer-only run (`judge_pending`) have no score yet: the scores are then null, never computed from
    the failed tries alone, and `judge_pending_attempts` counts the answers that wait for the judge."""
    pending = sum(bool(r.get("judge_pending")) for r in rows)
    if pending:
        return {"correctness": None, "hallucination_rate": None, "static_recall": None,
                "correctness_excl_overflow": None, "questions": len({r["qid"] for r in rows}),
                "attempts": len(rows), "answered_attempts": sum(r.get("failure") is None for r in rows),
                "judge_pending_attempts": pending}
    answered = [r for r in rows if r.get("failure") is None and r.get("scored", True)]
    corr = per_question(rows)
    return {
        "correctness": _mean(corr.values()),
        "hallucination_rate": (round(sum((r.get("contradicted") or 0) > 0 for r in answered) / len(answered), 4)
                               if answered else None),
        "static_recall": _mean(per_question(rows, "static_recall").values()),
        "correctness_excl_overflow": _mean(per_question(rows, drop_overflow=True).values()),
        "questions": len(corr),
        "attempts": len(rows),
        "answered_attempts": len(answered),
    }


def question_table(rows: list[dict]) -> list[dict]:
    """Per question over its attempts: correctness, each attempt's recall, failures and the `unstable` flag."""
    order: list[str] = []
    byq: dict[str, list[dict]] = {}
    for r in rows:
        if r["qid"] not in byq:
            order.append(r["qid"])
        byq.setdefault(r["qid"], []).append(r)
    out = []
    for qid in order:
        rs = byq[qid]
        pending = sum(bool(r.get("judge_pending")) for r in rs)
        vals = [r["required_recall"] for r in rs if r.get("scored", True) and r.get("required_recall") is not None]
        if pending:  # answer only: no score for this question until its answers are judged
            vals = []
        out.append({
            "qid": qid,
            "group": rs[0].get("group"),
            "tier": rs[0].get("tier"),
            "time_sensitive": rs[0].get("time_sensitive"),
            "attempts": len(rs),
            "scored_attempts": len(vals),
            "correctness": round(sum(vals) / len(vals), 4) if vals else None,
            "recall_by_attempt": [round(v, 4) for v in vals],
            "failures": [r.get("failure") for r in rs if r.get("failure")],
            "evaluation_failed": [r.get("evaluation_failed") for r in rs if r.get("evaluation_failed")],
            "contradicted_attempts": sum((r.get("contradicted") or 0) > 0 for r in rs
                                         if r.get("failure") is None and r.get("scored", True)),
            "unstable": len(vals) >= 2 and max(vals) - min(vals) > UNSTABLE_GAP,
            **({"judge_pending_attempts": pending} if pending else {}),
        })
    return out


def _pool(rows: list[dict], key: str) -> dict:
    acc: dict[str, list[int]] = {}
    for r in rows:
        for s, (e, n) in (r.get(key) or {}).items():
            t = acc.setdefault(s, [0, 0])
            t[0] += e
            t[1] += n
    return {s: {"entailed": e, "atoms": n, "recall": round(e / n, 4) if n else None} for s, (e, n) in sorted(acc.items())}


def _aggregate(rows: list[dict]) -> dict:
    """Run metrics over attempt rows. `headline` is the standard's; the rest are older fields kept for comparison
    (the source and reach pools hold required atoms only)."""
    def med(key):
        vals = [r[key] for r in rows]
        return statistics.median(vals) if vals else None

    if any(r.get("judge_pending") for r in rows):
        return _answer_only_aggregate(rows)
    scored = [r for r in rows if r.get("scored", True)]
    req = sum(r["required_atoms"] for r in scored)
    outcomes = Counter()
    for r in scored:
        outcomes.update(r.get("required_outcomes") or {})
    by_endpoint = Counter()
    for r in rows:
        by_endpoint.update(r.get("calls_by_endpoint") or {})
    table = question_table(rows)
    tiers = sorted({str(r["tier"]) for r in rows if r.get("tier") is not None})
    recalls = [r["required_recall"] for r in scored if r["required_recall"] is not None]
    return {
        "headline": headline(rows),
        "headline_by_tier": {t: headline([r for r in rows if str(r.get("tier")) == t]) for t in tiers} or None,
        "failures": {lab: sum(r.get("failure") == lab for r in rows) for lab in answer_mod.FAILURE_LABELS},
        "unjudged_attempts": len(rows) - len(scored),
        "evaluation_failed": {k: sum(r.get("evaluation_failed") == k for r in rows) for k in EVALUATION_FAILED},
        "setup_retried_attempts": sum((r.get("setup_tries") or 1) > 1 for r in rows),
        # agent shell commands that never started, and corpus tries that never read the corpus (counted only on rows
        # of tries with a corpus)
        "shell_calls_not_started": sum(r.get("shell_calls_not_started", 0) for r in rows),
        "tries_without_corpus_read": sum(r.get("corpus_reads") == 0 for r in rows),
        "all_correct": {"attempts": sum(bool(r["correct"]) for r in scored),
                        "questions_every_attempt": sum(q["scored_attempts"] > 0 and q["correctness"] == 1
                                                       for q in table),
                        "questions_any_attempt": sum(any(r["qid"] == q["qid"] and r["correct"] for r in scored)
                                                     for q in table)},
        "unstable_questions": sum(q["unstable"] for q in table),
        "slow_tool_calls": sum(r.get("slow_tool_calls", 0) for r in rows),
        "tool_timeouts": sum(r.get("tool_timeouts", 0) for r in rows),
        "tool_replies_cut": sum(r.get("tool_replies_cut", 0) for r in rows),
        # tries answered by the forced final call at the call limit (rescued from step_limit)
        "forced_final_answers": sum(bool(r.get("forced_final")) for r in rows),
        # tries that reached the call limit, whatever their label (answered by the forced call or failed)
        "reached_call_limit": sum(bool(r.get("reached_call_limit")) for r in rows),
        # runs with rows under the model-turn limit only: tries that reached the turn limit, and tries that hit the
        # tool-call safety cap; both reported, never silent
        **({"reached_model_turn_limit": sum(bool(r.get("reached_model_turn_limit")) for r in rows),
            "tool_call_safety_cap_hit": sum(bool(r.get("tool_call_safety_cap_hit")) for r in rows)}
           if any("model_turns" in r for r in rows) else {}),
        # tries the whole-try watchdog ended (runs where one fired only)
        **({"watchdog_fired": sum("watchdog_step" in r for r in rows)}
           if any("watchdog_step" in r for r in rows) else {}),
        # tries whose end killed a command still running (runs where one did only)
        **({"sandbox_killed_tries": sum("sandbox_killed" in r for r in rows)}
           if any("sandbox_killed" in r for r in rows) else {}),
        "recall_by_answer_source": _pool(scored, "by_answer_source"),
        "recall_by_reach": _pool(scored, "by_reach"),
        "recall_by_answer_source_all_atoms": _pool(scored, "by_answer_source_all_atoms"),
        "recall_by_reach_all_atoms": _pool(scored, "by_reach_all_atoms"),
        # older fields, over scored attempts
        "questions": len(table),
        "attempts": len(rows),
        "correct": sum(bool(r["correct"]) for r in scored),
        "required_atoms": req,
        "required_outcomes": {o: outcomes.get(o, 0) for o in judge_mod.OUTCOMES},
        "required_recall_mean": round(statistics.mean(recalls), 4) if recalls else None,
        "required_recall_pooled": round(sum(r["required_entailed"] for r in scored) / req, 4) if req else None,
        "atoms_contradicted": sum(r["contradicted"] for r in scored),
        "questions_with_contradiction": sum(r["contradicted"] > 0 for r in scored),
        "stopped_at_call_limit": sum(r.get("failure") == "step_limit" or r["stopped"] == "call_limit" for r in rows),
        "median_tool_calls": med("tool_calls"),
        "median_wall_ms": med("wall_ms"),
        "median_tool_bytes": med("tool_bytes"),
        "total_tool_calls": sum(r["tool_calls"] for r in rows),
        "tool_calls_by_endpoint": dict(sorted(by_endpoint.items())),
        "fixture_calls": sum(r.get("fixture_calls", 0) for r in rows),
        "fixture_misses": sum(r.get("fixture_misses", 0) for r in rows),
        "fixture_other_errors": sum(r.get("fixture_other_errors", 0) for r in rows),
        "total_tool_errors": sum(r["tool_errors"] for r in rows),
        "answer_cost_usd": round(sum(r["answer_cost_usd"] for r in rows), 4),
        "judge_cost_usd": round(sum(r["judge_cost_usd"] for r in rows), 4),
        **({"okg_cli": okg_cli_totals(rows)} if any(r.get("okg_cli") for r in rows) else {}),
    }


def okg_cli_totals(rows: list[dict]) -> dict:
    """The okg-cli arm's okg commands over a run's tries: counts by command, by okg refusal code and by runner
    refusal, by refusal code (okg's or `runner_<reason>`; empty for records written before it), time-outs, cut
    outputs, and the seconds spent in okg commands."""
    out: dict = {"tries_with_no_okg_command": 0}
    for key in ("by_command", "okg_refusals", "okg_errors", "runner_refusals", "exit_codes", "refusal_codes"):
        c: Counter = Counter()
        for r in rows:
            c.update((r.get("okg_cli") or {}).get(key) or {})
        out[key] = dict(sorted(c.items()))
    for key in ("commands", "commands_run", "timeouts", "cancelled", "truncated"):
        out[key] = sum((r.get("okg_cli") or {}).get(key, 0) for r in rows)
    for key in ("seconds", "queued_seconds"):
        out[key] = round(sum((r.get("okg_cli") or {}).get(key, 0.0) for r in rows), 3)
    out["tries_with_no_okg_command"] = sum(bool(r.get("okg_cli")) and not r["okg_cli"].get("commands_run")
                                           for r in rows)
    out["seconds_per_command"] = round(out["seconds"] / out["commands_run"], 3) if out["commands_run"] else None
    return out


#: Aggregate fields that come from a judge's verdicts: null in an answer-only run's result (_answer_only_aggregate).
_JUDGED_FIELDS = ("headline_by_tier", "all_correct", "unstable_questions", "recall_by_answer_source",
                  "recall_by_reach", "recall_by_answer_source_all_atoms", "recall_by_reach_all_atoms", "correct",
                  "required_atoms", "required_outcomes", "required_recall_mean", "required_recall_pooled",
                  "atoms_contradicted", "questions_with_contradiction")


def _answer_only_aggregate(rows: list[dict]) -> dict:
    """_aggregate's fields for an answer-only run (--judge-after): what the answers and their tool calls show
    (failures, calls, time, cost), with every judged field null. The headline says how many answers wait for the
    judge; score.py gives the scores once they are judged."""
    agg = _aggregate([{**r, "judge_pending": False, "scored": False} for r in rows])
    agg.update({k: None for k in _JUDGED_FIELDS})
    agg["headline"] = headline(rows)
    agg["unjudged_attempts"] = sum(bool(r.get("judge_pending")) for r in rows)
    agg["judge_pending_attempts"] = agg["unjudged_attempts"]
    return agg


def aggregate_by(rows: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(str(r[key]), []).append(r)
    return {g: _aggregate(rs) for g, rs in sorted(groups.items())}


def load_records(path: Path) -> dict[tuple[str, int], dict]:
    """Records by (question id, attempt); a record from before attempts existed is attempt 1."""
    done: dict[tuple[str, int], dict] = {}
    if path.exists():
        for line in path.read_text().split("\n"):
            if line.strip():
                r = json.loads(line)
                done[(r["qid"], r.get("attempt", 1))] = r
    return done


def summary_rows(qs: list[dict], done: dict[tuple[str, int], dict], attempts: int | None,
                 group_key: str = "group") -> list[dict]:
    """Attempt rows in question order; `attempts=None` takes every recorded attempt."""
    rows = []
    for q in qs:
        nums = sorted(n for (qid, n) in done if qid == q["id"])
        for n in nums if attempts is None else [n for n in range(1, attempts + 1) if (q["id"], n) in done]:
            rows.append(_summarize_question(q, done[(q["id"], n)], group_key))
    return rows


def judge_identity(a: argparse.Namespace) -> dict:
    """The judge this run uses, as written on every record it judges: the judge is the run's own client."""
    model, effort = judge_settings(a)
    return {"model": model, "reasoning_effort": effort, "prompt_source_sha256": judge_mod.PROMPT_SOURCE_SHA256,
            **_route(model)}


def _url_only(url: str) -> str:
    """scheme://host:port/path of a URL (no credentials, query or fragment)."""
    from urllib.parse import urlsplit

    u = urlsplit(url)
    return f"{u.scheme}://{u.hostname or ''}{f':{u.port}' if u.port else ''}{u.path}"


def _route(model: str, compat_base_url: str | None = None) -> dict:
    """A model on a route other than OpenRouter names its route on every record and in the run record, so its results
    never mix with OpenRouter runs."""
    if model.startswith("openai-direct/"):  # never mixed with OpenRouter runs
        import openai_direct
        # where the calls go when $OKG_EVAL_OPENAI_URL moves them (the relay); absent when unset, so a resume never
        # mixes the two
        moved = os.environ.get(openai_direct.URL_ENV)
        return {"route": openai_direct.ROUTE, **({"request_url": _url_only(moved)} if moved else {})}
    if model.startswith("compat/"):  # the route and its address (a relay or not), no key
        import openai_compat
        return openai_compat.route_record(openai_compat.base_url_of(compat_base_url))
    return {}


def answerer_identity(a: argparse.Namespace) -> dict:
    """The run's answering client settings, as written on every record (answered or failed) and in run_record."""
    return {"model": a.model, "reasoning_effort": _effort_for(a.model, a.effort),
            **_route(a.model, getattr(a, "compat_base_url", None)),
            **({"provider": a.provider} if getattr(a, "provider", None) else {})}


def _differs(stored: dict, current: dict) -> str:
    diff = [k for k in sorted(set(current) | set(stored)) if stored.get(k) != current.get(k)]
    return (f"{', '.join(diff)}: {({k: stored.get(k) for k in diff})} != "
            f"{({k: current.get(k) for k in diff})}")


def check_record_judges(done: dict[tuple[str, int], dict], judge: dict, *, what: str = "resume",
                        fix: str = "use a new --run-id") -> list[tuple[str, int]]:
    """Refuse stored records judged by another judge; returns the keys of records without a `judge` key.

    A judged record carries `judge` (judge_identity); a failed attempt, never
    judged, carries `judge: null`. An answered record with `judge: null`, or
    one naming another judge, is refused. rejudge.py uses this for its own
    records-<tag>.jsonl too.
    """
    missing = []
    for key, r in sorted(done.items()):
        if r.get("judge_after") is not None:
            raise SystemExit(f"{what} refused: {key[0]}#{key[1]} comes from an answer-only run (run.py --judge-after "
                             f"{r['judge_after'].get('backend')}:{r['judge_after'].get('model')}), which judged "
                             "nothing; judge its records with score.py, or use a new --run-id")
        if "judge" not in r:
            missing.append(key)
            continue
        failed = bool((r.get("answer") or {}).get("failure"))
        if r["judge"] is None:
            if not failed:
                raise SystemExit(f"{what} refused: {key[0]}#{key[1]} was answered but its record names no judge")
            continue
        if not isinstance(r["judge"], dict) or r["judge"] != judge:
            stored = r["judge"] if isinstance(r["judge"], dict) else {"judge": r["judge"]}
            raise SystemExit(f"{what} refused: {key[0]}#{key[1]} was judged with another judge "
                             f"({_differs(stored, judge)}); {fix}, so one records file never mixes judges")
    return missing


def check_resume_judge(done: dict[tuple[str, int], dict], judge: dict | None, *, resume_legacy: bool,
                       answerer: dict | None = None, judge_after: dict | None = None) -> int:
    """Refuse to resume into records judged by another judge or answered by another answerer; returns the
    number of legacy records.

    run.py writes `answerer` (answerer_identity) on every record and `judge`
    on every judged one (`judge: null` on a failed attempt). A stored record
    that names another judge or another answerer is refused, so a stopped
    run whose attempts all failed (no judge on any record) cannot resume with
    another model either. A record lacking `judge` or `answerer` predates
    these fields (legacy): it is refused unless `resume_legacy`, and
    `resume_legacy` without any legacy record is refused too, so the run
    record never claims what did not happen. Runs before any server start,
    client or model call.

    With `judge_after` (an answer-only run, --judge-after), every stored
    record must come from an answer-only run that expects the same judge
    (`judge: null` and the same `judge_after`); a record judged in-line, or
    one naming another expected judge, is refused, so one records file never
    mixes judged and unjudged answers.
    """
    if judge_after is not None:
        legacy = set()
        for key, r in sorted(done.items()):
            if r.get("judge_after") != judge_after or r.get("judge") is not None:
                was = (f"expects judge {r['judge_after']}" if r.get("judge_after") else
                       "was judged in-line" if r.get("judge") else "names no expected judge")
                raise SystemExit(f"resume refused: {key[0]}#{key[1]} {was}; this answer-only run expects "
                                 f"{judge_after}. Use a new --run-id, so one records file never mixes judges")
    else:
        legacy = set(check_record_judges(done, judge))
    if answerer is not None:
        for key, r in sorted(done.items()):
            if "answerer" not in r:
                legacy.add(key)
                continue
            if r["answerer"] != answerer:
                stored = r["answerer"] if isinstance(r["answerer"], dict) else {"answerer": r["answerer"]}
                raise SystemExit(f"resume refused: {key[0]}#{key[1]} was answered with other answerer settings "
                                 f"({_differs(stored, answerer)}); use a new --run-id, so one records file "
                                 "never mixes answerers")
    legacy_keys = sorted(legacy)
    if legacy_keys and not resume_legacy:
        raise SystemExit(f"resume refused: {len(legacy_keys)} records name no judge or answerer (written before "
                         f"records named them, first {legacy_keys[0][0]}#{legacy_keys[0][1]}); use a new "
                         "--run-id, or pass --resume-legacy if they were answered and judged with this run's "
                         "settings (recorded in the run record)")
    if resume_legacy and not legacy_keys:
        raise SystemExit("--resume-legacy: no stored record lacks a judge or answerer; drop the flag")
    return len(legacy_keys)


def store_model_input(priv: Path, ans: dict) -> None:
    """Move the exact system text and tool list out of the answer into <priv>/prompts/, once per distinct one.

    Files: `system-<sha256>.txt` (the text, UTF-8) and `tools-<sha256>.json` (the list, canonical JSON as hashed),
    mode 600, written only if absent. The answer keeps `model_input: {system_sha256, tools_sha256}` (None when
    the attempt failed before the first model call, or the arm offered no tools). Private: the prompt may quote
    deployment text and the tool list is the server's; never committed.
    """
    mi = ans.get(answer_mod.PROMPT_KEY) or {}
    text, tools = mi.get("system"), mi.get("tools")
    shas = answer_mod.prompt_sha256(text, tools)
    pdir = priv / "prompts"
    if text is not None or tools is not None:
        pdir.mkdir(mode=0o700, exist_ok=True)
    for kind, body, sha in (("system", text, shas["system_sha256"]), ("tools", tools, shas["tools_sha256"])):
        if body is None:
            continue
        path = pdir / (f"system-{sha}.txt" if kind == "system" else f"tools-{sha}.json")
        if not path.exists():
            data = body if kind == "system" else json.dumps(body, sort_keys=True, separators=(",", ":"),
                                                            ensure_ascii=False)
            path.write_text(data, encoding="utf-8")
            os.chmod(path, 0o600)
    ans[answer_mod.PROMPT_KEY] = shas


def final_answer_at_limit(a: argparse.Namespace) -> bool | None:
    """Whether a try is asked for a forced final answer at the call limit; None for a backend that cannot be asked
    (backends.Backend.forced_final)."""
    if not backends.resolve(getattr(a, "backend", backends.HARNESS)).forced_final:
        return None
    return getattr(a, "final_answer_at_limit", "on") == "on"


def turn_limit_on(a: argparse.Namespace) -> bool:
    """Whether tries are limited by model turns instead of tool calls."""
    return getattr(a, "max_model_turns", answer_mod.DEFAULT_MAX_MODEL_TURNS) > 0


def top_level_limits(a: argparse.Namespace) -> dict:
    """The results file's top-level limit fields: `max_calls`, or under the model-call limit max_calls None (it
    limits nothing) plus the model-call limit and the safety cap."""
    if not turn_limit_on(a):
        return {"max_calls": a.max_calls}
    return {"max_calls": None, "max_model_turns": a.max_model_turns, "tool_call_safety_cap": a.tool_call_safety_cap}


def setup_identity(a: argparse.Namespace, base_prompt: str) -> dict:
    """What else decides an answer, written on every record: the eval.toml experiment (variant) and the prompt.

    An arm with live tools adds the live-tools file's sha256, the okg URL and the generation; its toolset's
    `prepare` adds the sha256 of the live tool list (run.py checks the resume again once it is known)."""
    variant = ((a.eval_config or {}).get("variant") or {}).get("name")
    out = {"variant": variant, "system_prompt_sha256": _sha256(base_prompt.encode("utf-8")),
           "backend": getattr(a, "backend", backends.HARNESS)}
    if out["backend"] == backends.HARNESS:
        # the harness loop cuts long tool replies: records answered under another cap (or before the cap) differ
        out["tool_reply_cap_bytes"] = a.tool_reply_cap
        # ... and stops each model call at max_tokens: records answered under another limit differ too
        out["max_output_tokens"] = a.max_output_tokens
    if (fa := final_answer_at_limit(a)) is not None:
        # a forced final answer at the call limit: records answered under the other rule (or with no such key)
        # differ
        out["final_answer_at_limit"] = fa
    if turn_limit_on(a):
        # the model-turn limit: records answered under the tool-call limit (no such key) or under other turn limits
        # differ
        out.update(max_model_turns=a.max_model_turns, tool_call_safety_cap=a.tool_call_safety_cap)
    if getattr(a, "shell", "off") != "off" or getattr(a, "agent_prompt", "as-is") != "as-is":
        out.update(shell=a.shell, agent_prompt=a.agent_prompt)  # absent for setups without them
    if getattr(a, "shell_timeout", sandbox_mod.SHELL_TIMEOUT_S) != sandbox_mod.SHELL_TIMEOUT_S:
        out["shell_timeout_s"] = a.shell_timeout
    if getattr(a, "shell_output_bytes", sandbox_mod.SHELL_OUTPUT_BYTES) != sandbox_mod.SHELL_OUTPUT_BYTES:
        out["shell_output_bytes"] = a.shell_output_bytes  # absent at the default
    if getattr(a, "sandbox_tools", None):  # a resume never mixes tries with other sandbox programs
        out["sandbox_tools"] = {k: v["sha256"] for k, v in a.sandbox_tools.items()}
    if getattr(a, "corpus_search", False):
        out["corpus_search"] = True
    if getattr(a, "corpus_file_tools", False):  # absent otherwise
        out["corpus_file_tools"] = True
    if getattr(a, "corpus_no_grep", False):  # the paper's vector setup; absent otherwise
        out["corpus_no_grep"] = True
    if getattr(a, "corpus_no_read", False):  # the paper's grep-only setup; absent otherwise
        out["corpus_no_read"] = True
    live = getattr(a, "live", None)
    if live is not None:
        out.update(live_tools_sha256=live.sha256, okg_url=a.okg_url, generation=a.generation)
    elif arm_of(a).external_okg:  # okg-url: a running okg server, no live file
        out.update(okg_url=a.okg_url, generation=a.generation)
    if arm_of(a).name in NO_LIVE_ARMS:
        # these arms have no live-tools file to tell them apart from another arm under the same run id (the corpus
        # digest is only known later), so their records name the arm; absent for the other arms
        out["arm"] = arm_of(a).name
    if arm_of(a).okg_cli:
        # okg as shell commands: the arm, the graph, the okg build's label and the
        # runner's rules decide an answer; the appended help text's sha256 joins them once it is read (prepare)
        out.update(arm=arm_of(a).name, generation=a.generation, okg_cli_code_rev=a.code_rev,
                   okg_cli_deployment=a.deployment, okg_cli_commands=",".join(okg_cli_mod.ALLOWED),
                   okg_cli_timeout_s=a.okg_cli_timeout, okg_cli_output_cap_bytes=a.okg_cli_output_cap,
                   okg_cli_help_appended=True)
        if getattr(a, "okg_cli_entry", None):  # a launcher of its own is part of the okg build that answers
            try:
                out["okg_cli_entry_sha256"] = _sha256(Path(a.okg_cli_entry).read_bytes())
            except OSError:
                raise SystemExit(f"--okg-cli-entry {a.okg_cli_entry} cannot be read") from None
        if getattr(a, "okg_cli_env", None):
            out["okg_cli_env_names"] = ",".join(sorted(e.split("=", 1)[0] for e in a.okg_cli_env))
    return out


def check_resume_setup(done: dict[tuple[str, int], dict], setup: dict, later: tuple[str, ...] = ()) -> None:
    """Refuse to resume into records answered under another experiment, prompt or backend, so one records file
    never mixes setups. A record written before records named their setup is taken as no experiment; one
    written before records named their backend is taken as the harness's: each is refused when this run
    differs. Keys in `later` are not known yet (the live tool list, before the servers are read) and are left
    out of this check; run.py checks again once they are."""
    setup = {"backend": backends.HARNESS, **setup}
    for key, r in sorted(done.items()):
        stored = dict(r.get("setup") or {"variant": None, "system_prompt_sha256": setup["system_prompt_sha256"]})
        stored.setdefault("backend", backends.HARNESS)
        for k in later:
            if k not in setup:
                stored.pop(k, None)
        if stored != setup:
            raise SystemExit(f"resume refused: {key[0]}#{key[1]} was answered with another setup "
                             f"({_differs(stored, setup)}); use a new --run-id")


#: Why an answered attempt has no score (Archi phases.py: status `evaluation_failed`).
EVALUATION_FAILED = ("judge_error", "unjudgeable")
#: Judge attempts per answer (each is judge.judge with its own retries on bad output).
JUDGE_TRIES = 2


async def attempt_record(client, q: dict, ans: dict, attempt: int, ledger, *, judge: dict | None = None,
                         answerer: dict | None = None, judge_after: dict | None = None) -> dict:
    """Judge an answered attempt; score a failed one 0 without a judge call.

    With `judge` (run.py passes judge_identity), the record names the judge
    that judged it as `judge`, and `judge: null` on a failed attempt, which
    no judge saw. Other callers (score.py, cross_judge.py, rejudge.py) pass
    none and get the record without the key. With `answerer` (run.py passes
    answerer_identity), every record, answered or failed, names the
    answering client's settings as `answerer`.

    As Archi's scoring phase, an answered attempt the judge cannot score is
    `evaluation_failed`: excluded from every metric, never scored 0, and
    counted. That is either `judge_error` (the judge failed again on a second
    try) or `unjudgeable` (any atom judged unjudgeable; its judgments are
    kept). Spend problems still stop the run.

    With `judge_after` (run.py --judge-after: answer only), no judge is
    called: every record says `judge: null` and `judge_after` (the facts
    judge expected later); a failed attempt is still scored 0, an answered
    one keeps `score: null` until score.py judges it.
    """
    rec = {"qid": q["id"], "attempt": attempt, "answer": ans, "judgments": None, "score": None,
           "required_outcomes": None, "judge_cost": 0.0}
    if answerer is not None:
        rec["answerer"] = dict(answerer)
    if judge_after is not None:
        rec["judge"], rec["judge_after"] = None, dict(judge_after)
    elif judge is not None:
        rec["judge"] = None if ans.get("failure") else dict(judge)
    if ans.get("failure") in UNSCORED_FAILURES:  # a setup failure: no answer, excluded from every score
        rec["score"] = None
        return rec
    if ans.get("failure"):
        rec["score"] = judge_mod.failed_score(q)
        return rec
    if judge_after is not None:
        return rec
    before = ledger.total()
    errors = []
    js = None
    for _ in range(JUDGE_TRIES):
        try:
            js = await judge_mod.judge(client, q, ans["answer"])
            break
        except (llm.BudgetExceeded, llm.SpendUnknown, llm.ProviderStop):
            raise
        except Exception as e:  # noqa: BLE001 - recorded on the attempt
            errors.append(f"{type(e).__name__}: {str(e)[:300]}")
    rec["judge_cost"] = ledger.total() - before
    if js is None:
        rec.update(evaluation_failed="judge_error", judge_error=errors)
    elif any(j["outcome"] == "unjudgeable" for j in js):
        rec.update(evaluation_failed="unjudgeable", judgments=js)
    else:
        rec.update(judgments=js, score=judge_mod.score(q, js), required_outcomes=required_outcomes(q, js))
    return rec


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def harness_rev() -> dict:
    """The harness's identity: a sha256 over its own .py files (names and bytes), plus the git commit when
    the harness runs from a git checkout (None otherwise, e.g. a tar copy on a run host)."""
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    files = sorted(here.glob("*.py"))
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    try:
        git = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10)
        sha = git.stdout.strip() if git.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        sha = None
    return {"content_sha256": h.hexdigest(), "files": len(files), "git_sha": sha}


def sandbox_secrets(a: argparse.Namespace, bctx, live) -> list[str | None]:
    """Every secret file or folder of this run: none may be inside the sandbox (sandbox.check_binds)."""
    out = [os.environ.get("OPENROUTER_KEY_FILE"),
           os.environ.get("OPENAI_API_KEY_FILE"),  # the openai-direct route's key (openai_direct.py)
           getattr(a, "okg_token_file", None)]
    out += [e.token_file for e in (live.endpoints if live else ())]
    out += [os.environ.get("EMBED_KEY_FILE")]
    out += [getattr(a, "okg_cli_dsn_file", None)]  # the okg-cli arm's read-only connection string
    return out


def private_paths(a: argparse.Namespace) -> list[str]:
    """The golden set and the folder holding it: never inside a sandbox, nor holding a
    bind or the corpus. Path checks only; never read for secret values."""
    b = Path(a.bundle).resolve()
    # the okg-cli arm has no corpus: its okg source tree and deployment folder stay outside the sandbox too
    return [str(b), str(b.parent)] + okg_cli_mod.secrets_of(a)[1][1:]


def backend_record(a: argparse.Namespace, bctx: backends.BackendContext | None) -> dict:
    """run_record.backend: name, version and model."""
    b = backends.resolve(getattr(a, "backend", backends.HARNESS))
    rec = bctx.record() if bctx is not None else {"name": b.name, "version": None,
                                                   "model": backends.agent_model(b.name, a.model)}
    if bctx is not None and bctx.tool_check is not None:  # an agent's passed tool-list check (counts only)
        rec["tool_check"] = dict(bctx.tool_check)
    if bctx is not None and getattr(bctx, "shell_check", None) is not None:
        rec["shell_check"] = dict(bctx.shell_check)
    return rec


def run_record(a: argparse.Namespace, adapter, *, base_prompt: str, arm_rec: dict, served: dict | None,
               backend: dict | None = None) -> dict:
    """The run's manifest (eval standard, "Run record"); every value is an id, a digest or a setting.

    `resume_legacy: true` is present only when the run resumed into records that name no judge or answerer."""
    if a.export_manifest:
        export_sha = _sha256(Path(a.export_manifest).read_bytes())
    else:
        export_sha = cases.export_manifest_digest(adapter, a.bundle)
    return {
        "run_id": a.run_id,
        "arm": arm_rec,
        "backend": backend if backend is not None else backend_record(a, None),
        "attempts": a.attempts,
        "harness": harness_rev(),
        "okg_code_rev": a.code_rev,
        "generation": a.generation if arm_of(a).corpus_kind == "okg-generation" else None,
        "served_instructions": served["instructions"] if served else None,
        "snapshot_sha256": a.snapshot_sha256,
        "export_manifest_sha256": export_sha,
        "bundle_sha256": cases.digest(adapter, a.bundle),
        "answerer": answerer_identity(a),
        "prompt_cache": prompt_cache_record(a),
        # an answer-only run judged nothing: `judge` is null and `judge_after` names the judge score.py should use
        "judge": None if judge_after_of(a) else {
            "model": judge_settings(a)[0], "reasoning_effort": judge_settings(a)[1],
            "prompt_version": judge_mod.PROMPT_VERSION,
            "prompt_source_sha256": judge_mod.PROMPT_SOURCE_SHA256, "tries": JUDGE_TRIES},
        **({"judge_after": judge_after_of(a)} if judge_after_of(a) else {}),
        "system_prompt": {"frozen_file": Path(a.system_prompt_file).name if a.system_prompt_file else None,
                          "sha256": _sha256(base_prompt.encode("utf-8"))},
        "limits": features(a)["limits"],
        "features": features(a),
        **({"resume_legacy": True} if a.resume_legacy else {}),
        "eval_config": a.eval_config,
    }


async def dry_route_check(bctx, endpoints: list[answer_mod.Endpoint], local_tools, base_prompt: str, priv: Path,
                          setup_retries: int) -> dict:
    """A dry run's per-question check: open every endpoint, build the routes, and store the exact system text and
    tool list a try would send (prompts/, as store_model_input), with no model call. For an agent backend the
    tool list is the one the agent is given (backends.prepare)."""
    shell = getattr(bctx, "shell", "off") if bctx is not None else "off"
    if bctx is None or bctx.backend.run is None:
        if shell != "off":  # the harness's own bash; with shell "only" no MCP tool is offered (okgq reaches them)
            local_tools = [*(local_tools or []), sandbox_mod.shell_tool(bctx.sandbox)]
            if shell == "only":
                endpoints = []
        out = await answer_mod.check_routes(endpoints, local_tools, base_prompt=base_prompt)
    else:
        st = {"setup_tries": 0, "instr_by_ep": {}, "server_tools": {}}
        _system, routes = await backends.prepare(endpoints, base_prompt, st, setup_retries)
        routes = backends.offered_routes(bctx, routes, st)
        by_ep: dict[str, int] = {}
        for ep_name, _t in routes.values():
            by_ep[ep_name] = by_ep.get(ep_name, 0) + 1
        out = {"tools_offered": len(routes), "by_endpoint": by_ep, answer_mod.PROMPT_KEY: st["model_input"]}
    store_model_input(priv, out)
    return out


class GuardedClient:
    """A model client whose every call first reserves one call in a shared cross_judge.SpendGuard and frees it
    when the call ends (its cost is in the ledger by then, or it failed with none), so calls in flight count
    against the cap. Used with --workers > 1; llm.Ledger.check alone sees only finished calls."""

    def __init__(self, inner, guard):
        self.inner, self.guard = inner, guard
        # the agent loop reads this opt-in from the client it is given (the openai-compat route's reasoning-only
        # re-ask must not be lost behind the guard)
        if getattr(inner, "reask_reasoning_only", False):
            self.reask_reasoning_only = True

    async def chat(self, *args, **kwargs):
        self.guard.admit()  # synchronous: concurrent tries cannot interleave between the check and the reservation
        try:
            return await self.inner.chat(*args, **kwargs)
        finally:
            self.guard.inflight -= 1

    async def aclose(self) -> None:
        await self.inner.aclose()


async def run_tries(jobs: list[tuple[dict, int]], one_try, workers: int) -> None:
    """Run `one_try(q, n)` for every job, at most `workers` at once, in job order.

    With 1 worker this is the plain sequential loop. With more, each worker takes the next job when it is free.
    After the first exception (a spend problem, a route error, anything else) no new try starts; the tries
    already in flight are not cancelled, so no model call is cut off after the provider has charged it and every
    cost reaches the ledger. Each of them ends on its own (answered and recorded, or stopped by the same error at
    its next call, unrecorded, so a resume answers it again). The first exception is then raised as is, so the
    caller handles it exactly as in the sequential loop. A cancellation of the caller (SIGTERM) cancels every
    worker.
    """
    if workers <= 1:
        for q, n in jobs:
            await one_try(q, n)
        return
    it = iter(jobs)
    errors: list[BaseException] = []

    async def worker() -> None:
        for q, n in it:  # one shared iterator: each job is taken once
            if errors:
                return
            try:
                await one_try(q, n)
            except Exception as e:  # noqa: BLE001 - raised by run_tries once every worker has stopped
                errors.append(e)
                return

    tasks = [asyncio.create_task(worker()) for _ in range(min(workers, len(jobs)))]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    if errors:
        raise errors[0]


async def _main(a: argparse.Namespace) -> None:
    arm = arm_of(a)
    okg = arm.starts_okg_server
    dsn = trace_stats.dsn_from_env() if okg else None  # fail before any spend if unset
    adapter = cases.load_adapter(a.loader)
    all_qs = adapter.load(a.bundle)
    eval_config.check_pin(a.eval_config, cases.digest(adapter, a.bundle))
    qs = all_qs
    if a.ids:
        want = {i.strip() for i in a.ids.split(",") if i.strip()}
        unknown = sorted(want - {q["id"] for q in qs})
        if unknown:
            raise SystemExit(f"--ids: not in the golden set: {unknown[:5]}")
        qs = [q for q in qs if q["id"] in want]
    if a.first:
        qs = qs[: a.first]
    priv = Path(a.private_dir) / a.run_id
    priv.mkdir(parents=True, exist_ok=True)
    base_prompt = Path(a.system_prompt_file).read_text() if a.system_prompt_file else answer_mod.BASE_PROMPT
    allow = okg_allow(a)

    # Resume: the stored records must name this run's judge and answerer, checked before the leakage scan,
    # any server, client or model call.
    rec_path = priv / "records.jsonl"
    done = load_records(rec_path)
    after = judge_after_of(a)
    judge = None if after else judge_identity(a)
    answerer = answerer_identity(a)
    check_resume_judge(done, judge, resume_legacy=a.resume_legacy, answerer=answerer, judge_after=after)
    setup = setup_identity(a, base_prompt)
    check_resume_setup(done, setup, later=LATER_SETUP_KEYS)

    # Leakage guard: before any spend, on every run, over every case of the set
    # (not only the selected ones), against the generation this run reads. An
    # arm that reads no okg graph has nothing for this guard to scan.
    leak = None
    names_forbidden = any(q.get("forbidden") or q.get("forbidden_ids") for q in all_qs)
    if names_forbidden and (arm.uses_okg or arm.okg_cli) and not (a.leakage_guard or a.no_leakage_guard):
        raise SystemExit("the cases name forbidden sources: pass --leakage-guard, or --no-leakage-guard to run "
                         "without it (recorded in the result)" if okg else
                         f"the cases name forbidden sources and --arm {arm.name} cannot run the leak check: pass "
                         "--no-leakage-guard to run without it (recorded in the result)")
    if a.leakage_guard:
        if not any(q.get("forbidden") or q.get("forbidden_ids") for q in all_qs):
            raise SystemExit("--leakage-guard: the case set names no forbidden sources")
        leak = run_leakage(all_qs, adapter, generation=a.generation, priv=priv,
                           okg_python=a.okg_python or str(Path(a.okg_bin).parent / "python"))
        print(f"leakage: {leak['nodes_in_generation']} nodes and {leak['edges_in_generation']} edges in {a.generation}, {leak['rows_after_prefilter']} "
              f"after prefilter, {leak['pattern_urls_seen']} pattern urls, {len(leak['hits'])} hits", flush=True)
        if not leak["ok"]:
            raise SystemExit(f"LEAKAGE: cases {leak['cases_leaked']} have their source in the graph; run refused")

    ledger = llm.Ledger(a.ledger, a.cap, a.reserve, a.run_id)
    # An answer-only run with an agent backend calls no OpenRouter model: no client is opened and no key is read,
    # so nothing can be charged. The harness backend still answers through OpenRouter.
    agent_answers = backends.resolve(a.backend).run is not None
    answer_cache = answer_prompt_cache(a)
    client = None if a.dry_run or (after and agent_answers) else llm.make_client(
        ledger, a.model, _effort_for(a.model, a.effort), prompt_cache=answer_cache, provider=a.provider,
        **({"compat_base_url": a.compat_base_url, "compat_key_file": a.compat_key_file}
           if a.model.startswith("compat/") else {}))
    jm, je = judge_settings(a)
    # The judge shares the answering client only when it would send the same requests: same model and effort, and
    # no cache marker on the answerer's (the judge sends none; prompt_cache_record).
    share = ((jm, je) == (a.model, _effort_for(a.model, a.effort)) and llm.cache_marker(a.model, answer_cache) is None
             and not a.provider)  # a pinned provider is the answerer's setting only
    try:
        judge_client = None if after else client if client is None or share \
            else llm.make_client(ledger, jm, je, prompt_cache=llm.PROMPT_CACHE_OFF)
    except BaseException:
        if client is not None:
            await client.aclose()
        raise
    try:  # the agent's program, version, model and secrets, before any server start or spend
        bctx = backends.make_context(a.backend, model=a.model, effort=_effort(a.effort), ledger=ledger,
                                     run_id=a.run_id, log_dir=priv / "backend-logs", bin_path=a.backend_bin,
                                     dry_run=a.dry_run)
    except BaseException:
        for c in {id(x): x for x in (client, judge_client) if x is not None}.values():
            await c.aclose()
        raise
    # --workers > 1: calls in flight count against the cap. Each reserves --reserve (the per-call amount the
    # sequential check already assumes), so a call is refused when ledger total + (in flight + 1) x reserve > cap;
    # with one call in flight that is llm.Ledger.check's own rule. --workers 1 keeps the plain check.
    answer_client, judge_use, guard = client, judge_client, None
    if a.workers > 1 and client is not None:
        import cross_judge  # here: cross_judge imports run
        guard = cross_judge.SpendGuard(a.ledger, "", a.cap, a.reserve, 0.0)  # prefix "": every row, as Ledger.total
        answer_client = GuardedClient(client, guard)
        judge_use = (None if judge_client is None else answer_client if judge_client is client
                     else GuardedClient(judge_client, guard))
    bctx.shell, bctx.agent_prompt = a.shell, a.agent_prompt
    bctx.final_answer_at_limit = a.final_answer_at_limit == "on"
    bctx.max_model_turns = getattr(a, "max_model_turns", answer_mod.DEFAULT_MAX_MODEL_TURNS)
    bctx.tool_call_safety_cap = getattr(a, "tool_call_safety_cap", answer_mod.DEFAULT_TOOL_CALL_SAFETY_CAP)
    if a.sandbox_bind:  # every try in bubblewrap; refused before any server start if a bind would show a secret
        bctx.sandbox = sandbox_mod.SandboxConfig(binds=tuple(a.sandbox_bind), python=a.sandbox_python,
                                                 bwrap=a.sandbox_bwrap, lane_root=sandbox_mod.lane_root_of(priv),
                                                 corpus=a.corpus if arm.name in CORPUS_ARMS else None,
                                                 okgq=arm.okgq, shell_timeout_s=a.shell_timeout,
                                                 shell_output_bytes=a.shell_output_bytes,
                                                 path_dirs=tuple(a.sandbox_path))
        live = getattr(a, "live", None)
        sandbox_mod.check_binds(bctx.sandbox, secrets=sandbox_secrets(a, bctx, live) + private_paths(a),
                                programs=[bctx.bin])
        sandbox_mod.check_corpus(bctx.sandbox, secrets=sandbox_secrets(a, bctx, live) + private_paths(a))
    if bctx.backend.run is not None:  # per-try folders a killed run left behind (this user's, past any live try)
        removed = backends.clean_stale_tmp(a.answer_timeout + 2 * bctx.kill_grace_s + 60, bctx.tmp_root)
        if removed:
            print(f"removed {removed} stale agent temp folders", flush=True)
    env = dict(kv.split("=", 1) for kv in a.server_env)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    spent_before = ledger.total()
    fx_proc = None
    proc = token = url = None
    toolset = None
    if okg:
        proc, token = serve.start(okg_bin=a.okg_bin, deployment=a.deployment, port=a.port, mode=a.mode,
                                  run_id=a.run_id, log=priv / "mcp-serve.log", env=env)
        url = f"http://127.0.0.1:{a.port}/mcp"
    stopped_early = None
    served = None
    dry_checked: list[dict] = []
    try:
        if okg:
            # One extra MCP session (initialize + list_tools) to record the served
            # instructions. okg's mcp_call_log records tool calls only, so it adds
            # no row to this run's server_trace.
            served = await answer_mod.probe(url, token)
            print(f"served instructions: {served['instructions']['bytes']} bytes md5 {served['instructions']['md5']}; "
                  f"server tools {served['tools']}", flush=True)
        if a.fixture_tools:
            fx_path = priv / "fixtures.json"
            fx_path.write_text(json.dumps({q["id"]: q.get("fixtures") or [] for q in qs}, ensure_ascii=False))
            fx_proc, fx_token = fixtures_mod.start(tools=a.fixture_tools, fixtures=fx_path, port=a.fixture_port,
                                                   log=priv / "fixture-serve.log", call_log=priv / "fixture-calls.jsonl")
            fx_url = f"http://127.0.0.1:{a.fixture_port}/mcp"
        okg_ep = (answer_mod.Endpoint(name="okg", url=url, token=token, allow=allow,
                                      expose_prefix=a.okg_tool_prefix) if okg else None)
        toolset = arm.build(arms.ArmContext(args=a, corpus=arm.corpus(a), okg=okg_ep))
        if served is not None:
            toolset.record["server_tools"] = served["tools"]
        if toolset.prepare is not None:  # e.g. okg-live: the running okg serves --generation (SystemExit if not)
            prepared = await toolset.prepare()
            more_setup = prepared.pop("setup", {})
            toolset.record.update(prepared, **more_setup)
            if more_setup:  # e.g. the live tool list's sha256: part of every record's setup, checked on resume
                setup.update(more_setup)
                check_resume_setup(done, setup)
        if toolset.okg_cli is not None:  # the okg-cli arm: each try's sandbox gets its own socket to this runner
            if bctx.sandbox is None:
                raise SystemExit(f"--arm {arm.name} runs every try in the sandbox: give --sandbox-bind")
            bctx.sandbox.okg_cli = toolset.okg_cli
        # what every try is given as its base system text: the prompt file, plus a toolset's own text (the okg-cli
        # arm's help for its shell commands). The run record keeps the prompt file's own digest.
        try_prompt = base_prompt + (toolset.system_append or "")

        def endpoints_for(q: dict) -> list[answer_mod.Endpoint]:
            endpoints = list(toolset.endpoints)
            if a.fixture_tools:
                endpoints.append(answer_mod.Endpoint(name="fixtures", url=fx_url, token=fx_token,
                                                     headers={fixtures_mod.CASE_HEADER: q["id"]},
                                                     instructions=False))
            return endpoints

        if a.dry_run:
            for q in qs:
                routes = await dry_route_check(bctx, endpoints_for(q), toolset.local_tools, try_prompt, priv,
                                               a.setup_retries)
                dry_checked.append({"qid": q["id"], **routes})

        async def tool_list_check(q: dict) -> None:
            """An agent backend's tool-list check (backends.check_tool_list): before any real question, the
            tools in the agent's own model request (sent to a loopback stand-in, no model called) must equal
            the routes, or the run stops."""
            if bctx.backend.run is None or bctx.tool_check is not None:
                return
            if toolset.local_tools:  # backends.answer refuses these before any agent starts
                return
            chk = await backends.check_tool_list(bctx, endpoints_for(q), base_prompt=try_prompt,
                                                 max_calls=a.max_calls, tool_timeout=a.tool_timeout,
                                                 setup_retries=a.setup_retries)
            print(f"tool-list check: {bctx.backend.name}'s model request carries {chk['tools_in_request']} tools: "
                  f"the {chk['routed']} routed ones"
                  + (f" and {', '.join(chk['extras_declared'])} (declared)" if chk["extras_declared"] else ""),
                  flush=True)
            if "exact_prompt" in chk:
                ex = chk["exact_prompt"]
                print(f"exact-prompt check: no text but ours in {ex['text_parts']} text parts; leftovers "
                      f"{ex['leftovers'] or 'none'}; native shell tools {ex['native_tools'] or 'none'}",
                      flush=True)

        async def shell_check(q: dict) -> None:
            """A sandboxed run's check (backends.shell_check) in the try's own sandbox: okgq, closed routes, refusals."""
            if bctx.sandbox is None or getattr(bctx, "shell_check", None) is not None:
                return
            vals = [Path(f).read_text().strip() for f in sandbox_secrets(a, bctx, getattr(a, "live", None))
                    if f and Path(f).is_file()] + okg_cli_mod.secrets_of(a)[0]
            bctx.shell_check = await backends.shell_check(
                bctx, endpoints_for(q), base_prompt=try_prompt, tool_timeout=a.tool_timeout,
                setup_retries=a.setup_retries, secret_values=vals, max_calls=a.max_calls,
                secret_paths=[f for f in sandbox_secrets(a, bctx, getattr(a, "live", None)) if f] + private_paths(a))
            sc = bctx.shell_check
            print(f"shell check: okgq reaches {sc['okgq_tools']} tools; {sc['outside_routes_closed']} outside routes "
                  f"closed; {sc['model_route_refusals']} forbidden model requests refused; login read-only: "
                  f"{sc['login_read_only']}; no secret visible; nothing left after the sandbox", flush=True)
            if sc.get("okg_cli"):
                print(f"shell check: the sandbox's `okg --help` lists the {sc['okg_cli']['help_commands']} commands; "
                      f"the runner refused {sc['okg_cli']['refused_forms']} forbidden forms", flush=True)

        if a.dry_run and qs:
            await shell_check(qs[0])
            await tool_list_check(qs[0])

        shell_setup: list[str] = []  # the tries that failed as backends.SHELL_SETUP (SHELL_SETUP_STOP)

        async def one_try(q: dict, n: int) -> None:
            ans = await backends.answer(bctx, answer_client, endpoints_for(q), q, max_calls=a.max_calls,
                                        base_prompt=try_prompt, tool_timeout=a.tool_timeout,
                                        answer_timeout=a.answer_timeout,
                                        local_tools=toolset.local_tools,
                                        setup_retries=a.setup_retries, tool_reply_cap=a.tool_reply_cap,
                                        max_output_tokens=a.max_output_tokens)
            store_model_input(priv, ans)
            rec = await attempt_record(judge_use, q, ans, n, ledger, judge=judge, answerer=answerer,
                                       judge_after=after)
            rec["setup"] = dict(setup)
            with rec_path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[(q["id"], n)] = rec
            if ans["failure"] == backends.SHELL_SETUP:
                shell_setup.append(q["id"])
            if rec["answer"].get("failure") is None and corpus_reads(rec["answer"]) == 0:
                print(f"{time.strftime('%H:%M:%S')} {q['id']} #{n} NO CORPUS READ: the try never read the corpus",
                      flush=True)
            s = rec["score"]
            result = (f"FAILED {ans['failure']}" if ans["failure"] else
                      f"ANSWERED (judge after: {after['backend']}:{after['model']})" if after else
                      f"EVALUATION FAILED {rec['evaluation_failed']}" if s is None else
                      f"recall={s['required_entailed']}/{s['required_atoms']} contra={s['contradicted']}")
            print(f"{time.strftime('%H:%M:%S')} {q['id']} #{n} calls={len(ans['calls'])} {result} "
                  f"spent=${ledger.total():.3f}", flush=True)
            shell_setup_stop(shell_setup)

        if not a.dry_run:  # resume: tries already recorded are skipped, except shell setup failures (no answer)
            jobs = pending_jobs(qs, a.attempts, done)
            if jobs:
                await shell_check(jobs[0][0])
                await tool_list_check(jobs[0][0])
            await run_tries(jobs, one_try, a.workers)
    except (llm.BudgetExceeded, llm.SpendUnknown) as e:
        # a cost the ledger cannot count is an error (the run exits non-zero); the cap is a planned stop
        stopped_early = f"budget: {e}" if isinstance(e, llm.BudgetExceeded) else f"error: spend unknown: {e}"
        print(f"STOP {stopped_early}", flush=True)
    except Exception as e:  # noqa: BLE001 - recorded in the summary, then re-raised after it is written
        stopped_early = f"error: {type(e).__name__}: {str(e)[:300]}"
        print(f"STOP {stopped_early}", flush=True)
    finally:
        if toolset is not None and toolset.close is not None:
            toolset.close()
        if proc is not None:
            serve.stop(proc)
        if fx_proc is not None:
            serve.stop(fx_proc)
        if client is not None:
            await client.aclose()
        if judge_client is not None and judge_client is not client:
            await judge_client.aclose()
    if a.dry_run:
        print(json.dumps({"dry_run": True, "features": features(a), "backend": backend_record(a, bctx),
                          "cases_checked": len(dry_checked),
                          "stopped_early": stopped_early,
                          "tools_offered": sorted({d["tools_offered"] for d in dry_checked}),
                          "by_endpoint": dry_checked[0]["by_endpoint"] if dry_checked else None,
                          # the sha256s of the exact system text and tool list a try would send (the texts are
                          # in <private-dir>/<run-id>/prompts/), and the toolset's record (okg-live: the checks)
                          "model_input": sorted({json.dumps(d["model_input"], sort_keys=True)
                                                 for d in dry_checked if d.get("model_input")}),
                          "toolset": toolset.record if toolset is not None else None,
                          "served_instructions": served["instructions"] if served else None,
                          "leakage": {k: leak[k] for k in ("ok", "nodes_in_generation", "pattern_urls_seen", "hits")}
                          if leak else None,
                          "ledger_total_usd": round(ledger.total(), 4)}, indent=1))
        if stopped_early:
            raise SystemExit(f"dry run stopped early: {stopped_early}")
        return
    finished = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rows = summary_rows(qs, done, a.attempts, a.group_key)
    summary = {
        "run_id": a.run_id,
        "arm": arm.record(a, toolset, a.arm_label),
        "run_record": run_record(a, adapter, base_prompt=base_prompt, arm_rec=arm.record(a, toolset, a.arm_label),
                                 served=served, backend=backend_record(a, bctx)),
        "features": features(a),
        "code_rev": a.code_rev,
        "generation": a.generation if arm.corpus_kind == "okg-generation" else None,
        "deployment": a.deployment,
        "nomos_mode": a.mode if okg else None,
        "transport": "mcp streamable-http" if arm.uses_okg else None,
        "model": a.model,
        "reasoning_effort": a.effort,
        **({"provider": a.provider} if a.provider else {}),
        **top_level_limits(a),
        "limits": features(a)["limits"],
        "attempts": a.attempts,
        "judge_prompt": judge_mod.PROMPT_VERSION,
        "judge_prompt_source_sha256": judge_mod.PROMPT_SOURCE_SHA256,
        "bundle_sha256": cases.digest(adapter, a.bundle),
        "case_loader": a.loader if a.loader == "golden" else Path(a.loader).name,
        "served_instructions": served["instructions"] if served else None,
        "server_tools": served["tools"] if served else None,
        "tools_offered": sorted({t for r in done.values() for t in r["answer"].get("tools_offered", [])}),
        "system_prompt": answer_mod.instructions_digest(base_prompt),
        "leakage": {k: leak[k] for k in ("ok", "generation", "nodes_in_generation", "edges_in_generation", "rows_after_prefilter", "prefilter",
                                         "pattern_urls_seen", "literals", "ids", "cases_leaked")} if leak else None,
        "started": started,
        "finished": finished,
        "stopped_early": stopped_early,
        "spend_usd_this_invocation": round(ledger.total() - spent_before, 4),
        "spend_usd_ledger_total": round(ledger.total(), 4),
        "aggregate": _aggregate(rows),
        "by_group": aggregate_by(rows, "group") if a.report_by_group else None,
        "by_time_sensitive": aggregate_by(rows, "time_sensitive") if a.report_by_group else None,
        "server_trace": trace_stats.stats(dsn, session=a.run_id) if okg else None,
        "per_question": question_table(rows),
        "questions": rows,
    }
    Path(a.out).write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(json.dumps(summary["aggregate"]["headline"], indent=1))
    if stopped_early and stopped_early.startswith("error:"):
        raise SystemExit(f"run stopped early: {stopped_early}")


async def main_with_signals(a: argparse.Namespace) -> None:
    """_main, with SIGTERM and SIGHUP cancelling it, so every finally-block runs: agents, servers and clients
    are stopped before the process exits (exit status non-zero, naming the signal)."""
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    got: list[signal.Signals] = []

    def stop(sig: signal.Signals) -> None:
        got.append(sig)
        task.cancel()

    for sig in (signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, stop, sig)
    try:
        await _main(a)
    except asyncio.CancelledError:
        if got:
            raise SystemExit(f"run stopped by {got[0].name}; agents and servers were stopped") from None
        raise
    finally:
        for sig in (signal.SIGTERM, signal.SIGHUP):
            loop.remove_signal_handler(sig)
        # a try the watchdog left behind would hold asyncio.run's shutdown forever
        if await backends.release_left_behind():
            print("WATCHDOG: exiting without waiting for the left-behind tries still running", flush=True)
            sys.stderr.flush()
            os._exit(LEFT_BEHIND_EXIT)


if __name__ == "__main__":
    asyncio.run(main_with_signals(_args()))
