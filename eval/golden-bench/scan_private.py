"""Check committed files for text from the private golden set.

Fails if any file under the given paths contains a run of 8 consecutive words
from any question, reference answer or atom text in the bundle, or any atom
text whole. Words are lower-cased runs of letters and digits.

Usage: python scan_private.py --bundle BUNDLE.zip [--loader ADAPTER] [--self-test] [--results] PATH...

With --results, every scanned .json file must also pass `check_result`: only
allow-listed keys, no private-data keys (answers, judgments, rationales,
tool arguments), and no string of 8 or more words outside a few fields of
harness-written text.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import cases

N = 8
_WORD = re.compile(r"[a-z0-9]+")


def _shingles(text: str) -> set[tuple[str, ...]]:
    w = _WORD.findall(text.lower())
    return {tuple(w[i:i + N]) for i in range(len(w) - N + 1)}


def private_sets(bundle: str, loader: str = "golden") -> tuple[set[tuple[str, ...]], set[str]]:
    adapter = cases.load_adapter(loader)
    private: set[tuple[str, ...]] = set()
    whole: set[str] = set()
    for q in adapter.load(bundle):
        for text in (q["question"], q["reference_answer"], *(x["text"] for x in q["atoms"])):
            private |= _shingles(text)
        whole |= {x["text"].lower() for x in q["atoms"] if len(x["text"]) >= 20}
    for text in getattr(adapter, "private_texts", lambda _p: [])(bundle):
        private |= _shingles(text)
    return private, whole


def scan(files: list[Path], private: set[tuple[str, ...]], whole: set[str]) -> int:
    bad = 0
    for f in files:
        text = f.read_text(errors="replace")
        hits = _shingles(text) & private
        low = text.lower()
        hits_whole = [t for t in whole if t in low]
        if hits or hits_whole:
            bad += 1
            print(f"PRIVATE TEXT in {f}: {len(hits)} 8-word runs, {len(hits_whole)} whole atoms")
    print(f"scanned {len(files)} files; {bad} with private text")
    return bad


def self_test(private: set[tuple[str, ...]], whole: set[str]) -> dict[str, int]:
    """Negative control: plant real private text in temporary files; the scan must catch it.

    Plants one 8-word run from the private set (the smallest, so the choice is
    fixed) and one whole atom (the shortest of 20 or more characters), each
    with surrounding text, plus a clean file. The planted text is never
    printed, and the files are deleted when the check ends. Returns the number
    of files flagged per plant.
    """
    if not private:
        raise SystemExit("self-test: the private set is empty; nothing to plant")
    plants = {"shingle": "notes before " + " ".join(min(private)).upper() + " notes after",
              "clean": "qid c1 recall 0.5 contradicted 0 attempts 5"}
    if whole:
        plants["whole_atom"] = "prefix. " + min(whole, key=lambda t: (len(t), t)) + " .suffix"
    out: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="scan-private-selftest-") as d:
        for name, text in plants.items():
            f = Path(d) / f"{name}.md"
            f.write_text(text)
            with redirect_stdout(io.StringIO()):  # the report names the temp file only; keep the output clean
                out[name] = scan([f], private, whole)
    if out["shingle"] != 1 or out.get("whole_atom", 1) != 1 or out["clean"] != 0:
        raise SystemExit(f"self-test FAILED: the scan did not catch planted private text ({out})")
    print(f"self-test passed: planted 8-word run caught, planted whole atom "
          f"{'caught' if whole else 'not planted (no atom of 20+ characters)'}, clean file passed")
    return out


#: Keys a committed result may hold (run.py, rejudge.py and compare.py outputs).
RESULT_KEYS = frozenset("""
a aggregate all_correct answer_cost_usd answer_timeout_s answered_attempts answerer arm arm_kind attempt attempts
atoms atoms_contradicted b bundle_sha256 by_answer_source by_answer_source_all_atoms by_group by_reach
by_reach_all_atoms by_time_sensitive bytes calls calls_by_endpoint calls_by_tool case_loader cases_leaked category
cached_tokens ci95 code_rev completion_tokens content_sha256 contradicted contradicted_attempts corpus correct correctness
correctness_excl_overflow count custom_system_prompt deployment difference difference_is dry_run edges_in_generation
entailed error_code errors evaluation_failed export_manifest_sha256 failed_attempts failure failures features files
filter finished fixture_calls fixture_misses fixture_other_errors fixture_server fixture_tools
forced_answer_at_limit frozen_file generation git_sha group hallucination_rate harness has_fixtures headline
headline_by_tier ids judge judge_cost_usd judge_prompt judge_prompt_source_sha256 kind label leakage
leakage_guard leakage_guard_waived limits literals llm_turns max_calls max_ms md5 mean_a mean_b median_tool_bytes
median_tool_calls median_wall_ms metric model name nodes_in_generation nomos_mode ok okg_catalog okg_catalog_prefix
okg_code_rev okg_query_offered okg_tool_prefix okg_tool_schemas okg_tools okg_tools_allow_list over_10s
overflow_questions_dropped p50_bytes p50_ms p90_bytes p90_ms parallel_calls_each_count path_name pattern_urls_seen
per_question prefilter prompt_source_sha256 prompt_tokens prompt_version qid questions questions_any_attempt
questions_every_attempt questions_in_one_run_only questions_with_contradiction reasoning_effort recall
recall_by_answer_source recall_by_answer_source_all_atoms recall_by_attempt recall_by_reach recall_by_reach_all_atoms
rejudge_finished rejudge_spend_usd rejudge_stopped_early rejudged_from report_by_group required_atoms
required_entailed required_outcomes required_recall required_recall_mean required_recall_pooled resamples
rows_after_prefilter run_id run_record scored scored_attempts seed served_instructions server_tools server_trace
session setup_retried_attempts setup_retries setup_tries sha256 since slow_tool_calls smoke snapshot_sha256
source_pools spend_usd_ledger_total spend_usd_this_invocation started static_recall static_required_atoms
static_required_entailed stopped stopped_at_call_limit stopped_early system_prompt tier time_sensitive tool
tool_bytes tool_calls tool_calls_by_endpoint tool_errors tool_ms tool_ms_unknown_calls model_ms tool_name tool_timeout_s tool_timeouts tools
tools_offered total_bytes total_tool_calls total_tool_errors transport tries unjudged_attempts unjudgeable
unstable unstable_questions until wall_ms mcp_sessions_per_question
""".split())
#: Summary keys score.py writes: ids, counts, metrics and settings only. The
#: citation kinds are written as `kind_<kind>` and the runner as `runner`, so no generic key such as `url`,
#: `path` or `source` is on the list for another result to fill with private text.
RESULT_KEYS |= frozenset("""
resume_legacy
owner version
agreement exact judge_a judge_b mean_diff pairs within_1
variant exploratory overrides
all_questions no_overflow
comparisons
attempts_lowered_to deviations eval_config golden_set_sha256 id quality_judges schema setting standard_version settings
answers_scored applicable arms assistant attempts_unavailable backend budget_usd citations
cited cited_by_kind cited_fetched completeness counts
doc_names_sha256 domain_substitution empty eval expected_sources expected_sources_items facts facts_judge
failed fetched helpfulness inputs items_total judge_failed judged judges kind_doc_name kind_node_id kind_path
kind_ticket kind_url max_call_usd mean no_citations node_kinds not_applicable only_attempt
operator partial payload_refused per_arm per_judge prompt_commit prompt_source prompts quality
rate_mean_per_answer rate_pooled recall_mean relevance reserve_usd reuse_verdicts rubric runner scores
share_partial share_supports share_unsupported specificity spend_prefix subset_items subset_size support
support_judge support_prompt_sha256 supports system_prompt_sha256 template_sha256 unavailable unfetched_by_kind
unjudged unsupported verbatim_sha256
""".split())
#: run_record.backend: which agent loop answered, who paid, and what it adds.
RESULT_KEYS |= frozenset("paid_by cost_source prompt_added".split())
#: The judge block: eval_config's [judge] block and the facts judge's source, a score.py
#: judge deviation, and run_record.judged_by (the facts judge that graded: output limit, config sha256, deviation id).
RESULT_KEYS |= frozenset("judge_block facts_judge_from passes max_tokens judge_deviation config_facts_judge judged_by "
                         "max_tokens_sent eval_config_sha256 deviation".split())
#: The answerer override: run.py --answerer/--answerer-effort, with the config's own answerer.
RESULT_KEYS |= frozenset("answerer_override config_answerer".split())
#: The answer key: judged_by.answer_key and eval_config.answer_key (name, sha256, selected_by).
RESULT_KEYS |= frozenset("answer_key selected_by".split())
#: run_record.backend.tool_check: counts and tool names from the agent's tool-list check.
RESULT_KEYS |= frozenset("tool_check passed tools_in_request routed extras_declared tool_definition_tokens".split())
#: ... and the tool-text floor.
RESULT_KEYS |= frozenset("tool_text_tokens_floor".split())
#: run_record.backend and features of the prompt and shell settings: the settings, each
#: agent's native shell limits, the sandbox, and the exact-prompt and shell checks (counts and names only).
RESULT_KEYS |= frozenset("""shell agent_prompt native_shell tools time_limit output_cut sandbox namespaces
read_only_binds routes leftovers_accepted exact_prompt text_parts leftovers native_tools native_tool_chars
shell_check okgq_tools outside_routes_closed secrets_checked nothing_left source proxy_calls egress forwarded refused
generations_seen generations_not_reported model_route_refusals login_read_only shown_text decision""".split())
#: features and arm.toolset of the okg-live setup and the worker pool.
RESULT_KEYS |= frozenset("live_tools workers mcp_url server_label".split())
#: An answer-only run (run.py --judge-after): the judge expected and the answers waiting for it.
RESULT_KEYS |= frozenset("judge_after judge_pending judge_pending_attempts".split())
#: run_record.prompt_cache: each client's cache setting and whether it sent the marker.
RESULT_KEYS |= frozenset("prompt_cache marker_sent".split())
#: The tool-reply cap: the limit, and counts of cut replies and their full size.
RESULT_KEYS |= frozenset("tool_reply_cap_bytes tool_replies_cut cut_from_bytes".split())
#: The forced final answer at the call limit: the setting, per-try flag and
#: reason, the summary count, and whether a backend supports it.
RESULT_KEYS |= frozenset("final_answer_at_limit forced_final forced_final_reason forced_final_answers "
                         "forced_final_supported reached_call_limit without_forced_final".split())
#: The model-turn limit and the tool-call safety cap: the limits, the per-try
#: fields and the summary counts.
RESULT_KEYS |= frozenset("max_model_turns tool_call_safety_cap model_turns reached_model_turn_limit "
                         "tool_call_safety_cap_hit forced_at_model_turn_limit limits_from_command_line replaces".split())
#: The whole-try watchdog: the row's step and the summary count.
RESULT_KEYS |= frozenset({"watchdog_step", "watchdog_fired"})
#: Commands killed at a try's end: the row's count and the summary count.
RESULT_KEYS |= frozenset({"sandbox_killed", "sandbox_killed_tries"})
#: The output limit of each model call, in features.limits and eval-config settings.
RESULT_KEYS |= frozenset({"max_output_tokens"})
#: The setups without the knowledge graph: the model route, the corpus-live setup and its search index, the sandbox's
#: corpus mount, and the harness bash's limit.
RESULT_KEYS |= frozenset("""route start end
limit window before after corpus_mount okgq okgq_absent corpus_read_only
mcp_servers search index_sha256 corpus_sha256 corpus_index_sha256 chunks embedding dimensions endpoint chunker version
chunk_chars overlap units embedded_text embed_cap_usd top_k_default reply_cap_bytes corpus files bytes okg_server
shell_timeout_s corpus_search""".split())
#: The agent shell's own checks: shell commands that never started, and how often a corpus try read the corpus.
RESULT_KEYS |= frozenset("""command shell_calls_not_started not_started
corpus_reads tries_without_corpus_read""".split())
#: The okg-cli arm: the runner's settings in arm.toolset (names, limits and
#: digests), the appended help text's size and digest, the shell check's okg part, and each try's okg command counts.
RESULT_KEYS |= frozenset("""okg_cli commands commands_run timeouts cancelled truncated seconds queued_seconds
seconds_per_command tries_with_no_okg_command source_tree path_name path_sha256 entry file_name sha256 database role
connection_variables extra_env_names timeout_s output_bytes_per_stream parallel connections_per_try refused_options
okg_command okg_cli_help appended heading_sha256 help_commands refused_forms python_flags
okg_cli_login_role checked dropped_connections slots_per_try stderr_logged_bytes
okg_instructions_appended generation_checked""".split())
#: Whether the okg build serves `okg guide` (the runner record, arm.toolset.okg_cli).
RESULT_KEYS |= frozenset({"guide_offered"})
#: The pinned OpenRouter provider endpoint of the answerer, in the run
#: summary and run_record.answerer, only when the run pinned one.
RESULT_KEYS |= frozenset({"provider"})
#: The paper's setups: model and judge endpoint addresses (scheme://host:port/path, written by
#: the harness: `base_url` of the openai-compat route, `request_url` when the relay moves openai-direct calls), the
#: corpus file tools' settings, the query embedder's record, and the reasoning-only re-ask counts.
RESULT_KEYS |= frozenset("""base_url request_url corpus_file_tools file_tools grep grep_max_files grep_lines_per_file
grep_timeout_s read_chars query_embedder price_usd_per_m_tokens free query_prefix_sha256 reasoning_only_reask
reasoning_only_empty revision query_prefix pooling max_len""".split())
#: Keys that hold private data; never allowed, whatever the allow-list says.
PRIVATE_KEYS = frozenset({"answer", "judgments", "rationale", "args", "arguments", "result_head", "question",
                          "reference_answer", "text", "messages", "content", "judge_error", "error", "gold"})
#: Maps whose keys come from the data (answer sources, groups, tools, labels): their keys are not
#: allow-listed but must be short (fewer than 8 words, at most 120 characters).
RESULT_MAP_KEYS = frozenset({
    "by_answer_source", "by_reach", "by_answer_source_all_atoms", "by_reach_all_atoms", "recall_by_answer_source",
    "recall_by_reach", "recall_by_answer_source_all_atoms", "recall_by_reach_all_atoms", "calls_by_tool",
    "calls_by_endpoint", "tool_calls_by_endpoint", "by_group", "by_time_sensitive", "headline_by_tier",
    "required_outcomes", "failures", "evaluation_failed", "toolset", "by_endpoint", "overrides",
    "live_endpoints"})
#: The okg-cli arm's maps: okg command names, exit codes, okg's refusal and error codes, the runner's refusal reasons.
RESULT_MAP_KEYS = RESULT_MAP_KEYS | {"by_command", "exit_codes", "okg_refusals", "okg_errors", "runner_refusals",
                                     "runner_exit_codes", "refusal_codes"}
#: Harness-written text that may run to 8 words or more (the 8-word scan still covers it).
RESULT_TEXT_KEYS = frozenset({"stopped_early", "rejudge_stopped_early", "metric", "difference_is", "headline",
                              "failed_attempts", "source_pools", "judge_prompt", "prompt_version", "description"})
#: Endpoint addresses the harness writes: a URL reads as many words (scheme, host, port,
#: path), so it is harness-written text here; the 8-word private-text scan still covers it.
RESULT_TEXT_KEYS = RESULT_TEXT_KEYS | {"request_url", "base_url", "endpoint"}
#: Also harness-written: an accepted leftover's text and decision in an exact-prompt run record,
#: and each agent's native shell limits (sandbox.NATIVE_SHELLS).
RESULT_TEXT_KEYS = RESULT_TEXT_KEYS | {"shown_text", "decision", "time_limit", "output_cut", "source"}


def check_result(obj, path: str = "$") -> list[str]:
    """Problems with one committed result (empty when it holds ids, labels and metrics only)."""
    bad: list[str] = []

    def short(text: str) -> bool:
        return len(_WORD.findall(text.lower())) < N and len(text) <= 120

    def walk(o, where: str, key: str | None, in_map: bool):
        if isinstance(o, dict):
            for k, v in o.items():
                at = f"{where}.{k}"
                if k in PRIVATE_KEYS:
                    bad.append(f"{at}: private-data key")
                elif in_map:
                    if not short(str(k)):
                        bad.append(f"{at}: map key too long")
                elif k not in RESULT_KEYS and k not in RESULT_MAP_KEYS:
                    bad.append(f"{at}: key not in the allow-list")
                walk(v, at, k, k in RESULT_MAP_KEYS)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{where}[{i}]", key, False)
        elif isinstance(o, str) and key not in RESULT_TEXT_KEYS and not short(o):
            bad.append(f"{where}: string of {N}+ words or over 120 characters")

    walk(obj, path, None, False)
    return bad


def check_results(files: list[Path]) -> int:
    bad = 0
    for f in files:
        if f.suffix != ".json":
            continue
        problems = check_result(json.loads(f.read_text()))
        if problems:
            bad += 1
            print(f"RESULT FIELDS in {f}: {len(problems)} problems, first: {problems[:3]}")
    return bad


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--config", help="an eval.toml: takes --bundle and --loader from it")
    p.add_argument("--bundle", action="append",
                   help="the case set: the CMS zip, or the path an adapter reads; repeat it to scan for the private "
                        "text of several versions (answer keys) at once")
    p.add_argument("--loader", default=None, help="case loader: `golden`, `export_dir` or a json_cases config (.json)")
    p.add_argument("--self-test", action="store_true",
                   help="first prove the scan catches planted private text (negative control); exit 2 if not")
    p.add_argument("--results", action="store_true",
                   help="also check every .json file's fields against the result allow-list")
    p.add_argument("paths", nargs="*")
    a = p.parse_args(argv)
    if a.config:
        if a.bundle or a.loader is not None:
            p.error("--config sets --bundle and --loader; give neither")
        import eval_config
        cfg = eval_config.load(a.config)
        # the golden set and every listed answer key: a later key's reworded or added atoms are private text too
        keys = cfg.raw["golden_set"].get("answer_keys") or {}
        a.bundle = list(dict.fromkeys([cfg.host_path(cfg.raw["golden_set"]["path"]),
                                       *(cfg.host_path(t["path"]) for t in keys.values())]))
        a.loader = cfg.loader()
    elif not a.bundle:
        p.error("give --config or --bundle")
    else:
        a.loader = a.loader or "golden"
    if not a.paths and not a.self_test:
        p.error("give paths to scan, or --self-test")
    private, whole = set(), set()
    for bundle in a.bundle:
        more, more_whole = private_sets(bundle, a.loader)
        private |= more
        whole |= more_whole
    if a.self_test:
        try:
            self_test(private, whole)
        except SystemExit as e:
            print(e, file=sys.stderr)
            sys.exit(2)
    files = [f for p_ in a.paths for f in (Path(p_).rglob("*") if Path(p_).is_dir() else [Path(p_)]) if f.is_file()]
    if files or a.paths:
        bad = scan(files, private, whole)
        if a.results:
            bad_fields = check_results(files)
            print(f"checked result fields in {sum(f.suffix == '.json' for f in files)} files; {bad_fields} failed")
            bad += bad_fields
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
