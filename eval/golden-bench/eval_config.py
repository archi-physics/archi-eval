"""The eval config: `<deployment>/eval/eval.toml`.

One file holds what is the eval's own (its question set, prompt, tools, spend caps and judge), and this module
holds what is the standard's (`STANDARD`: the answerer, the judges, the limits, the attempts, the okg tools and the
arms), so two teams cannot score "the same" eval differently. `run.py --config FILE` and `score.py --config FILE`
turn the file into their flags.

The rules:

- **Standard settings are locked.** The answerer, the judges, the limits, the
  attempts, the okg tools and the arms come from `STANDARD`. An eval may change
  one only under `[standard]`, and only with a `[[deviations]]` entry naming
  that setting, a reason, and an id that appears in the eval's changes log.
  A deviation without a change, or a change without a deviation, is refused.
- **No silent override.** A flag that the config sets may not be given on the
  command line too; the run is refused and names the setting to change in the
  file. Per-run flags (run id, output paths, the okg build and port, the item
  filter, dry run) stay on the command line. `--attempts` may be lowered for a
  smoke run (recorded as `attempts_lowered_to`; the result's features say
  `smoke`), never raised. `--resume-legacy` and score.py's spend-guard flags
  (`--spend-prefix`, `--reserve`, `--max-call-usd`) are refused too: their
  harness defaults apply. Both parsers refuse abbreviated flags.
- **Host paths stay out of the file.** A private path is written as
  `${VAR}` and read from the environment; an unset variable stops the load. A
  relative path is relative to the config file.
- **Variants.** `[variants.<name>]` names another configuration to try
  (any standard setting, nested tables merged, VARIANT_ANSWER_KEYS, [spend] run_reserve_usd, and `arm`)
  with a description; `--variant NAME` applies it without a deviation, and the
  record says `variant: {name, exploratory: true, overrides}`. A variant's
  `arm` is the setup the experiment runs: run.py takes it as `--arm` (another
  `--arm` is refused), and it need not be one of the eval's arms, since an
  experiment is never the eval's result.
- **Recorded.** Both tools write `eval_config` into the run record: the file's
  name and sha256, the standard's version, every deviation, and the settings
  in effect.

File format (TOML; every key is listed in `KEYS`, an unknown key stops the load):

    schema = "okg-eval/1"
    eval = "my-eval"               # the eval's name, recorded on every attempt
    deployment = "my-deployment"   # the okg deployment the okg arm serves
    owner = "my team"              # who owns the golden set
    changes_log = "CHANGES.md"     # deviations must name an id found here

    [golden_set]
    loader = "cases.json"          # "golden" (the CMS bundle), "export_dir" (benchmark.json + labels.json in a
                                   # folder) or a json_cases config (one JSON file per case)
    path = "${GOLD_SET}"           # the set on the host
    sha256 = "..."                 # optional pin: another version is refused
    answer_keys = {v0 = {path = "...", sha256 = "..."}, v1 = {path = "...", sha256 = "..."}}
                                   # optional, with [judge] answer_key: the answer-key versions score.py may
                                   # grade against (each file is refused unless its sha256 matches)

    [answer]
    system_prompt = "system-prompt.md"   # the eval's frozen prompt; must exist when run.py runs
    okg_mode = "off"
    okg_tool_prefix = "okg-mcp_"         # optional
    leakage_guard = true                 # true: scan the graph for the cases' forbidden sources first;
                                         # false: the cases name none; "waived": run without (recorded)
    fixture_tools = "${GOLD_SET}/tools/fixtures.json"    # optional
    live_tools = "live-tools.toml"       # optional: the live MCP servers of an arm that takes them (okg-live;
                                         # live_tools.py); usually set by a variant, not here
    judge = "inline"                     # optional: "inline" (default: run.py judges each answer with the facts
                                         # judge) or "after" (answer only: run.py calls no judge, every record names
                                         # the facts judge expected, and score.py judges them later)
    report_by_group = true               # optional

    [score]
    expected_sources = "..."       # optional: the expected-sources file (score.py --expected-sources)
    doc_names = "..."              # optional
    node_kinds = ["..."]           # optional
    domain_assistant = "..."       # the answer-quality prompt's two CMS phrases, replaced
    domain_operator = "..."        #   (both or neither; neither = the paper's CMS text)

    [spend]
    ledger = "${EVAL_HOME}/spend-ledger.jsonl"
    run_cap_usd = 10.0             # run.py's cap on the LEDGER's total, over every run.py run on it
                                   # (llm.Ledger); raise it deliberately, or start a new ledger file
    run_reserve_usd = 0.5
    score_budget_usd = 10.0        # score.py's cap per scoring run

    [judge]                        # optional: the facts judge of every configuration that judges after the
                                   # run (answer.judge = "after") and names no facts_judge of its own
    facts = {name = "luna", backend = "openai-direct", model = "gpt-6-luna", reasoning_effort = "xhigh",
             max_tokens = 32000, passes = 2}   # max_tokens must equal judge.MAX_TOKENS; passes: the
                                   # independent grading passes the eval expects (recorded, not run)
    answer_key = "v1"              # optional, with [golden_set] answer_keys: the key score.py grades against
                                   # (score.py --config --answer-key NAME picks another listed key; recorded)

    [standard]                     # only with a deviation for each key
    arms = ["okg", "none"]

    [[deviations]]
    id = "S1"                      # an id in the changes log
    setting = "arms"
    reason = "standard-agent and docs-rag are not built yet"

    [variants.fable-answers]       # run.py/score.py --variant fable-answers
    description = "Fable 5.1 answers instead of luna"
    answerer = {model = "anthropic/claude-fable-5.1"}

    [variants.pi]                  # another agent loop (backends.py) with the same tools
    description = "Pi answers with the okg tools"
    backend = "pi"

    [variants.live]                # another setup: okg plus live services
    description = "okg plus the live services, with the live-setup prompt"
    arm = "okg-live"
    live_tools = "live-tools.toml"
    system_prompt = "system-prompt-live.md"
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

SCHEMA = "okg-eval/1"
#: Bump when a STANDARD value changes; results under different versions are not comparable on that setting.
STANDARD_VERSION = "2026-10-09.3"
#: The eval standard's settings. One place, every eval.
STANDARD: dict[str, Any] = {
    # the answerer in every arm
    "answerer": {"model": "openai/gpt-6-luna", "reasoning_effort": "medium"},
    # the facts judge (Archi's comparator v3 prompt); "none" sends no reasoning field
    "facts_judge": {"name": "astra-api", "backend": "openrouter", "model": "openai/gpt-6-astra",
                    "reasoning_effort": "none"},
    # the answer-quality panel; the facts judge also judges support
    "quality_judges": [{"name": "astra", "backend": "openrouter", "model": "openai/gpt-6-astra"},
                       {"name": "fable", "backend": "openrouter", "model": "anthropic/claude-fable-5.1"}],
    # the per-try limits. tool_reply_cap_bytes: a longer tool reply is cut before the model sees it (0: no cap);
    # max_output_tokens: each model call's max_tokens; final_answer_at_limit: one forced final answer at the call limit
    "limits": {"max_calls": 50, "tool_timeout_s": 120.0, "answer_timeout_s": 900.0, "setup_retries": 2,
               "tool_reply_cap_bytes": 1 << 19, "max_output_tokens": 64000, "final_answer_at_limit": True},
    # tries per question for a run that informs a decision
    "attempts": 5,
    # the okg tools offered (never `query`)
    "okg_tools": ["inspect", "search", "expand", "filter", "map", "aggregate"],
    # the eval's arms
    "arms": ["okg", "standard-agent", "docs-rag", "none"],
    # the agent loop that answers with an arm's tools (backends.py)
    "backend": "harness",
}

KEYS = {
    "": {"schema", "eval", "deployment", "owner", "changes_log", "golden_set", "answer", "score", "spend",
         "standard", "deviations", "variants", "judge"},
    "golden_set": {"loader", "path", "sha256", "answer_keys"},
    "answer": {"system_prompt", "okg_mode", "okg_tool_prefix", "leakage_guard", "fixture_tools", "live_tools",
               "report_by_group", "judge", "shell", "agent_prompt", "shell_timeout_s", "shell_output_bytes",
               "corpus_search", "corpus_file_tools", "corpus_grep", "corpus_read"},
    "score": {"expected_sources", "doc_names", "node_kinds", "domain_assistant", "domain_operator"},
    "spend": {"ledger", "run_cap_usd", "run_reserve_usd", "score_budget_usd"},
    "deviation": {"id", "setting", "reason"},
    "judge": {"facts", "answer_key"},
    "judge_facts": {"name", "backend", "model", "reasoning_effort", "max_tokens", "passes"},
    "answer_key": {"path", "sha256"},
}
REQUIRED = {"": {"schema", "eval", "deployment", "owner", "changes_log", "golden_set", "answer", "spend"},
            "golden_set": {"loader", "path"}, "answer": {"system_prompt", "okg_mode", "leakage_guard"},
            "spend": {"ledger", "run_cap_usd", "run_reserve_usd", "score_budget_usd"},
            "deviation": {"id", "setting", "reason"}, "judge": {"facts"},
            "judge_facts": {"name", "backend", "model", "reasoning_effort", "max_tokens", "passes"},
            "answer_key": {"path", "sha256"}}

#: Flags the config sets, per tool. Given on the command line as well, they are refused.
MANAGED = {
    "run": {"--resume-legacy", "--backend", "--bundle", "--loader", "--deployment", "--mode", "--ledger", "--cap", "--reserve", "--max-calls",
            "--tool-timeout", "--answer-timeout", "--setup-retries", "--tool-reply-cap", "--max-output-tokens",
            "--final-answer-at-limit",
            "--effort", "--model",
            "--judge-model",
            "--judge-effort", "--system-prompt-file", "--okg-tools", "--okg-tool-prefix", "--okg-allow-query",
            "--fixture-tools", "--live-tools", "--leakage-guard", "--no-leakage-guard", "--report-by-group",
            "--judge-after", "--shell", "--agent-prompt", "--shell-timeout", "--shell-output-bytes",
            "--corpus-search", "--corpus-file-tools", "--corpus-no-grep", "--corpus-no-read"},
    # --judge, --facts-judge and --reasoning-effort are not here: score.py may name the facts judge on the command
    # line, but one that differs from the config's needs --deviation ID (expand)
    "score": {"--eval", "--bundle", "--loader", "--expected-sources", "--doc-names", "--node-kinds",
              "--support-judge", "--quality-judges", "--judge-reasoning-effort", "--domain-assistant",
              "--domain-operator", "--ledger", "--budget", "--spend-prefix", "--reserve", "--max-call-usd"},
}
#: [judge] facts.backend: the judge backends score.py knows (score.BACKENDS; kept here so a config loads alone).
JUDGE_BACKENDS = ("openrouter", "openai-direct")
#: Judge backends whose reasoning effort score.py sends per judge (--judge-reasoning-effort): every paid backend but
#: OpenRouter, whose judges share score.py's one --reasoning-effort as before.
PER_JUDGE_EFFORT_BACKENDS = ("openai-direct",)
#: Loaders named by module; anything else is a json_cases config file next to the eval.toml.
MODULE_LOADERS = ("golden", "export_dir")
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")


def _stop(path: Path | str, why: str) -> SystemExit:
    return SystemExit(f"eval config {Path(path).name}: {why}")


def _keys(path: Path, where: str, table: Any, kind: str) -> dict:
    if not isinstance(table, dict):
        raise _stop(path, f"{where or 'the file'} must be a table")
    extra = sorted(set(table) - KEYS[kind])
    if extra:
        raise _stop(path, f"unknown key(s) {extra} in {where or 'the top level'} (known: {sorted(KEYS[kind])})")
    missing = sorted(REQUIRED.get(kind, set()) - set(table))
    if missing:
        raise _stop(path, f"missing key(s) {missing} in {where or 'the top level'}")
    return table


def _flat(d: dict, prefix: str = "") -> dict[str, Any]:
    """Dotted setting names of the STANDARD tree, down to tables (lists are leaves)."""
    out = {}
    for k, v in d.items():
        name = f"{prefix}{k}"
        out[name] = v
        if isinstance(v, dict):
            out.update(_flat(v, name + "."))
    return out


SETTINGS = _flat(STANDARD)


#: What a variant may set: any standard setting (nested tables merge), these [answer] keys, and `arm`.
VARIANT_ANSWER_KEYS = ("system_prompt", "okg_mode", "okg_tool_prefix", "fixture_tools", "live_tools", "judge",
                       "shell", "agent_prompt", "shell_timeout_s", "shell_output_bytes", "corpus_search",
                       "corpus_file_tools", "corpus_grep", "corpus_read")
#: [answer] keys that are not strings: each one's check, and what it must be.
NON_STRING_ANSWER_KEYS = {
    "shell_timeout_s": (lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v <= 600,
                        "a number of seconds above 0 and at most 600"),
    "shell_output_bytes": (lambda v: isinstance(v, int) and not isinstance(v, bool) and 1024 <= v <= 1 << 19,
                           "a whole number of bytes from 1024 to 524288 (the tool-reply cap)"),
    "corpus_search": (lambda v: isinstance(v, bool), "true or false"),
    "corpus_file_tools": (lambda v: isinstance(v, bool), "true or false"),
    "corpus_grep": (lambda v: isinstance(v, bool), "true or false"),
    "corpus_read": (lambda v: isinstance(v, bool), "true or false"),
}


def _check_answer_value(path: Path, where: str, k: str, v: Any) -> None:
    if k in NON_STRING_ANSWER_KEYS:
        ok, what = NON_STRING_ANSWER_KEYS[k]
        if not ok(v):
            raise _stop(path, f"{where} {k} must be {what}")
    elif not isinstance(v, str):
        raise _stop(path, f"{where} {k} must be a string")
#: Variant keys for the okg server the variant reads, each a path relative to the config:
#: `okg_deployment` the deployment folder the server serves (its agent_surface.served becomes the variant's okg_tools)
#: and `okg_guidance` the text served as that deployment's guidance (agent_surface.instructions). run.py ignores
#: them; launch.py applies them to a per-run copy of the folder and records what it served.
VARIANT_SERVER_KEYS = ("okg_deployment", "okg_guidance")
#: [spend] keys a variant may set: the per-call reserve,
#: which a sandboxed Pi try also holds for each model request it has made until the try is charged.
VARIANT_SPEND_KEYS = ("run_reserve_usd",)
#: answer.shell and answer.agent_prompt (sandbox.SHELL_MODES and AGENT_PROMPTS).
SHELL_MODES = ("off", "with-tools", "only")
AGENT_PROMPTS = ("as-is", "exact")
#: answer.judge: run.py judges each answer ("inline", the default) or answers only ("after": score.py judges later).
JUDGE_MODES = ("inline", "after")


@dataclass(frozen=True)
class EvalConfig:
    path: Path
    sha256: str
    raw: dict
    settings: dict           # STANDARD with the eval's deviations (and the chosen variant) applied
    deviations: tuple        # ({id, setting, reason}, ...)
    variants: dict = None    # name -> its table (checked at load)
    variant: dict | None = None  # the chosen variant: {name, description, overrides}
    judge: dict | None = None    # the [judge] facts block as checked at load (None: the file has no [judge])
    base_facts_judge: dict | None = None  # the facts judge of STANDARD plus [standard] deviations, before [judge]
    facts_judge_from: str = "standard"   # where settings["facts_judge"] comes from: standard, deviation, judge, variant
    answer_key: dict | None = None  # [judge] answer_key as {name, path, sha256}; None: the set has no listed keys

    @property
    def variant_arm(self) -> str | None:
        """The setup the chosen variant runs (its `arm`), or None."""
        return (self.variant or {}).get("overrides", {}).get("arm")

    @property
    def okg_server(self) -> dict:
        """The chosen variant's okg server setup (VARIANT_SERVER_KEYS) with host paths, or {} (none set)."""
        o = (self.variant or {}).get("overrides", {})
        return {k: self.host_path(o[k]) for k in VARIANT_SERVER_KEYS if k in o}

    def with_variant(self, name: str) -> "EvalConfig":
        """This config with variant `name` applied: an exploratory configuration, recorded as such."""
        if name not in (self.variants or {}):
            raise _stop(self.path, f"no variant {name!r} (known: {sorted(self.variants or {})})")
        table = self.variants[name]
        settings, raw = copy.deepcopy(self.settings), copy.deepcopy(self.raw)
        overrides = {}
        if "facts_judge" in table:  # an explicit override: merged over the standard's judge, never over [judge]'s
            settings["facts_judge"] = copy.deepcopy(self.base_facts_judge or settings["facts_judge"])
        for k, v in table.items():
            if k == "description":
                continue
            if k == "arm":
                overrides["arm"] = v
            elif k in VARIANT_SERVER_KEYS:  # the server's setup: recorded, applied by launch.py, not by run.py
                overrides[k] = v
            elif k in VARIANT_SPEND_KEYS:
                raw["spend"][k] = v
                overrides[f"spend.{k}"] = v
            elif k in VARIANT_ANSWER_KEYS:
                raw["answer"][k] = v
                overrides[f"answer.{k}"] = v
            elif isinstance(v, dict):
                for k2, v2 in v.items():
                    _set(settings, f"{k}.{k2}", v2)
                    overrides[f"{k}.{k2}"] = v2
            else:
                settings[k] = v
                overrides[k] = v
        fj_from = _apply_judge_block(settings, raw, self.judge, self.base_facts_judge,
                                     "variant" if "facts_judge" in table else self.facts_judge_from)
        _check_backend(self.path, f"[variants.{name}]", settings)
        return EvalConfig(path=self.path, sha256=self.sha256, raw=raw, settings=settings,
                          deviations=self.deviations, variants=self.variants,
                          judge=self.judge, base_facts_judge=self.base_facts_judge, facts_judge_from=fj_from,
                          answer_key=self.answer_key,
                          variant={"name": name, "description": table["description"], "overrides": overrides})

    @property
    def dir(self) -> Path:
        return self.path.parent

    def host_path(self, value: str | None) -> str | None:
        """A config path: ${VAR} from the environment (unset stops the load); relative = to the config file."""
        if value is None:
            return None
        def sub(m):
            v = os.environ.get(m.group(1))
            if not v:
                raise _stop(self.path, f"${{{m.group(1)}}} is not set in the environment")
            return v
        s = _VAR.sub(sub, value)
        p = Path(s)
        return str(p if p.is_absolute() else self.dir / p)

    def loader(self) -> str:
        loader = self.raw["golden_set"]["loader"]
        return loader if loader in MODULE_LOADERS else self.host_path(loader)

    def record(self) -> dict:
        """What a run record says about the config: ids, hashes and settings, never host paths."""
        return {"path_name": self.path.name, "sha256": self.sha256, "schema": SCHEMA, "eval": self.raw["eval"],
                "standard_version": STANDARD_VERSION,
                "golden_set_sha256": self.raw["golden_set"].get("sha256"),
                "deviations": [{"id": d["id"], "setting": d["setting"]} for d in self.deviations],
                "settings": applied_settings(self.settings),
                # the [judge] block as written (passes, max_tokens) and where the facts judge in `settings` came from
                "judge_block": None if self.judge is None else dict(self.judge),
                "facts_judge_from": self.facts_judge_from,
                # a variant is an exploratory configuration: never the eval's standard result
                "variant": None if self.variant is None else {
                    "name": self.variant["name"], "exploratory": True,
                    "overrides": dict(sorted(self.variant["overrides"].items()))}}


def _set(tree: dict, dotted: str, value: Any) -> None:
    *head, last = dotted.split(".")
    for k in head:
        tree = tree[k]
    tree[last] = value


def load(path: str | Path) -> EvalConfig:
    path = Path(path).resolve()
    if not path.is_file():
        raise SystemExit(f"eval config: no file at {path}")
    raw_bytes = path.read_bytes()
    try:
        raw = tomllib.loads(raw_bytes.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise _stop(path, f"not TOML ({e})") from None
    _keys(path, "", raw, "")
    if raw["schema"] != SCHEMA:
        raise _stop(path, f"schema is {raw['schema']!r}, not {SCHEMA!r}")
    for name in ("eval", "deployment", "owner", "changes_log"):
        if not isinstance(raw[name], str) or not raw[name].strip():
            raise _stop(path, f"{name} must be a non-empty string")
    for kind in ("golden_set", "answer", "score", "spend"):
        if kind in raw:
            _keys(path, f"[{kind}]", raw[kind], kind)
    a = raw["answer"]
    if a["leakage_guard"] not in (True, False, "waived"):
        raise _stop(path, 'answer.leakage_guard must be true, false (the cases name no forbidden source) or "waived"')
    if a["okg_mode"] not in ("off", "audit"):
        raise _stop(path, "answer.okg_mode must be off or audit")
    if a.get("judge", "inline") not in JUDGE_MODES:
        raise _stop(path, 'answer.judge must be "inline" (run.py judges each answer) or "after" (answer only)')
    for k in NON_STRING_ANSWER_KEYS:
        if k in a:
            _check_answer_value(path, "[answer]", k, a[k])
    for k in ("run_cap_usd", "run_reserve_usd", "score_budget_usd"):
        v = raw["spend"][k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            raise _stop(path, f"spend.{k} must be a number >= 0")
    sc = raw.get("score", {})
    if ("domain_assistant" in sc) != ("domain_operator" in sc):
        raise _stop(path, "score.domain_assistant and score.domain_operator go together")
    if "node_kinds" in sc and (not isinstance(sc["node_kinds"], list)
                               or not all(isinstance(k, str) and k for k in sc["node_kinds"])):
        raise _stop(path, "score.node_kinds must be a list of node kinds")

    log = path.parent / raw["changes_log"]
    if not log.is_file():
        raise _stop(path, f"changes_log {raw['changes_log']} not found next to the config")
    log_text = log.read_text()
    devs = raw.get("deviations", [])
    if not isinstance(devs, list):
        raise _stop(path, "deviations must be a list of tables ([[deviations]])")
    overrides = raw.get("standard", {})
    if not isinstance(overrides, dict):
        raise _stop(path, "[standard] must be a table")
    flat_over = {}
    for k, v in overrides.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                flat_over[f"{k}.{k2}"] = v2
        else:
            flat_over[k] = v
    unknown = sorted(set(flat_over) - set(SETTINGS))
    if unknown:
        raise _stop(path, f"[standard] names unknown setting(s) {unknown} (known: {sorted(SETTINGS)})")
    seen_ids, dev_settings = set(), set()
    for d in devs:
        _keys(path, "[[deviations]]", d, "deviation")
        if not isinstance(d["id"], str) or not _ID.fullmatch(d["id"]):
            raise _stop(path, f"deviation id {d['id']!r} must be a short label")
        if d["id"] in seen_ids:
            raise _stop(path, f"deviation id {d['id']} occurs twice")
        seen_ids.add(d["id"])
        if not re.search(rf"(?<![A-Za-z0-9.]){re.escape(d['id'])}(?![A-Za-z0-9])", log_text):
            raise _stop(path, f"deviation {d['id']} is not in {raw['changes_log']}: log it there first")
        if not isinstance(d["reason"], str) or len(d["reason"].split()) < 3:
            raise _stop(path, f"deviation {d['id']} needs a reason (a few words at least)")
        if d["setting"] not in flat_over:
            raise _stop(path, f"deviation {d['id']} names {d['setting']!r}, which [standard] does not change")
        dev_settings.add(d["setting"])
    for k, v in flat_over.items():
        if k not in dev_settings:
            raise _stop(path, f"[standard] changes {k} without a deviation: add [[deviations]] with setting = {k!r}")
        if v == SETTINGS[k]:
            raise _stop(path, f"[standard] sets {k} to the standard's own value; drop it and its deviation")
        _check_type(path, f"[standard] {k}", v, SETTINGS[k])
    settings = copy.deepcopy(STANDARD)
    for k, v in flat_over.items():
        _set(settings, k, v)
    _check_backend(path, "[standard]", settings)
    block = _judge_block(path, raw.get("judge"))
    fj_deviates = any(k == "facts_judge" or k.startswith("facts_judge.") for k in flat_over)
    if block is not None and fj_deviates:
        raise _stop(path, "[judge] and a [standard] facts_judge deviation both set the facts judge; keep one")
    base_fj = copy.deepcopy(settings["facts_judge"])
    fj_from = _apply_judge_block(settings, raw, block, base_fj, "deviation" if fj_deviates else "standard")
    variants = raw.get("variants", {})
    if not isinstance(variants, dict):
        raise _stop(path, "[variants] must hold one table per variant ([variants.<name>])")
    for name, table in variants.items():
        where = f"[variants.{name}]"
        if not _ID.fullmatch(name):
            raise _stop(path, f"{where}: a variant name is a short label")
        if not isinstance(table, dict):
            raise _stop(path, f"{where} must be a table")
        if not isinstance(table.get("description"), str) or len(table["description"].split()) < 3:
            raise _stop(path, f"{where} needs a description (a few words: what it tries)")
        for k, v in table.items():
            if k == "arm":
                import arms  # here, not at the top: as backends below
                if not isinstance(v, str) or v not in arms.REGISTRY:
                    raise _stop(path, f"{where} arm {v!r} is not a registered arm ({', '.join(arms.names())})")
                continue
            if k in VARIANT_SERVER_KEYS:
                if not isinstance(v, str) or not v or "${" in v or Path(v).is_absolute():
                    raise _stop(path, f"{where} {k} must be a path relative to the config (no ${{VAR}}: it is part "
                                      "of the setup, so it lives in the repository)")
                continue
            if k in VARIANT_SPEND_KEYS:
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not 0 < v <= raw["spend"][k]:
                    raise _stop(path, f"{where} {k} must be a positive number no larger than [spend] {k} "
                                      f"({raw['spend'][k]})")
                continue
            if k == "description" or k in VARIANT_ANSWER_KEYS:
                if k in VARIANT_ANSWER_KEYS:
                    _check_answer_value(path, where, k, v)
                if k == "okg_mode" and v not in ("off", "audit"):
                    raise _stop(path, f"{where} okg_mode must be off or audit")
                if k == "judge" and v not in JUDGE_MODES:
                    raise _stop(path, f'{where} judge must be "inline" or "after"')
                if k == "shell" and v not in SHELL_MODES:
                    raise _stop(path, f"{where} shell must be one of {SHELL_MODES}")
                if k == "agent_prompt" and v not in AGENT_PROMPTS:
                    raise _stop(path, f"{where} agent_prompt must be one of {AGENT_PROMPTS}")
                continue
            if k in dev_settings or any(d.startswith(k + ".") for d in dev_settings):
                raise _stop(path, f"{where} changes {k}, which a deviation already changes; an experiment may not "
                                  "undo or redo a logged deviation")
            if k not in STANDARD:
                raise _stop(path, f"{where}: unknown key {k!r} (a standard setting, {list(VARIANT_ANSWER_KEYS)}, "
                                  f"{list(VARIANT_SERVER_KEYS)}, arm or description)")
            if isinstance(STANDARD[k], dict):
                if not isinstance(v, dict) or set(v) - set(STANDARD[k]):
                    raise _stop(path, f"{where} {k} must be a table of {sorted(STANDARD[k])}")
                for k2, v2 in v.items():
                    if f"{k}.{k2}" in dev_settings:
                        raise _stop(path, f"{where} changes {k}.{k2}, which a deviation already changes")
                    _check_type(path, f"{where} {k}.{k2}", v2, STANDARD[k][k2])
            else:
                _check_type(path, f"{where} {k}", v, STANDARD[k])
        if "okg_guidance" in table and "okg_deployment" not in table:
            raise _stop(path, f"{where} okg_guidance needs okg_deployment (the folder whose guidance it replaces)")
        if not (set(table) - {"description"}):
            raise _stop(path, f"{where} changes nothing")
    cfg = EvalConfig(path=path, sha256=hashlib.sha256(raw_bytes).hexdigest(), raw=raw, settings=settings,
                     deviations=tuple(devs), variants=variants, judge=block, base_facts_judge=base_fj,
                     facts_judge_from=fj_from, answer_key=_answer_key(path, raw))
    for name in variants:  # each variant applied once now, so a bad one (e.g. a backend without its model) stops the load
        cfg.with_variant(name)
    return cfg


JUDGE_KEYS = {"name", "backend", "model", "reasoning_effort"}


def _judge_block(path: Path, table: Any) -> dict | None:
    """The [judge] block's facts judge, checked: every key given, known strings, the backend one score.py knows,
    max_tokens the judge's own output limit (judge.MAX_TOKENS: one limit, not a second copy) and passes >= 1."""
    if table is None:
        return None
    _keys(path, "[judge]", table, "judge")
    f = _keys(path, "[judge] facts", table["facts"], "judge_facts")
    for k in ("name", "backend", "model", "reasoning_effort"):
        if not isinstance(f[k], str) or not f[k].strip():
            raise _stop(path, f"[judge] facts.{k} must be a non-empty string")
    if not _ID.fullmatch(f["name"]):
        raise _stop(path, "[judge] facts.name must be a short label")
    if f["backend"] not in JUDGE_BACKENDS:
        raise _stop(path, f"[judge] facts.backend {f['backend']!r} is not one of {list(JUDGE_BACKENDS)}")
    mt = f["max_tokens"]
    if not isinstance(mt, int) or isinstance(mt, bool) or mt < 1:
        raise _stop(path, "[judge] facts.max_tokens must be a positive whole number")
    import judge  # here, not at the top: as backends below
    if mt != judge.MAX_TOKENS:
        raise _stop(path, f"[judge] facts.max_tokens is {mt}, but the judge's output limit is judge.MAX_TOKENS "
                          f"({judge.MAX_TOKENS}); the harness has one limit: change judge.py (and log it), not the "
                          "config alone")
    p = f["passes"]
    if not isinstance(p, int) or isinstance(p, bool) or p < 1:
        raise _stop(path, "[judge] facts.passes must be a whole number of at least 1")
    return dict(f)


_SHA256 = re.compile(r"[0-9a-f]{64}")


def _answer_key(path: Path, raw: dict) -> dict | None:
    """[judge] answer_key with [golden_set] answer_keys (both or neither), checked: each version a short label with
    a path and a distinct 64-hex sha256, a [golden_set] sha256 pin one of them, and the chosen version listed.
    Returns {name, path, sha256} of the chosen version, or None when the set lists no versions."""
    keys = raw["golden_set"].get("answer_keys")
    chosen = (raw.get("judge") or {}).get("answer_key")
    if keys is None and chosen is None:
        return None
    if keys is None or chosen is None:
        raise _stop(path, "[golden_set] answer_keys and [judge] answer_key go together: list the versions and name "
                          "the one score.py grades against, or neither")
    if not isinstance(keys, dict) or not keys:
        raise _stop(path, "[golden_set] answer_keys must be a table of {path, sha256} by version name")
    for name, t in keys.items():
        where = f"[golden_set] answer_keys.{name}"
        if not _ID.fullmatch(name):
            raise _stop(path, f"{where}: a version name is a short label")
        _keys(path, where, t, "answer_key")
        if not isinstance(t["path"], str) or not t["path"].strip():
            raise _stop(path, f"{where}.path must be a non-empty string")
        if not isinstance(t["sha256"], str) or not _SHA256.fullmatch(t["sha256"]):
            raise _stop(path, f"{where}.sha256 must be a sha256 (64 lower-case hex digits)")
    shas = [t["sha256"] for t in keys.values()]
    if len(set(shas)) != len(shas):
        raise _stop(path, "[golden_set] answer_keys: two versions have the same sha256")
    pin = raw["golden_set"].get("sha256")
    if pin is not None and pin not in shas:
        raise _stop(path, "[golden_set] sha256 is none of the answer_keys' sha256: the questions' set must be one "
                          "of the listed versions")
    if not isinstance(chosen, str) or chosen not in keys:
        raise _stop(path, f"[judge] answer_key {chosen!r} is not one of [golden_set] answer_keys {sorted(keys)}")
    return {"name": chosen, "path": keys[chosen]["path"], "sha256": keys[chosen]["sha256"]}


def _pick_answer_key(cfg: EvalConfig, picked: list[str]) -> dict | None:
    """The answer key score.py grades against: score.py's --answer-key NAME (a listed version), else [judge]'s."""
    if len(picked) > 1:
        raise _stop(cfg.path, "--answer-key may be given once")
    if not picked:
        return cfg.answer_key
    if cfg.answer_key is None:
        raise _stop(cfg.path, f"--answer-key {picked[0]}: the config lists no answer keys ([golden_set] answer_keys)")
    keys = cfg.raw["golden_set"]["answer_keys"]
    if picked[0] not in keys:
        raise _stop(cfg.path, f"--answer-key {picked[0]!r} is not one of [golden_set] answer_keys {sorted(keys)}")
    return {"name": picked[0], "path": keys[picked[0]]["path"], "sha256": keys[picked[0]]["sha256"]}


def _apply_judge_block(settings: dict, raw: dict, block: dict | None, base_fj: dict | None, fj_from: str) -> str:
    """Set settings["facts_judge"] from [judge] where it applies; returns where the facts judge comes from.

    [judge] is the facts judge of a configuration that judges after the run (answer.judge = "after": score.py
    grades the answers) unless that configuration names its own (`fj_from` "variant" or "deviation"). A
    configuration that judges in the run keeps the standard's in-run judge (run.py judges through OpenRouter only).
    """
    if fj_from in ("variant", "deviation"):
        return fj_from
    if block is not None and raw["answer"].get("judge", "inline") == "after":
        settings["facts_judge"] = dict(block)
        return "judge"
    if fj_from == "judge":  # the base judges after the run with [judge]; this variant judges in the run
        settings["facts_judge"] = copy.deepcopy(base_fj)
    return "standard"


#: The backends asked for a forced final answer at the call limit (backends.Backend.forced_final; kept here so a
#: config loads without the agents, and checked against the registry by a test).
FORCED_FINAL_BACKENDS = frozenset({"harness"})


def applied_settings(settings: dict) -> dict:
    """The settings as a run applies them: the tool-reply cap and the output limit are the harness loop's
    (answer.cap_reply, answer.final_answer), so with an agent backend they are not applied and are shown as None;
    the forced final answer at the call limit likewise for a backend that cannot be asked (FORCED_FINAL_BACKENDS)."""
    if settings.get("backend") == "harness":
        return settings
    out = copy.deepcopy(settings)
    out["limits"]["tool_reply_cap_bytes"] = None
    out["limits"]["max_output_tokens"] = None
    if settings.get("backend") not in FORCED_FINAL_BACKENDS:
        out["limits"]["final_answer_at_limit"] = None
    return out


def _check_backend(path: Path, where: str, settings: dict) -> None:
    """The backend must be registered and must take the answerer model."""
    import backends  # here, not at the top: score.py and scan_private.py load configs without the agents

    name = settings["backend"]
    if name not in backends.REGISTRY:
        raise _stop(path, f"{where} backend {name!r} is not one of {backends.names()}")
    try:
        backends.agent_model(name, settings["answerer"]["model"])
    except SystemExit as e:
        raise _stop(path, f"{where}: {e}. A variant or deviation that sets backend {name} must also set "
                          "answerer.model") from None


def _check_type(path: Path, where: str, v: Any, like: Any) -> None:
    """`v` must have `like`'s type (an int may stand for a float); list items are checked against `like`'s."""
    if not (type(v) is type(like) or (isinstance(v, (int, float)) and not isinstance(v, bool)
                                      and isinstance(like, float))):
        raise _stop(path, f"{where} must be a {type(like).__name__}")
    if isinstance(like, list):
        if not v:
            raise _stop(path, f"{where} must not be empty")
        if like and isinstance(like[0], dict):  # a judge list
            for j in v:
                if not isinstance(j, dict) or not {"name", "backend", "model"} <= set(j) or set(j) - JUDGE_KEYS \
                        or not all(isinstance(x, str) and x for x in j.values()):
                    raise _stop(path, f"{where}: each judge is {{name, backend, model[, reasoning_effort]}} strings")
                if j["backend"] not in ("openrouter",):
                    raise _stop(path, f"{where}: judge backend must be openrouter")
        elif not all(isinstance(x, str) and x for x in v):
            raise _stop(path, f"{where} must list non-empty strings")


# ---- turning the config into flags --------------------------------------------------------------------------------

def run_argv(cfg: EvalConfig, arm: str, starts_okg: bool, has_tools: bool, external_okg: bool = False,
             reads_graph: bool = False) -> list[str]:
    """run.py flags for one arm. The arm must be one of the eval's arms, or the chosen variant's `arm`.

    `external_okg`: the arm reads an okg server that is already running; it gets the okg tool flags but not the
    server's mode, and cannot run the leak check (which reads the generation through the harness's own server).
    """
    s, a, sp = cfg.settings, cfg.raw["answer"], cfg.raw["spend"]
    if arm not in s["arms"] and arm != cfg.variant_arm:
        raise _stop(cfg.path, f"arm {arm!r} is not one of this eval's arms {s['arms']}")
    lim = s["limits"]
    fj = s["facts_judge"]
    if a.get("judge", "inline") == "after":  # answer only: name the facts judge score.py is to use; no judge flags
        judge_flags = ["--judge-after", f"{fj['backend']}:{fj['model']}"]
        if fj["backend"] == "openai-direct" and "reasoning_effort" in fj:  # recorded
            judge_flags += ["--judge-effort", fj["reasoning_effort"]]
    else:
        if fj["backend"] != "openrouter":
            raise _stop(cfg.path, "run.py judges through OpenRouter only: facts_judge.backend must be openrouter "
                                  '(or set answer.judge = "after" and judge with score.py)')
        judge_flags = ["--judge-model", fj["model"], "--judge-effort", fj["reasoning_effort"]]  # "none": no field
    out = ["--bundle", cfg.host_path(cfg.raw["golden_set"]["path"]), "--loader", cfg.loader(),
           "--deployment", cfg.raw["deployment"], "--ledger", cfg.host_path(sp["ledger"]),
           "--cap", str(sp["run_cap_usd"]), "--reserve", str(sp["run_reserve_usd"]),
           "--max-calls", str(lim["max_calls"]), "--tool-timeout", str(lim["tool_timeout_s"]),
           "--answer-timeout", str(lim["answer_timeout_s"]), "--setup-retries", str(lim["setup_retries"]),
           *(["--tool-reply-cap", str(lim["tool_reply_cap_bytes"]), "--max-output-tokens",
               str(lim["max_output_tokens"])] if s["backend"] == "harness" else []),
           *(["--final-answer-at-limit", "on" if lim["final_answer_at_limit"] else "off"]
             if s["backend"] in FORCED_FINAL_BACKENDS else []),
           "--model", s["answerer"]["model"], "--effort", s["answerer"]["reasoning_effort"],
           *judge_flags, "--backend", s["backend"]]
    prompt = cfg.host_path(a["system_prompt"])
    if not Path(prompt).is_file():
        raise _stop(cfg.path, f"answer.system_prompt {a['system_prompt']} does not exist: write the eval's frozen "
                              "prompt there first")
    out += ["--system-prompt-file", prompt]
    if a.get("report_by_group"):
        out += ["--report-by-group"]
    if starts_okg or external_okg:
        if starts_okg:
            out += ["--mode", a["okg_mode"]]
        out += ["--okg-tools", ",".join(s["okg_tools"])]
        if "query" in s["okg_tools"]:  # an arm built to test `query` (a deviation or a variant)
            out += ["--okg-allow-query"]
        if a.get("okg_tool_prefix"):
            out += ["--okg-tool-prefix", a["okg_tool_prefix"]]
        if a["leakage_guard"] is True:
            if external_okg:
                raise _stop(cfg.path, f"arm {arm!r} reads a running okg server and cannot run the leak check that "
                                      "answer.leakage_guard = true asks for")
            out += ["--leakage-guard"]
        elif a["leakage_guard"] == "waived":  # recorded in the result as a waiver
            out += ["--no-leakage-guard"]
    elif reads_graph:  # the graph through the okg command line: no okg MCP flag, and no leak check either
        if a["leakage_guard"] is True:
            raise _stop(cfg.path, f"arm {arm!r} reads the graph through the okg command line and cannot run the leak "
                                  "check that answer.leakage_guard = true asks for")
        if a["leakage_guard"] == "waived":
            out += ["--no-leakage-guard"]
    if has_tools and a.get("fixture_tools"):
        out += ["--fixture-tools", cfg.host_path(a["fixture_tools"])]
    if has_tools and a.get("live_tools"):  # run.py refuses it for an arm that takes no live tools
        out += ["--live-tools", cfg.host_path(a["live_tools"])]
    if a.get("shell", "off") != "off":
        out += ["--shell", a["shell"]]
    if a.get("agent_prompt", "as-is") != "as-is":
        out += ["--agent-prompt", a["agent_prompt"]]
    if "shell_timeout_s" in a:
        out += ["--shell-timeout", str(a["shell_timeout_s"])]
    if "shell_output_bytes" in a:
        out += ["--shell-output-bytes", str(a["shell_output_bytes"])]
    if a.get("corpus_search"):
        out += ["--corpus-search"]
    if a.get("corpus_file_tools"):
        out += ["--corpus-file-tools"]
    if a.get("corpus_grep") is False:
        out += ["--corpus-no-grep"]
    if a.get("corpus_read") is False:
        out += ["--corpus-no-read"]
    return out


def score_argv(cfg: EvalConfig, answer_key: dict | None = None) -> list[str]:
    """score.py flags. The golden set is the answer key's file (`answer_key`, else [judge] answer_key) when the
    config lists answer keys, else [golden_set] path."""
    s, sc, sp = cfg.settings, cfg.raw.get("score", {}), cfg.raw["spend"]
    key = answer_key or cfg.answer_key
    bundle = key["path"] if key else cfg.raw["golden_set"]["path"]
    fj, qj = s["facts_judge"], s["quality_judges"]
    judges = [fj, *qj]
    names = [j["name"] for j in judges]
    if len(set(names)) != len(names):
        raise _stop(cfg.path, f"judge names must differ: {names}")
    efforts = {j.get("reasoning_effort", "none") for j in judges if j["backend"] == "openrouter"}
    if len(efforts) > 1:
        raise _stop(cfg.path, f"score.py sends one reasoning effort to every OpenRouter judge; got {sorted(efforts)}")
    out = ["--eval", cfg.raw["eval"], "--bundle", cfg.host_path(bundle),
           "--loader", cfg.loader(), "--ledger", cfg.host_path(sp["ledger"]), "--budget", str(sp["score_budget_usd"])]
    for j in judges:
        out += ["--judge", f"{j['name']}={j['backend']}:{j['model']}"]
        if j["backend"] in PER_JUDGE_EFFORT_BACKENDS and j.get("reasoning_effort"):
            out += ["--judge-reasoning-effort", f"{j['name']}={j['reasoning_effort']}"]
    out += ["--facts-judge", fj["name"], "--support-judge", fj["name"],
            "--quality-judges", ",".join(j["name"] for j in qj)]
    if efforts and efforts != {"none"}:
        out += ["--reasoning-effort", efforts.pop()]
    if sc.get("expected_sources"):
        out += ["--expected-sources", cfg.host_path(sc["expected_sources"])]
    if sc.get("doc_names"):
        out += ["--doc-names", cfg.host_path(sc["doc_names"])]
    if sc.get("node_kinds"):
        out += ["--node-kinds", ",".join(sc["node_kinds"])]
    if "domain_assistant" in sc:
        out += ["--domain-assistant", sc["domain_assistant"], "--domain-operator", sc["domain_operator"]]
    return out


def _flag_of(tok: str) -> str | None:
    return tok.split("=", 1)[0] if tok.startswith("--") else None


def expand(argv: list[str], tool: str, *, arm_info=None) -> tuple[list[str], dict | None]:
    """Replace `--config FILE` by the config's flags. Returns (argv, the run record's eval_config or None).

    `arm_info(name) -> (canonical name, starts_okg_server, has_tools[, external_okg])` is run.py's arm lookup.
    With a variant that sets `arm`, that arm is the run's: it is added as `--arm` unless given, and another
    `--arm` is refused.
    """
    argv = list(argv)
    idx = [i for i, t in enumerate(argv) if t == "--config" or t.startswith("--config=")]
    if not idx:
        return argv, None
    if len(idx) > 1:
        raise SystemExit("--config given twice")
    i = idx[0]
    if argv[i] == "--config":
        if i + 1 >= len(argv):
            raise SystemExit("--config needs a file")
        path, rest = argv[i + 1], argv[:i] + argv[i + 2:]
    else:
        path, rest = argv[i].split("=", 1)[1], argv[:i] + argv[i + 1:]
    cfg = load(path)
    vi = [j for j, t in enumerate(rest) if t == "--variant" or t.startswith("--variant=")]
    if len(vi) > 1:
        raise SystemExit("--variant given twice")
    if vi:
        j = vi[0]
        if rest[j] == "--variant":
            if j + 1 >= len(rest):
                raise SystemExit("--variant needs a name")
            vname, rest = rest[j + 1], rest[:j] + rest[j + 2:]
        else:
            vname, rest = rest[j].split("=", 1)[1], rest[:j] + rest[j + 1:]
        cfg = cfg.with_variant(vname)
    given = {f for f in map(_flag_of, rest) if f}
    for f in given:  # belt and braces: the parsers refuse abbreviations too
        if f != "--config" and len(f) > 2 and "--config".startswith(f):
            raise _stop(cfg.path, f"{f} looks like an abbreviated --config; give --config once, in full")
    clash = sorted(given & MANAGED[tool])
    if clash:
        raise _stop(cfg.path, f"{', '.join(clash)} {'is' if len(clash) == 1 else 'are'} set by the config; change "
                              "it in the file (a standard setting needs a deviation), not on the command line")
    override = None
    if tool == "run":
        cfg, rest, override = _answerer_override(cfg, rest)
    rec = cfg.record()
    if override is not None:
        rec = {**rec, "answerer_override": override}
    if tool == "run":
        arm = None
        for j, t in enumerate(rest):
            if t == "--arm" and j + 1 < len(rest):
                arm = rest[j + 1]
            elif t.startswith("--arm="):
                arm = t.split("=", 1)[1]
        varm = cfg.variant_arm
        if varm is not None:
            if arm is not None and arm_info(arm)[0] != arm_info(varm)[0]:
                raise _stop(cfg.path, f"variant {cfg.variant['name']} runs arm {varm!r}; drop --arm {arm}")
            if arm is None:
                rest = rest + ["--arm", varm]
            arm = varm
        info = arm_info(arm or "okg")
        name, starts_okg, has_tools = info[:3]
        cfg_argv = run_argv(cfg, name, starts_okg, has_tools, external_okg=bool(info[3]) if len(info) > 3 else False,
                            reads_graph=bool(info[4]) if len(info) > 4 else False)
        attempts = cfg.settings["attempts"]
        given_attempts = None
        for j, t in enumerate(rest):
            if t == "--attempts" and j + 1 < len(rest):
                given_attempts = rest[j + 1]
            elif t.startswith("--attempts="):
                given_attempts = t.split("=", 1)[1]
        if given_attempts is None:
            cfg_argv += ["--attempts", str(attempts)]
        else:
            try:
                n = int(given_attempts)
            except ValueError:
                raise SystemExit(f"--attempts {given_attempts!r} is not a number") from None
            if n > attempts:
                raise _stop(cfg.path, f"--attempts {n} is more than the eval's {attempts}; lower is a smoke run, "
                                      "higher needs a deviation in the file")
            rec = {**rec, "attempts_lowered_to": n}
    else:
        picked, rest = _take(rest, "--answer-key")
        key = _pick_answer_key(cfg, picked)
        cfg_argv, rest, deviation = score_judge_argv(cfg, score_argv(cfg, key), rest)
        if deviation is not None:
            rec = {**rec, "judge_deviation": deviation}
        if key is not None:  # the answer key graded against; check_pin compares the loaded file with its sha256
            rec = {**rec, "answer_key": {"name": key["name"], "sha256": key["sha256"],
                                         "selected_by": "command line" if picked else "config"}}
    return cfg_argv + rest, json.loads(json.dumps(rec))


def _answerer_override(cfg: EvalConfig, rest: list[str]) -> tuple[EvalConfig, list[str], dict | None]:
    """run.py --answerer MODEL / --answerer-effort EFFORT: the answering
    model and effort of this run, in place of the config's (the variant's). Each may be given once; the config with
    the override applied is returned (the backend must take the model), with the record's `answerer_override`: the
    model and effort used and the config's own. Giving the config's own values is refused (no override to record)."""
    models, rest = _take(rest, "--answerer")
    efforts, rest = _take(rest, "--answerer-effort")
    if not models and not efforts:
        return cfg, rest, None
    if cfg.variant is None:
        raise _stop(cfg.path, "--answerer and --answerer-effort change a variant's answerer for one run; with no "
                              "--variant they would change the standard's (that needs a deviation in the file)")
    if len(models) > 1 or len(efforts) > 1:
        raise _stop(cfg.path, "--answerer and --answerer-effort may each be given once")
    if any(not v.strip() for v in models + efforts):
        raise _stop(cfg.path, "--answerer and --answerer-effort need a value")
    own = dict(cfg.settings["answerer"])
    used = {"model": models[0] if models else own["model"],
            "reasoning_effort": efforts[0] if efforts else own["reasoning_effort"]}
    if used == {"model": own["model"], "reasoning_effort": own["reasoning_effort"]}:
        raise _stop(cfg.path, f"--answerer/--answerer-effort name the config's own answerer ({own['model']}, "
                              f"{own['reasoning_effort']}); drop them")
    settings = copy.deepcopy(cfg.settings)
    settings["answerer"] = {**settings["answerer"], **used}
    _check_backend(cfg.path, "--answerer", settings)
    return (replace(cfg, settings=settings), rest,
            {**used, "config_answerer": {"model": own["model"], "reasoning_effort": own["reasoning_effort"]}})


def _take(rest: list[str], flag: str) -> tuple[list[str], list[str]]:
    """Remove every `flag VALUE` / `flag=VALUE` from rest; returns (values, the rest without them)."""
    vals, out, i = [], [], 0
    while i < len(rest):
        t = rest[i]
        if t == flag:
            if i + 1 >= len(rest):
                raise SystemExit(f"{flag} needs a value")
            vals.append(rest[i + 1])
            i += 2
            continue
        if t.startswith(flag + "="):
            vals.append(t.split("=", 1)[1])
        else:
            out.append(t)
        i += 1
    return vals, out


def _judge_of(spec: str) -> tuple[str, str, str]:
    """(name, backend, model) of a --judge NAME=BACKEND:MODEL (score.parse_judge checks it again)."""
    name, _, rest = spec.partition("=")
    backend, _, model = rest.partition(":")
    if not name or not backend or not model:
        raise SystemExit(f"--judge wants NAME=BACKEND:MODEL, got {spec!r}")
    return name, backend, model


def _norm_effort(backend: str, effort: str | None) -> str | None:
    """A judge's effort for comparison: an OpenRouter judge with no effort sends none, as "none" does."""
    return "none" if effort is None and backend == "openrouter" else effort


def score_judge_argv(cfg: EvalConfig, cfg_argv: list[str], rest: list[str]) -> tuple[list[str], list[str], dict | None]:
    """score.py's facts judge under --config. Returns (config flags, rest, deviation record).

    The config's facts judge (settings["facts_judge"]: the variant's own, else [judge], else the standard's) is the
    default. `--judge NAME=BACKEND:MODEL` on the command line names the facts judge (with `--facts-judge`, the one
    it names); a judge given under a config judge's name replaces that judge. `--reasoning-effort` sets the facts
    judge's effort only. A facts judge whose backend, model or effort differs from the config's is refused unless
    `--deviation ID` is given, with ID a short label found in the eval's changes log; the deviation is returned for
    the run record. `--deviation` with the config's own judge is refused too.
    """
    user_judges, rest = _take(rest, "--judge")
    user_facts, rest = _take(rest, "--facts-judge")
    user_effort, rest = _take(rest, "--reasoning-effort")
    devs, rest = _take(rest, "--deviation")
    if len(user_facts) > 1 or len(user_effort) > 1 or len(devs) > 1:
        raise _stop(cfg.path, "--facts-judge, --reasoning-effort and --deviation may each be given once")
    if not (user_judges or user_facts or user_effort or devs):
        return cfg_argv, rest, None
    pairs = [(cfg_argv[i], cfg_argv[i + 1]) for i in range(0, len(cfg_argv), 2)]  # score_argv: every flag has a value
    judges = {_judge_of(v)[0]: v for f, v in pairs if f == "--judge"}
    efforts = dict(v.split("=", 1) for f, v in pairs if f == "--judge-reasoning-effort")
    global_effort = next((v for f, v in pairs if f == "--reasoning-effort"), None)
    fj = cfg.settings["facts_judge"]
    quality = {j["name"] for j in cfg.settings["quality_judges"]}
    for spec in user_judges:
        name = _judge_of(spec)[0]
        if name in quality and judges.get(name) != spec:
            raise _stop(cfg.path, f"--judge {spec}: {name!r} is a quality judge set by the config; name the facts "
                                  "judge something else")
        if [_judge_of(s)[0] for s in user_judges].count(name) > 1:
            raise SystemExit("--judge names must be unique")
        judges[name] = spec
    facts = user_facts[0] if user_facts else (_judge_of(user_judges[0])[0] if user_judges else fj["name"])
    if facts not in judges:
        raise _stop(cfg.path, f"--facts-judge {facts!r} is not a --judge")
    _, backend, model = _judge_of(judges[facts])
    if user_effort:
        efforts[facts] = user_effort[0]
    effort = efforts.get(facts, global_effort)
    used = {"name": facts, "backend": backend, "model": model, "reasoning_effort": effort}
    want = {k: fj.get(k) for k in ("name", "backend", "model", "reasoning_effort")}
    differs = (backend, model, _norm_effort(backend, effort)) != (
        fj["backend"], fj["model"], _norm_effort(fj["backend"], fj.get("reasoning_effort")))
    if differs and not devs:
        raise _stop(cfg.path, f"the facts judge {backend}:{model} (effort {effort}) differs from the facts judge set "
                              f"by the config ({fj['backend']}:{fj['model']}, effort {fj.get('reasoning_effort')}, "
                              f"from {cfg.facts_judge_from}). Grade with the config's judge, or declare a deviation: "
                              f"log an id in {cfg.raw['changes_log']} and give --deviation ID")
    if devs and not differs:
        raise _stop(cfg.path, f"--deviation {devs[0]}: the facts judge is the config's own "
                              f"({fj['backend']}:{fj['model']}); drop --deviation")
    deviation = None
    if devs:
        did = devs[0]
        if not _ID.fullmatch(did):
            raise _stop(cfg.path, f"--deviation {did!r} must be a short label")
        log = cfg.dir / cfg.raw["changes_log"]
        if not re.search(rf"(?<![A-Za-z0-9.]){re.escape(did)}(?![A-Za-z0-9])", log.read_text()):
            raise _stop(cfg.path, f"--deviation {did} is not in {cfg.raw['changes_log']}: log it there first")
        deviation = {"id": did, "facts_judge": used, "config_facts_judge": want}
    out: list[str] = []
    for f, v in pairs:
        if f in ("--judge", "--judge-reasoning-effort", "--reasoning-effort", "--facts-judge"):
            continue
        out += [f, v]
    for spec in judges.values():
        out += ["--judge", spec]
    for name, e in efforts.items():
        if name in judges:
            out += ["--judge-reasoning-effort", f"{name}={e}"]
    if global_effort is not None:
        out += ["--reasoning-effort", global_effort]
    out += ["--facts-judge", facts]
    return out, rest, deviation


def check_pin(rec: dict | None, digest: str | None) -> None:
    """Refuse a golden set other than the one the config pins, before any call: the answer key's sha256 when the
    record names one (score.py with answer keys), else golden_set.sha256."""
    key = (rec or {}).get("answer_key")
    pin = key["sha256"] if key else (rec or {}).get("golden_set_sha256")
    if pin is not None and digest != pin:
        what = f"answer key {key['name']}" if key else "golden_set.sha256"
        raise SystemExit(f"eval config {rec['path_name']}: the golden set's digest {str(digest)[:16]}... is not the "
                         f"pinned {pin[:16]}... ({what}): another version of the set. Update the pin on purpose.")
