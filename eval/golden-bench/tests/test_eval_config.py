"""eval_config.py: one eval.toml per eval, the standard's settings locked, no silent override."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import eval_config as ec
import export_dir
import run
import score

REPO = Path(__file__).resolve().parents[3]

BASE = '''schema = "okg-eval/1"
eval = "t-eval"
deployment = "cms"
owner = "test team"
changes_log = "CHANGES.md"

[golden_set]
loader = "cases.json"
path = "${T_GOLD}"

[answer]
system_prompt = "prompt.md"
okg_mode = "off"
leakage_guard = false

[spend]
ledger = "${T_HOME}/ledger.jsonl"
run_cap_usd = 5.0
run_reserve_usd = 0.5
score_budget_usd = 3.0
'''
ARMS = '''
[standard]
arms = ["okg", "none"]

[[deviations]]
id = "S1"
setting = "arms"
reason = "standard-agent and docs-rag are not built yet"
'''


@pytest.fixture
def env(tmp_path, monkeypatch):
    gold = tmp_path / "gold"
    gold.mkdir()
    (gold / "q1.json").write_text(json.dumps({"id": "q1", "question": "Which team owns the transfer queue on the north cluster today?",
                                             "answer": "B.", "atoms": [{"id": "G1", "text": "team b owns the transfer queue",
                                                                        "required": True}]}))
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("T_GOLD", str(gold))
    monkeypatch.setenv("T_HOME", str(home))
    cfgdir = tmp_path / "eval"
    cfgdir.mkdir()
    (cfgdir / "cases.json").write_text(json.dumps({"glob": "*.json", "fields": {
        "id": "id", "question": "question", "reference_answer": "answer", "atoms": "atoms"}}))
    (cfgdir / "CHANGES.md").write_text("| S1 | arms |\n| Q2 | limits |\n")
    (cfgdir / "prompt.md").write_text("You answer questions.\n")
    (cfgdir / "other-prompt.md").write_text("You answer questions tersely.\n")
    return {"dir": cfgdir, "gold": gold, "home": home, "tmp": tmp_path}


def write(env, text, name="eval.toml") -> str:
    p = env["dir"] / name
    p.write_text(text)
    return str(p)


def test_run_flags_come_from_the_config_and_the_standard(env):
    cfg = write(env, BASE + ARMS)
    a = run._args(["--config", cfg, "--arm", "none", "--run-id", "r1", "--code-rev", "c",
                   "--private-dir", str(env["tmp"] / "p"), "--out", str(env["tmp"] / "o.json")])
    assert (a.model, a.effort, a.max_calls, a.tool_timeout, a.answer_timeout, a.attempts, a.cap) == (
        "openai/gpt-6-luna", "medium", 50, 120.0, 900.0, 5, 5.0)
    assert a.tool_reply_cap == 1 << 19  # the standard's tool-reply cap
    assert run.judge_settings(a) == ("openai/gpt-6-astra", None)
    assert run.judge_identity(a)["model"] == "openai/gpt-6-astra"
    assert run.answerer_identity(a) == {"model": "openai/gpt-6-luna", "reasoning_effort": "medium"}
    assert a.bundle == str(env["gold"]) and a.loader == str(env["dir"] / "cases.json")
    assert a.ledger == str(env["home"] / "ledger.jsonl")
    rec = a.eval_config
    assert rec["eval"] == "t-eval" and rec["deviations"] == [{"id": "S1", "setting": "arms"}]
    assert rec["standard_version"] == ec.STANDARD_VERSION and len(rec["sha256"]) == 64
    assert str(env["tmp"]) not in json.dumps(rec)  # no host path in the record


def test_okg_arm_gets_the_standard_tools_and_the_guard(env):
    text = BASE.replace("leakage_guard = false", 'leakage_guard = true\nokg_tool_prefix = "p_"') + ARMS
    argv, _ = ec.expand(["--config", write(env, text), "--arm", "okg"], "run", arm_info=run._arm_info)
    assert argv[argv.index("--okg-tools") + 1] == "inspect,search,expand,filter,map,aggregate"
    assert "--leakage-guard" in argv and argv[argv.index("--okg-tool-prefix") + 1] == "p_"
    assert argv[argv.index("--mode") + 1] == "off"


def test_a_flag_the_config_sets_is_refused_on_the_command_line(env):
    cfg = write(env, BASE + ARMS)
    for flag in (["--max-calls", "40"], ["--model=x"], ["--judge-model", "y"], ["--bundle", "/b"],
                 ["--tool-reply-cap", "0"]):
        with pytest.raises(SystemExit, match="set by the config"):
            ec.expand(["--config", cfg, "--arm", "none", *flag], "run", arm_info=run._arm_info)
    with pytest.raises(SystemExit, match="set by the config"):
        ec.expand(["--config", cfg, "--judge", "x=openrouter:m"], "score")


def test_attempts_may_be_lowered_for_a_smoke_run_never_raised(env):
    cfg = write(env, BASE + ARMS)
    argv, rec = ec.expand(["--config", cfg, "--arm", "none", "--attempts", "1"], "run", arm_info=run._arm_info)
    assert rec["attempts_lowered_to"] == 1 and argv.count("--attempts") == 1
    with pytest.raises(SystemExit, match="more than the eval's 5"):
        ec.expand(["--config", cfg, "--arm", "none", "--attempts", "6"], "run", arm_info=run._arm_info)


def test_an_arm_outside_the_evals_arms_is_refused(env):
    with pytest.raises(SystemExit, match="not one of this eval's arms"):
        ec.expand(["--config", write(env, BASE + ARMS), "--arm", "standard-agent"], "run",
                  arm_info=lambda n: ("standard-agent", False, True))


@pytest.mark.parametrize("extra, match", [
    ('\n[standard]\narms = ["okg", "none"]\n', "without a deviation"),
    (ARMS.replace('setting = "arms"', 'setting = "attempts"'), "does not change"),
    (ARMS.replace('id = "S1"', 'id = "S9"'), "not in CHANGES.md"),
    ('\n[standard]\nattempts = 5\n[[deviations]]\nid = "S1"\nsetting = "attempts"\nreason = "a b c"\n',
     "standard's own value"),
    ('\n[standard]\nattempts = "five"\n[[deviations]]\nid = "S1"\nsetting = "attempts"\nreason = "a b c"\n',
     "must be a int"),
    ('\n[standard]\nmodel = "x"\n', "unknown setting"),
    ('\nsurprise = 1\n', "unknown key"),
    (ARMS.replace('reason = "standard-agent and docs-rag are not built yet"', 'reason = "no"'), "needs a reason"),
])
def test_bad_configs_are_refused(env, extra, match):
    with pytest.raises(SystemExit, match=match):
        ec.load(write(env, BASE + extra))


def test_a_nested_standard_setting_can_deviate_with_its_own_entry(env):
    text = BASE + ARMS + '\n[standard.limits]\nmax_calls = 40\n' \
        '\n[[deviations]]\nid = "Q2"\nsetting = "limits.max_calls"\nreason = "the replica is slow today"\n'
    text = text.replace('\n[standard]\narms', '\n[standard]\narms', 1)
    cfg = ec.load(write(env, text))
    assert cfg.settings["limits"]["max_calls"] == 40 and cfg.settings["limits"]["tool_timeout_s"] == 120.0


def test_the_tool_reply_cap_can_deviate_with_its_own_entry(env):
    text = BASE + ARMS + '\n[standard.limits]\ntool_reply_cap_bytes = 0\n' \
        '\n[[deviations]]\nid = "Q2"\nsetting = "limits.tool_reply_cap_bytes"\nreason = "compare with runs before the cap"\n'
    cfg = ec.load(write(env, text))
    assert cfg.settings["limits"]["tool_reply_cap_bytes"] == 0 and cfg.settings["limits"]["max_calls"] == 50
    argv, _ = ec.expand(["--config", write(env, text), "--arm", "none"], "run", arm_info=run._arm_info)
    assert argv[argv.index("--tool-reply-cap") + 1] == "0"
    with pytest.raises(SystemExit, match="deviation"):
        ec.load(write(env, BASE + ARMS + '\n[standard.limits]\ntool_reply_cap_bytes = 0\n'))


def test_an_agent_backend_gets_no_tool_reply_cap(env):
    """The cap is the harness loop's: an agent backend's run gets no --tool-reply-cap and its record shows null."""
    import dataclasses
    cfg = ec.load(write(env, BASE + ARMS))
    assert "--tool-reply-cap" in ec.run_argv(cfg, "none", False, False)
    agent = dataclasses.replace(cfg, settings={**cfg.settings, "backend": "pi"})
    assert "--tool-reply-cap" not in ec.run_argv(agent, "none", False, False)
    assert agent.record()["settings"]["limits"]["tool_reply_cap_bytes"] is None
    assert cfg.record()["settings"]["limits"]["tool_reply_cap_bytes"] == 1 << 19
    assert agent.settings["limits"]["tool_reply_cap_bytes"] == 1 << 19  # the config itself is not changed


def test_unset_environment_and_pin_mismatch_stop(env, monkeypatch):
    cfg = write(env, BASE + ARMS)
    monkeypatch.delenv("T_GOLD")
    with pytest.raises(SystemExit, match=r"\$\{T_GOLD\} is not set"):
        ec.expand(["--config", cfg, "--arm", "none"], "run", arm_info=run._arm_info)
    with pytest.raises(SystemExit, match="pinned"):
        ec.check_pin({"path_name": "eval.toml", "golden_set_sha256": "a" * 64}, "b" * 64)
    ec.check_pin({"path_name": "eval.toml", "golden_set_sha256": None}, "b" * 64)


def test_score_flags_and_a_free_scoring_run_from_the_config(env):
    cfg = write(env, BASE + ARMS + '\n[score]\ndomain_assistant = "X support"\ndomain_operator = "X user"\n')
    gb = env["tmp"] / "priv-run" / "r1"
    gb.mkdir(parents=True)
    (gb / "records.jsonl").write_text(json.dumps({"qid": "q1", "attempt": 1, "answer": {
        "stopped": "answered", "answer": "b", "failure": None, "calls": []}}) + "\n")
    a = score._args(["--config", cfg, "--run", f"gb=golden-bench:{gb}", "--run-id", "s1",
                     "--private-dir", str(env["tmp"] / "sp"), "--out", str(env["tmp"] / "s.json"),
                     "--scores", "citations"])
    assert [j for j in a.judge] == ["astra-api=openrouter:openai/gpt-6-astra", "astra=openrouter:openai/gpt-6-astra",
                                    "fable=openrouter:anthropic/claude-fable-5.1"]
    assert (a.facts_judge, a.support_judge, a.quality_judges, a.reasoning_effort) == (
        "astra-api", "astra-api", "astra,fable", None)
    assert (a.domain_assistant, a.budget, a.eval) == ("X support", 3.0, "t-eval")
    assert score.main(["--config", cfg, "--run", f"gb=golden-bench:{gb}", "--run-id", "s1",
                       "--private-dir", str(env["tmp"] / "sp"), "--out", str(env["tmp"] / "s.json"),
                       "--scores", "citations"]) == 0
    s = json.loads((env["tmp"] / "s.json").read_text())
    assert s["run_record"]["eval_config"]["eval"] == "t-eval"
    assert s["run_record"]["quality_judges"] == []  # no quality score in this run: no panel ran
    import scan_private
    assert not scan_private.check_result(s)


def test_export_dir_reads_its_format_strictly(tmp_path):
    bench = [{"id": "s1", "question": "How many?", "answer": "3",
              "expected_atoms": [{"id": "A1", "text": "three", "required": True}]}]
    labels = {"s1": {"tier": "golden", "time_sensitive": False, "atoms": [{"id": "A1", "answer_source": "docs"}]}}
    (tmp_path / "benchmark.json").write_text(json.dumps(bench))
    (tmp_path / "labels.json").write_text(json.dumps(labels))
    (q,) = export_dir.load(tmp_path)
    assert (q["id"], q["atoms"][0]["required"], q["atoms"][0]["answer_source"], q["tier"]) == (
        "s1", True, "docs", "golden")
    assert len(export_dir.digest(tmp_path)) == 64 and export_dir.export_manifest_digest(tmp_path) is None
    del bench[0]["expected_atoms"][0]["required"]
    (tmp_path / "benchmark.json").write_text(json.dumps(bench))
    with pytest.raises(SystemExit, match="no boolean `required`"):
        export_dir.load(tmp_path)


RUN_BASE = ["--arm", "none", "--run-id", "r1", "--code-rev", "c", "--private-dir", "/tmp/p", "--out", "/tmp/o.json"]


@pytest.mark.parametrize("extra", [["--max-c", "40"], ["--eff", "high"], ["--judge-m", "x/y"], ["--att", "9"],
                                   ["--resume-legacy"]])
def test_the_real_run_parser_refuses_abbreviations_and_locked_flags(env, extra):
    with pytest.raises(SystemExit):
        run._args(["--config", write(env, BASE + ARMS), *RUN_BASE, *extra])


@pytest.mark.parametrize("extra", [["--reasoning", "high"], ["--quality", "fable"], ["--bud", "999"],
                                   ["--facts", "fable"], ["--spend-prefix", "zzz"], ["--reserve", "0"],
                                   ["--max-call-usd", "9"]])
def test_the_real_score_parser_refuses_abbreviations_and_locked_flags(env, extra):
    with pytest.raises(SystemExit):
        score._args(["--config", write(env, BASE + ARMS), "--run", "gb=golden-bench:/x/r", "--run-id", "s",
                     "--private-dir", "/tmp/p", "--out", "/tmp/o.json", *extra])


@pytest.mark.parametrize("flag", ["--conf", "--confi"])
def test_an_abbreviated_config_flag_never_runs_on_harness_defaults(env, flag):
    with pytest.raises(SystemExit):
        run._args([flag, write(env, BASE + ARMS), *RUN_BASE, "--bundle", "b", "--ledger", "l"])
    with pytest.raises(SystemExit):
        score._args([flag, write(env, BASE + ARMS), "--run", "gb=golden-bench:/x/r", "--run-id", "s", "--eval", "e",
                     "--bundle", "b", "--private-dir", "/tmp/p", "--out", "/tmp/o.json"])


def test_export_dir_refuses_an_empty_set_and_an_item_without_id(tmp_path):
    (tmp_path / "labels.json").write_text("{}")
    (tmp_path / "benchmark.json").write_text("[]")
    with pytest.raises(SystemExit, match="holds no items"):
        export_dir.load(tmp_path)
    (tmp_path / "benchmark.json").write_text(json.dumps([{"question": "q", "expected_atoms": []}]))
    with pytest.raises(SystemExit, match="no string `id`"):
        export_dir.load(tmp_path)


VARIANTS = '''
[variants.fable-answers]
description = "Fable 5.1 answers instead of luna"
answerer = {model = "anthropic/claude-fable-5.1"}

[variants.tight]
description = "half the tool budget, one attempt"
limits = {max_calls = 25}
attempts = 1
system_prompt = "other-prompt.md"
'''


def test_a_variant_tries_another_configuration_and_is_recorded_as_exploratory(env):
    cfg = write(env, BASE + ARMS + VARIANTS)
    a = run._args(["--config", cfg, "--variant", "fable-answers", *RUN_BASE])
    assert (a.model, a.effort, a.max_calls) == ("anthropic/claude-fable-5.1", "medium", 50)
    v = a.eval_config["variant"]
    assert v == {"name": "fable-answers", "exploratory": True,
                 "overrides": {"answerer.model": "anthropic/claude-fable-5.1"}}
    assert a.eval_config["settings"]["answerer"]["model"] == "anthropic/claude-fable-5.1"
    a = run._args(["--config", cfg, "--variant=tight", *RUN_BASE])
    assert (a.max_calls, a.attempts, Path(a.system_prompt_file).name) == (25, 1, "other-prompt.md")
    # the eval's own result (no variant) is unchanged and says so
    a = run._args(["--config", cfg, *RUN_BASE])
    assert a.eval_config["variant"] is None and a.model == "openai/gpt-6-luna"
    with pytest.raises(SystemExit, match="no variant 'nope'"):
        run._args(["--config", cfg, "--variant", "nope", *RUN_BASE])
    with pytest.raises(SystemExit):
        run._args(["--variant", "tight", *RUN_BASE, "--bundle", "b", "--ledger", "l"])  # needs --config


@pytest.mark.parametrize("table, match", [
    ('[variants.x]\ndescription = "a b c"\n', "changes nothing"),
    ('[variants.x]\nanswerer = {model = "m"}\n', "needs a description"),
    ('[variants.x]\ndescription = "a b c"\nmodel = "m"\n', "unknown key"),
    ('[variants.x]\ndescription = "a b c"\nlimits = {max_turns = 3}\n', "must be a table of"),
    ('[variants.x]\ndescription = "a b c"\nattempts = "two"\n', "must be a int"),
])
def test_bad_variants_are_refused(env, table, match):
    with pytest.raises(SystemExit, match=match):
        ec.load(write(env, BASE + ARMS + "\n" + table))


def test_external_attempts_from_any_system_are_scored(env):
    ext = env["tmp"] / "my-system-run1.jsonl"
    call = {"ordinal": 1, "name": "search", "status": "success", "query": "q", "response": "page about b",
            "error": None, "duration_ms": 5}
    ext.write_text(json.dumps({"item_id": "q1", "attempt": 1, "answer": "b", "status": "answered", "failure": None,
                               "tool_calls": [call]}) + "\n")
    out = env["tmp"] / "s.json"
    assert score.main(["--config", write(env, BASE + ARMS), "--run", f"mine=external:{ext}", "--run-id", "s1",
                       "--private-dir", str(env["tmp"] / "sp"), "--out", str(out), "--scores", "citations"]) == 0
    s = json.loads(out.read_text())
    (arm,) = s["arms"]
    assert (arm["arm"], arm["runner"], arm["run_id"], arm["answered_attempts"]) == ("mine", "external",
                                                                                   "my-system-run1", 1)
    with pytest.raises(SystemExit, match="drop --reuse-verdicts"):
        score.main(["--config", write(env, BASE + ARMS), "--run", f"mine=external:{ext}", "--run-id", "s2",
                    "--private-dir", str(env["tmp"] / "sp2"), "--out", str(out), "--scores", "facts",
                    "--reuse-verdicts"])


@pytest.mark.parametrize("line, match", [
    ({"item_id": "q1", "attempt": 1, "answer": "b", "status": "answered", "failure": None}, "wants exactly"),
    ({"item_id": "q1", "attempt": 0, "answer": "b", "status": "answered", "failure": None, "tool_calls": []},
     "integer >= 1"),
    ({"item_id": "q1", "attempt": 1, "answer": None, "status": "failed", "failure": None, "tool_calls": None},
     "failure label"),
    ({"item_id": "q1", "attempt": 1, "answer": "b", "status": "done", "failure": None, "tool_calls": []},
     "unknown status"),
    ({"item_id": "q1", "attempt": 1, "answer": "b", "status": "answered", "failure": None,
      "tool_calls": [{"name": "x"}]}, "a tool call wants exactly"),
])
def test_bad_external_attempts_are_refused(tmp_path, line, match):
    import attempts
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps(line) + "\n")
    with pytest.raises(SystemExit, match=match):
        attempts.load_external(p, eval="e", arm="a")


def test_query_in_the_okg_tools_is_offered_and_a_missing_prompt_is_refused(env):
    text = BASE + ARMS + VARIANTS + '''
[variants.with-query]
description = "also offer the query tool"
okg_tools = ["inspect", "search", "expand", "filter", "map", "aggregate", "query"]
'''
    argv, rec = ec.expand(["--config", write(env, text), "--arm", "okg", "--variant", "with-query"], "run",
                          arm_info=run._arm_info)
    assert "--okg-allow-query" in argv and argv[argv.index("--okg-tools") + 1].endswith(",query")
    (env["dir"] / "prompt.md").unlink()
    with pytest.raises(SystemExit, match="does not exist"):
        ec.expand(["--config", write(env, BASE + ARMS), "--arm", "none"], "run", arm_info=run._arm_info)


def test_run_refuses_unknown_ids(env, monkeypatch):
    import asyncio
    a = run._args(["--config", write(env, BASE + ARMS), *RUN_BASE, "--ids", "q1,typo"])
    with pytest.raises(SystemExit, match="not in the golden set"):
        asyncio.run(run._main(a))


def test_scan_private_takes_the_golden_set_from_the_config(env, tmp_path, capsys):
    import scan_private
    clean = tmp_path / "clean.txt"
    clean.write_text("nothing private here\n")
    with pytest.raises(SystemExit) as e:
        scan_private.main(["--config", write(env, BASE + ARMS), "--self-test", str(clean)])
    assert e.value.code == 0
    with pytest.raises(SystemExit):
        scan_private.main(["--config", write(env, BASE + ARMS), "--bundle", "x", str(clean)])


def _gb_records(path: Path, variant):
    path.mkdir(parents=True, exist_ok=True)
    setup = {"variant": variant, "system_prompt_sha256": "x"}
    (path / "records.jsonl").write_text(json.dumps({"qid": "q1", "attempt": 1, "setup": setup, "answer": {
        "stopped": "answered", "answer": "b", "failure": None, "calls": []}}) + "\n")
    return path


def _score(env, *runs, out="s.json", priv="sp", extra=()):
    argv = ["--config", write(env, BASE + ARMS + VARIANTS), "--run-id", "s1", "--private-dir",
            str(env["tmp"] / priv), "--out", str(env["tmp"] / out), "--scores", "citations", *extra]
    for r in runs:
        argv += ["--run", r]
    return score.main(argv)


def test_scoring_an_experiments_answers_marks_the_arm_and_the_result(env):
    exp = _gb_records(env["tmp"] / "p" / "exp1", "fable-answers")
    std = _gb_records(env["tmp"] / "p" / "std1", None)
    assert _score(env, f"std=golden-bench:{std}", f"exp=golden-bench:{exp}") == 0
    s = json.loads((env["tmp"] / "s.json").read_text())
    assert [(a["arm"], a["variant"]) for a in s["arms"]] == [("std", None), ("exp", "fable-answers")]
    assert s["exploratory"] is True
    assert _score(env, f"std=golden-bench:{std}", out="s2.json", priv="sp2") == 0
    assert json.loads((env["tmp"] / "s2.json").read_text())["exploratory"] is False


def test_an_arm_mixing_setups_is_refused(env):
    p = _gb_records(env["tmp"] / "p" / "mix", None)
    with (p / "records.jsonl").open("a") as f:
        f.write(json.dumps({"qid": "q1", "attempt": 2, "setup": {"variant": "tight", "system_prompt_sha256": "x"},
                            "answer": {"stopped": "answered", "answer": "b", "failure": None, "calls": []}}) + "\n")
    with pytest.raises(SystemExit, match="different setups"):
        _score(env, f"m=golden-bench:{p}")


def test_run_resume_refuses_another_experiment_or_prompt():
    done = {("q1", 1): {"setup": {"variant": "tight", "system_prompt_sha256": "a"}}}
    run.check_resume_setup(done, {"variant": "tight", "system_prompt_sha256": "a"})
    for other in ({"variant": None, "system_prompt_sha256": "a"}, {"variant": "tight", "system_prompt_sha256": "b"}):
        with pytest.raises(SystemExit, match="another setup"):
            run.check_resume_setup(done, other)
    legacy = {("q1", 1): {}}  # written before records named their setup: taken as the standard setup
    run.check_resume_setup(legacy, {"variant": None, "system_prompt_sha256": "z"})
    with pytest.raises(SystemExit, match="another setup"):
        run.check_resume_setup(legacy, {"variant": "tight", "system_prompt_sha256": "z"})


def test_an_edited_external_file_never_reuses_saved_grades(env):
    ext = env["tmp"] / "mine.jsonl"
    line = {"item_id": "q1", "attempt": 1, "answer": "b", "status": "answered", "failure": None, "tool_calls": []}
    ext.write_text(json.dumps(line) + "\n")
    assert _score(env, f"mine=external:{ext}") == 0
    ext.write_text(json.dumps({**line, "answer": "team b owns it"}) + "\n")
    with pytest.raises(SystemExit, match="external_inputs"):
        _score(env, f"mine=external:{ext}")


@pytest.mark.parametrize("line, match", [
    ({"item_id": "q1", "attempt": True, "answer": "b", "status": "answered", "failure": None, "tool_calls": []},
     "integer >= 1"),
    ({"item_id": "", "attempt": 1, "answer": "b", "status": "answered", "failure": None, "tool_calls": []},
     "non-empty"),
    ({"item_id": "q1", "attempt": 1, "answer": "b", "status": "answered", "failure": "x", "tool_calls": []},
     "failure null"),
    ({"item_id": "q1", "attempt": 1, "answer": "b", "status": "failed", "failure": "x", "tool_calls": []},
     "answer null"),
    ({"item_id": "q1", "attempt": 1, "answer": "b", "status": "answered", "failure": None, "tool_calls": [
        {"ordinal": "one", "name": 5, "status": "success", "query": None, "response": 7, "error": None,
         "duration_ms": -3}]}, "wrong type"),
])
def test_external_lines_are_type_checked(tmp_path, line, match):
    import attempts
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps(line) + "\n")
    with pytest.raises(SystemExit, match=match):
        attempts.load_external(p, eval="e", arm="a")


@pytest.mark.parametrize("table, match", [
    ('[variants.x]\ndescription = "a b c"\narms = ["okg"]\n', "already changes"),
    ('[variants.x]\ndescription = "a b c"\nquality_judges = [{name = "x"}]\n', "each judge"),
    ('[variants.x]\ndescription = "a b c"\nokg_tools = [1]\n', "non-empty strings"),
    ('[variants.x]\ndescription = "a b c"\nokg_mode = "loud"\n', "off or audit"),
])
def test_experiments_are_checked_like_the_standard(env, table, match):
    with pytest.raises(SystemExit, match=match):
        ec.load(write(env, BASE + ARMS + "\n" + table))
