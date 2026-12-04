"""The facts judge in one place: eval.toml's [judge] block, its checks, which configurations take it, score.py's
refusal of another judge without --deviation, the judge's one output limit, and run_record.judged_by."""
from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest

import cases
import eval_config as ec
import judge
import run
import scan_private
import score
from test_eval_config import ARMS, BASE, env, write  # noqa: F401  (env is a fixture)

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "compops"
LUNA = {"name": "luna", "backend": "openai-direct", "model": "gpt-6-luna", "reasoning_effort": "xhigh",
        "max_tokens": 32000, "passes": 2}
JUDGE = ('\n[judge]\nfacts = {name = "luna", backend = "openai-direct", model = "gpt-6-luna", '
         'reasoning_effort = "xhigh", max_tokens = 32000, passes = 2}\n')
VARIANTS = '''
[variants.after]
description = "answers only, graded afterwards"
judge = "after"

[variants.own]
description = "answers only, its own grader"
judge = "after"
facts_judge = {name = "astra-own", backend = "openrouter", model = "openai/gpt-6-astra", reasoning_effort = "none"}

[variants.inline]
description = "judged in the run as before"
system_prompt = "other-prompt.md"
'''


def _paper_copy(tmp_path: Path, monkeypatch, log_row: str | None = None) -> Path:
    """A copy of examples/compops (the paper's config), with an extra changes-log row when given."""
    monkeypatch.setenv("CMS_EVAL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CMS_PAPER_KEY_DIR", str(tmp_path / "key"))
    d = tmp_path / "examples" / "compops"
    shutil.copytree(EXAMPLE, d)
    if log_row:
        with (d / "CHANGES.md").open("a") as f:
            f.write(log_row + "\n")
    return d / "paper-rerun.toml"


SCORE_TAIL = ["--run", "b=golden-bench:/x/r", "--run-id", "s", "--private-dir", "/tmp/p", "--out", "/tmp/o.json",
              "--scores", "facts"]


# ---- the block and which configurations take it ----------------------------------------------------------------


def test_the_paper_shell_run_flags_name_the_judge_block(monkeypatch, tmp_path):
    monkeypatch.setenv("CMS_EVAL_HOME", str(tmp_path))
    monkeypatch.setenv("CMS_PAPER_KEY_DIR", str(tmp_path / "key"))
    cfg = ec.load(EXAMPLE / "paper-rerun.toml").with_variant("paper-shell")  # the example: its prompt path resolves
    argv = ec.run_argv(cfg, "corpus-live", False, True)
    i = argv.index("--judge-after")
    assert argv[i:i + 4] == ["--judge-after", "openai-direct:gpt-6-luna", "--judge-effort", "xhigh"]
    assert "--judge-model" not in argv


def test_a_variant_inherits_the_block_or_overrides_it_and_in_run_judging_keeps_the_standard(env):
    cfg = ec.load(write(env, BASE + ARMS + JUDGE + VARIANTS))
    assert cfg.settings["facts_judge"] == ec.STANDARD["facts_judge"]  # the base judges in the run
    assert cfg.with_variant("after").settings["facts_judge"] == LUNA
    assert cfg.with_variant("own").settings["facts_judge"]["name"] == "astra-own"
    assert "max_tokens" not in cfg.with_variant("own").settings["facts_judge"]  # never merged over [judge]'s
    assert cfg.with_variant("inline").settings["facts_judge"] == ec.STANDARD["facts_judge"]
    # a base that answers only takes [judge]; its variant that judges in the run goes back to the standard's
    after_base = BASE.replace("leakage_guard = false", 'leakage_guard = false\njudge = "after"')
    vb = '\n[variants.back]\ndescription = "judged in the run again"\njudge = "inline"\n'
    cfg2 = ec.load(write(env, after_base + ARMS + JUDGE + vb))
    assert cfg2.settings["facts_judge"] == LUNA and cfg2.facts_judge_from == "judge"
    back = cfg2.with_variant("back")
    assert back.settings["facts_judge"] == ec.STANDARD["facts_judge"] and back.facts_judge_from == "standard"
    # no [judge]: nothing changes
    plain = ec.load(write(env, BASE + ARMS + VARIANTS))
    assert plain.judge is None and plain.with_variant("after").settings["facts_judge"] == ec.STANDARD["facts_judge"]


@pytest.mark.parametrize("facts, match", [
    ('{name = "luna", backend = "openai-direct", model = "gpt-6-luna", reasoning_effort = "xhigh", max_tokens = 32000}',
     r"missing key\(s\) \['passes'\]"),
    ('{name = "luna", backend = "openai-direct", model = "gpt-6-luna", reasoning_effort = "xhigh", max_tokens = 32000, '
     'passes = 2, temperature = 0}', "unknown key"),
    ('{name = "luna", backend = "anthropic", model = "m", reasoning_effort = "xhigh", max_tokens = 32000, passes = 2}',
     "is not one of"),
    ('{name = "luna", backend = "openai-direct", model = "", reasoning_effort = "xhigh", max_tokens = 32000, '
     'passes = 2}', "model must be a non-empty string"),
    ('{name = "a b", backend = "openai-direct", model = "m", reasoning_effort = "xhigh", max_tokens = 32000, '
     'passes = 2}', "short label"),
    ('{name = "luna", backend = "openai-direct", model = "m", reasoning_effort = "xhigh", max_tokens = 0, passes = 2}',
     "positive whole number"),
    ('{name = "luna", backend = "openai-direct", model = "m", reasoning_effort = "xhigh", max_tokens = "32000", '
     'passes = 2}', "positive whole number"),
    ('{name = "luna", backend = "openai-direct", model = "m", reasoning_effort = "xhigh", max_tokens = true, '
     'passes = 2}', "positive whole number"),
    ('{name = "luna", backend = "openai-direct", model = "m", reasoning_effort = "xhigh", max_tokens = 8000, '
     'passes = 2}', "judge.MAX_TOKENS"),
    ('{name = "luna", backend = "openai-direct", model = "m", reasoning_effort = "xhigh", max_tokens = 32000, '
     'passes = 0}', "at least 1"),
    ('{name = "luna", backend = "openai-direct", model = "m", reasoning_effort = "xhigh", max_tokens = 32000, '
     'passes = 1.5}', "at least 1"),
])
def test_a_bad_judge_block_is_refused(env, facts, match):
    with pytest.raises(SystemExit, match=match):
        ec.load(write(env, BASE + ARMS + f"\n[judge]\nfacts = {facts}\n"))


def test_a_judge_block_with_other_keys_or_beside_a_judge_deviation_is_refused(env):
    with pytest.raises(SystemExit, match="unknown key"):
        ec.load(write(env, BASE + ARMS + JUDGE.replace("[judge]\n", "[judge]\nquality = 1\n")))
    with pytest.raises(SystemExit, match="missing key"):
        ec.load(write(env, BASE + ARMS + "\n[judge]\n"))
    dev = BASE + '\n[standard]\narms = ["okg", "none"]\n[standard.facts_judge]\nmodel = "openai/other"\n' \
        '\n[[deviations]]\nid = "S1"\nsetting = "arms"\nreason = "standard-agent and docs-rag missing"\n' \
        '\n[[deviations]]\nid = "Q2"\nsetting = "facts_judge.model"\nreason = "another judge model here"\n'
    assert ec.load(write(env, dev)).settings["facts_judge"]["model"] == "openai/other"  # alone it loads
    with pytest.raises(SystemExit, match="both set the facts judge"):
        ec.load(write(env, dev + JUDGE))


def test_the_judges_output_limit_is_one_constant_and_reaches_the_judge_call():
    assert judge.MAX_TOKENS == 32000
    seen = []

    class Client:
        async def chat(self, messages, **kw):
            seen.append(kw)
            p = json.loads(messages[-1]["content"])
            return {"role": "assistant", "content": json.dumps({"judgments": [
                {"atom_id": a["id"], "outcome": "entailed", "rationale": "r"} for a in p["gold_atoms"]]})}, {}
    q = {"id": "q1", "question": "Who?", "reference_answer": None,
         "atoms": [{"id": "G1", "text": "team b", "required": True}]}
    asyncio.run(judge.judge(Client(), q, "team b"))
    assert seen[0]["max_tokens"] == 32000 and seen[0]["purpose"] == "judge"


# ---- score.py: the config's judge by default, another only with a deviation --------------------------------------

def test_score_takes_the_config_judge_with_its_own_effort(monkeypatch, tmp_path):
    toml = _paper_copy(tmp_path, monkeypatch)
    sargv = ec.score_argv(ec.load(toml).with_variant("paper-shell"))
    assert "luna=openai-direct:gpt-6-luna" in sargv and sargv[sargv.index("--facts-judge") + 1] == "luna"
    assert sargv[sargv.index("--judge-reasoning-effort") + 1] == "luna=xhigh"
    assert "--reasoning-effort" not in sargv  # the quality panel's OpenRouter judge (fable) keeps no effort
    a = score._args(["--config", str(toml), "--variant", "paper-shell", *SCORE_TAIL])
    assert (a.facts_judge, score.effort_of(a, "luna"), score.effort_of(a, "fable")) == ("luna", "xhigh", None)
    assert "judge_deviation" not in a.eval_config
    # the config's own judge named on the command line is no deviation
    a = score._args(["--config", str(toml), "--variant", "paper-shell", *SCORE_TAIL,
                     "--judge", "luna=openai-direct:gpt-6-luna", "--reasoning-effort", "xhigh"])
    assert a.judge.count("luna=openai-direct:gpt-6-luna") == 1 and score.effort_of(a, "luna") == "xhigh"
    assert "judge_deviation" not in a.eval_config


@pytest.mark.parametrize("extra", [["--judge", "luna=openrouter:openai/gpt-6-luna"],
                                   ["--judge", "x=openai-direct:gpt-6-sol"],
                                   ["--reasoning-effort", "medium"],
                                   ["--reasoning-effort=high"],
                                   ["--facts-judge", "fable"]])
def test_score_refuses_another_judge_without_a_deviation(monkeypatch, tmp_path, extra):
    toml = _paper_copy(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="differs from the facts judge set by the config"):
        score._args(["--config", str(toml), "--variant", "paper-shell", *SCORE_TAIL, *extra])


def test_a_deviation_must_be_logged_must_change_the_judge_and_is_recorded(monkeypatch, tmp_path):
    toml = _paper_copy(tmp_path, monkeypatch, "| J1 | grade with Luna at high effort | a test |")
    base = ["--config", str(toml), "--variant", "paper-shell", *SCORE_TAIL]
    with pytest.raises(SystemExit, match="is not in CHANGES.md"):
        score._args(base + ["--reasoning-effort", "high", "--deviation", "J9"])
    with pytest.raises(SystemExit, match="drop --deviation"):
        score._args(base + ["--deviation", "J1"])
    a = score._args(base + ["--reasoning-effort", "high", "--deviation", "J1"])
    assert score.effort_of(a, "luna") == "high" and score.effort_of(a, "fable") is None
    assert a.eval_config["judge_deviation"] == {
        "id": "J1", "facts_judge": {"name": "luna", "backend": "openai-direct", "model": "gpt-6-luna",
                                    "reasoning_effort": "high"},
        "config_facts_judge": {"name": "luna", "backend": "openai-direct", "model": "gpt-6-luna",
                               "reasoning_effort": "xhigh"}}
    with pytest.raises(SystemExit, match="quality judge set by the config"):
        score._args(base + ["--judge", "fable=openrouter:x/y", "--deviation", "J1"])


def test_without_a_config_the_judge_flags_are_unchanged_and_deviation_is_refused(capsys):
    plain = ["--run", "b=golden-bench:/x/r", "--run-id", "s", "--private-dir", "/tmp/p", "--out", "/tmp/o.json",
             "--eval", "e", "--bundle", "b.zip", "--scores", "facts"]
    a = score._args(plain + ["--judge", "luna=openai-direct:gpt-6-luna", "--reasoning-effort", "xhigh"])
    assert a.judge_efforts == {} and score.effort_of(a, "luna") == "xhigh" and a.eval_config is None
    with pytest.raises(SystemExit):
        score._args(plain + ["--judge", "luna=openai-direct:gpt-6-luna", "--deviation", "J1"])
    assert "--deviation needs --config" in capsys.readouterr().err


# ---- score.py end to end: judged_by names the judge that graded ------------------------------------------------

class FakeClient:
    """Stands in for the judge's client: records each call's settings, every atom entailed."""
    made: list = []

    def __init__(self, spec, ledger):
        self.spec, self.kw = spec, []
        FakeClient.made.append(self)

    async def chat(self, messages, **kw):
        self.kw.append(kw)
        p = json.loads(messages[-1]["content"])
        return {"role": "assistant", "content": json.dumps({"judgments": [
            {"atom_id": a["id"], "outcome": "entailed", "rationale": "r"} for a in p["gold_atoms"]]})}, {}


def _scored(env, *extra, log_row=None):
    if log_row:
        with (env["dir"] / "CHANGES.md").open("a") as f:
            f.write(log_row + "\n")
    cfg = write(env, BASE + ARMS + JUDGE + VARIANTS)
    gb = env["tmp"] / "priv-run" / "r1"
    gb.mkdir(parents=True, exist_ok=True)
    (gb / "records.jsonl").write_text(json.dumps({"qid": "q1", "attempt": 1, "answer": {
        "stopped": "answered", "answer": "team b owns it", "failure": None, "calls": []}}) + "\n")
    out = env["tmp"] / "s.json"
    FakeClient.made = []
    assert score.main(["--config", cfg, "--variant", "after", "--run", f"gb=golden-bench:{gb}", "--run-id", "s1",
                       "--private-dir", str(env["tmp"] / "sp"), "--out", str(out), "--scores", "facts", *extra],
                      client_factory=FakeClient) == 0
    return json.loads(out.read_text())


def test_judged_by_names_the_config_judge_that_graded(env):
    s = _scored(env)
    (client,) = FakeClient.made
    assert (client.spec.name, client.spec.backend, client.spec.model) == ("luna", "openai-direct", "gpt-6-luna")
    assert client.kw and all(k["max_tokens"] == judge.MAX_TOKENS == 32000 for k in client.kw)
    rr = s["run_record"]
    golden = cases.digest(cases.load_adapter(str(env["dir"] / "cases.json")), str(env["gold"]))
    assert rr["judged_by"] == {
        "name": "luna", "backend": "openai-direct", "model": "gpt-6-luna", "reasoning_effort": "xhigh",
        "max_tokens": 32000, "max_tokens_sent": True, "prompt_source_sha256": judge.PROMPT_SOURCE_SHA256,
        "bundle_sha256": golden, "harness": run.harness_rev(), "eval_config_sha256": rr["eval_config"]["sha256"],
        "deviation": None, "answer_key": None}
    assert rr["eval_config"]["facts_judge_from"] == "judge" and rr["eval_config"]["judge_block"] == LUNA
    assert {j["name"]: j["reasoning_effort"] for j in rr["judges"]}["luna"] == "xhigh"
    assert scan_private.check_result(s) == []  # every new key is on the privacy allow-list


def test_judged_by_records_a_declared_deviation(env):
    s = _scored(env, "--judge", "alt=openai-direct:gpt-6-luna", "--reasoning-effort", "high", "--deviation", "J1",
                log_row="| J1 | grade with Luna at high effort |")
    (client,) = FakeClient.made
    assert client.spec.name == "alt"
    jb = s["run_record"]["judged_by"]
    assert (jb["name"], jb["model"], jb["reasoning_effort"], jb["deviation"]) == ("alt", "gpt-6-luna", "high", "J1")
    dev = s["run_record"]["eval_config"]["judge_deviation"]
    assert dev["id"] == "J1" and dev["config_facts_judge"]["reasoning_effort"] == "xhigh"
    assert scan_private.check_result(s) == []


def test_no_judge_called_means_no_judged_by(env):
    cfg = write(env, BASE + ARMS + JUDGE + VARIANTS)
    gb = env["tmp"] / "priv-run" / "r2"
    gb.mkdir(parents=True)
    (gb / "records.jsonl").write_text(json.dumps({"qid": "q1", "attempt": 1, "answer": {
        "stopped": "answered", "answer": "b", "failure": None, "calls": []}}) + "\n")
    assert score.main(["--config", cfg, "--variant", "after", "--run", f"gb=golden-bench:{gb}", "--run-id", "s2",
                       "--private-dir", str(env["tmp"] / "sp2"), "--out", str(env["tmp"] / "s2.json"),
                       "--scores", "citations"]) == 0
    s = json.loads((env["tmp"] / "s2.json").read_text())
    assert s["run_record"]["judged_by"] is None


def test_units_graded_under_another_output_limit_never_resume(env, tmp_path):
    cfg = write(env, BASE + ARMS + JUDGE + VARIANTS)
    gb = env["tmp"] / "priv-run" / "r3"
    gb.mkdir(parents=True)
    (gb / "records.jsonl").write_text(json.dumps({"qid": "q1", "attempt": 1, "answer": {
        "stopped": "answered", "answer": "b", "failure": None, "calls": []}}) + "\n")
    sp = env["tmp"] / "sp3"
    assert score.main(["--config", cfg, "--variant", "after", "--run", f"gb=golden-bench:{gb}", "--run-id", "s3",
                       "--private-dir", str(sp), "--out", str(env["tmp"] / "s3.json"), "--scores", "citations"]) == 0
    fp = json.loads((sp / score.FINGERPRINT).read_text())
    assert fp["judge_max_tokens"] == judge.MAX_TOKENS == 32000
    old = {**fp, "judge_max_tokens": 8000}  # a private dir graded on main before the limit moved
    (tmp_path / score.FINGERPRINT).write_text(json.dumps(old))
    with pytest.raises(SystemExit, match="judge_max_tokens"):
        score.check_fingerprint(tmp_path, {"unit": 1}, fp)
    del old["judge_max_tokens"]  # saved before the key existed: also refused
    (tmp_path / score.FINGERPRINT).write_text(json.dumps(old))
    with pytest.raises(SystemExit, match="judge_max_tokens"):
        score.check_fingerprint(tmp_path, {"unit": 1}, fp)
