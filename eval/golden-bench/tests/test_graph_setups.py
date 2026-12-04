"""The variant keys that say what the okg server serves (okg_deployment, okg_guidance), the per-run deployment copy
launch.py builds from them (set_served, prepare_deployment), and run.py's answerer override (--answerer), on the
paper's config. No model, no network, no okg server: the launcher's job with a server is tested in test_launch.py."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import eval_config
import launch
import run as run_mod

HARNESS = Path(__file__).resolve().parents[1]
CFG = HARNESS.parents[1] / "examples" / "compops" / "paper-rerun.toml"


@pytest.fixture(autouse=True)
def _eval_home(tmp_path, monkeypatch):
    monkeypatch.setenv("CMS_EVAL_HOME", str(tmp_path / "home"))  # the config's ledger is ${CMS_EVAL_HOME}/...
    monkeypatch.setenv("CMS_PAPER_KEY_DIR", str(tmp_path / "key"))


def _flag(argv: list[str], f: str) -> str:
    return argv[argv.index(f) + 1]


# ---- the eval.toml variants -----------------------------------------------------------------------------------------


def _cfg(tmp_path: Path, variant: str, *, with_dep: bool = True) -> Path:
    d = tmp_path / "ev"
    d.mkdir(exist_ok=True)
    (d / "CHANGES.md").write_text("| S1 | arms |\n")
    (d / "prompt.md").write_text("You answer.\n")
    if with_dep:
        (d / "dep").mkdir(exist_ok=True)
        (d / "dep" / "deployment.yaml").write_text("name: t\n")
        (d / "guide.md").write_text("Guidance.\n")
    (d / "eval.toml").write_text(f'''schema = "okg-eval/1"
eval = "t"
deployment = "t"
owner = "test team"
changes_log = "CHANGES.md"

[golden_set]
loader = "golden"
path = "x.zip"

[answer]
system_prompt = "prompt.md"
okg_mode = "off"
leakage_guard = false

[spend]
ledger = "l.jsonl"
run_cap_usd = 1.0
run_reserve_usd = 0.5
score_budget_usd = 1.0

[variants.v]
description = "a test variant here"
arm = "okg-live"
{variant}''')
    return d / "eval.toml"


@pytest.mark.parametrize("variant, why", [
    ('okg_guidance = "guide.md"\n', "needs okg_deployment"),
    ('okg_deployment = "${HOME}/dep"\n', "no \\$\\{VAR\\}"),
    ('okg_deployment = 3\n', "must be a path"),
])
def test_bad_server_keys_are_refused(tmp_path, variant, why):
    with pytest.raises(SystemExit, match=why):
        eval_config.load(_cfg(tmp_path, variant))


def test_server_keys_resolve_against_the_config(tmp_path):
    cfg = eval_config.load(_cfg(tmp_path, 'okg_deployment = "dep"\nokg_guidance = "guide.md"\n')).with_variant("v")
    assert cfg.okg_server == {"okg_deployment": str(tmp_path / "ev" / "dep"),
                              "okg_guidance": str(tmp_path / "ev" / "guide.md")}
    assert eval_config.load(_cfg(tmp_path, 'judge = "after"\n')).with_variant("v").okg_server == {}


# ---- run.py --answerer: another model for one run ------------------------------------------------------------------

def test_answerer_override_replaces_the_model_and_is_recorded():
    argv, rec = eval_config.expand(["--config", str(CFG), "--variant", "paper-graph", "--answerer",
                                    "openai-direct/gpt-6.1-sol", "--run-id", "x"], "run", arm_info=run_mod._arm_info)
    assert _flag(argv, "--model") == "openai-direct/gpt-6.1-sol" and _flag(argv, "--effort") == "medium"
    assert "--answerer" not in argv and _flag(argv, "--run-id") == "x"
    assert rec["answerer_override"] == {"model": "openai-direct/gpt-6.1-sol", "reasoning_effort": "medium",
                                        "config_answerer": {"model": "openai-direct/gpt-6-luna",
                                                            "reasoning_effort": "medium"}}
    assert rec["settings"]["answerer"]["model"] == "openai-direct/gpt-6.1-sol"
    import scan_private
    assert scan_private.check_result({"run_record": {"eval_config": {"answerer_override": rec["answerer_override"]}}}) \
        == []
    argv, rec = eval_config.expand(["--config", str(CFG), "--variant", "paper-graph", "--answerer-effort=high"],
                                   "run", arm_info=run_mod._arm_info)
    assert _flag(argv, "--effort") == "high" and rec["answerer_override"]["model"] == "openai-direct/gpt-6-luna"


@pytest.mark.parametrize("extra, why", [
    (["--answerer", "openai-direct/gpt-6-luna"], "the config's own answerer"),
    (["--answerer", "a/b", "--answerer", "c/d"], "each be given once"),
    (["--answerer", " "], "need a value"),
    (["--model", "a/b"], "set by the config"),
])
def test_answerer_override_refusals(extra, why):
    with pytest.raises(SystemExit, match=why):
        eval_config.expand(["--config", str(CFG), "--variant", "paper-graph", *extra], "run",
                           arm_info=run_mod._arm_info)


def test_answerer_override_is_not_a_score_flag():
    argv, _ = eval_config.expand(["--config", str(CFG), "--variant", "paper-graph", "--answerer", "a/b"], "score")
    assert "--answerer" in argv  # left for score.py's own parser, which refuses it


# ---- the per-run deployment copy ----------------------------------------------------------------------------------


@pytest.mark.parametrize("text, why", [
    ("name: t\n", "no top-level `agent_surface:`"),
    ("agent_surface:\n  served: [a, b]\n", "no single plain"),
    ("agent_surface:\n  served:\n  - a b\n", "not a plain list"),
    ("agent_surface:\n  served:\n  instructions: x\n", "not a plain list"),
])
def test_set_served_refuses_a_shape_it_does_not_know(text, why):
    with pytest.raises(launch.Refused, match=why):
        launch.set_served(text, ["a"])


def test_prepare_deployment_refuses_guidance_without_an_instructions_file(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "deployment.yaml").write_text("name: t\nagent_surface:\n  served:\n  - a\n")
    (tmp_path / "g.md").write_text("x")
    with pytest.raises(launch.Refused, match="names no agent_surface.instructions"):
        launch.prepare_deployment(src, tmp_path / "out", ["a"], tmp_path / "g.md")
    rec = launch.prepare_deployment(src, tmp_path / "out", ["a", "b"], None)
    assert rec["instructions_file"] is None and (tmp_path / "out" / "t" / "deployment.yaml").read_text().endswith(
        "  - a\n  - b\n")


def test_okg_commit_of_reads_a_rev_file_beside_the_tree(tmp_path):
    (tmp_path / "src").mkdir()
    assert launch.okg_commit_of(str(tmp_path / "src"))[0] is None
    (tmp_path / "REV").write_text("0123456789abcdef0123456789abcdef01234567\n")
    rev, where = launch.okg_commit_of(str(tmp_path / "src"))
    assert rev == "0123456789abcdef0123456789abcdef01234567" and where.endswith("REV")


def test_served_dump_format_is_sorted_with_indent_1():
    """SERVED_PY writes the tool list sorted by name, with indent 1 and sorted keys, so its sha256 is stable and
    compares across runs."""
    rows = [{"name": "b", "description": "", "inputSchema": {"type": "object"}},
            {"name": "a", "description": "d", "inputSchema": {}}]
    want = json.dumps(sorted(rows, key=lambda r: r["name"]), indent=1, sort_keys=True)
    assert "json.dumps(rows, indent=1, sort_keys=True)" in launch.SERVED_PY
    assert "sorted(tools, key=lambda t: t.name)" in launch.SERVED_PY
    assert want.startswith('[\n {\n  "description": "d"')


def test_answerer_override_needs_a_variant():
    with pytest.raises(SystemExit, match="with no --variant"):
        eval_config.expand(["--config", str(CFG), "--answerer", "openai-direct/gpt-6.1-sol"], "run",
                           arm_info=run_mod._arm_info)


def test_absolute_server_paths_and_escaping_instructions_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="must be a path relative"):
        eval_config.load(_cfg(tmp_path, f'okg_deployment = "{tmp_path}/ev/dep"\n'))
    src = tmp_path / "src"
    src.mkdir()
    (src / "deployment.yaml").write_text("name: t\nagent_surface:\n  served:\n  - a\n  instructions: /etc/x\n")
    with pytest.raises(launch.Refused, match="not a file inside the deployment folder"):
        launch.prepare_deployment(src, tmp_path / "out", ["a"], None)
