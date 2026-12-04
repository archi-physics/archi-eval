"""The eval config's answer keys: [golden_set] answer_keys and [judge] answer_key, checked when the config loads
(score.py --config --answer-key picks another listed key). Synthetic configs only."""
from __future__ import annotations

from pathlib import Path

import pytest

import eval_config as ec
from test_eval_config import ARMS, BASE, env, write  # noqa: F401  (env is a fixture)

KEYS = ('answer_keys = {a = {path = "${T_GOLD}", sha256 = "%s"}, b = {path = "${T_GOLD}", sha256 = "%s"}}\n'
        % ("a" * 64, "b" * 64))
FACTS = ('facts = {name = "luna", backend = "openai-direct", model = "gpt-6-luna", reasoning_effort = "xhigh", '
         'max_tokens = 32000, passes = 2}\n')


def _cfg(golden_extra: str = "", judge_extra: str | None = 'answer_key = "b"\n') -> str:
    text = BASE.replace('path = "${T_GOLD}"\n', 'path = "${T_GOLD}"\n' + golden_extra, 1) + ARMS
    if judge_extra is not None:
        text += "\n[judge]\n" + FACTS + judge_extra
    return text


@pytest.mark.parametrize("golden_extra, judge_extra, match", [
    (KEYS, "", "go together"),
    ("", 'answer_key = "b"\n', "go together"),
    (KEYS, None, "go together"),
    (KEYS, 'answer_key = "c"\n', "not one of"),
    ('answer_keys = {a = {path = "x", sha256 = "abc"}}\n', 'answer_key = "a"\n', "64 lower-case hex"),
    ('answer_keys = {a = {path = "x"}}\n', 'answer_key = "a"\n', "missing key"),
    ('answer_keys = {a = {path = "x", sha256 = "%s", note = "n"}}\n' % ("a" * 64), 'answer_key = "a"\n', "unknown key"),
    ('answer_keys = {a = {path = "x", sha256 = "%s"}, b = {path = "y", sha256 = "%s"}}\n' % ("a" * 64, "a" * 64),
     'answer_key = "a"\n', "same sha256"),
    ('sha256 = "%s"\n' % ("c" * 64) + KEYS, 'answer_key = "a"\n', "none of the answer_keys"),
])
def test_bad_answer_keys_are_refused(env, golden_extra, judge_extra, match):
    with pytest.raises(SystemExit, match=match):
        ec.load(write(env, _cfg(golden_extra, judge_extra)))


def test_a_config_without_answer_keys_is_unchanged(env):
    cfg = ec.load(write(env, _cfg(judge_extra="")))
    assert cfg.answer_key is None
    argv, rec = ec.expand(["--config", write(env, _cfg(judge_extra=""))], "score")
    assert Path(argv[argv.index("--bundle") + 1]) == env["gold"] and "answer_key" not in rec
    with pytest.raises(SystemExit, match="lists no answer keys"):
        ec.expand(["--config", write(env, _cfg(judge_extra="")), "--answer-key", "v0"], "score")
