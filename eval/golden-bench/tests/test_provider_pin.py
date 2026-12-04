"""`--provider` pins one OpenRouter endpoint for the answering model."""
import asyncio
import json
import types

import httpx
import pytest

import llm
import run


def _chat(tmp_path, provider, served="DeepInfra"):
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"provider": served, "choices": [{"message": {"content": "{}"}}],
                                         "usage": {"cost": 0.001}})

    (tmp_path / "key").write_text("k")
    ledger = llm.Ledger(tmp_path / "l.jsonl", 1.0, 0.0, "r")
    c = llm.Client(str(tmp_path / "key"), ledger, model="qwen/qwen3.8-27b", provider=provider)
    c._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(c.chat([{"role": "user", "content": "x"}], purpose="answer", qid="q"))
    rows = [json.loads(l) for l in (tmp_path / "l.jsonl").read_text().splitlines()]
    return seen["body"], rows


def test_pinned_provider_sends_one_endpoint_without_fallback(tmp_path):
    body, rows = _chat(tmp_path, "deepinfra/bf16")
    assert body["provider"] == {"order": ["deepinfra/bf16"], "allow_fallbacks": False, "require_parameters": True}
    assert rows[-1]["provider"] == "DeepInfra"


def test_no_provider_leaves_request_and_ledger_unchanged(tmp_path):
    body, rows = _chat(tmp_path, None)
    assert "provider" not in body
    assert "provider" not in rows[-1]


def test_answerer_identity_names_the_provider_only_when_set():
    a = types.SimpleNamespace(model="qwen/qwen3.8-27b", effort="high", provider="deepinfra/bf16")
    assert run.answerer_identity(a)["provider"] == "deepinfra/bf16"
    assert "provider" not in run.answerer_identity(types.SimpleNamespace(model="m", effort="high", provider=None))


# ---- refusals at the command line, the allow-list, a whole run, resume ---------------------------------------

from test_eval_standard import BASE_ARGS, FakeLLM, _cases, _patch_run, _q, _run  # noqa: E402

import scan_private  # noqa: E402


def _parse(tmp_path, *extra):
    return run._args([x.replace("PRIV", str(tmp_path)) for x in BASE_ARGS] + list(extra))


@pytest.mark.parametrize("extra, match", [
    (["--provider", ""], "it is empty"),
    (["--provider", "deepinfra/bf16", "--backend", "pi"], "does not reach"),
])
def test_provider_refused_where_it_cannot_apply(tmp_path, capsys, extra, match):
    with pytest.raises(SystemExit):
        _parse(tmp_path, *extra)
    assert match in capsys.readouterr().err


def test_provider_parses_for_the_harness_and_defaults_to_none(tmp_path):
    assert _parse(tmp_path).provider is None
    a = _parse(tmp_path, "--model", "qwen/qwen3.8-27b", "--provider", "deepinfra/bf16")
    assert run.answerer_identity(a) == {"model": "qwen/qwen3.8-27b", "reasoning_effort": "medium",
                                        "provider": "deepinfra/bf16"}


def test_allow_list_accepts_the_provider_key():
    assert scan_private.check_result({"provider": "deepinfra/bf16",
                                      "answerer": {"model": "qwen/qwen3.8-27b", "provider": "deepinfra/bf16"}}) == []


def _pinned_run(monkeypatch, tmp_path, *extra):
    _cases(monkeypatch, [_q("q1")])
    fake = FakeLLM(lambda f, qid, m, t, tc: {"role": "assistant", "content": "a"})
    _patch_run(monkeypatch, tmp_path, fake)
    made = []

    def client(*_a, **k):
        made.append(k)
        return fake

    monkeypatch.setattr(run.llm, "Client", client)
    return _run(tmp_path, "--model", "qwen/qwen3.8-27b", *extra), made


def test_whole_run_pins_the_answerer_only_and_records_it(tmp_path, monkeypatch):
    res, made = _pinned_run(monkeypatch, tmp_path, "--provider", "deepinfra/bf16")
    # same model and effort as the judge, yet the judge gets its own unpinned client
    assert [(k["model"], k.get("provider")) for k in made] == [("qwen/qwen3.8-27b", "deepinfra/bf16"),
                                                               ("qwen/qwen3.8-27b", None)]
    assert res["provider"] == "deepinfra/bf16"
    assert res["run_record"]["answerer"]["provider"] == "deepinfra/bf16"
    assert scan_private.check_result({"provider": res["provider"],
                                      "run_record": {"answerer": res["run_record"]["answerer"]}}) == []
    recs = [json.loads(x) for x in (tmp_path / "priv" / "r1" / "records.jsonl").read_text().splitlines()]
    assert recs and all(r["answerer"]["provider"] == "deepinfra/bf16" for r in recs)
    # resuming the pinned records without the pin, or with another provider, is refused
    for extra in ([], ["--provider", "novita/fp8"]):
        with pytest.raises(SystemExit, match="other answerer settings"):
            _pinned_run(monkeypatch, tmp_path, *extra)


def test_whole_run_without_provider_is_unchanged(tmp_path, monkeypatch):
    res, made = _pinned_run(monkeypatch, tmp_path)
    assert [(k["model"], k.get("provider")) for k in made] == [("qwen/qwen3.8-27b", None)]  # the judge shares it
    assert "provider" not in res and "provider" not in res["run_record"]["answerer"]
    recs = [json.loads(x) for x in (tmp_path / "priv" / "r1" / "records.jsonl").read_text().splitlines()]
    assert recs and all("provider" not in r["answerer"] for r in recs)
