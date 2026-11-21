"""Tests for llm/ (no network: mock client and canned provider responses)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "harness"))
from llm import clients as CL  # noqa: E402
from llm import context as CX  # noqa: E402
from llm import parse as P  # noqa: E402
from llm import run_llm as R  # noqa: E402
from llm import store as ST  # noqa: E402
import build as B  # noqa: E402


# ---------------------------------------------------------------- cache / ledger
def test_cache_key_sensitivity():
    k = ST.cache_key("m", "sys", "prompt", 0, {"t": 1})
    assert k == ST.cache_key("m", "sys", "prompt", 0, {"t": 1})
    others = [ST.cache_key("m2", "sys", "prompt", 0, {"t": 1}), ST.cache_key("m", "sys", "prompt!", 0, {"t": 1}),
              ST.cache_key("m", "sys", "prompt", 1, {"t": 1}), ST.cache_key("m", "sys", "prompt", 0, {"t": 2}),
              ST.cache_key("m", "sys2", "prompt", 0, {"t": 1})]
    assert len({k, *others}) == 6


def test_cache_roundtrip_dedups_prompt(tmp_path):
    c = ST.Cache(tmp_path)
    req = {"model_id": "a/b", "system": "s", "prompt": "P" * 1000, "sample": 0, "params": {}}
    c.put("a/b", "k1", req, {"text": "{}"})
    c.put("a/b", "k2", {**req, "sample": 1}, {"text": "{}"})
    assert c.get("a/b", "k1")["response"]["text"] == "{}" and c.get("a/b", "nope") is None
    assert len(list((tmp_path / "prompts").iterdir())) == 1
    assert c.prompt(c.get("a/b", "k2")["request"]["prompt_sha256"]) == "P" * 1000


def test_cost_and_budget_guard(tmp_path):
    led = ST.Ledger(tmp_path / "l.jsonl")
    paid = {"model_id": "x", "billing": "paid", "price_in_per_m": 4.0, "price_out_per_m": 20.0}
    assert ST.cost_usd(paid, 1_000_000, 100_000) == pytest.approx(6.0)
    with pytest.raises(ST.BudgetError):
        led.check(paid, 0.1, allow_spend=False, budget=10)
    led.check(paid, 0.1, allow_spend=True, budget=10)
    led.add(model="x", cost_usd=9.95, billed=True)
    led.add(model="y", cost_usd=50.0, billed=False)                 # free tier: nominal, not counted
    assert led.billed_total() == pytest.approx(9.95)
    with pytest.raises(ST.BudgetError):
        led.check(paid, 0.1, allow_spend=True, budget=10)
    free = {"model_id": "g", "billing": "free_tier", "price_in_per_m": None, "price_out_per_m": None}
    led.check(free, None, allow_spend=False, budget=0)               # free models never blocked
    with pytest.raises(ST.BudgetError):
        led.check({**paid, "price_in_per_m": None}, None, allow_spend=True, budget=100)


def test_models_yaml_pins_versions_and_billing():
    for name, cfg in CL.load_models().items():
        assert cfg["billing"] in {"free_tier", "paid", "rental"} and cfg["provider"] in CL.PROVIDERS
        assert "latest" not in cfg["model_id"]
        if cfg["billing"] == "paid":
            assert cfg["price_in_per_m"] is not None and cfg["price_out_per_m"] is not None


def test_run_one_uses_cache_and_ledger(tmp_path, monkeypatch):
    cfg = {"provider": "mock", "model_id": "mock-1", "billing": "free_tier", "price_in_per_m": 1.0,
           "price_out_per_m": 1.0}
    client = CL.MockClient(cfg, lambda s, p: '{"predictions": []}')
    led, cache = ST.Ledger(tmp_path / "l.jsonl"), ST.Cache(tmp_path / "c")
    args = type("A", (), {"assume_output_tokens": 10, "allow_spend": False, "budget": 0})()
    r1, c1 = R.run_one(cfg, client, led, cache, "sys", "prompt", 0, args, {"kernel": "k"})
    r2, c2 = R.run_one(cfg, client, led, cache, "sys", "prompt", 0, args, {"kernel": "k"})
    r3, c3 = R.run_one(cfg, client, led, cache, "sys", "prompt", 1, args, {"kernel": "k"})
    assert (c1, c2, c3) == (False, True, False) and client.calls == 2 and r1["text"] == r2["text"]
    recs = led.records()
    assert len(recs) == 3 and recs[1]["cached"] and recs[0]["cost_usd"] > 0


def test_paid_model_blocked_without_allow_spend(tmp_path):
    cfg = {"provider": "mock", "model_id": "mock-paid", "billing": "paid", "price_in_per_m": 1.0,
           "price_out_per_m": 1.0}
    client = CL.MockClient(cfg)
    args = type("A", (), {"assume_output_tokens": 10, "allow_spend": False, "budget": 100})()
    with pytest.raises(ST.BudgetError):
        R.run_one(cfg, client, ST.Ledger(tmp_path / "l"), ST.Cache(tmp_path / "c"), "s", "p", 0, args, {})
    assert client.calls == 0


def test_retries_then_succeeds():
    class Flaky:
        n = 0

        def complete(self, system, prompt, json_mode=True):
            Flaky.n += 1
            if Flaky.n < 3:
                raise CL.RetryableError("429", wait_s=0)
            return CL.LLMResponse(text="ok")
    waits = []
    assert CL.call_with_retries(Flaky(), "s", "p", sleep=waits.append).text == "ok" and len(waits) == 2


def test_load_env_never_overrides(tmp_path, monkeypatch):
    p = tmp_path / ".env"
    p.write_text("FOO_TEST_KEY=abc\n# comment\nBAR_TEST_KEY='x y'\n")
    monkeypatch.setenv("FOO_TEST_KEY", "already")
    monkeypatch.delenv("BAR_TEST_KEY", raising=False)
    CL.load_env(p)
    import os
    assert os.environ["FOO_TEST_KEY"] == "already" and os.environ["BAR_TEST_KEY"] == "x y"


# ---------------------------------------------------------------- provider response parsing
def test_parse_gemini_separates_thoughts():
    js = {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": '{"a": 1}'}]},
                          "finishReason": "STOP"}],
          "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20, "thoughtsTokenCount": 50},
          "modelVersion": "gemini-x-001"}
    r = CL.parse_gemini(js)
    assert r.text == '{"a": 1}' and r.reasoning == "thinking..." and r.input_tokens == 100
    assert r.output_tokens == 70 and r.reasoning_tokens == 50 and r.model_version == "gemini-x-001"
    with pytest.raises(CL.LLMError):
        CL.parse_gemini({"promptFeedback": {"blockReason": "SAFETY"}})


def test_parse_openai_compat():
    js = {"model": "Q", "choices": [{"message": {"content": "{}", "reasoning_content": "hmm"},
                                     "finish_reason": "stop"}],
          "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    r = CL.parse_openai_compat(js)
    assert (r.text, r.reasoning, r.input_tokens, r.output_tokens) == ("{}", "hmm", 10, 5)


# ---------------------------------------------------------------- context / leak control
def test_strip_comments_keeps_strings():
    src = 'int a = 1; // c1\nconst char* s = "http://x /* not a comment */";\n/* multi\nline */ char c = \'/\';\n'
    out = CX.strip_comments(src)
    assert "c1" not in out and "multi" not in out and "http://x /* not a comment */" in out and "'/'" in out
    assert out.count("\n") == src.count("\n")


@pytest.fixture(scope="module")
def all_contexts():
    if not CX.DATASET.exists():
        pytest.skip("no dataset")
    return {n: CX.context(n) for n in B.kernel_names()}


def test_sources_have_no_comments_or_origin(all_contexts):
    for name, ctx in all_contexts.items():
        src = ctx["source"]
        assert "__global__" in src, name
        for bad in ("Origin:", "HeCBench", "cuda-samples", "Copyright", "own_coursework", "/*"):
            assert bad not in src, (name, bad)
        allowed = {"// timing harness (see above)"}
        for ln in src.splitlines():
            if "//" in ln and not any(a in ln for a in allowed) and not ln.strip().startswith("// ----"):
                # a '//' may only remain inside a string literal
                assert '"' in ln, (name, ln)


def test_prompts_render_and_list_every_config(all_contexts):
    import pandas as pd
    labels = pd.read_csv(CX.DATASET, usecols=["kernel", "label_us"])
    for strategy in R.STRATEGIES:
        for name, ctx in list(all_contexts.items())[:: 5]:
            if strategy == "direct_fewshot":
                ctx = R.build_context(strategy, name)
            system, prompt = R.render(strategy, ctx)
            assert "{{" not in prompt and ctx["n_meaning"] in prompt
            if strategy.startswith("direct"):
                assert prompt.count("\n| ") >= len(ctx["configs"])
            m = CX.meta(name)
            for col in ("label", "ncu", "bound_expected", f"access_pattern: {m['access_pattern']}",
                        f"bound_expected: {m['bound_expected']}", m.get("notes", "@@")[:40]):
                assert col not in prompt, (strategy, name, col)
    # no measured runtime appears verbatim (to 2 decimals) in a prompt
    ctx = all_contexts["vec_div"]
    _, prompt = R.render("direct_cot", ctx)
    for v in labels[labels.kernel == "vec_div"]["label_us"]:
        assert f"{v:.2f}" not in prompt


# ---------------------------------------------------------------- answers
def test_extract_json_variants():
    assert P.extract_json('{"a": 1}') == {"a": 1}
    assert P.extract_json('Sure!\n```json\n{"a": 2}\n```\nDone') == {"a": 2}
    assert P.extract_json('noise {"a": {"b": 3}} trailing') == {"a": {"b": 3}}
    with pytest.raises(ValueError):
        P.extract_json("no json here")
    got = P.extract_json('{"analysis": "cost \\alpha n, \\\\\\ln(n), C:\\dir", "x": "a\\"b", "y": 1}')
    assert got["analysis"] == "cost \\alpha n, \\\\ln(n), C:\\dir" and got["x"] == 'a"b' and got["y"] == 1


def test_validate_direct():
    cfgs = [(1000, 64, 16), (1000, 128, 8)]
    obj = {"predictions": [{"n": 1000, "block": 64, "log10_runtime_us": 1.5, "log10_low_us": 1, "log10_high_us": 2},
                           {"n": 1000, "block": 128, "log10_runtime_us": 1.4}]}
    pred, interval, probs = P.validate_direct(obj, cfgs)
    assert pred == {(1000, 64): 1.5, (1000, 128): 1.4} and interval == {(1000, 64): (1, 2)}
    assert probs == ["(1000, 128): no interval"]
    obj["predictions"][1]["log10_runtime_us"] = 99
    pred, _, probs = P.validate_direct(obj, cfgs)
    assert len(pred) == 1 and any("out of range" in p for p in probs) and any("missing" in p for p in probs)
    assert P.validate_direct({"x": 1}, cfgs)[2] == ["no 'predictions' list"]


@pytest.mark.parametrize("expr,n,block,want", [
    ("2*n", 10, 64, 20), ("n**2 + 3*n", 4, 64, 28), ("n^2", 3, 64, 9), ("ceil(n/block)*block", 100, 64, 128),
    ("log2(n)*n", 8, 64, 24), ("max(n, block)", 10, 64, 64), ("min(n,block)/2", 10, 64, 5), ("1e3", 1, 1, 1000),
    ("sqrt(n)", 16, 1, 4), ("floor(n/3)", 10, 1, 3), (12, 1, 1, 12)])
def test_safe_formula_ok(expr, n, block, want):
    assert P.eval_formula(P.safe_formula(expr), n, block) == pytest.approx(want)


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo hi')", "n.__class__", "open('x')", "lambda: 1", "n if n else 1",
    "exec('1')", "[n]", "n; 1", "x*n", "N*2", "n(2)", "'n'", "0x10", "1j*n", "eval('n')", "", "n" * 500,
    "sympy.S(1)", "n @ n", "n % 2", "True", None, True, "Symbol('n')"])
def test_safe_formula_rejects(expr):
    with pytest.raises(P.FormulaError):
        P.safe_formula(expr)


def test_validate_hybrid():
    good = {"fp32_flops": "2*n", "fp64_flops": "0", "int_ops": "10*n", "dram_bytes_read": "8*n",
            "dram_bytes_written": "4*n", "launches": "1", "syncs_per_block": "0", "access_pattern": "coalesced",
            "uses_atomics": "none", "reuse_notes": "none", "checklist": {"fma_counted_as_2": True}}
    out, probs = P.validate_hybrid(good, [(100, 64, 2)])
    assert probs == [] and P.eval_formula(out["dram_bytes_read"], 100, 64) == 800
    bad = {**good, "int_ops": "__import__('os')", "access_pattern": "weird", "fp32_flops": "-n"}
    del bad["launches"]
    _, probs = P.validate_hybrid(bad, [(100, 64, 2)])
    assert any(p.startswith("int_ops:") for p in probs) and "missing launches" in probs
    assert any("negative" in p for p in probs) and any("access_pattern" in p for p in probs)
    st = R.parse_answer("hybrid_extract", json.dumps(bad), [(100, 64, 2)])
    assert st["status"] == "invalid"
    assert R.parse_answer("hybrid_extract", json.dumps(good), [(100, 64, 2)])["status"] == "ok"


def test_call_deadline_and_network_errors_retry():
    import threading
    import requests
    stop = threading.Event()

    class Stalls:                              # first call hangs, second succeeds
        calls = 0

        def complete(self, system, prompt, json_mode=True):
            Stalls.calls += 1
            if Stalls.calls == 1:
                stop.wait(5)
            return CL.LLMResponse(text="ok")

    waits = []
    r = CL.call_with_retries(Stalls(), "s", "p", sleep=waits.append, deadline_s=0.2, log=None)
    stop.set()
    assert r.text == "ok" and len(waits) == 1

    class NetFail:
        calls = 0

        def complete(self, system, prompt, json_mode=True):
            NetFail.calls += 1
            if NetFail.calls == 1:
                raise requests.exceptions.ConnectionError("dns")
            return CL.LLMResponse(text="ok")

    waits = []
    assert CL.call_with_retries(NetFail(), "s", "p", sleep=waits.append, log=None).text == "ok" and len(waits) == 1

    class Huge:                                # server asks for an hour: capped
        calls = 0

        def complete(self, system, prompt, json_mode=True):
            Huge.calls += 1
            if Huge.calls == 1:
                raise CL.RetryableError("429", wait_s=3600)
            return CL.LLMResponse(text="ok")

    waits = []
    CL.call_with_retries(Huge(), "s", "p", sleep=waits.append, log=None)
    assert waits == [CL.MAX_WAIT_S]


def test_gemini_daily_quota_is_not_retried(monkeypatch):
    class Resp:
        status_code, text = 429, "quota"

        def json(self):
            return {"error": {"details": [
                {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
                    {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "500"}]},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "17917s"}]}}

    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(CL.requests, "post", lambda *a, **k: Resp())
    waits = []
    with pytest.raises(CL.DailyQuotaError):
        CL.call_with_retries(CL.GeminiClient({"model_id": "m"}), "s", "p", sleep=waits.append, log=None)
    assert waits == []


def test_gemini_key_env_per_model(monkeypatch):
    seen = {}

    class Resp:
        status_code = 200

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "{}"}]}, "finishReason": "STOP"}]}

    def post(url, json=None, timeout=None, headers=None):
        seen["key"] = headers["x-goog-api-key"]
        return Resp()

    monkeypatch.setenv("GEMINI_API_KEY", "free")
    monkeypatch.setenv("OTHER_KEY", "other")
    monkeypatch.setattr(CL.requests, "post", post)
    CL.GeminiClient({"model_id": "m"}).complete("s", "p")
    assert seen["key"] == "free"
    CL.GeminiClient({"model_id": "m", "api_key_env": "OTHER_KEY"}).complete("s", "p")
    assert seen["key"] == "other"
