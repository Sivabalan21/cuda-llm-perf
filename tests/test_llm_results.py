"""Tests for llm/retrieve.py and eval/llm_results.py (no network)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "harness"))
import llm_results as LR  # noqa: E402
from llm import retrieve as RT  # noqa: E402
from llm import run_llm as R  # noqa: E402
import build as B  # noqa: E402


def test_device_code_extracts_kernels_only():
    src = ('#include <x>\nint host(){return 1;}\n__device__ float sq(float x){ if (x) { return x*x; } return 0; }\n'
           '__constant__ float c[4];\n__global__ void k(float* a){ a[0] = sq(a[0]); }\nint main(){ k<<<1,1>>>(0); }\n')
    d = RT.device_code(src)
    assert "sq(float x)" in d and "void k(" in d and "host" not in d and "main" not in d and "__constant__" not in d


@pytest.fixture(scope="module")
def folds():
    if not (ROOT / "data" / "splits.json").exists():
        pytest.skip("no splits")
    return RT.kernel_folds()


def test_neighbors_come_from_other_folds_only(folds):
    for name in B.kernel_names():
        nb = RT.neighbors(name, k=3)
        assert len(nb) == 3 and name not in nb
        assert all(folds[n] != folds[name] for n in nb), name


def test_fewshot_prompt_shows_neighbors_with_runtimes(folds):
    ctx = R.build_context("direct_fewshot", "hb_softmax", shots=2)
    _, prompt = R.render("direct_fewshot", ctx)
    assert prompt.count("## Reference program") == 2 and "measured runtime (us)" in prompt
    assert len(ctx["example_names"]) == 2 and "hb_softmax" not in ctx["example_names"]
    assert prompt.count("## Program to predict") == 1


def _sample(kernel, s, preds, status="ok", cfg="m", strategy="direct_zero"):
    return {"model_cfg": cfg, "strategy": strategy, "kernel": kernel, "sample": s, "status": status,
            "pred_log10_us": {f"{n}|{b}": v for (n, b), v in preds.items()},
            "interval_log10_us": {f"{n}|{b}": [v - 0.5, v + 0.5] for (n, b), v in preds.items()}}


def test_predictions_median_and_last_record_wins(tmp_path):
    p = tmp_path / "s.jsonl"
    recs = [_sample("k", 0, {(10, 64): 1.0}), _sample("k", 1, {(10, 64): 2.0}), _sample("k", 2, {(10, 64): 9.0}),
            _sample("k", 2, {(10, 64): 3.0})]                    # re-run of sample 2 replaces the first one
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    ss = LR.load_samples(p)
    assert len(ss) == 3
    df = LR.predictions(ss)
    assert df.iloc[0].pred_us == pytest.approx(100.0) and df.iloc[0].k == 3
    assert df.iloc[0].lo_us == pytest.approx(10 ** 1.5)
    assert LR.predictions(ss, max_samples=1).iloc[0].pred_us == pytest.approx(10.0)


def test_answer_quality():
    q = LR.answer_quality([{"status": "ok"}, {"status": "ok"}, {"status": "incomplete"}, {"status": "ok"}])
    assert q == {"samples": 4, "share_ok": 0.75, "share_incomplete": 0.25}
