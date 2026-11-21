"""Step 14: hybrid features and the feature-vs-ncu check."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
import hybrid as H  # noqa: E402

ANS = {"fp32_flops": "2*n", "fp64_flops": "0", "int_ops": "10*n", "dram_bytes_read": "8*n",
       "dram_bytes_written": "4*n", "launches": "1", "syncs_per_block": "0", "access_pattern": "coalesced"}


def _df():
    return pd.DataFrame({"kernel": ["k"] * 2, "n": [1000, 4000], "block": [128, 256]})


def test_features_median_over_samples_and_bad_formulas():
    s = [{"kernel": "k", "sample": 0, "answer": dict(ANS)},
         {"kernel": "k", "sample": 1, "answer": {**ANS, "fp32_flops": "4*n"}},
         {"kernel": "k", "sample": 2, "answer": {**ANS, "fp32_flops": "__import__('os')"}}]   # rejected, not evaluated
    f = H.features(s, _df()).set_index("n")
    assert f.loc[1000, "llm_fp32_flops"] == 3000          # median of 2000 and 4000; the bad formula is skipped
    assert f.loc[4000, "llm_dram_bytes"] == 48000 and f.loc[1000, "llm_k"] == 3


def test_missing_kernel_gives_nan_not_a_guess():
    f = H.features([], _df())
    assert f["llm_fp32_flops"].isna().all()
    assert np.isnan(H.h1(None, f.assign(**{c: f[c] for c in f})).astype(float)).all()


def test_feature_error_exact_and_2x():
    d = pd.DataFrame({"kernel": ["a", "b"], "ncu_status": ["ok", "ok"],
                      "llm_fp32_flops": [100.0, 400.0], "llm_fp64_flops": [0.0, 0.0], "fp32_flops": [100.0, 100.0],
                      "fp64_flops": [0.0, 0.0], "llm_dram_read_bytes": [8.0, 8.0], "dram_read_bytes": [8.0, 8.0],
                      "llm_dram_write_bytes": [0.0, 4.0], "dram_write_bytes": [0.0, 4.0],
                      "llm_dram_bytes": [8.0, 12.0], "dram_bytes": [8.0, 12.0], "llm_int_inst": [1.0, 1.0],
                      "int_inst": [1.0, 1.0]})
    s, per_k = H.feature_error(d)
    f = s["flops (fp32 + fp64)"]
    assert f["rows"] == 2 and math.isclose(f["within_2x"], 0.5) and math.isclose(per_k.loc["b", "flops (fp32 + fp64)"],
                                                                                   math.log10(4))
    assert s["dram write bytes"]["rows"] == 1 and s["dram bytes"]["median_abs_log10"] == 0
