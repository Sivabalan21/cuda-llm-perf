"""Tests for models/baselines.py (no GPU, synthetic rows + leakage checks on the real splits)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "eval"))
import baselines as BL  # noqa: E402
import splits as S  # noqa: E402

C = BL.C


def rows(**cols):
    n = len(next(iter(cols.values())))
    base = {"fp32_flops": [0.0] * n, "fp64_flops": [0.0] * n, "dram_bytes": [0.0] * n, "int_inst": [0.0] * n,
            "waves_calc": [10.0] * n, "occupancy_calc": [1.0] * n}
    base.update(cols)
    return pd.DataFrame(base)


def test_b1_memory_bound_cold_and_batched():
    big = rows(dram_bytes=[C["bw"] * 100e-6])                    # 100 us of DRAM traffic
    assert BL.b1(None, big)[0] == pytest.approx(100 + C["over_cold"])
    small = rows(dram_bytes=[C["bw"] * 1e-6])                    # 1 us: would be labelled in batched mode
    assert BL.b1(None, small)[0] == pytest.approx(1 + C["over_batched"])


def test_b1_takes_max_of_compute_and_memory():
    d = rows(fp32_flops=[C["p32"] * 200e-6], fp64_flops=[C["p64"] * 50e-6], dram_bytes=[C["bw"] * 100e-6])
    assert BL.b1(None, d)[0] == pytest.approx(250 + C["over_cold"])


def test_tail_factor():
    assert BL.tail_factor(np.array([1.0, 1.5, 0.25, 10.0, np.nan])).tolist() == [1.0, pytest.approx(4 / 3), 4.0,
                                                                                  1.0, 1.0]


def test_b2_recovers_known_parameters():
    rng = np.random.default_rng(0)
    n = 300
    d = rows(fp32_flops=10 ** rng.uniform(6, 11, n), dram_bytes=10 ** rng.uniform(5, 10, n),
             int_inst=10 ** rng.uniform(5, 10, n), waves_calc=10 ** rng.uniform(-1, 2, n),
             occupancy_calc=rng.choice([0.125, 0.25, 0.5, 1.0], n))
    true = np.array([np.log(0.6), np.log(0.9), np.log(0.3), 3.0, 0.4])
    d["label_us"] = BL.b2_model(true, BL._b2_terms(d))
    got = BL.b2_fit(d)
    assert np.exp(got[:3]) == pytest.approx(np.exp(true[:3]), rel=0.05)
    assert got[3] == pytest.approx(3.0, abs=0.2) and got[4] == pytest.approx(0.4, abs=0.03)


def test_b5_power_law_is_exact():
    tr = pd.DataFrame({"kernel": "k", "block": 256, "n": [1e3, 1e4, 1e5, 1e6], "label_us": [1, 4, 16, 64]})
    te = pd.DataFrame({"kernel": ["k", "k"], "block": [256, 256], "n": [1e7, 1e8]})
    assert BL.b5(tr, te) == pytest.approx([256, 1024])


def test_b5_falls_back_to_other_blocks():
    tr = pd.DataFrame({"kernel": "k", "block": [64, 64, 128, 128], "n": [10, 100, 10, 100],
                       "label_us": [1.0, 10.0, 3.0, 30.0]})
    te = pd.DataFrame({"kernel": ["k"], "block": [1024], "n": [1000]})
    assert BL.b5(tr, te)[0] == pytest.approx(200.0)               # median curve 2 -> 20 -> 200


def test_b0_fallbacks():
    tr = pd.DataFrame({"size_idx": [0, 0, 1], "block": [64, 128, 64], "label_us": [1.0, 3.0, 10.0]})
    te = pd.DataFrame({"size_idx": [0, 1, 5], "block": [128, 1024, 64]})
    assert BL.b0(tr, te).tolist() == [3.0, 10.0, 5.5]             # exact; same size; same block


# ---------------------------------------------------------------- leakage on the real splits
@pytest.fixture(scope="module")
def real():
    if not S.DATASET.exists() or not S.SPLITS.exists():
        pytest.skip("no dataset/splits yet")
    return pd.read_csv(S.DATASET), S.load()


@pytest.mark.parametrize("split", ["group_kfold", "novel", "size_extrap"])
def test_training_rows_never_overlap_test_rows(real, split):
    df, sp = real
    seen = []

    def spy(train, test):
        assert not set(S.row_ids(train)) & set(S.row_ids(test))
        assert (train["status"] == "ok").all()
        if split in ("group_kfold", "novel"):
            assert not set(train["kernel"]) & set(test["kernel"])
        if split == "group_kfold":
            assert not set(train["group"]) & set(test["group"])
        seen.append(len(test))
        return np.ones(len(test))

    out = BL.predict_split(df, sp[split], {"spy": spy})
    assert sum(seen) == len(out) == sum(1 for f in sp[split].values() if f >= 0)
    assert out["spy"].notna().all()


def test_b1_on_real_data_is_finite(real):
    df, _ = real
    p = BL.b1(None, df)
    assert np.isfinite(p).all() and (p > 0).all()
