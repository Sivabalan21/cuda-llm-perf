"""Tests for eval/metrics.py and eval/splits.py (no GPU)."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import metrics as M  # noqa: E402
import splits as S  # noqa: E402


def toy():
    """2 kernels x 2 sizes x 3 blocks, all ok, labels >= 10 us."""
    rows = []
    for k, base in (("a", 10.0), ("b", 100.0)):
        for n, scale in ((1000, 1.0), (4000, 4.0)):
            for b, f in ((64, 1.5), (256, 1.0), (1024, 2.0)):        # block 256 is the best
                rows.append({"kernel": k, "n": n, "block": b, "status": "ok", "label_us": base * scale * f})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- pointwise
def test_perfect_prediction():
    r = M.pointwise([1, 10, 100], [1, 10, 100])
    assert r["median_abs_log10"] == 0 and r["gm_ratio"] == 1 and r["mdape"] == 0
    assert r["within_10"] == r["within_2x"] == 1 and r["coverage"] == 1


def test_factor_two_overprediction():
    r = M.pointwise([2, 20, 200, 2000], [1, 10, 100, 1000])
    assert r["median_abs_log10"] == pytest.approx(math.log10(2))
    assert r["bias_log10"] == pytest.approx(math.log10(2))
    assert r["gm_ratio"] == pytest.approx(2)
    assert r["mdape"] == pytest.approx(100) and r["mape"] == pytest.approx(100)
    assert r["within_50"] == 0 and r["within_2x"] == 1          # exactly 2x counts as within 2x


def test_log_error_is_symmetric_but_ape_is_not():
    over, under = M.pointwise([20], [10]), M.pointwise([5], [10])
    assert over["median_abs_log10"] == pytest.approx(under["median_abs_log10"])
    assert over["mdape"] == 100 and under["mdape"] == 50
    assert under["bias_log10"] < 0 < over["bias_log10"]


def test_within_thresholds():
    r = M.pointwise([1.05, 1.2, 1.4, 1.9, 3.0], [1, 1, 1, 1, 1])
    assert r["within_10"] == 0.2 and r["within_25"] == 0.4 and r["within_50"] == 0.6 and r["within_2x"] == 0.8


def test_missing_predictions_are_reported_not_scored():
    r = M.pointwise([np.nan, -1, 0, 10], [10, 10, 10, 10])
    assert r["missing"] == 3 and r["coverage"] == 0.25 and r["median_abs_log10"] == 0


# ---------------------------------------------------------------- ranks
def test_rank_perfect_and_reversed():
    df = toy()
    df["pred_us"] = df["label_us"] * 3                    # wrong scale, right order
    rs = M.rank_summary(df)
    assert rs["spearman_median"] == pytest.approx(1) and rs["kendall_median"] == pytest.approx(1)
    df["pred_us"] = 1 / df["label_us"]
    rs = M.rank_summary(df)
    assert rs["spearman_median"] == pytest.approx(-1) and rs["kendall_median"] == pytest.approx(-1)


def test_rank_constant_prediction_is_nan_and_counted():
    df = toy()
    df["pred_us"] = np.where(df["kernel"] == "a", 5.0, df["label_us"])
    rs = M.rank_summary(df)
    assert rs["kernels_nan"] == 1 and rs["spearman_median"] == pytest.approx(1)


# ---------------------------------------------------------------- regret
def test_regret_zero_when_best_block_found():
    df = toy()
    df["pred_us"] = df["label_us"] * 7
    r = M.regret_summary(df)
    assert r["pairs"] == 4 and r["regret_mean"] == 0 and r["top1_hit"] == 1


def test_regret_wrong_choice():
    df = toy()
    df["pred_us"] = np.where(df["block"] == 1024, 1.0, 50.0)     # always picks 1024 (2x slower than best)
    r = M.regret_summary(df)
    assert r["regret_mean"] == pytest.approx(1.0) and r["top1_hit"] == 0


def test_regret_ties_are_averaged():
    df = toy()
    df["pred_us"] = 1.0                                        # constant: expected regret of a random pick
    r = M.regret_summary(df)
    assert r["regret_mean"] == pytest.approx(np.mean([0.5, 0.0, 1.0]))
    assert r["top1_hit"] == pytest.approx(1 / 3)


def test_regret_needs_every_candidate():
    df = toy()
    df["pred_us"] = df["label_us"]
    df.loc[0, "pred_us"] = np.nan
    r = M.regret_summary(df)
    assert r["pairs_missing"] == 1 and r["pairs"] == 4


# ---------------------------------------------------------------- subsets / evaluate
def test_subsets_exclude_tiny_and_unstable():
    df = pd.DataFrame({"status": ["ok", "ok", "ok", "unstable"], "label_us": [1.5, 5.0, 50.0, 50.0]})
    s = M.subsets(df)
    assert s["headline"].tolist() == [False, True, True, False]
    assert s["lt10us"].tolist() == [False, True, False, False]
    assert s["ge10us"].tolist() == [False, False, True, False]
    assert M.train_mask(df).tolist() == [True, True, True, False]


def test_evaluate_shape():
    df = toy()
    df["pred_us"] = df["label_us"]
    res = M.evaluate(df)
    assert set(res) == {"headline", "lt10us", "ge10us"}
    assert res["headline"]["median_abs_log10"] == 0 and res["headline"]["regret"]["regret_mean"] == 0
    assert res["lt10us"]["n"] == 0


def test_join_predictions_rejects_duplicates(tmp_path):
    p = pd.DataFrame({"kernel": ["vec_div"] * 2, "n": [65536] * 2, "block": [256] * 2, "pred_us": [1.0, 2.0]})
    with pytest.raises(ValueError):
        M.join_predictions(p)


# ---------------------------------------------------------------- splits on the real dataset
@pytest.fixture(scope="module")
def data():
    if not S.DATASET.exists():
        pytest.skip("no dataset yet")
    df = pd.read_csv(S.DATASET)
    return df, S.make_splits(df, seed=0)


def test_splits_pass_checks(data):
    df, sp = data
    assert S.check(df, sp) == []


def test_group_kfold_no_group_leak_and_balanced(data):
    df, sp = data
    d = S.attach(df, sp)
    for f in range(S.K):
        tr, te = d[d.fold_group_kfold != f], d[d.fold_group_kfold == f]
        assert not set(tr["group"]) & set(te["group"])
        assert not set(tr["kernel"]) & set(te["kernel"])
    sizes = d["fold_group_kfold"].value_counts()
    assert len(sizes) == S.K and sizes.min() >= 0.75 * len(df) / S.K and sizes.max() <= 1.25 * len(df) / S.K


def test_every_row_tested_once(data):
    df, sp = data
    for name in ("group_kfold", "random_kfold"):
        assert len(sp[name]) == len(df) and min(sp[name].values()) == 0


def test_random_kfold_does_leak(data):
    """The control split puts the same kernel in train and test (that is its purpose)."""
    df, sp = data
    d = S.attach(df, sp)
    tr, te = d[d.fold_random_kfold != 0], d[d.fold_random_kfold == 0]
    assert set(te["kernel"]) <= set(tr["kernel"])


def test_novel_and_size_extrap(data):
    df, sp = data
    d = S.attach(df, sp)
    assert set(d[d.fold_novel == 0]["origin"]) == {"own_coursework", "own_variant", "own_new"}
    te = d[d.fold_size_extrap == 0]
    assert (te.groupby("kernel")["n"].nunique() == 2).all() and te["kernel"].nunique() == df["kernel"].nunique()


def test_splits_reproducible(data):
    df, _ = data
    assert S.make_splits(df, 0) == S.make_splits(df, 0)
    assert S.make_splits(df, 0)["random_kfold"] != S.make_splits(df, 1)["random_kfold"]


def test_check_detects_group_leak(data):
    df, sp = data
    bad = dict(sp)
    gk = dict(sp["group_kfold"])
    first = next(i for i in gk if i.startswith("cs_reduce0|"))
    gk[first] = (gk[first] + 1) % S.K
    bad["group_kfold"] = gk
    assert any("groups split" in p for p in S.check(df, bad))
