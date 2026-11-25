"""Step 16: cluster bootstrap and Holm correction in eval/analysis.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import analysis as AN  # noqa: E402


def test_cluster_bootstrap_constant_and_seeded():
    g = [np.full(5, 0.2), np.full(3, 0.2)]
    assert AN.cluster_bootstrap(g, np.median, b=200) == (0.2, 0.2)
    g = [np.array([0.1, 0.2]), np.array([0.5]), np.array([0.9, 1.0, 1.1])]
    a = AN.cluster_bootstrap(g, np.median, b=300, seed=1)
    assert a == AN.cluster_bootstrap(g, np.median, b=300, seed=1) and a[0] <= a[1]


def test_paired_holm_is_monotone_and_bounded(monkeypatch):
    rng = np.random.default_rng(0)
    rows = []
    for k in range(20):
        for m, shift in (("X", 0.0), ("Y", 0.3), ("Z", 0.01)):
            rows.append({"method": m, "kernel": f"k{k}", "abs_err": abs(rng.normal(0.2 + shift, 0.05))})
    monkeypatch.setattr(AN, "PAIRS", [("X", "Y"), ("X", "Z")])
    r = AN.paired(pd.DataFrame(rows))
    assert (r["p_holm"] >= r["p"]).all() and (r["p_holm"] <= 1).all()
    assert r.set_index("B").loc["Y", "p_holm"] < 0.01        # a real 0.3 shift is detected


def test_paired_bootstrap_covers_shift_and_is_seeded():
    rng = np.random.default_rng(1)
    x = 0.2 + rng.normal(0, 0.05, 51)
    lo, hi = AN.paired_bootstrap(x)
    assert lo < np.median(x) < hi and lo > 0.1 and (lo, hi) == AN.paired_bootstrap(x)
    assert AN.paired_bootstrap(np.zeros(10)) == (0.0, 0.0)
