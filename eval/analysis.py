#!/usr/bin/env python3
"""Step 16: statistics over all methods (reads results/analysis/all_preds.csv from eval/collect.py).

  1. Headline table (RQ1-RQ4): every method on the headline rows (status ok, label >= 2 us),
     with 95% CLUSTER-BOOTSTRAP intervals over kernels (2,000 resamples, seed 0) for the
     median |log10 error| and the mean block regret; trend (per-kernel Spearman median, IQR)
     and argmin metrics from eval/metrics.py. Partial runs are scored on the rows they cover
     and their coverage is shown.
  2. Paired comparisons: Wilcoxon signed-rank tests on per-kernel median |log10 error|, on the
     kernels both methods cover, with a Holm correction over the whole family of tests.
  3. Error by GPU concept (meta.yaml tags) and by origin (public vs. own/novel kernels, RQ5).
  4. Error decomposition (hybrid): counting error = |log10(H1 / B1)| (same roofline, LLM vs ncu
     counts); performance-model error = |log10(B1 / measured)|. Per kernel, median over rows.

    python eval/analysis.py
Outputs: results/analysis/{headline.md, headline.csv, paired.md, by_tag.md, decomposition.csv, summary.json}
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import metrics as M  # noqa: E402
import splits as S  # noqa: E402

OUT = ROOT / "results" / "analysis"
B = 2000
SEED = 0
TAGS = ["access_pattern", "uses_shared", "uses_atomics", "precision", "divergence"]

# (A, B): is A different from B? Holm-corrected as one family.
PAIRS = [("3.1 Pro few-shot", "B2 calibrated roofline (ncu)"), ("3.1 Pro few-shot", "B4 XGBoost + ncu"),
         ("3.1 Pro hybrid H2 calibrated", "B2 calibrated roofline (ncu)"),
         ("3.1 Pro hybrid H2 calibrated", "B4 XGBoost + ncu"),
         ("3.1 Pro hybrid H2 calibrated", "3.1 Pro few-shot"),
         ("3.5 Flash-Lite hybrid H2 calibrated", "3.5 Flash-Lite few-shot"),
         ("3.1 Flash-Lite hybrid H2 calibrated", "3.1 Flash-Lite zero-shot"),
         ("3.1 Pro hybrid H3 XGBoost", "B4 XGBoost + ncu"),
         ("3.1 Pro hybrid H3 XGBoost", "B3 XGBoost static"),
         ("3.5 Flash-Lite hybrid H3 XGBoost", "B3 XGBoost static"),
         ("3.1 Pro zero-shot", "3.1 Pro CoT"), ("3.1 Pro zero-shot", "3.1 Pro few-shot"),
         ("3.5 Flash-Lite zero-shot", "3.5 Flash-Lite CoT"), ("3.5 Flash-Lite zero-shot", "3.5 Flash-Lite few-shot"),
         ("3.1 Flash-Lite zero-shot", "3.1 Flash-Lite CoT"), ("3.1 Flash-Lite zero-shot", "3.1 Flash-Lite few-shot"),
         ("3.1 Pro zero-shot", "3.5 Flash-Lite zero-shot"), ("3.1 Pro few-shot", "3.5 Flash-Lite few-shot"),
         ("Gemma 4 31B zero-shot", "3.1 Pro zero-shot"), ("Gemma 4 31B few-shot", "3.1 Pro few-shot"),
         ("3.5 Flash-Lite zero-shot [no GPU specs]", "3.5 Flash-Lite zero-shot"),
         ("3.5 Flash-Lite zero-shot [no grid]", "3.5 Flash-Lite zero-shot"),
         ("3.1 Pro zero-shot [no GPU specs]", "3.1 Pro zero-shot"),
         ("3.1 Pro zero-shot [no grid]", "3.1 Pro zero-shot"),
         ("Qwen 1.5B LoRA", "Qwen 1.5B frozen + head"), ("Qwen 1.5B LoRA", "B3 XGBoost static"),
         ("Qwen 1.5B LoRA", "B4 XGBoost + ncu"), ("Qwen 1.5B LoRA", "3.1 Pro few-shot")]
KEY_METHODS = ["B2 calibrated roofline (ncu)", "B4 XGBoost + ncu", "3.1 Pro few-shot", "3.1 Pro hybrid H2 calibrated",
               "3.5 Flash-Lite few-shot", "3.5 Flash-Lite hybrid H2 calibrated", "Gemma 4 31B zero-shot"]


def frame():
    base = pd.read_csv(M.DATASET)
    allp = pd.read_csv(OUT / "all_preds.csv")
    d = allp.merge(base, on=M.KEYS, how="left")
    d["origin_group"] = np.where(d["origin"].isin(S.PUBLIC_ORIGINS), "public", "own (novel)")
    hl = M.subsets(d)["headline"] & np.isfinite(d["pred_us"]) & (d["pred_us"] > 0)
    d = d[hl].copy()
    d["abs_err"] = (np.log10(d["pred_us"]) - np.log10(d["label_us"])).abs()
    return base, allp, d


def cluster_bootstrap(groups, stat, b=B, seed=SEED):
    """groups: list of per-kernel arrays; stat(concatenated array) -> float. 95% percentile interval."""
    rng = np.random.default_rng(seed)
    k = len(groups)
    vals = []
    for _ in range(b):
        idx = rng.integers(0, k, k)
        x = np.concatenate([groups[i] for i in idx])
        if len(x):
            vals.append(stat(x))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def headline(base, allp, d):
    rows = []
    for meth, g in allp.groupby("method", sort=False):
        df = base.merge(g[M.KEYS + ["pred_us"]], on=M.KEYS, how="inner")
        ev = M.evaluate(df)["headline"]
        e = d[d["method"] == meth]
        per_k = [x.to_numpy() for _, x in e.groupby("kernel")["abs_err"]]
        lo, hi = cluster_bootstrap(per_k, np.median) if per_k else (np.nan, np.nan)
        reg = M.block_regret(df[M.subsets(df)["headline"]]).dropna()
        rk = [x.to_numpy() for _, x in reg.groupby("kernel")["regret"]]
        rlo, rhi = cluster_bootstrap(rk, np.mean) if rk else (np.nan, np.nan)
        first = g.iloc[0]
        rows.append({"method": meth, "family": first["family"], "strategy": first["strategy"],
                     "variant": first["variant"] if isinstance(first["variant"], str) else "",
                     "kernels": int(e["kernel"].nunique()), "rows": int(len(e)),
                     "median_abs_log10": ev.get("median_abs_log10", np.nan), "ci_lo": lo, "ci_hi": hi,
                     "within_2x": ev.get("within_2x", np.nan), "bias_log10": ev.get("bias_log10", np.nan),
                     "spearman_median": ev["rank"]["spearman_median"], "spearman_q25": ev["rank"]["spearman_q25"],
                     "spearman_q75": ev["rank"]["spearman_q75"], "regret_mean": ev["regret"]["regret_mean"],
                     "regret_ci_lo": rlo, "regret_ci_hi": rhi, "regret_p90": ev["regret"]["regret_p90"],
                     "top1_hit": ev["regret"]["top1_hit"]})
    return pd.DataFrame(rows).sort_values("median_abs_log10")


def paired_bootstrap(diff, b=B, seed=SEED):
    """95% percentile interval of the MEDIAN per-kernel difference, resampling kernels (2,000 times)."""
    x = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    med = np.median(x[rng.integers(0, len(x), (b, len(x)))], axis=1)
    return float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def paired(d):
    pk = d.groupby(["method", "kernel"])["abs_err"].median().unstack(0)
    rows = []
    for a, b in PAIRS:
        if a not in pk or b not in pk:
            continue
        x = pk[[a, b]].dropna()
        if len(x) < 5:
            continue
        diff = x[a] - x[b]
        p = stats.wilcoxon(x[a], x[b]).pvalue if (diff != 0).any() else 1.0
        lo, hi = paired_bootstrap(diff)
        rows.append({"A": a, "B": b, "kernels": len(x), "diff_lo": lo, "diff_hi": hi, "median_A": float(x[a].median()),
                     "median_B": float(x[b].median()), "median_diff": float(diff.median()),
                     "A_better_kernels": int((diff < 0).sum()), "p": float(p)})
    r = pd.DataFrame(rows)
    if len(r):                               # Holm step-down
        order = np.argsort(r["p"].to_numpy())
        m = len(r)
        adj = np.empty(m)
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (m - rank) * r["p"].iloc[i]))
            adj[i] = run
        r["p_holm"] = adj
    return r


def by_tag(d):
    out = {}
    e = d[d["method"].isin(KEY_METHODS)]
    for tag in TAGS + ["origin_group"]:
        t = e.groupby([tag, "method"])["abs_err"].median().unstack("method")
        n = e[e["method"] == KEY_METHODS[0]].groupby(tag)["kernel"].nunique().rename("kernels")
        out[tag] = t.join(n)
    return out


def decomposition(d):
    rows = []
    wide = d.pivot_table(index=M.KEYS, columns="method", values="pred_us").reset_index()
    lab = d.drop_duplicates(M.KEYS).set_index(M.KEYS)["label_us"]
    wide = wide.join(lab, on=M.KEYS)
    for fam in ["3.1 Pro", "3.5 Flash-Lite", "3.1 Flash-Lite", "Gemma 4 31B"]:
        h1 = f"{fam} hybrid H1 roofline"
        if h1 not in wide:
            continue
        w = wide.dropna(subset=[h1, "B1 roofline (ncu)"])
        cnt = (np.log10(w[h1]) - np.log10(w["B1 roofline (ncu)"])).abs()
        mod = (np.log10(w["B1 roofline (ncu)"]) - np.log10(w["label_us"])).abs()
        g = pd.DataFrame({"kernel": w["kernel"], "counting": cnt, "model": mod}).groupby("kernel").median()
        g["family"] = fam
        rows.append(g.reset_index())
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return 0
    base, allp, d = frame()
    h = headline(base, allp, d)
    h.to_csv(OUT / "headline.csv", index=False)
    L = ["| method | kernels | median abs log10 [95% CI] | within 2x | bias | Spearman median [IQR] | "
         "regret mean [95% CI] | top-1 hit |", "|" + "---|" * 8]
    for _, r in h.iterrows():
        L.append(f"| {r['method']} | {r['kernels']} | {fmt(r['median_abs_log10'])} [{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}] | "
                 f"{fmt(r['within_2x'], 2)} | {fmt(r['bias_log10'], 2)} | {fmt(r['spearman_median'])} "
                 f"[{fmt(r['spearman_q25'])}, {fmt(r['spearman_q75'])}] | {fmt(r['regret_mean'])} "
                 f"[{fmt(r['regret_ci_lo'])}, {fmt(r['regret_ci_hi'])}] | {fmt(r['top1_hit'], 2)} |")
    (OUT / "headline.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    p = paired(d)
    p.to_csv(OUT / "paired.csv", index=False)
    P = ["| A | B | kernels | median A | median B | median diff (A-B) [95% CI] | A better on | p | p (Holm) |",
         "|" + "---|" * 9]
    for _, r in p.iterrows():
        P.append(f"| {r['A']} | {r['B']} | {r['kernels']} | {r['median_A']:.3f} | {r['median_B']:.3f} | "
                 f"{r['median_diff']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}] | {r['A_better_kernels']}/{r['kernels']} | {r['p']:.3g} | {r['p_holm']:.3g} |")
    (OUT / "paired.md").write_text("\n".join(P) + "\n", encoding="utf-8")

    T = []
    for tag, t in by_tag(d).items():
        cols = [c for c in KEY_METHODS if c in t.columns]
        T.append(f"### {tag}\n\n| {tag} | kernels | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 2))
        for idx, r in t.iterrows():
            T.append(f"| {idx} | {int(r['kernels']) if r['kernels'] == r['kernels'] else '—'} | "
                     + " | ".join(fmt(r[c]) for c in cols) + " |")
        T.append("")
    (OUT / "by_tag.md").write_text("Median |log10 error| on the headline rows.\n\n" + "\n".join(T), encoding="utf-8")

    dec = decomposition(d)
    dec.to_csv(OUT / "decomposition.csv", index=False)
    summ = {"headline": h.to_dict("records"), "paired": p.to_dict("records"),
            "decomposition_median": dec.groupby("family")[["counting", "model"]].median().to_dict("index")
            if len(dec) else {}}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float) + "\n", encoding="utf-8")
    print((OUT / "headline.md").read_text(encoding="utf-8"))
    print((OUT / "paired.md").read_text(encoding="utf-8"))
    print(json.dumps(summ["decomposition_median"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
