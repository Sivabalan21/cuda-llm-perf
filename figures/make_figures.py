#!/usr/bin/env python3
"""Step 16: every report figure, generated from saved results (no GPU, no API calls).

Run after eval/collect.py and eval/analysis.py (or use `make figures`, which runs all three):
    python figures/make_figures.py
Writes figures/*.png (300 dpi) and figures/*.pdf:
  fig1_accuracy      median |log10 error| with 95% cluster-bootstrap CI, and mean block regret (RQ1-RQ4)
  fig2_scatter       predicted vs measured runtime for four representative methods
  fig3_features      LLM-extracted vs ncu-measured counts (3.1 Pro hybrid extraction, RQ3)
  fig4_decomposition counting error vs performance-model error per kernel (hybrid H1 vs B1)
  fig5_obfuscation   per-kernel error, original vs identifier-obfuscated source (RQ5)
  fig6_curves        runtime vs n for case-study kernel pairs, measured and predicted (RQ4)
  fig7_ablation      error with GPU specs / grid removed from the prompt (if those runs exist)
Colors: one fixed hue per model family (validated categorical palette, slots 1-4 in order),
neutral gray for the non-LLM baselines; marker shape is a second, color-independent cue.
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import metrics as M  # noqa: E402

A = ROOT / "results" / "analysis"
FIG = ROOT / "figures"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52524e", "#8a8984", "#e1e0d9"
FAMILY = {"baseline": ("#8a8984", "s"), "3.1 Flash-Lite": ("#2a78d6", "o"), "3.5 Flash-Lite": ("#eb6834", "D"),
          "3.1 Pro": ("#1baf7a", "^"), "Gemma 4 31B": ("#eda100", "v"),
          "Qwen 1.5B": ("#e87ba4", "P")}
L2_BYTES = 5.5 * 2 ** 20

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"wrote figures/{name}.png/.pdf")


def data():
    base = pd.read_csv(M.DATASET)
    allp = pd.read_csv(A / "all_preds.csv")
    head = pd.read_csv(A / "headline.csv")
    head["variant"] = head["variant"].fillna("")
    return base, allp, head


def legend_handles(fams):
    return [plt.Line2D([], [], color=FAMILY[f][0], marker=FAMILY[f][1], linestyle="", markersize=6, label=f)
            for f in fams]


# ------------------------------------------------------------------ fig 1
def fig_accuracy(head):
    h = head[(head["variant"] == "") & (head["kernels"] >= 45)].sort_values("median_abs_log10", ascending=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 0.26 * len(h) + 1.2), sharey=True,
                                 gridspec_kw={"width_ratios": [1.3, 1]})
    y = np.arange(len(h))
    for ax, col, lo, hi, xl in ((a1, "median_abs_log10", "ci_lo", "ci_hi", "median |log10(pred / measured)|"),
                                (a2, "regret_mean", "regret_ci_lo", "regret_ci_hi", "mean block-size regret")):
        for yi, (_, r) in zip(y, h.iterrows()):
            c, m = FAMILY.get(r["family"], FAMILY["baseline"])
            ax.plot([r[lo], r[hi]], [yi, yi], color=c, linewidth=2, solid_capstyle="round")
            ax.plot(r[col], yi, marker=m, color=c, markersize=7, markeredgecolor="white", markeredgewidth=1.2)
        ax.set_xlabel(xl)
        ax.set_xlim(left=0)
    a1.set_yticks(y, h["method"])
    a1.axvline(np.log10(2), color=MUTED, linestyle=":", linewidth=1)
    a1.text(np.log10(2), len(h) - 0.4, " 2x", color=INK2, fontsize=8, va="bottom")
    a1.set_title("Runtime error (lower is better), 95% CI over kernels", loc="left", fontsize=9, color=INK)
    a2.set_title("Choosing the block size", loc="left", fontsize=9, color=INK)
    fams = [f for f in FAMILY if f in set(h["family"])]
    a1.legend(handles=legend_handles(fams), loc="upper right", fontsize=8)   # the top-right of panel 1 is empty
    save(fig, "fig1_accuracy")


# ------------------------------------------------------------------ fig 2
def fig_scatter(base, allp):
    methods = [("B2 calibrated roofline (ncu)", "baseline"), ("3.1 Pro few-shot", "3.1 Pro"),
               ("3.1 Pro hybrid H2 calibrated", "3.1 Pro"), ("3.5 Flash-Lite few-shot", "3.5 Flash-Lite")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharex=True, sharey=True)
    for ax, (meth, fam) in zip(axes, methods):
        d = base.merge(allp[allp["method"] == meth][M.KEYS + ["pred_us"]], on=M.KEYS)
        d = d[M.subsets(d)["headline"] & d["pred_us"].gt(0)]
        lim = [1, 2e5]
        ax.fill_between(lim, [v / 2 for v in lim], [v * 2 for v in lim], color=GRID, alpha=0.6, linewidth=0)
        ax.plot(lim, lim, color=MUTED, linewidth=1)
        c, m = FAMILY[fam]
        ax.scatter(d["label_us"], d["pred_us"], s=6, color=c, marker=m, alpha=0.55, linewidths=0)
        ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlim(lim), ax.set_ylim(lim)
        mae = np.median(np.abs(np.log10(d["pred_us"] / d["label_us"])))
        ax.set_title(f"{meth}\nmedian |log10| = {mae:.3f}", fontsize=8, loc="left", color=INK)
        ax.set_xlabel("measured (us)")
    axes[0].set_ylabel("predicted (us)")
    axes[-1].text(1.5e4, 1.3, "band = within 2x", fontsize=7, color=INK2, ha="right")
    save(fig, "fig2_scatter")


# ------------------------------------------------------------------ fig 3
def fig_features(base):
    f = ROOT / "results" / "hybrid" / "features_gemini-3.1-pro-think.csv"
    if not f.exists():
        return
    d = base.merge(pd.read_csv(f), on=M.KEYS)
    d = d[d["ncu_status"].eq("ok")]
    pairs = [("FP32 + FP64 FLOPs", d["llm_fp32_flops"] + d["llm_fp64_flops"], d["fp32_flops"] + d["fp64_flops"]),
             ("DRAM bytes read", d["llm_dram_read_bytes"], d["dram_read_bytes"]),
             ("DRAM bytes written", d["llm_dram_write_bytes"], d["dram_write_bytes"]),
             ("integer instructions", d["llm_int_inst"], d["int_inst"])]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    c, m = FAMILY["3.1 Pro"]
    for ax, (name, llm, ncu) in zip(axes, pairs):
        ok = (llm > 0) & (ncu > 0)
        x, y = ncu[ok], llm[ok]
        lo, hi = min(x.min(), y.min()) / 2, max(x.max(), y.max()) * 2
        ax.fill_between([lo, hi], [lo / 2, hi / 2], [lo * 2, hi * 2], color=GRID, alpha=0.6, linewidth=0)
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1)
        ax.scatter(x, y, s=6, color=c, marker=m, alpha=0.5, linewidths=0)
        ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
        e = np.abs(np.log10(y / x))
        ax.set_title(f"{name}\nmedian |log10| {e.median():.3f}, within 2x {np.mean(e <= np.log10(2)):.0%}",
                     fontsize=8, loc="left", color=INK)
        ax.set_xlabel("Nsight Compute (measured)")
    axes[0].set_ylabel("3.1 Pro formula (from source)")
    save(fig, "fig3_features")


# ------------------------------------------------------------------ fig 4
def fig_decomposition():
    f = A / "decomposition.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    d = d[d["family"] == "3.1 Pro"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    c, m = FAMILY["3.1 Pro"]
    top = max(d["counting"].max(), d["model"].max()) * 1.1
    ax.plot([0, top], [0, top], color=MUTED, linewidth=1)
    ax.scatter(d["counting"], d["model"], s=22, color=c, marker=m, edgecolors="white", linewidths=0.8)
    label = pd.concat([d.nlargest(4, "counting"), d.nlargest(3, "model")]).drop_duplicates("kernel")
    label = label.sort_values("model")
    placed = []
    for _, r in label.iterrows():               # stagger labels that would land on top of each other
        dy = 2
        while any(abs(r["model"] - m) < 0.08 * top and abs(r["counting"] - c) < 0.35 * top and abs(dy - o) < 9
                  for c, m, o in placed):
            dy += 9
        placed.append((r["counting"], r["model"], dy))
        ax.annotate(r["kernel"], (r["counting"], r["model"]), fontsize=7, color=INK2, xytext=(5, dy),
                    textcoords="offset points")
    ax.set_xlim(0, top), ax.set_ylim(0, top)
    ax.set_xlabel("counting error: |log10(roofline with LLM counts / with ncu counts)|")
    ax.set_ylabel("model error: |log10(roofline with ncu counts / measured)|")
    ax.set_title(f"Per kernel (3.1 Pro). Medians: counting {d['counting'].median():.3f}, "
                 f"model {d['model'].median():.3f}", fontsize=8, loc="left", color=INK)
    save(fig, "fig4_decomposition")


# ------------------------------------------------------------------ fig 5
def fig_obfuscation():
    f = ROOT / "results" / "obfuscation" / "per_kernel.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    settings = list(dict.fromkeys(d["setting"]))
    fig, axes = plt.subplots(1, len(settings), figsize=(2.9 * len(settings), 3), sharex=True, sharey=True)
    top = max(d["original"].max(), d["obfuscated"].max()) * 1.08
    for ax, s in zip(np.atleast_1d(axes), settings):
        g = d[d["setting"] == s]
        fam = "3.1 Pro" if "Pro" in s else "3.5 Flash-Lite"
        c, m = FAMILY[fam]
        ax.plot([0, top], [0, top], color=MUTED, linewidth=1)
        ax.scatter(g["original"], g["obfuscated"], s=22, color=c, marker=m, edgecolors="white", linewidths=0.8)
        worse = int((g["obfuscated"] > g["original"]).sum())
        ax.set_title(f"{s}\nworse after renaming: {worse}/{len(g)}", fontsize=8, loc="left", color=INK)
        ax.set_xlim(0, top), ax.set_ylim(0, top)
        ax.set_xlabel("original source")
    np.atleast_1d(axes)[0].set_ylabel("identifier-obfuscated source")
    fig.suptitle("Per-kernel median |log10 error|; points above the line got worse", x=0.01, y=1.1, ha="left",
                 fontsize=9, color=INK)
    save(fig, "fig5_obfuscation")


# ------------------------------------------------------------------ fig 6
CASES = [("jacobi_thread", "jacobi_warp"), ("transpose_naive", "transpose_tiled"), ("sgemm_naive", "sgemm_tiled"),
         ("trig_accurate", "trig_fast")]


def fig_curves(base, allp):
    show = [("B2 calibrated roofline (ncu)", "baseline", "--"), ("3.1 Pro few-shot", "3.1 Pro", "-"),
            ("3.1 Pro hybrid H2 calibrated", "3.1 Pro", ":")]
    cases = [c for c in CASES if all(k in set(base["kernel"]) for k in c)]
    if not cases:
        return
    fig, axes = plt.subplots(len(cases), 2, figsize=(8.5, 2.4 * len(cases)), squeeze=False)
    for row, pair in enumerate(cases):
        for col, k in enumerate(pair):
            ax = axes[row, col]
            g = base[(base["kernel"] == k) & (base["status"] == "ok")]
            blk = 256 if 256 in set(g["block"]) else int(g["block"].mode().iloc[0])
            g = g[g["block"] == blk].sort_values("n")
            ax.plot(g["n"], g["label_us"], color=INK, marker="o", markersize=4, linewidth=1.6, label="measured")
            for meth, fam, ls in show:
                p = g[M.KEYS].merge(allp[allp["method"] == meth][M.KEYS + ["pred_us"]], on=M.KEYS)
                ax.plot(p["n"], p["pred_us"], color=FAMILY[fam][0], linestyle=ls, linewidth=1.6, label=meth)
            over = g[g["dram_bytes"] > L2_BYTES]
            if len(over) and len(over) < len(g):
                ax.axvline(over["n"].iloc[0], color=MUTED, linestyle=":", linewidth=1)
                ax.text(over["n"].iloc[0], ax.get_ylim()[1] if False else g["label_us"].max(), " > L2",
                        fontsize=7, color=INK2, va="top")
            ax.set_xscale("log"), ax.set_yscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())   # minor labels collide on short ranges
            ax.set_title(f"{k} (block {blk})", fontsize=8, loc="left", color=INK)
            if row == len(cases) - 1:
                ax.set_xlabel("n")
            if col == 0:
                ax.set_ylabel("runtime (us)")
    axes[0, 1].legend(fontsize=7, loc="upper left")
    fig.subplots_adjust(hspace=0.45)
    save(fig, "fig6_curves")


# ------------------------------------------------------------------ fig 7
def fig_ablation(head):
    rows = []
    for fam in ("3.5 Flash-Lite", "3.1 Pro"):
        for v in ("", "no GPU specs", "no grid"):
            name = f"{fam} zero-shot" + (f" [{v}]" if v else "")
            r = head[head["method"] == name]
            if len(r):
                rows.append((fam, v or "full prompt", r.iloc[0]))
    if len({(f, v) for f, v, _ in rows}) < 4:
        return
    fig, ax = plt.subplots(figsize=(6, 2.8))
    labels = []
    for i, (fam, v, r) in enumerate(rows):
        c, m = FAMILY[fam]
        ax.plot([r["ci_lo"], r["ci_hi"]], [i, i], color=c, linewidth=2)
        ax.plot(r["median_abs_log10"], i, marker=m, color=c, markersize=7, markeredgecolor="white")
        labels.append(f"{fam}: {v} ({int(r['kernels'])} kernels)")
    ax.set_yticks(range(len(rows)), labels)
    ax.set_xlabel("median |log10 error| (zero-shot), 95% CI over kernels")
    ax.set_xlim(left=0)
    save(fig, "fig7_ablation")


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return 0
    FIG.mkdir(exist_ok=True)
    base, allp, head = data()
    fig_accuracy(head)
    fig_scatter(base, allp)
    fig_features(base)
    fig_decomposition()
    fig_obfuscation()
    fig_curves(base, allp)
    fig_ablation(head)
    return 0


if __name__ == "__main__":
    sys.exit(main())
