#!/usr/bin/env python3
"""Build the LaTeX report draft from the saved result tables and figures (numbers come from results/analysis).

    python report/make_report.py        # writes report/latex/main.tex and copies the figures next to it
    cd report/latex && pdflatex main && pdflatex main      (or upload the folder to Overleaf)
WARNING: overwrites main.tex. Once you start editing main.tex by hand, do not run this again.
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "results" / "analysis"
TEX = ROOT / "report" / "latex"
PRE = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{mathptmx,graphicx,booktabs,xcolor}
\usepackage[hidelinks]{hyperref}
\newcommand{\todo}[1]{\textcolor{red}{\textbf{[TO DO] #1}}}
\title{Predicting CUDA Kernel Runtime with Large Language Models}
\author{Siva Balan Saravanan (ss21176)\\ New York University\\
GPUs: Architecture and Programming, Fall 2026, Project 2}
\date{}
\begin{document}
\maketitle
"""
BIB = r"""
% Check every entry (authors, title, venue, year) against the paper, cite it with \cite{...} in Section 2,
% and delete the ones you do not use.
\begin{thebibliography}{99}
\bibitem{roofline} S. Williams, A. Waterman, and D. Patterson. Roofline: an insightful visual performance model for
multicore architectures. Communications of the ACM, 2009. doi:10.1145/1498765.1498785
\bibitem{hongkim} S. Hong and H. Kim. An analytical model for a GPU architecture with memory-level and thread-level
parallelism awareness. ISCA, 2009. doi:10.1145/1555754.1555775
\bibitem{baghsorkhi} S. Baghsorkhi et al. PPoPP, 2010. doi:10.1145/1693453.1693470 (complete this entry)
\bibitem{gpumech} GPUMech. MICRO, 2014. doi:10.1109/MICRO.2014.59 (complete this entry)
\bibitem{gpgpusim} GPGPU-Sim. ISPASS, 2009. doi:10.1109/ISPASS.2009.4919648 (complete this entry)
\bibitem{accelsim} Accel-Sim. ISCA, 2020. doi:10.1109/ISCA45697.2020.00047 (complete this entry)
\bibitem{braun} L. Braun et al. 2020. arXiv:2001.07104 (complete this entry)
\bibitem{neusight} S. Lee et al. NeuSight. arXiv:2407.13853 (complete this entry)
\bibitem{bolet} G. Bolet et al. 2025. arXiv:2505.03988 (complete this entry)
\bibitem{gpuflopbench} gpuFLOPBench. 2025. arXiv:2512.04355 (complete this entry)
\bibitem{omniwise} Omniwise. 2025. arXiv:2506.20886 (complete this entry)
\bibitem{llmperf} LLMPerf. 2025. arXiv:2503.11244 (complete this entry)
\end{thebibliography}
\end{document}
"""


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    H = pd.read_csv(A / "headline.csv").set_index("method")
    e = lambda m: f"{H.loc[m, 'median_abs_log10']:.3f}"  # noqa: E731
    ci = lambda m: f"{e(m)} [{H.loc[m, 'ci_lo']:.3f}, {H.loc[m, 'ci_hi']:.3f}]"  # noqa: E731
    reg = lambda m: f"{100 * H.loc[m, 'regret_mean']:.1f}%"  # noqa: E731
    B2, B3, B4 = "B2 calibrated roofline (ncu)", "B3 XGBoost static", "B4 XGBoost + ncu"
    FS, H2, H3 = "3.1 Pro few-shot", "3.1 Pro hybrid H2 calibrated", "3.1 Pro hybrid H3 XGBoost"
    LORA, FROZ = "Qwen 1.5B LoRA", "Qwen 1.5B frozen + head"
    ft = LORA in H.index and FROZ in H.index

    L = []

    def esc(t):
        t = t.replace("\\", r"\textbackslash{}")
        for c in "&%$#_":
            t = t.replace(c, "\\" + c)
        t = t.replace("|", r"\textbar{}").replace("<", "$<$").replace(">", "$>$")
        return re.sub(r"(?<![\w.])-(?=\d)", "$-$", t)

    def h(t, lvl=1):
        t = re.sub(r"^\d+(\.\d+)?\.? ", "", t)
        if t == "Abstract":
            L.append(r"\begin{abstract}")
            state["abstract"] = True
            return
        if state.pop("abstract", False):
            L.append(r"\end{abstract}" + "\n")
        star = "*" if t in ("Acknowledgment",) else ""
        L.append((r"\section" if lvl == 1 else r"\subsection") + star + "{" + esc(t) + "}")

    def p(t):
        L.append(esc(t) + "\n")

    def todo(t):
        L.append(r"\todo{" + esc(t) + "}\n")

    def bullets(xs):
        L.append("\n".join([r"\begin{itemize}"] + [r"  \item " + esc(x) for x in xs] + [r"\end{itemize}", ""]))

    def table(rows, caption, size=9):
        n = len(rows[0])
        body = [" & ".join(esc(str(v)) for v in r) + r" \\" for r in rows]
        L.append("\n".join([r"\begin{table}[htbp]\centering\small",
                            r"\caption{" + esc(re.sub(r"^Table \d+\. ", "", caption)) + "}",
                            r"\begin{tabular}{l" + "r" * (n - 1) + "}", r"\toprule", body[0], r"\midrule", *body[1:],
                            r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]))

    def fig(name, caption, width=6.3):
        shutil.copy(ROOT / "figures" / f"{name}.pdf", TEX / f"{name}.pdf")
        L.append("\n".join([r"\begin{figure}[htbp]\centering",
                            rf"\includegraphics[width={min(1, width / 6.3):.2f}\linewidth]{{{name}.pdf}}",
                            r"\caption{" + esc(re.sub(r"^Figure \d+\. ", "", caption)) + "}", r"\end{figure}", ""]))

    state = {}
    TEX.mkdir(parents=True, exist_ok=True)
    h("Abstract")
    p(f"We ask whether large language models (LLMs) can predict the runtime of CUDA kernels from source code, and whether "
      f"it helps to let the LLM count work while a performance model computes the time. We measured 51 kernels at about six "
      f"problem sizes and five block sizes (1,488 configurations) on one RTX 2080 Ti and evaluated three Gemini models and "
      f"one open model (Gemma 4 31B) against five non-LLM baselines, always predicting kernels whose group was held out of "
      f"training. The best direct prediction (Gemini 3.1 Pro with two retrieved examples) has a median absolute log10 error "
      f"of {ci(FS)}; the hybrid with a calibrated roofline reaches {ci(H2)}. A calibrated roofline that uses profiler "
      f"counters of the test kernel reaches {ci(B2)}; with 51 kernels these differences are not statistically significant. "
      f"Adding LLM-extracted counts to a static-feature model reduces its error from {e(B3)} to {e(H3)}, which is "
      f"significant. Swapping measured for LLM counts changes a plain roofline by a median of only 0.02 to 0.03, while that "
      f"roofline itself is off by 0.27: in this setting the time model, not the counting, limits accuracy.")

    h("1. Introduction")
    p("Choosing among kernel variants, problem sizes or block sizes normally means compiling and running each candidate on "
      "the target GPU. A model that estimates runtime from source code would give programmers, and tools that search over "
      "many generated kernels, a cheap first filter. LLMs can read code they were never trained to time, so they are a "
      "natural candidate, but guessing a wall-clock time mixes two different skills: understanding what the code does, and "
      "calculating how long a specific GPU needs for it.")
    p("This project separates the two. We compare direct prediction with a hybrid in which the LLM returns formulas for "
      "floating-point operations, integer operations and DRAM traffic, and a performance model turns those counts into a "
      "time. We also check the counts against Nsight Compute, test whether well-known names help, and study trends and "
      "block-size choice, not only pooled error. Everything is done on a single GPU; we do not predict across GPUs.")
    bullets(["RQ1: How accurately do LLMs predict absolute runtime?", "RQ2: Which prompting strategy helps?",
             "RQ3: Does the hybrid beat direct prediction, and how good are the extracted counts?",
             "RQ4: Are trends over problem size and the choice of block size preserved?",
             "RQ5: How much does recognizing famous code help?",
             "RQ6: Does fine-tuning a small model on this data help?"])

    h("2. Literature Survey")
    todo("Write this section in your own words. Suggested structure and papers (open each paper and check any number "
         "before quoting it):")
    bullets([
        "Analytical models: roofline (Williams et al., CACM 2009); MWP-CWP (Hong and Kim, ISCA 2009); Baghsorkhi et al. "
        "(PPoPP 2010); GPUMech (MICRO 2014). Common point: interpretable, but someone must supply the work counts.",
        "Simulation: GPGPU-Sim (ISPASS 2009); Accel-Sim (ISCA 2020). Common point: detailed but slow.",
        "Classic machine learning: Braun et al. 2020 (random versus held-out-suite error); NeuSight. Common point: "
        "generalization to unseen programs is the hard part.",
        "LLM-based: Bolet et al. 2025 (compute- versus bandwidth-bound); gpuFLOPBench 2025 (FLOP counts); Omniwise 2025 "
        "(AMD counters); LLMPerf 2025 (OpenCL runtime). Common point: none of these predicts CUDA runtime from counts.",
        "Gap: end with what is missing and how this project addresses it."])

    h("3. Proposed Idea")
    p("Direct prediction. The prompt contains the comment-free source, a description of the problem size n, the GPU "
      "specification with measured ceilings, the measurement protocol and the list of configurations. The model returns "
      "log10 runtime and an 80% interval for every configuration. We test zero-shot, chain-of-thought (CoT) and few-shot "
      "prompts; few-shot adds the two most similar kernels, with measured runtimes, chosen by TF-IDF over device code and "
      "only from other folds. We use the median of K samples.")
    p("Hybrid. The LLM answers a different question: it gives formulas in n and the block size for FP32 and FP64 "
      "operations, integer operations, DRAM bytes read and written, and launches. The formulas are parsed with a token "
      "whitelist and SymPy and are never executed as code. Three time models use them: H1, a plain roofline; H2, a "
      "calibrated roofline with a soft maximum of the FLOP, byte and integer terms, a wave-tail factor and an occupancy "
      "term; and H3, XGBoost on static features plus the LLM counts.")
    p("Why this should help. Counting operations is a code-reading task, whereas converting counts to time needs "
      "bandwidth, throughput and overhead numbers that can be measured once per GPU. Splitting the problem also makes "
      "errors explainable: a wrong time can be traced to a wrong count or to the time model.")

    h("4. Experimental Setup")
    p("Hardware and software: CIMS cuda2, device 0, NVIDIA RTX 2080 Ti (Turing, 68 SMs, 5.5 MiB L2, 11 GB GDDR6), CUDA "
      "12.6 (nvcc 12.6.85, ncu 2024.3.2), nvcc -O3 -arch=sm_75, SM clock 1350 MHz. Measured ceilings: 557 GB/s DRAM "
      "(STREAM triad), 11.3 TFLOP/s FP32, 304 GFLOP/s FP64; launch overhead 2.9 us (single) and 1.9 us (batched).")
    p("Kernels: 51 programs in 34 groups: 18 from HeCBench, 14 from the CUDA samples and 19 of our own (5 coursework, 5 "
      "variants, 9 new). Every result is checked against a CPU reference.")
    p("Labels: CUDA events without a profiler, 5 warm-up and 50 timed launches, median, with the L2 flushed before each "
      "launch; kernels under 10 us are timed in back-to-back batches (105 configurations). 1,486 of 1,488 configurations "
      "passed the 5% variation limit (median CV 0.6%); runtimes span 2.5 us to 138 ms. A repeat sweep drifted by a median "
      "factor of 1.001 (5th to 95th percentile 0.994 to 1.019). Counters come from a separate Nsight Compute pass.")
    p("Models: Gemini 3.1 Flash-Lite and 3.5 Flash-Lite (K=5), Gemini 3.1 Pro (K=3) and the open-weights Gemma 4 31B "
      "(K=3, no CoT), all called through the Gemini API with reasoning enabled. All responses are stored, so the results "
      "can be rebuilt without calling a model.")
    p("Baselines: B0 median by size; B1 plain roofline with ncu counts; B2 calibrated roofline with ncu counts; B3 XGBoost "
      "on static features; B4 XGBoost on static features and ncu counts. B1, B2 and B4 use counters measured on the test "
      "kernel, which an LLM reading only source code does not have.")
    p("Evaluation: 5-fold cross-validation grouped by source program. The main metric is the median of |log10(predicted / "
      "measured)|; 0.30 corresponds to a factor of two. We report 95% cluster-bootstrap intervals over kernels (2,000 "
      "resamples) and paired Wilcoxon tests on per-kernel medians with a Holm correction. With 51 kernels the tests detect "
      "only large differences, so a non-significant result does not show that two methods are equal. Block-size regret is "
      "the slowdown of the chosen block size relative to the best one.")

    h("5. Experiments and Analysis")
    h("5.1 Accuracy (RQ1, RQ2)", 2)
    M = [B2, B4, FS, "3.5 Flash-Lite few-shot", "3.5 Flash-Lite CoT", "Gemma 4 31B few-shot", "3.1 Pro CoT",
         "3.1 Pro zero-shot", "3.5 Flash-Lite zero-shot", "Gemma 4 31B zero-shot", "3.1 Flash-Lite zero-shot",
         "3.1 Flash-Lite CoT", "3.1 Flash-Lite few-shot", "B1 roofline (ncu)", "B0 median-by-size", B3]
    rows = [["Method", "Error [95% CI]", "Within 2x", "Block regret", "Best block"]]
    rows += [[m, ci(m), f"{100 * H.loc[m, 'within_2x']:.0f}%", reg(m), f"{100 * H.loc[m, 'top1_hit']:.0f}%"] for m in M]
    table(rows, "Table 1. Direct prediction and baselines (51 kernels; lower error is better).")
    p(f"Without any measurement of the test kernel, the LLMs are typically within a factor of 1.5 to 1.9 at the median and "
      f"lower in error than the methods that also lack counters (B0, {e('B0 median-by-size')}; B3, {e(B3)}). Pro few-shot "
      f"({e(FS)}) is nominally behind B2 ({e(B2)}) and B4 ({e(B4)}), but neither difference is significant. Few-shot and "
      f"CoT prompts improve the pooled error of some models, but no test against zero-shot is significant. The stated 80% "
      f"intervals contained the measured value only 14 to 44% of the time for the Gemini models, so they should not be "
      f"used as uncertainty estimates. Pro tends to predict too short a time (median bias -0.15 to -0.21 in log10).")
    fig("fig1_accuracy", "Figure 1. Error and block-size regret of all methods, with 95% intervals over kernels.")
    fig("fig2_scatter", "Figure 2. Predicted against measured runtime; the band is a factor of two.")

    h("5.2 Hybrid (RQ3)", 2)
    HM = [f"{m} hybrid {k}" for m in ("3.1 Pro", "3.5 Flash-Lite", "3.1 Flash-Lite", "Gemma 4 31B")
          for k in ("H1 roofline", "H2 calibrated", "H3 XGBoost")]
    table([["Method", "Error [95% CI]", "Within 2x", "Block regret"]]
          + [[m, ci(m), f"{100 * H.loc[m, 'within_2x']:.0f}%", reg(m)] for m in HM], "Table 2. Hybrid prediction.")
    p(f"H2 with Pro reaches {e(H2)}, nominally the best LLM-based result, but it is not significantly better than Pro "
      f"few-shot, and for 3.5 Flash-Lite few-shot ({e('3.5 Flash-Lite few-shot')}) is nominally better than H2 "
      f"({e('3.5 Flash-Lite hybrid H2 calibrated')}). The significant result is H3 against B3: the same model class "
      f"improves from {e(B3)} to {e(H3)} (Pro; Holm p < 0.001) when it receives the LLM counts. So the LLM supplies "
      f"information that static compiler features lack.")
    fig("fig3_features", "Figure 3. Counts extracted by Gemini 3.1 Pro against Nsight Compute.")
    p("Counts. Pro's median error is 0.023 for FLOPs, 0.001 for DRAM bytes read and 0.176 for integer instructions. Gemma, "
      "which can be run locally, is similar for FLOPs and reads. Written bytes look poor (0.22), but most of this comes "
      "from the reference: for kernels whose output size is known exactly, ncu reports 2.7% of the written bytes at 0.25 "
      "MiB, 17% at 1 MiB, 94% at 16 MiB and 99.8% at 256 MiB, as expected when results stay in the 5.5 MiB write-back L2. "
      "Above twice the L2 size the LLM formulas are within a factor of two on 97% of rows. The same effect biases every "
      "method that uses ncu write counts.")
    fig("fig4_decomposition", "Figure 4. Effect of the LLM counts on a roofline against the error of that roofline.", 3.8)
    p("Error decomposition. Replacing ncu counts by LLM counts changes the plain roofline by a median of 0.023 (Pro) to "
      "0.033, while the roofline with ncu counts is off by 0.269. This measures the effect on the prediction, not the "
      "accuracy of every count, since an error in a non-dominant roofline term is hidden by the maximum. It still shows "
      "that better time models would help more than better counting here.")

    h("5.3 Trends and block size (RQ4)", 2)
    p(f"The per-kernel rank correlation is 0.96 to 0.99 for every method, including B0, because runtime is dominated by n; "
      f"it does not separate methods. Block-size choice does: Pro few-shot has a mean regret of {reg(FS)}, as low as B4 "
      f"({reg(B4)}), while the roofline methods B1, B2, H1 and H2 have 24 to 33%, since they barely model how block size "
      f"affects scheduling and occupancy. H3 reaches {reg(H3)}.")
    fig("fig6_curves", "Figure 5. Runtime against n for contrasting kernel pairs; the dotted line marks traffic beyond the L2.", 5.0)

    h("5.4 Memorization and ablations (RQ5)", 2)
    p("We renamed every identifier in 20 public kernels and neutralized the description of n; on cuda2 the renamed "
      "kernels gave correct results and the same register and shared-memory usage as the originals. Error changed by "
      "-0.081 and +0.008 (3.5 Flash-Lite zero-shot and CoT) and by -0.032 and +0.030 (Pro). There is no consistent loss, "
      "although 20 kernels cannot exclude a modest effect. Pro few-shot has a "
      "slightly higher error on our own kernels than on public ones (0.200 against 0.180), but so does B2 (0.154 against 0.112).")
    fig("fig5_obfuscation", "Figure 6. Per-kernel error with original and renamed identifiers.")
    p("Removing the GPU specification raised the zero-shot error of 3.5 Flash-Lite from 0.257 to 0.267 and of Pro from "
      "0.234 to 0.276 (worse on 38 of 51 kernels; p = 0.018 before and 0.37 after correction). The prompt still named the "
      "sm_75 architecture, so this removes the numbers rather than the GPU generation. Removing the grid size had no "
      "significant effect.")
    fig("fig7_ablation", "Figure 7. Ablations of the zero-shot prompt.", 5.0)

    h("5.5 Why predictions fail", 2)
    p("Signed median log10 errors below are for B2, B4, Pro few-shot and Pro H2; counters are medians over "
      "configurations. The causes are consistent with the counters but were not measured directly.")
    bullets([
        "hist_atomic (-1.92, -1.69, -0.61, -2.00): all input bytes update 256 shared bins. Memory throughput is 4.6% and "
        "SM throughput 0.5%, so neither roofline resource is busy; serialized atomics are a likely cause. The LLM is "
        "closest, possibly because contention is visible in the code but not in operation counts.",
        "sieve_shared and sieve_global (Pro few-shot -0.97, -0.91): irregular atomic updates and load imbalance; SM "
        "throughput is only 10 to 15%.",
        "hb_bsearch (-0.30, -0.46, -0.62, -0.53): occupancy is 95%, but memory throughput 43% and SM throughput 13%, "
        "consistent with dependent random loads.",
        "cs_recursive_gaussian (Pro few-shot -0.61): one thread per image column, 25% occupancy and 4% memory and SM "
        "throughput, so latency rather than throughput dominates.",
        "jacobi_thread and jacobi_warp: the same DRAM bytes and FLOPs, but 3.5 times apart; occupancy is 25% against 95% "
        "and memory throughput 46% against 90%.",
        "transpose_naive and transpose_tiled: the same DRAM bytes and within 5% of each other, yet Pro zero-shot and "
        "few-shot predict the naive version about three times too slow.",
        "vec_div and vec_fdividef: ten times fewer counted FLOPs but the same runtime (84% memory throughput); Pro "
        "correctly predicts nearly equal times."])

    h("5.6 Fine-tuning a small model (RQ6)", 2)
    if ft:
        p(f"We fine-tuned Qwen2.5-Coder-1.5B with LoRA (rank 16) and a regression head, training one model per fold and "
          f"predicting only held-out groups. Settings were fixed before any test score was computed. The control trains "
          f"only the head on the frozen model. LoRA reaches {ci(LORA)} and the control {ci(FROZ)}, against {e(B3)} for "
          f"B3, {e(B4)} for B4 and {e(FS)} for Pro few-shot; block regret is {reg(LORA)} and {reg(FROZ)}.")
        todo("One or two sentences interpreting this result (see results/analysis/paired.md).")
        p("Training used a rented A100, because the model does not run on CIMS in the available time; the saved "
          "predictions are in results/finetune. One seed was used.")
    else:
        todo("Fine-tuning results are not in yet.")

    h("5.7 Limitations", 2)
    p("One GPU and 51 kernels; hosted models may change; K differs between models; Gemma CoT was not run; 6 LLM answers "
      "were unusable and the other samples of those kernels were used; ncu under-counts writes that stay in the L2. "
      "H3 differs slightly by platform (at most 0.014); the values here are from cuda2.")

    h("6. Conclusions")
    bullets([
        "Reading only source code, current LLMs predict CUDA runtime on this GPU to within about a factor of 1.5 at the "
        "median; we found no significant difference from baselines that use profiler counters, but 51 kernels cannot "
        "resolve small gaps.",
        "LLMs count FLOPs and bytes read well, and their counts significantly improve a static-feature model; the time "
        "model is the larger source of error.",
        "Atomics, irregular access and latency-bound kernels are predicted worst, and block-size choice needs a model of "
        "scheduling, not only of work."])

    h("Acknowledgment")
    todo("Adjust to the course policy: AI tools (Claude) were used for code, analysis scripts and drafting; the study's "
         "LLMs were Gemini and Gemma.")
    (TEX / "main.tex").write_text(PRE + "\n".join(L) + BIB, encoding="utf-8", newline="\n")
    print(f"wrote {TEX / 'main.tex'} (fine-tuning section: {'filled' if ft else 'pending'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
