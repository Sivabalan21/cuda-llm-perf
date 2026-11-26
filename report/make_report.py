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
\usepackage{mathptmx,graphicx,booktabs,xcolor,amsmath}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit}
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
\begin{thebibliography}{99}
\bibitem{roofline} S. Williams, A. Waterman, and D. Patterson. \textbf{Roofline: an insightful visual performance model for
multicore architectures}. Communications of the ACM, 52(4):65--76, 2009.
\bibitem{hongkim} S. Hong and H. Kim. \textbf{An analytical model for a GPU architecture with memory-level and thread-level
parallelism awareness}. In ISCA, pages 152--163, 2009.
\bibitem{baghsorkhi} S. S. Baghsorkhi, M. Delahaye, S. J. Patel, W. D. Gropp, and W. W. Hwu. \textbf{An adaptive performance
modeling tool for GPU architectures}. In PPoPP, pages 105--114, 2010.
\bibitem{gpumech} J.-C. Huang, J. H. Lee, H. Kim, and H.-H. S. Lee. \textbf{GPUMech: GPU performance modeling technique based on
interval analysis}. In MICRO, pages 268--279, 2014.
\bibitem{gpgpusim} A. Bakhoda, G. L. Yuan, W. W. L. Fung, H. Wong, and T. M. Aamodt. \textbf{Analyzing CUDA workloads using a
detailed GPU simulator}. In ISPASS, pages 163--174, 2009.
\bibitem{accelsim} M. Khairy, Z. Shen, T. M. Aamodt, and T. G. Rogers. \textbf{Accel-Sim: an extensible simulation framework for
validated GPU modeling}. In ISCA, pages 473--486, 2020.
\bibitem{braun} L. Braun, S. Nikas, C. Song, V. Heuveline, and H. Fr\"oning. \textbf{A simple model for portable and fast
prediction of execution time and power consumption of GPU kernels}. arXiv:2001.07104, 2020.
\bibitem{neusight} S. Lee, A. Phanishayee, and D. Mahajan. \textbf{Forecasting GPU performance for deep learning training and
inference}. arXiv:2407.13853, 2024.
\bibitem{bolet} G. Bolet, G. Georgakoudis, H. Menon, K. Parasyris, N. Hasabnis, H. Estes, K. W. Cameron, and G. Oren.
\textbf{Can large language models predict parallel code performance?} arXiv:2505.03988, 2025.
\bibitem{gpuflopbench} G. Bolet, G. Georgakoudis, K. Parasyris, H. Menon, N. Hasabnis, K. W. Cameron, and G. Oren.
\textbf{Counting without running: evaluating LLMs' reasoning about code complexity}. arXiv:2512.04355, 2025.
\bibitem{omniwise} Z. Wang, C. Ramos, M. A. Awad, and K. Lowery. \textbf{Omniwise: predicting GPU kernels performance with LLMs}.
arXiv:2506.20886, 2025.
\bibitem{llmperf} K. N. M. Nguyen, H. D. N. Do, H. T. Le, and T. T. Dao. \textbf{LLMPerf: GPU performance modeling meets large
language models}. arXiv:2503.11244, 2025.
\bibitem{xgboost} T. Chen and C. Guestrin. \textbf{XGBoost: a scalable tree boosting system}. In KDD, pages 785--794, 2016.
\bibitem{lora} E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen. \textbf{LoRA: low-rank
adaptation of large language models}. arXiv:2106.09685, 2021.
\bibitem{qwen} B. Hui et al. \textbf{Qwen2.5-Coder technical report}. arXiv:2409.12186, 2024.
\bibitem{hecbench} Z. Jin and J. S. Vetter. \textbf{A benchmark suite for improving performance portability of the SYCL
programming model}. In ISPASS, pages 325--327, 2023.
\end{thebibliography}
\end{document}
"""


FIG = r"""\begin{figure}[htbp]\centering
\begin{tikzpicture}[font=\small, node distance=4mm and 7mm,
  box/.style={draw, rounded corners, align=center, minimum height=9mm, text width=27mm},
  llm/.style={box, fill=blue!8}, num/.style={box, fill=gray!12}, arr/.style={-{Stealth[length=2mm]}}]
\node[box] (src) {Kernel source\\+ size meaning};
\node[box, below=of src] (gpu) {GPU specification\\+ measured ceilings};
\node[box, below=of gpu] (cfg) {Configurations\\$(n, \text{block}, \text{grid})$};
\node[llm, right=12mm of gpu, yshift=11mm] (d) {LLM: direct\\(zero-shot, CoT,\\few-shot)};
\node[llm, right=12mm of gpu, yshift=-11mm] (x) {LLM: counts as\\formulas in $n$, block};
\node[box, right=of d] (dt) {$\log_{10}$ runtime\\per configuration};
\node[num, right=of x] (ev) {Safe parsing,\\evaluation at each $(n, \text{block})$};
\node[num, right=of ev] (tm) {Time model\\H1 / H2 / H3};
\node[box, above=of tm] (ht) {$\log_{10}$ runtime\\per configuration};
\draw[arr] (src.east) -- (d.west); \draw[arr] (src.east) -- (x.west);
\draw[arr] (gpu.east) -- (d.west); \draw[arr] (gpu.east) -- (x.west);
\draw[arr] (cfg.east) -- (d.west); \draw[arr] (cfg.east) -- (x.west);
\draw[arr] (d) -- (dt); \draw[arr] (x) -- (ev); \draw[arr] (ev) -- (tm); \draw[arr] (tm) -- (ht);
\end{tikzpicture}
\caption{Direct prediction (top) and the proposed hybrid (bottom). Blue: done by the LLM; gray: deterministic code.}
\end{figure}
"""
EQ = r"""\begin{equation}
t = L + \operatorname{smax}_8\!\left(\frac{F}{\alpha P_{32}}, \frac{B}{\beta W}, \frac{I}{\gamma P_{32}/2}\right)
\cdot \frac{\lceil w \rceil}{w} \cdot \max\!\left(1, \frac{o^*}{o}\right)
\end{equation}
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
        t = re.sub(r"(?<![\w.])-(?=\d)", "$-$", t)
        return re.sub(r" ?\[\[(\w+(?:,\w+)*)\]\]", r"~\\cite{\1}", t)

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

    def raw(t):
        L.append(t + "\n")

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
    p(f"Choosing kernel variants and launch configurations normally requires running every candidate on the target GPU, "
      f"so a model that predicts CUDA kernel runtime from source code would make tuning and automatic kernel search much "
      f"cheaper. We study whether large language models (LLMs) can provide such predictions, and propose a hybrid in which "
      f"the LLM reads the code and writes formulas for its floating-point work, integer work and DRAM traffic, while a "
      f"calibrated performance model turns these counts into time. On 51 kernels measured at 1,488 problem-size and "
      f"block-size configurations on an RTX 2080 Ti, with every kernel predicted by a model that never saw its group, the "
      f"best direct prediction (Gemini 3.1 Pro with two retrieved examples) has a median absolute log10 error of {e(FS)} (a "
      f"factor of 1.5) and the hybrid {e(H2)}, close to a calibrated roofline that uses profiler counters of the test "
      f"kernel ({e(B2)}). In the same time model, the LLM counts replace the profiler counts with a median change in error "
      f"of only +0.002 (95% interval -0.016 to +0.018), and adding them to a static-feature model reduces its error from "
      f"{e(B3)} to {e(H3)}; the time model, not the counting, limits accuracy.")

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
    p("Work on predicting GPU performance can be grouped by where the knowledge about the program and about the hardware "
      "comes from: equations, detailed simulation, models trained on measurements, or language models that read code.")
    p("Analytical models describe the hardware with equations. The roofline model [[roofline]] bounds performance by peak "
      "compute and by memory bandwidth times operational intensity. Later models add GPU-specific mechanisms: memory-level "
      "and thread-level parallelism [[hongkim]], a performance modeling tool for GPU architectures [[baghsorkhi]], and "
      "interval analysis [[gpumech]]. Pros: they are cheap to evaluate, need few or no measurements, and explain their "
      "predictions. Cons: they need a description of the work, such as operation counts and memory traffic, which must "
      "come from a programmer, a compiler, a profiler or a trace, and the simplest ones ignore effects such as the "
      "serialization of atomics, which matter in our results.")
    p("Simulators replace equations with a model of the machine that is run step by step. GPGPU-Sim [[gpgpusim]] executes "
      "CUDA workloads on a detailed GPU model, and Accel-Sim [[accelsim]] adds a trace-driven front end for NVIDIA's native "
      "instruction set and infrastructure for validating the model against hardware. Pros: they can represent contention "
      "and caching that simple equations miss. Cons: every input has to be simulated, which is far slower than running it, "
      "and the simulator must be configured and validated for each GPU, so they do not suit quick comparisons of many "
      "kernels, sizes and block sizes.")
    p("Machine-learning models learn the link between program features and time from measurements. Braun et al. [[braun]] "
      "train random forests on hardware-independent features of 189 kernels and report median errors between 8.86% and 52% "
      "for execution time, depending on the GPU. NeuSight [[neusight]] predicts small working sets and bounds the prediction "
      "by performance laws, which helps on models and GPUs that were not used in training. Pros: once trained they are fast "
      "and need no hand-written model. Cons: they need many measurements, their features must be extracted by tools, and "
      "their accuracy depends strongly on how similar the test programs are to the training programs. Two lessons apply "
      "to us: how test programs are held out changes what an error means, and combining learning with physical limits can "
      "generalize better than learning alone. Our grouped splits and our hybrid follow these lessons.")
    p("Recent work uses large language models (LLMs) that read the source. The studies differ mainly in what is predicted. "
      "Bolet et al. [[bolet]] ask whether a kernel is compute-bound or bandwidth-bound; reasoning models reach up to 64% "
      "accuracy from source alone and 100% when profiling data is given. gpuFLOPBench [[gpuflopbench]] asks for FLOP counts "
      "and finds errors of several orders of magnitude when operations are hidden in divisions or math functions; our "
      "prompt therefore states how such operations are to be counted. Omniwise [[omniwise]] fine-tunes a model to predict "
      "counters such as bandwidth and cache hit rates on AMD GPUs. LLMPerf [[llmperf]] predicts runtime, but for OpenCL, "
      "with a mean absolute percentage error of 24.25% on generated validation programs and 46.1% on public ones. Pros: "
      "they need only the source code, and the model already knows common programming patterns. Cons: answers are not "
      "deterministic, may come from memorized code, and are hard to check, and most studies predict a single quantity "
      "(a class, a count or a counter) rather than time across problem sizes and launch configurations.")
    p("Why this is not enough: analytical models need counts that someone must supply, while the LLM studies predict "
      "classes, counts or counters, or predict time directly without checking the reasoning behind it. We are not aware "
      "of a study that lets an LLM supply operation and byte counts as formulas in the problem size, checks those counts "
      "against a profiler, feeds them to a calibrated time model, and evaluates the result on CUDA kernels across problem "
      "sizes and block sizes, with a test for memorized code. This project combines these parts on one GPU.")

    h("3. Proposed Idea")
    p("We compare two ways of using an LLM (Figure 1). In direct prediction the LLM reads the program and states runtimes. "
      "In the proposed hybrid the LLM only describes the work as formulas, and deterministic code computes the time. This "
      "section describes both and explains the reason for each choice.")
    raw(FIG)
    h("3.1 Input given to the LLM", 2)
    p("Every prompt contains the same context. (1) The program source with comments removed and the project's own "
      "header files pasted in, so that the model sees all code that runs, and comments cannot reveal the intended "
      "behavior or the expected speed. (2) A sentence that defines the problem size n for this program (for example "
      "``number of rows; each row has 784 floats''), because n means different things in different programs. (3) The GPU: "
      "name, architecture, number of SMs, limits per SM, cache sizes, and the bandwidth, FP32 and FP64 throughput and "
      "launch overhead that we measured on this GPU. Measured values are given instead of data-sheet values because they "
      "are what a kernel can actually reach. (4) The measurement protocol, including the L2 flush and the batched timing "
      "of very short kernels, because these decide what ``runtime'' means. (5) The list of configurations (n, block size "
      "and the resulting grid size). One call predicts all configurations of a kernel, so the model must keep its answers "
      "consistent across sizes, and the number of calls stays small.")
    h("3.2 Direct prediction", 2)
    p("The model returns, for every configuration, log10 of the runtime in microseconds and an 80% interval, as JSON. We "
      "ask for log10 because runtimes span more than five orders of magnitude, and an error of a factor of two should "
      "count the same for a 5 us kernel as for a 50 ms one. We test three prompts. Zero-shot gives only the context. "
      "Chain-of-thought (CoT) also asks the model to write out, before answering, the work, the DRAM traffic, the limiting "
      "resource and the effect of the block size. Few-shot adds two other kernels with their measured runtimes, chosen as "
      "the most similar device code (TF-IDF over the __global__ and __device__ functions). The examples come only from "
      "kernels in other cross-validation folds; otherwise the model could see measurements of the kernel it is predicting "
      "or of a close variant. Each prompt is sent K times (K = 3 or 5) with reasoning enabled, and the prediction is the "
      "median of the K answers in log10, which is robust to a single bad answer.")
    h("3.3 Hybrid: the LLM counts, a model computes the time", 2)
    p("The second prompt asks the model not to predict time, but to describe one call of the kernel launch as formulas in "
      "n and the block size: FP32 and FP64 floating-point operations, integer instructions, DRAM bytes read and written, "
      "the number of launches, and barriers per block. It also states the counting rules: a fused multiply-add counts as "
      "two operations, divisions and transcendental functions count as the several instructions they compile to (the "
      "main source of error found by gpuFLOPBench [[gpuflopbench]]), and data reused while it fits in the 5.5 MiB L2 is "
      "read from DRAM once. Formulas instead of numbers are requested so that one answer covers every size, and so that "
      "the model has to reason about how the work grows with n.")
    p("The formulas are never executed as code. They are split into tokens, and only numbers, n, block, the four "
      "arithmetic operators, powers, parentheses and a short list of functions (log, sqrt, ceil, floor, min, max) are "
      "accepted; only then are they parsed with SymPy. Each formula is evaluated at every configuration, and the median "
      "over the K answers is used for each quantity. These counts feed three time models of increasing flexibility.")
    p("H1 is the plain roofline [[roofline]]: time = max(FLOPs / FLOP rate, bytes / bandwidth) plus the launch overhead, "
      "with the measured ceilings. It has no fitted parameters and shows what the counts alone imply.")
    p("H2 is a calibrated roofline:")
    raw(EQ)
    p("where F, B and I are the LLM's FLOP, byte and integer counts, P32 and W are the measured FP32 throughput and "
      "bandwidth, smax8 is a smooth maximum (the 8-norm), w is the number of waves of thread blocks, o is the occupancy "
      "computed from the compiled kernel, and L, alpha, beta, gamma and o* are five parameters fitted by robust least "
      "squares on log10 time, using only kernels of the other folds. The smooth maximum allows two resources to be "
      "nearly balanced, the wave factor charges for a partly empty last wave, and the occupancy term slows kernels that "
      "cannot keep enough warps active. Five parameters are few enough to fit from about 40 kernels without overfitting.")
    p("H3 is gradient-boosted trees (XGBoost [[xgboost]]) on static features of the compiled kernel (instruction mix, "
      "registers, shared memory, occupancy, waves, log n and grid size) plus the logarithms of the LLM counts. It can learn "
      "effects that H2 does not model, such as how the block size interacts with scheduling, but it needs training data.")
    h("3.4 Why split the task", 2)
    p("Counting operations and bytes is a code-reading task, which LLMs are trained for. Turning counts into time needs "
      "exact hardware numbers and arithmetic, which an equation does reliably and an LLM does not. Splitting the task also "
      "makes every prediction explainable: the counts can be compared with a profiler, so a wrong runtime can be traced "
      "either to a wrong count or to the time model. Section 5.2 uses this to locate the main source of error.")
    h("3.5 Guarding against misleading results", 2)
    bullets([
        "Leakage: all variants and sizes of a program stay in the same fold, and few-shot examples and model fitting use "
        "only other folds.",
        "Memorization: we rename every identifier in 20 public kernels and repeat the predictions (Section 5.4).",
        "Unfair baselines: B1, B2 and B4 receive profiler counters of the test kernel, which the LLM never sees, so they "
        "are a strong reference rather than a weak one.",
        "Noise: K samples per prompt, 95% bootstrap intervals over kernels and Holm-corrected paired tests."])

    h("4. Experimental Setup")
    p("Hardware and software: CIMS cuda2, device 0, NVIDIA RTX 2080 Ti (Turing, 68 SMs, 5.5 MiB L2, 11 GB GDDR6), CUDA "
      "12.6 (nvcc 12.6.85, ncu 2024.3.2), nvcc -O3 -arch=sm_75, SM clock 1350 MHz. Measured ceilings: 557 GB/s DRAM "
      "(STREAM triad), 11.3 TFLOP/s FP32, 304 GFLOP/s FP64; launch overhead 2.9 us (single) and 1.9 us (batched).")
    p("Kernels: 51 programs in 34 groups: 18 from HeCBench [[hecbench]], 14 from the CUDA samples and 19 of our own (5 "
      "coursework, 5 variants, 9 new). Each is a stand-alone program with a CPU reference against which every result is "
      "checked. Every kernel runs at 6 problem sizes, chosen per kernel to span working sets below and above the L2, and "
      "at block sizes 64, 128, 256, 512 and 1024 where the kernel allows them (46 kernels have all five, 5 have three or "
      "four), giving 1,488 configurations. The runtime of a kernel varies by a median factor of about 300 over its sizes.")
    p("Labels: CUDA events without a profiler, 5 warm-up and 50 timed launches, median, with the L2 flushed before each "
      "launch; kernels under 10 us are timed in back-to-back batches (105 configurations). 1,486 of 1,488 configurations "
      "passed the 5% variation limit (median CV 0.6%); runtimes span 2.5 us to 138 ms. A repeat sweep drifted by a median "
      "factor of 1.001 (5th to 95th percentile 0.994 to 1.019). Counters come from a separate Nsight Compute pass.")
    p("Models: Gemini 3.1 Flash-Lite and Gemini 3.5 Flash-Lite (K=5), Gemini 3.1 Pro (K=3) and the open-weights Gemma 4 "
      "31B (K=3, no CoT), called through the Gemini API on 20 and 21 November 2026 with the provider's default temperature "
      "and the highest reasoning level; Gemini 3.1 Pro was allowed 65,536 output tokens. Every request and response, "
      "including the model's reasoning summary, is stored with a hash of the model, prompt and sample number, so all "
      "results can be rebuilt without calling a model. Of all answers, 6 could not be used (2 not valid JSON, 4 with a "
      "formula that did not parse); the other samples of those kernels were used.")
    p("Software: Python 3.12 with NumPy 1.26, pandas 2.2, SciPy 1.13, SymPy 1.13 and XGBoost 2.1 (depth 5, learning rate "
      "0.05, 500 rounds). The fine-tuning of Section 5.6 used PyTorch, Transformers 4.49 and PEFT 0.14 on one NVIDIA "
      "A100 (40 GB).")
    p("Baselines: B0 median by size; B1 plain roofline with ncu counts; B2 calibrated roofline with ncu counts; B3 XGBoost "
      "on static features; B4 XGBoost on static features and ncu counts. B1, B2 and B4 use counters measured on the test "
      "kernel, which an LLM reading only source code does not have.")
    p("Evaluation: 5-fold cross-validation grouped by source program. The main metric is the median of |log10(predicted / "
      "measured)|; 0.30 corresponds to a factor of two. We report 95% cluster-bootstrap intervals over kernels (2,000 "
      "resamples) and paired Wilcoxon tests on per-kernel medians with a Holm correction. With 51 kernels the tests detect "
      "only large differences, so a non-significant result does not show that two methods are equal. Block-size regret is "
      "the slowdown of the chosen block size relative to the best one.")

    h("5. Experiments and Analysis")
    p("Measures of success. We consider the LLM approaches successful if (1) their median error is clearly lower than "
      "that of the baselines that also lack measurements of the test kernel (B0 and B3) and close to that of the "
      "baselines that use its profiler counters (B2 and B4); (2) they pick block sizes with low regret; (3) the extracted "
      "counts are within a factor of two of Nsight Compute for most configurations; and (4) accuracy does not drop when "
      "identifiers are renamed. The experiments below measure each of these.")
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
      "0.234 to 0.276 (worse on 38 of 51 kernels; p = 0.018 before and 0.39 after correction). The prompt still named the "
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
    assert ft, "results/finetune is missing"
    p(f"We fine-tuned Qwen2.5-Coder-1.5B [[qwen]] with LoRA [[lora]] (rank 16, 40 epochs) and a linear head that predicts "
      f"log10 runtime from the hidden state at each configuration line and from n, block and grid size. One model was "
      f"trained per fold and predicts only held-out groups; a control trains only the head on the frozen model. LoRA "
      f"reaches {ci(LORA)} and the control {ci(FROZ)}. LoRA is significantly better than the control (Holm p = 0.007), but "
      f"significantly worse than B4 ({e(B4)}) and Pro few-shot ({e(FS)}; Holm p < 0.001 for both). It is not significantly "
      f"different from B3 ({e(B3)}), and its block regret ({reg(LORA)}) is higher than that of B3 ({reg(B3)}).")
    p("On training kernels the LoRA models reach an error of 0.08 to 0.09, against 0.49 on held-out kernels. About 41 "
      "training kernels are enough to fit but not to generalize, which agrees with the remark of Bolet et al. [[bolet]] "
      "that fine-tuning needs much more data. A model that already understands code and is used as a counter makes better "
      "use of a small data set.")
    p("A correction is reported for transparency. In a first run the configuration lines were shuffled in training but "
      "sorted at test time, and the errors were 0.727 (LoRA) and 1.007 (control). We found the mismatch after scoring that "
      "run. The second run kept the data, the settings and the seed and changed only the test order (mean of eight random "
      "orders). Sorting the lines alone raises the error on training kernels from 0.09 to about 0.5 to 0.6, which confirms "
      "the cause; the first run is kept in results/finetune. Both runs used one seed and a rented NVIDIA A100, because "
      "training was not feasible on CIMS in the time available.")

    h("5.7 Size of the differences", 2)
    p("A non-significant test does not say how large a difference could be, so we also give 95% bootstrap intervals for the "
      "median per-kernel difference in error. This analysis was added after the main results were known, and the intervals "
      "are not adjusted for multiple comparisons, unlike the Holm p-values. A negative value means that A is more accurate; "
      "0.04 in log10 is about 10%.")
    Q = pd.read_csv(A / "paired.csv").set_index(["A", "B"])
    sel = [(H2, B2), (H2, B4), (H2, FS), (FS, B2), (FS, B4), (H3, B4), (H3, B3), ("3.1 Pro zero-shot", FS),
           ("Gemma 4 31B few-shot", FS), ("3.1 Pro zero-shot [no GPU specs]", "3.1 Pro zero-shot"), (LORA, FROZ), (LORA, FS)]
    table([["A", "B", "A - B [95% CI]", "Holm p"]]
          + [[x, y, "{:+.3f} [{:+.3f}, {:+.3f}]".format(*Q.loc[(x, y), ["median_diff", "diff_lo", "diff_hi"]]),
              "<0.001" if Q.loc[(x, y), "p_holm"] < 0.001 else f"{Q.loc[(x, y), 'p_holm']:.3f}"] for x, y in sel],
          "Table 3. Differences in median error between selected methods.")
    p("H2 and B2 use the same calibrated time model, the first with LLM counts and the second with ncu counts. Their "
      "difference is +0.002 with an interval of -0.016 to +0.018, so for a typical kernel the LLM counts can replace the "
      "profiler counts in this model with a change in error of at most about 4%. This is the clearest evidence of close "
      "agreement. The intervals of Pro few-shot against B2 and B4 are wider: they allow Pro few-shot to be slightly better "
      "or up to about 0.1 (25 to 30%) worse, so those comparisons remain open. For Pro without GPU specifications the "
      "interval excludes zero although the corrected p-value is 0.39, so we treat that effect as suggestive.")

    h("5.8 Limitations", 2)
    p("One GPU and 51 kernels; hosted models may change; K differs between models; Gemma CoT was not run; 6 LLM answers "
      "were unusable and the other samples of those kernels were used; ncu under-counts writes that stay in the L2. "
      "H3 differs slightly by platform (at most 0.014); the values here are from cuda2.")

    h("6. Conclusions")
    bullets([
        "Reading only source code, current LLMs predict CUDA runtime on this GPU to within about a factor of 1.5 at the "
        "median; we found no significant difference from baselines that use profiler counters, but 51 kernels cannot "
        "resolve small gaps.",
        "LLMs count FLOPs and bytes read well: in a calibrated roofline their counts replace profiler counts with almost "
        "no change for a typical kernel, and they significantly improve a static-feature model. The time model is the "
        "larger source of error.",
        "Atomics, irregular access and latency-bound kernels are predicted worst, and block-size choice needs a model of "
        "scheduling, not only of work."])

    (TEX / "main.tex").write_text(PRE + "\n".join(L) + BIB, encoding="utf-8", newline="\n")
    print(f"wrote {TEX / 'main.tex'} (fine-tuning section: {'filled' if ft else 'pending'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
