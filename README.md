# Predicting CUDA Kernel Runtime with Large Language Models

Can an LLM predict how long a CUDA kernel will run just by reading its source code, without running it on the GPU? If it can, choosing kernel variants and launch configurations becomes much cheaper, since today every candidate has to be timed on the target GPU.

This project measures **51 CUDA kernels at 1,488 problem-size and block-size configurations** on an RTX 2080 Ti, then tests how well LLMs predict their runtimes: directly, and through a **hybrid** in which the LLM reads the code and writes formulas for its floating-point work, integer work and DRAM traffic, while a calibrated roofline performance model turns those counts into time.

NYU Courant, *GPUs: Architecture and Programming*, Fall 2026 (Project 2).

![Accuracy of every method](figures/fig1_accuracy.png)

## Key results

Error is the median absolute log10 error (0.182 means within a factor of about 1.5). Every kernel is predicted by a model that never saw its group.

| Method | Error |
|---|---:|
| Calibrated roofline using the test kernel's own profiler counters (B2) | 0.135 |
| **Hybrid: Gemini 3.1 Pro counts + calibrated roofline (H2)** | **0.160** |
| XGBoost with profiler counters (B4) | 0.160 |
| **Gemini 3.1 Pro, direct prediction with retrieved examples** | **0.182** |
| XGBoost on static features only (B3) | 0.551 |
| XGBoost on static features + LLM counts (H3) | 0.218 |

- **LLM counts can replace profiler counts.** In the same time model, swapping Nsight Compute counts for LLM-derived counts changes the error by only **+0.002** (95% interval −0.016 to +0.018). The time model, not the counting, limits accuracy.
- **LLM counts make a static model much better:** adding them to a static-feature XGBoost model cuts its error from **0.551 to 0.218** (Holm-corrected Wilcoxon p < 0.001).
- **Choosing the block size:** Gemini 3.1 Pro few-shot has a mean block regret of **5.1%**, against **24–33%** for roofline methods.
- **A profiler pitfall:** Nsight Compute sees only part of the DRAM writes while the output fits in the L2 cache (2.7% at 0.25 MiB, 99.8% at 256 MiB), which biases profiler-based baselines too.
- **LLMs are overconfident:** their stated 80% intervals contain the true runtime far less often than 80% of the time.
- **Fine-tuning a small model** (Qwen2.5-Coder-1.5B, LoRA + regression head) reaches 0.494 on held-out kernels: better than its frozen control, but it memorizes its training kernels and does not generalize.
- **Memorization test:** renaming identifiers in 20 kernels gives no consistent change in accuracy.

The full findings, with the kernels where every method fails and why (from profiler evidence), are in [docs/FINDINGS.md](docs/FINDINGS.md). The report source is in [report/latex/main.tex](report/latex/main.tex).

## Method

- **Kernels:** 51 kernels from HeCBench and the CUDA samples ([`kernels/public/`](kernels/public/)) and my own ([`kernels/novel/`](kernels/novel/)), each with a `meta.yaml` (source, license, tags), plus 20 renamed copies for the memorization test ([`kernels/obfuscated/`](kernels/obfuscated/)).
- **Measurements:** cudaEvent timing without a profiler (warm-up launches, 50 timed launches, median, L2 flushed between launches), a separate Nsight Compute pass for counters, and measured bandwidth and FLOP ceilings. Every kernel is checked against a CPU reference.
- **Models:** Gemini 3.1 Pro, Gemini 3.1 Flash-Lite, Gemini 3.5 Flash-Lite and the open-weight Gemma 4 31B, with zero-shot, chain-of-thought and retrieved few-shot prompts, several samples per prompt.
- **Baselines B0–B5:** from simple scaling to rooflines and XGBoost models, some with the test kernel's profiler counters (a strong reference that an LLM-only method does not get).
- **Evaluation:** grouped 5-fold cross-validation by source program, median absolute log10 error with bootstrap intervals, paired Wilcoxon tests with Holm correction, per-kernel rank correlation and block-size regret.
- **Reproducibility:** all 4,648 LLM answers are cached in [`llm/cache/`](llm/cache/), so every table and figure rebuilds with no API calls; 195 unit tests.

## Reproduce

Requires Python 3.12. The measurements and LLM answers are saved, so this part needs **no GPU, no network and no API key**:

```bash
source env/modules.sh && bash env/setup_venv.sh   # pinned packages in env/requirements.txt
make test          # unit tests
make baselines     # baselines B0-B5      -> results/baselines/
make hybrid        # hybrid H1-H3         -> results/hybrid/
make obfuscation   # renamed-code test    -> results/obfuscation/
make figures       # all statistics and figures -> results/analysis/, figures/
```

Compiling and timing the kernels needs an NVIDIA GPU with CUDA 12.6 (measured on an RTX 2080 Ti, `-arch=sm_75`); calling an LLM again needs an API key in a git-ignored `.env`. See [readme.txt](readme.txt) for every step, including the measurement sweep and fine-tuning.

## Repository layout

| Folder | Contents |
|---|---|
| [`kernels/`](kernels/) | The CUDA kernels, with sources and licenses in each `meta.yaml` |
| [`harness/`](harness/) | Timing, Nsight Compute profiling, sweeps, static features, ceilings |
| [`data/`](data/) | Measurements (`data/processed/dataset.csv`), splits, GPU specification |
| [`llm/`](llm/) | Prompts, model clients, response cache, parsing |
| [`models/`](models/) | Baselines and the hybrid time models |
| [`eval/`](eval/) | Metrics, statistics, case studies |
| [`finetune/`](finetune/) | LoRA training script and data |
| [`results/`](results/), [`figures/`](figures/), [`report/`](report/) | Result tables, figures and the LaTeX report |
| [`docs/`](docs/) | Findings and the project plan |
| [`PROGRESS.md`](PROGRESS.md) | The project log: steps, decisions and commands run |

## Tech

CUDA · Nsight Compute · Python · Gemini and Gemma APIs · XGBoost · PyTorch, Transformers, PEFT (LoRA) · SymPy · SciPy statistics · LaTeX
