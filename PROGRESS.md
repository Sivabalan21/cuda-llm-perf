# Progress log

## Current step
**Step 6/6b: DONE (2026-11-20).** 51 kernels build and are correct on cuda2.
**Step 7: DONE (2026-11-20).**
**Step 8** (sweep): `probe_sizes.py`, `run_sweep.py` (timing + ncu passes, resumable, CV gate, nvidia-smi logging),
`build_dataset.py` (join + QC), `overnight.sh` written; 92 local tests pass. Probe: 50/51 kernels fine at their largest
size (max launch 65 ms, so no sizes shrunk); hb_silu failed once at n=33554432 but passed 4/4 reruns (intermittent, cause unknown;
every sweep config verifies, so a recurrence is marked `wrong`). Smoke run (8 timing + 4 ncu configs) passed end to end.
**Step 8: DONE (2026-11-20).** sweep1 ran on cuda2 Fri 2026-11-20 morning, finishing at 12:42 EST. Dataset:
`data/processed/dataset.csv` (1488 rows); results are under "Done". Optional: a timing-only repeat sweep `sweep2` for drift.
**Step 9: DONE (2026-11-20)** (laptop only): `eval/splits.py` writes `data/splits.json`; `eval/metrics.py` holds the metrics;
`tests/test_eval.py` has 21 tests; the full suite gives 113 passed, 3 skipped. On cuda2's pinned venv, test_eval also passes (21/21).
**Step 10: DONE on the laptop (2026-11-20)**: `models/baselines.py` (B0–B5), `results/baselines/{table.md,metrics.json,preds_*.csv}`,
`tests/test_baselines.py` (11 tests; full suite 124 passed, 3 skipped). **Rerun on cuda2: the committed results are the
CIMS ones** (B0–B2 identical; XGBoost differs slightly by platform, see step 10).
sweep2 (timing-only repeat) finished 2026-11-20 at 13:30: **drift median 1.001, p5 0.994, p95 1.019** (n=1488).
**Step 11: DONE for the cheap tier (2026-11-20)**: `llm/` (clients, cache, ledger, context, prompts, parse, run_llm), with
`tests/test_llm.py` (51 tests; full suite 175 passed, 3 skipped). 7 free Gemini calls made; all returned valid JSON.
Frontier tier (needs an Anthropic key and a budget OK) and open tier (Vast.ai, Monday) are still to be checked.
**Step 12: IN PROGRESS (go given 2026-11-20).** Free Gemini tier only (no Anthropic spend). Finished, K=5, all 51 kernels,
100% parsed: zero-shot on gemini-3.1-flash-lite-think (`results/llm/step12`) gives median |log10| 0.270; on
gemini-3.5-flash-lite-think (`step12_35lite`) it gives 0.257. Baselines: B2 0.135, B4 0.160. Paused at the daily quota:
3.1 CoT 85/255, 3.1 few-shot 88/255, 3.5 CoT 140/240 (48 kernels). Rerun the same commands after 03:00 ET; they resume from the cache.
Scoring: `python eval/llm_results.py --run step12 step12_35lite step12_35lite_cot ... --out results/llm/step12_summary`.
**Step 12 DONE 2026-11-21** (plus step 15 frontier rows): 9 runs (3.1 Flash-Lite, 3.5 Flash-Lite K=5; 3.1 Pro K=3) x
{zero, CoT, few-shot}, 51 kernels, 1,989 answers, all parsed. Free tier for the morning; from 13:55 a credited hackathon
key (Tier 3, internal billing, usable until 21:00 ET; ledger cap $400). Table: `results/llm/step12_summary/summary.md`.
Best LLM: Pro few-shot 0.182 median |log10| (B2 0.135, B4 0.160); Pro picks blocks as well as B4 (regret 5.1%).
**Step 13 (go 2026-11-21):** `llm/obfuscate.py`, 20 public kernels in `kernels/obfuscated/`. cuda2 check
(`python llm/obfuscate.py --build --check`): **20/20 OK** (correct at 2 sizes, identical ptxas registers/shared memory).
Runs `step13_{35lite,pro}_{zero,cot}` (zero-shot and CoT only: few-shot retrieval would key on the original code).
**Step 13 DONE 2026-11-21:** `eval/obfuscation.py` -> `results/obfuscation/`. Delta median |log10| (obfuscated -
original, 20 kernels): 3.5 Flash-Lite zero -0.081 / CoT +0.008; Pro zero -0.032 / CoT +0.030. No sign that names help
(the one p<0.05 is in the "obfuscated is better" direction; not significant after Holm). Obfuscation also neutralised
the description of n, so it removes names and hints together. cs_fdtd3d was re-run after the include-hoisting fix.
**Step 14 DONE 2026-11-21:** `models/hybrid.py` -> `results/hybrid/`. H2 (calibrated roofline on LLM counts): Pro 0.160
(B4 with ncu counts: 0.160; difference n.s.), 3.5 Flash-Lite 0.212, 3.1 Flash-Lite 0.207, Gemma 4 0.211. Feature check vs ncu (Pro): FLOPs
0.023, DRAM read 0.001, DRAM write 0.220 (ncu misses writes that stay in the L2: confirmed in write_check.md), int 0.176.
Decomposition: counting error 0.023 vs roofline-model error 0.27 -> the time model, not the LLM's counting, limits accuracy.
**Open model (Gemma 4 31B, gemma-4-31b-it via the hackathon key, free), all K=3, 153/153, 51 kernels:** zero-shot 0.268,
few-shot 0.222 (vs Pro few-shot 0.182, n.s.), hybrid H2 0.211. Few-shot finished 20:48 (reordered at 20:02 to cover every
kernel first). CoT not run (API time window; Gemma already reasons ~5k tokens per zero-shot answer). Gemma's rate limit is ~3 concurrent calls; a second key in the same project and the
free tier (503 overloaded) did not add capacity.
**Step 16 DONE 2026-11-24** (findings and corrections: `docs/FINDINGS.md`): `eval/collect.py`, `eval/analysis.py` (cluster bootstrap 2,000 resamples, Holm-
corrected Wilcoxon, error by tag, decomposition), `eval/case_studies.py`, `figures/make_figures.py` (7 figures), `Makefile`
(`make figures`). Ablations (zero-shot, prompt part removed): 3.5 Flash-Lite no GPU specs 0.267 / no grid 0.267 (vs 0.257,
n.s.); Pro no GPU specs 0.276 (worse on 38/51 kernels, raw p=0.018, Holm 0.35) / no grid 0.202 (n.s.). Most method-vs-
method differences among the top methods are within noise with 51 kernels; LLM counts in XGBoost (H3) vs static-only
B3 is the strongest effect (Holm p = 5e-5).
**LLM spend 2026-11-21: $358.61** at list price on the hackathon key (ledger; a few cost lines were lost to concurrent
appends before the file lock, so the real figure is slightly higher). Gemma: $0. No Anthropic spend.
**Step 17 DONE 2026-11-24:** LoRA on Qwen2.5-Coder-1.5B on a rented Vast.ai A100 (about $0.61/h; NYU HPC tried first,
the A100 did not start). Results and the run-1 correction: `docs/FINDINGS.md`. Scripts: `finetune/`.
Earlier note: **Step 17 (LoRA):** not possible via the Gemini API (no tuning endpoint on this key). Options for Sun 11-22: Vast.ai
(~$5-15, needs a spending OK) or cuda2 device 1 (free, ~1.5B model, home quota risk), or skip.
**Scope decided 2026-11-20: full plan, full scale** (see the Final decisions box in docs/PROJECT_PLAN.md), with guard rails:
kernel cutoff Sat 11-21 18:00; open model + LoRA time-boxed to Mon 11-23 and cut first; Tue/Wed for the report.
Fallback if it slips: reduced scope, ~30–35 kernels.
Week-1 exit criterion ("one kernel timed (CV < 5%) and profiled; ceilings stored") is met.
Plan: the full plan for now. **Checkpoint end of Sat 2026-11-21:** decide whether to switch to the 5-day plan
(final zip due 2026-11-25).

## Day-one results (cuda2, log: `logs/day1/day1_cuda2.log`, second run, which is the final one)
- Host / OS: cuda2.cims.nyu.edu, RHEL 9.9, kernel 5.14.0-687.61.1.el9_8.
- GPUs: 2× RTX 2080 Ti, cc 7.5, 11264 MiB, driver 595.104.02 (driver CUDA 13.2). Both idle, no processes.
  Max SM clock 2160 MHz.
- Device 0 properties (cudaGetDeviceProperties): 68 SMs, L2 = 5,767,168 B (5.5 MiB), smem/block 48 KiB,
  smem/SM 64 KiB, 65,536 regs/SM, 1024 max threads/SM (= 32 warps), clockRate 1635 MHz, memclk 7000 MHz,
  bus 352-bit (theoretical 616 GB/s).
- CUDA modules: cuda-11.4, 12.2, 12.4, **12.6 (used)**, 13.0. No separate nsight/ncu module.
- nvcc 12.6 (V12.6.85), `/usr/local/stow/cuda-12.6/bin/nvcc`. Nsight Compute **2024.3.2.0** (part of cuda-12.6). nsys present too.
- ncu defaults: `--clock-control base`, `--cache-control all` (as planned; we still pass them explicitly).
  Under ncu the SM clock was ~1345 MHz (`sm__cycles_elapsed.avg.per_second`), so base-clock locking works.
- `RmProfilingAdminOnly: 0`, so counters are open to non-admin users. No CIMS ticket needed.
- **ncu lock-file issue (solved):** `/tmp/nsight-compute-lock` belongs to another user (mode 0646), and the first run failed with
  `InterprocessLockFailed`. Fix: `export TMPDIR=/tmp/$USER` before running ncu. **Every ncu wrapper must set this.**
- **All planned metric names are valid** on this ncu/GPU: the full list in docs/PROJECT_PLAN.md ran without a metric error,
  including the † ones. `sm__maximum_warps_per_active_cycle_pct` is not in `--query-metrics`, but it is collected
  (a derived metric). `--page raw` also gives `launch__waves_per_multiprocessor`, `launch__occupancy_limit_{blocks,registers,shared_mem,warps}`
  and `sm__maximum_warps_avg_per_active_cycle` for free.
- Smoke kernel `a[i]=a[i]*2+1`, n = 2^24 floats (64 MiB), block 256: compiles (ptxas: 8 regs, no spills) and runs.
  Measured with ncu (full list, base clock, cache flushed):

  | metric | value | expected | note |
  |---|---|---|---|
  | `gpu__time_duration.sum` | 245.28 µs | — | ≈ 542 GB/s effective, ≈ 88% of 616 GB/s theoretical |
  | `dram__bytes_read.sum` | 67,131,072 B | 67,108,864 | +0.03% |
  | `dram__bytes_write.sum` | 65,869,376 B | 67,108,864 | −1.8%: ~1.2 MB of dirty lines were still in L2 when the kernel ended |
  | `..._ffma_pred_on.sum` | 16,777,216 | n | exact |
  | `..._integer_pred_on.sum` | 50,331,648 | — | 3n (index math) |
  | `launch__registers_per_thread` | 16 | ptxas said 8 | use ncu / occupancy API for allocated registers, not raw ptxas |
  | `launch__waves_per_multiprocessor` | 240.94 | 65536 / (68·4) | matches the planned waves formula |
  | `sm__warps_active.avg.pct_of_peak_sustained_active` | 83.25% | theoretical 100% | |
- Python: system `python3` is **3.9.25**; no conda on PATH.
- Disk: home on NFS, 4 GB quota (195 MB used). Local `/` (includes /tmp) is 90% full, 6.4 GB free.

## Done
- `env/day1_check.sh`: day-one verification script (sets a private TMPDIR, writes `day1_<host>.log`).
- Day-one verification on cuda2: GO on ncu. Log in `logs/day1/`.
- Step 1 code: `env/modules.sh`, `env/setup_venv.sh`, `env/requirements.txt`, `env/devprops.cu`, `env/record_env.py`,
  `tests/test_record_env.py` (5 tests pass locally on Python 3.13).
- **Step 1 done on cuda2:** `.venv` on Python 3.12.7 (venv ~250 MB; quota 453 MB / 4 GB), `data/hw_spec.json` recorded
  (nvcc 12.6.85, ncu 2024.3.2.0, driver 595.104.02, 68 SMs, L2 5,767,168 B, 616 GB/s theoretical), 5/5 tests pass on cuda2.
  cuda2 setup: deploy key `~/.ssh/cllp_deploy` (host alias `github-cllp`, write access), clone at `~/cuda-llm-perf`.
  **Delete the deploy key on GitHub and on cuda2 when the course ends.**

- **Step 2 done on cuda2** (log `logs/step2/smoke_timing_cuda2.jsonl`; GPU 0 idle, 1350 MHz, 53 °C before the run).
  vecadd, block 256, 50 reps, all results correct:

  | n | mode | batch | median µs | IQR µs | CV | GB/s | label |
  |---|---|---|---|---|---|---|---|
  | 65,536 | cold | 1 | 5.952 | 0.472 | 6.4% | 132 | |
  | 65,536 | batched (warm L2) | 337 | 2.478 | 0.005 | 0.24% | 317 | ✔ |
  | 1,048,576 | cold | 1 | 27.920 | 0.888 | 1.9% | 451 | ✔ |
  | 16,777,216 | cold | 1 | 365.088 | 1.000 | 0.14% | 551 (89% of 616) | ✔ |

  9/9 tests pass on cuda2.

- **Step 3 done on cuda2** (`data/raw/ncu/vecadd_n16M.{csv,json}`), vecadd n = 2^24, block 256:
  fp32_flops = 16,777,216 (= n, exact); DRAM read 134,282,304 B (8n + 0.05%); DRAM write 66,002,080 B (4n − 1.65%,
  dirty lines left in L2); ncu time 360.5 µs at base clock 1.343 GHz vs. event label 365.1 µs (step 2), within 1.3%;
  achieved occupancy 88.1% (theoretical 100%); memory throughput 86% of peak. 14/14 tests pass on cuda2.

- **Step 4 done on cuda2** (`data/hw_spec.json["ceilings"]`, `logs/step4/ceilings_cuda2.jsonl`, `data/raw/ncu/ceilings_*`):

  | ceiling | label conditions (events) | ncu base clock | theoretical |
  |---|---|---|---|
  | DRAM BW | **557.3 GB/s** (triad; copy 544) | 558.2 GB/s | 616 GB/s → 90.5% |
  | FP32 | **11,318 GFLOP/s** | 11,293 | 11,750 at 1350 MHz → 96% |
  | FP64 | **304.1 GFLOP/s** (= FP32/37) | 304.9 | 367 at 1350 MHz → 83% |
  | launch overhead | 2.94 µs cold (CV 17%), 1.88 µs batched | — | — |

  All benchmark CVs ≤ 0.07%. ncu FLOP counts match the hand-counted FLOPs (fma_f32 ratio 1.00009, triad 1.00000).
  **Finding: device 0 runs at ~1350 MHz even without the profiler.** nvidia-smi showed 1350 MHz before and after (99% util),
  and label-condition FP32 equals 96% of the 1350 MHz peak (it would be 75% at the 1635 MHz boost). Label and ncu conditions
  therefore run at the same clock, which also explains event ≈ ncu time (365 vs 360 µs in steps 2/3). To confirm, run `nvidia-smi -q -d CLOCK -i 0`
  (applications/locked clocks) at the next session.

- **Step 5 done on cuda2** (`logs/step5/check_cuda2.jsonl`): all 10 kernels build with nvcc and match the CPU reference
  at 3 sizes (block 256) plus blocks 64/1024 at the smallest size; 31/31 tests pass. Timed sanity runs (middle size, block 256, cold):

  | kernel | n | median µs | CV | note |
  |---|---|---|---|---|
  | vec_div / vec_fdividef / vec_mul / vec_div_1pt | 4,194,304 | 95.97 / 95.94 / 95.76 / 94.94 | ≤0.6% | all ~524 GB/s: memory-bound, so the division cost is hidden at this size |
  | jacobi_warp | 2048 | 42.13 | 1.4% | |
  | jacobi_thread | 2048 | 473.09 | 1.3% | **11.2× slower than warp-per-row (uncoalesced)**, the headline case study |
  | sieve_shared / sieve_global | 10^7 | 239.31 / 349.58 | 0.2% / 0.9% | global atomics 1.46× slower |
  | count_chars | 10^7 | 14.34 | 1.9% | |
  | write_chars | 10^7 | 190.46 | 1.4% | |

- **Step 6/6b done on cuda2** (`logs/kernel_checks/check_cuda2.jsonl`): all 51 kernels compiled on the first build and
  passed all 306 correctness runs (3 sizes + block extremes each). Every timing label has CV < 5% (cold, or batched where
  cold < 10 µs: cs_black_scholes, cs_fwt_radix4, hb_heat2d). 41 kernels were written by 3 subagents and reviewed by me
  (review fix: hb_hausdorff now resets its atomic-max output before every launch). Composition: 10 coursework + variants,
  9 own_new, 14 cuda-samples @ 0ec046d5, 18 HeCBench @ 4426c9fb. PolyBench was skipped (the repo has no licence grant).
  Contrast pairs seen in the middle-size timings: reduce0→reduce6 47→15 µs; hist_atomic vs hist_privatized 207 vs 14 µs (15×);
  softmax thread-per-row vs warp-per-row 746 vs 106 µs (7×); trig accurate vs fast 43 vs 21 µs; jacobi thread vs warp 11×.

- **Step 7 done on cuda2** (`data/static/functions.csv`, `data/static/sass_opcodes.json`, `logs/step7/occupancy_validation.json`):
  87 compiled functions from 51 programs (templated kernels give one function per instantiation), no register spills.
  `harness/occupancy.py` matches ncu launch statistics in **102/102** launches (2 block sizes × 51 programs). Allocated
  registers = max(ptxas, 16) matches ncu in 102/102 (ptxas 8–14 → 16 allocated); static smem matches in all cases.
  The first validation run found 4 mismatches, all from harness bugs, now fixed: ncu prints smem ≥ 1000 B as `Kbyte/block`
  (the parser read 32768 B as 32.768); and bool template args differ between ncu (0/1) and cu++filt (false/true).
  DRAM bytes / times were never affected (base units). The second run crashed after writing its results (NameError in a
  print), so the results were analysed from the pushed JSON; that bug is fixed too.

- **Step 8 done on cuda2** (sweep1; `data/raw/sweep/sweep1/{timing,ncu}.jsonl`, `data/processed/dataset.csv`,
  `logs/step8/qc_sweep1.md`, `logs/step8/overnight_sweep1.log`).
  - Probe: all 51 kernels are fine at their largest size (max single launch 65 ms), so no sizes were shrunk.
  - sweep1: 51 kernels × 6 sizes × valid blocks = **1488 configurations**.
    - Timing pass: 1486 `ok`, 2 `unstable`. Both are just over the 5% CV gate after 2 retries: sgemm_naive n=3072 b=64
      (CV 5.06%) and vec_mul n=262144 b=128 (CV 5.31%). They stay in the file but are excluded from headline numbers.
    - ncu pass: 1488/1488 ok. Static features joined 1488/1488 (templated kernels included).
  - Label CV (ok configs): median 0.55%, p90 2.6%, p99 4.5%.
  - Labels range from 2.51 µs to 80.3 ms. None are < 2 µs. 105 are < 10 µs; they use the batched (warm-L2) label and are
    reported separately. The most common kernels among them: count_chars 10, hb_silu 8, transpose_tiled 7, transpose_naive 6.
  - Conditions: nvidia-smi showed 1350 MHz on every sample, GPU temperature 52–57 °C, and no other process on GPU 0 for any configuration.
  - **ncu time / event label** (cold labels, n=1381): median 0.961, IQR 0.916–0.981. The per-kernel median ranges from 0.88
    (hb_layernorm, hb_jenkins_hash) to 0.99. ncu excludes the launch overhead. For batched labels the median is 1.16, because
    ncu flushes the cache and the batched label is warm-L2.
  - The occupancy calculator matches ncu's theoretical occupancy in **1488/1488** configurations.
  - Block-size sensitivity, as max/min label over the blocks of each (kernel, n): median 1.27×, p90 2.65×. 22% of
    (kernel, n) pairs are flat (< 1.05×), so the block-choice regret metric has signal.
  - Within-kernel label span (max/min over sizes): at least 35× for every kernel.
  - **Hand oracle formulas vs ncu** (own kernels; for step 14 feature-error analysis):
    - DRAM bytes: ncu/oracle ≈ 0.95–1.03 for vec_* and jacobi_*. The oracle is off for count_chars (0.75), write_chars (0.84),
      sieve_global (1.53) and sieve_shared (0.40), where the `n/16`-style formulas ignore cache reuse and atomic traffic.
      The ncu value is the reference.
    - FP32 FLOPs: vec_div and vec_div_1pt count **10× the oracle in ncu**. An IEEE `/` compiles to a reciprocal plus Newton
      refinement (about 10 FP32 instructions), while `__fdividef` is 1×. A useful example for the report: "FLOPs" depend on
      the counting convention.

- **Step 9 done** (laptop). `python eval/splits.py` writes `data/splits.json` (seed 0) with four splits:
  - `group_kfold` (primary): 5 folds by meta `group` (34 groups), with 294/300/294/306/294 test rows. No group or kernel
    appears on both sides of any fold.
  - `random_kfold`: the leakage control.
  - `novel`: train on 930 public rows, test on 558 rows (19 own kernels, 8 groups).
  - `size_extrap`: per kernel, the 2 largest sizes are the test set (496 rows).

  `eval/metrics.py` implements the planned metrics on the subsets headline (ok and ≥ 2 µs), lt10us and ge10us:
  - log10 error, gm ratio, bias, MdAPE/MAPE, within-10/25/50%/2×;
  - per-kernel Spearman/Kendall (median + IQR, with the number of NaN kernels) and the global values;
  - block regret (mean / median / p90, top-1 hit), tie-averaged.

  Missing or ≤ 0 predictions are counted (coverage), not silently dropped. CLI:
  `python eval/metrics.py --pred p.csv [--split group_kfold]`.

  **Sanity reference, not a model:** I scored the measured ncu kernel time as a "prediction" of the label. Headline:
  - median |log10| 0.018, within-10% 74%;
  - per-kernel Spearman median 0.998;
  - regret mean 0.7%, but **top-1 hit only 72%**. Many (kernel, n) pairs have near-tied blocks, so a ~4% measurement
    difference flips the argmin. Lead with regret rather than hit rate.

- **Step 10 done** (laptop, Python 3.13 with the pinned scipy-compatible / **xgboost 2.1.1**; run time 20 s):
  `python models/baselines.py`. Headline subset, median |log10 error| (gm ratio) / per-kernel Spearman / block regret mean:

  | baseline | group_kfold | novel | random_kfold | size_extrap |
  |---|---|---|---|---|
  | B0 median-per-size | 0.502 (3.68×) / 0.98 / 13% | 0.508 | 0.466 | 1.471 (size positions unseen) |
  | B1 roofline, ncu counts | 0.319 (3.19×) / 0.98 / 29% | 0.387 | 0.319 | 0.227 |
  | B2 calibrated roofline + occ/waves | **0.135 (1.64×)** / 0.98 / 24% | **0.161** | 0.125 | 0.088 |
  | B3 XGBoost static | 0.562 (4.86×) / 0.96 / 13% | 0.515 | **0.037** | 0.617 |
  | B4 XGBoost static + ncu counts | 0.157 (1.82×) / 0.98 / **5.9%** | 0.182 | **0.025** | 0.296 |
  | B5 log-log extrapolation (same kernel) | — | — | — | **0.051** |

  **Official numbers = the cuda2 rerun** (commit be3015d, `results/baselines/table.md`). B0/B1/B2/B5 are bit-identical to the
  laptop. XGBoost (same xgboost 2.1.1; laptop numpy 2.3 / Windows vs CIMS numpy 1.26 / Linux) differs slightly. CIMS values:
  - group_kfold: B3 0.551, B4 0.160 (regret 5.1%);
  - novel: B3 0.496, B4 0.179;
  - random_kfold: B3 0.034, B4 0.025;
  - size_extrap: B3 0.616, B4 0.314.

  The laptop table above differs in the third decimal for B3/B4; the conclusions are unchanged. Report the CIMS table.
  Findings:
  - **Leakage gap:** B3 is 0.037 on the random split but 0.562 on the grouped split (15×), the same effect Braun et al. report.
    B4 shows the same gap (0.025 vs 0.157).
  - **Best grouped baseline:** B2, the calibrated roofline (1.64×). Its fitted parameters are stable across folds:
    - BW efficiency 0.87–0.94 (vs the triad ceiling);
    - FP32 efficiency 0.60–0.72;
    - INT efficiency 0.23–0.31;
    - overhead 2.6–3.9 µs;
    - occupancy knee 0.10–0.29.
  - **Block choice is the weak spot of the analytical models.** B1 is block-blind (its regret equals a random pick, 29%), and
    B2's occupancy/tail terms only get it to 24%. B4 reaches 5.9% (p90 13.5%). This is where the hybrid needs learned
    calibration.
  - **Per-kernel Spearman is ~0.96–0.98 even for B0**, because n dominates (runtime span ≥ 35× per kernel). Trend fidelity
    across sizes is therefore easy, and the discriminating trend metric is block regret. Consider also reporting Spearman
    across blocks within (kernel, n) in step 16.
  - The < 10 µs subset is best served by uncalibrated B1 (0.141), because B2 fits one overhead for all kernels.

- **Step 11 done for the cheap tier** (laptop; the API calls run from the laptop, never on cuda2).
  - `llm/models.yaml`: pinned model IDs with billing type and prices. The Gemini IDs come from the ListModels API on 2026-11-20:
    `gemini-3.1-flash-lite` = version `3.1-flash-lite-05-2026`.
  - `llm/clients.py`:
    - Gemini via REST with `requests`;
    - Anthropic via the official SDK, lazily imported: adaptive thinking, summarized thinking text, effort high,
      **no server-side fallbacks** (they would swap the model being evaluated);
    - an OpenAI-compatible client for vLLM;
    - retries with backoff.
  - `llm/store.py`:
    - The cache is one JSON file per sample, keyed by sha256(model, system, prompt, sample, params). It stores the
      full response, the reasoning text and the raw JSON. Prompts are deduplicated into `llm/cache/prompts/`.
    - The ledger is `llm/ledger.jsonl`, with tokens and list-price cost per call.
    - The budget guard refuses paid models without `--allow-spend` and `--budget`.
  - `llm/context.py`: what the model sees.
    - Kernel source with **all comments stripped** (origin, notes) and common headers inlined.
    - The GPU block (specs + measured ceilings + launch overhead) and the measurement protocol (cold-L2 events;
      warm batched if < 10 µs).
    - The n meaning, and the (n, block, grid) table.
    - Never any tag, label or counter; tests check this.
  - Prompts: `llm/prompts/{system.txt,_context.j2,direct_zero.j2,direct_cot.j2,hybrid_extract.j2}`. Few-shot comes in step 12.
  - `llm/parse.py`: JSON extraction and validation. Formulas are **token-whitelisted before sympify**; tests cover
    23 injection or invalid cases.
  - Dry run: prompts are 1.5k–3.7k tokens. The estimate for the frontier run (Opus 5.5, all 51 kernels, direct_cot,
    K=3, 6k output tokens assumed) is **~$20 at list price**. The real cost depends on reasoning length.
  - Free Gemini test calls (`results/llm/step11_dryrun/`): 3 kernels (vec_div, cs_reduce6, hb_softmax) ×
    {direct_zero, hybrid_extract}, plus 1 call with thinking on. **All 7 returned valid JSON; all formulas parse.**
    - The default `gemini-3.1-flash-lite` used **0 thinking tokens**. Added the `gemini-3.1-flash-lite-think` config
      (`thinkingLevel: high`): 3,728 thinking tokens for vec_div hybrid, and the summary is cached.
    - Sanity check only (3 kernels, K=1, not a result): direct_zero median |log10| 0.39–0.46 per kernel; vec_div
      hybrid counted IEEE division as ~20 FLOPs/element.
  - Ledger so far: 7 calls, 18.8k input / 10.1k output tokens, $0.02 nominal (free tier, **$0 billed**).
  - **CIMS cache check:** on cuda2 (no API key there), the same run printed `ok (cached)` for all 3 kernels. The prompts
    rendered on CIMS are byte-identical to the laptop's, so the cached responses replay on CIMS.

## Open problems
- 2026-11-20 LLM run stalls. Corrected 2026-11-24: the last stop (22:01) was the daily quota (429, retryDelay about 5 h).
  The two earlier stalls (after 18:41 and 20:32) are unexplained: calls succeeded right after each restart, so the daily
  quota was not yet used up (possibly laptop sleep or a hung connection). Now: daily-quota 429 stops the run at once
  (exit 4), waits are capped at 600 s and logged, each attempt has a 900 s deadline (`llm/clients.py`).
- hb_silu failed verification once in the probe (n=33554432) but passed every rerun and all 30 sweep1 configs. Cause unknown;
  diagnostics are in place.
- Hand oracle DRAM formulas are inaccurate for sieve_* / count_chars / write_chars (see step 8). Fix or document them before step 14.
- Deadline: the course PDF puts the final submission on **2026-11-25** (presentations Dec 2/9). The 7-week plan does not fit.
  Decide at the Sat 11-21 checkpoint.
- 4 GB home quota: HeCBench is a large repo, so use a sparse/shallow clone of only the selected programs.
- `/tmp` on cuda2 is 90% full, so keep ncu reports and large files out of /tmp (TMPDIR only holds the lock file and small temp files).
- DRAM-write undercount from L2-resident dirty lines (−1.8% at 64 MiB). This gets worse at small sizes near L2 capacity.
  Keep it in mind when comparing LLM byte formulas against ncu (feature-error analysis).

## Decisions
- Measurement GPU: cuda2 RTX 2080 Ti, device 0 (sm_75).
- Toolchain: `module load cuda-12.6` (nvcc 12.6.85, ncu 2024.3.2). cuda-13.0 is available but not used.
- Python on cuda2 (revised 2026-11-20): CIMS module `python-3.12` plus a project `.venv` with pinned `env/requirements.txt`,
  installed from PyPI on cuda2 (PyPI is reachable from cuda2). System python3 3.9 lacks pandas, sklearn, sympy, xgboost and pyarrow.
  Reason: the course PDF requires everything to work on CIMS, and this setup is created and run on CIMS. `xgboost-cpu` keeps the venv small.
- Timing harness (step 2): `cold` mode = 1 launch per sample, L2 flushed (2×L2 memset) before each launch, outside the
  timed region. If the cold median is < 10 µs, a `batched` mode also runs (B back-to-back launches, ~2 ms per batch, **warm L2**).
  Both get recorded; the label policy for tiny configs is decided with real data in step 8. Note for the report: batched = warm cache.
- Static features are keyed per compiled FUNCTION (demangled name + template args, e.g. `sgemm_tiled<16>`), because
  templated kernels compile to a different function per block size. Configurations get joined via the ncu kernel name in step 8.
  Occupancy/waves come from `harness/occupancy.py` (Turing rules), validated against ncu launch statistics.
- Dataset files are CSV, not parquet (no pyarrow needed; ~2k rows).
- Course PDF rule: no software that isn't present or working on CIMS. LLM responses get cached in the repo so the evaluation reruns on CIMS without API keys.
- ncu runs with `TMPDIR=/tmp/$USER`, `--clock-control base --cache-control all --csv --page raw`.
- Open-model inference: Vast.ai; CIMS fallback on cuda2 device 1.
- LoRA (RQ6) runs on **Vast.ai**, in the same Monday rental as the open model (2026-11-20). Reason: CIMS has no PyTorch
  (no torch/conda module; system python has no torch), and a user-space torch install (~2–3 GB) would nearly fill the 4 GB quota.
  The report and readme.txt say training ran off-CIMS (like the API models); the predictions are cached so the evaluation reruns on CIMS.
- Own kernels: 5 from coursework + variants + ~5 new.
- **Label policy (step 8):** label = cold median (L2 flushed), unless the cold median is < 10 µs; then label = batched
  (warm-L2) median. The `label_mode` column records which one. In sweep1, 105/1488 labels are batched. The < 10 µs results
  are reported separately, and < 2 µs would be excluded (none occurred).
- Splits (step 9):
  - The novel-kernel holdout trains on **all public kernels (HeCBench + cuda-samples)**, not HeCBench only.
  - GroupKFold is implemented in plain Python (greedy, balanced, seeded) instead of sklearn's GroupKFold, so the folds are
    reproducible and balanced. sklearn 1.5's GroupKFold has no shuffle.
  - Unstable rows stay in splits.json; `metrics.train_mask` / `subsets` exclude them from training and scoring.
- Baselines (step 10):
  - XGBoost uses the native `xgb.train` API (no sklearn needed). Fixed hyper-parameters: depth 5, eta 0.05, 500 rounds,
    subsample/colsample 0.8, seed 0, 4 threads. Target log10(label). No tuning on test folds.
  - B4 uses ncu counts only (FLOPs, int instructions, DRAM bytes, intensity) plus the B1 time. It does not use measured
    durations or throughput % (they encode the label).
  - B2 uses smooth-max (p = 8) of the FLOP, byte and INT terms × wave tail ceil(w)/w × occupancy penalty max(1, knee/occ),
    plus an overhead term. It is fitted with robust least squares on log10 time.
  - B5 runs only on size_extrap.
- LLM setup (step 11):
  - The cheap tier is Gemini on the user's personal-Gmail AI Studio key (free tier, no billing account). NYU accounts
    cannot create Cloud projects. The key lives only in the laptop's git-ignored `.env`.
  - The frontier tier (Anthropic) is optional, pending the user's decision on spending.
  - Direct prompts ask for the whole configuration grid in one call (log10 µs + 80% interval).
  - The hybrid prompt asks for formulas in n and block, with gpuFLOPBench-style counting rules (FMA = 2; count the
    emitted instructions for division/transcendentals).
- Missing LLM predictions: count them (coverage) and score the rest. How a failed LLM answer is handled (retry, or a
  fallback value) is decided in step 11.
- No sizes were shrunk after the probe. The largest launch is 80 ms (sweep1).

## Commands run
- 2026-11-20, cuda2 (step 1): `git clone github-cllp:Sivabalan21/cuda-llm-perf.git`; `source env/modules.sh`;
  `bash env/setup_venv.sh`; `source env/modules.sh` (**must be re-sourced after the venv is created**);
  `python env/record_env.py`; `python -m pytest -q tests` (5 passed). Every cuda2 session starts with `cd ~/cuda-llm-perf && source env/modules.sh`.
- 2026-11-20, cuda2: module/package check. `python-3.12` module exists. System python 3.9.25 has numpy 1.23.5, scipy 1.9.3,
  matplotlib 3.4.3, yaml, jinja2, requests; it lacks pandas, sklearn, sympy, xgboost, pyarrow. cmake at /usr/bin/cmake. PyPI reachable (HTTP 200);
  api.anthropic.com reachable (HTTP 404 on HEAD /, i.e. the server answered).
- 2026-11-20, cuda2 (step 8): `python harness/probe_sizes.py`; smoke `run_sweep.py --run smoke ... --limit`;
  `nohup bash harness/overnight.sh sweep1 > logs/step8/overnight_sweep1.log 2>&1 &`. The timing pass finished at 10:46
  (`{'ok': 1486, 'unstable': 2}`), ncu + dataset at 12:42 (`ncu status: {'ok': 1488}`, `wrote data/processed/dataset.csv (1488 rows)`).
- 2026-11-19 23:58 EST, cuda2: `bash ~/day1_check.sh cuda-12.6`. ncu failed with InterprocessLockFailed.
- 2026-11-20, cuda2: `bash ~/day1_check.sh cuda-12.6` (with the TMPDIR fix). All checks passed; key outputs above.

## Final CIMS check (2026-11-24, cuda2, commit 34b3416)
`make figures` on cuda2 reproduces `headline.md` and `paired.md` exactly (fine-tuning and difference intervals included).
