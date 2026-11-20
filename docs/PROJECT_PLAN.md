# Let LLMs read kernels, let rooflines time them

> **Final decisions (these override anything below that disagrees):**
> - **Measurement GPU:** CIMS **cuda2, RTX 2080 Ti (Turing, sm_75), device 0**. All runtime labels and ncu features come from this one GPU. cuda5 (RTX 4070, sm_89) is the fallback only if cuda2 is blocked. Never mix GPUs in one dataset (flavor C only, no cross-GPU prediction).
> - **Open-model inference and optional LoRA:** a rented **Vast.ai** GPU (24–48 GB). A smaller CIMS-runnable fallback (Qwen2.5-Coder-7B at Q4 on cuda2 device 1, *never* while measuring) keeps the project runnable on CIMS. All LLM responses are cached to disk, so the evaluation reruns on CIMS without network or GPU.
> - **Own kernels:** five kernels from the author's earlier assignments (`kernels/own_coursework/`) plus contrasting variants form most of the "novel / unseen" group (see "Own coursework kernels" below).
> - **Analysis plan:** see "Analysis plan: explain every error" near the end.
> - Every deliverable must compile and run on CIMS.
> - **Scope (decided 2026-11-20):** the full plan at full scale (target ~55 kernels, 2 measurement nights, all baselines,
>   all prompting strategies, cheap + frontier + open model, obfuscation, and the RQ6 LoRA fine-tune), compressed to the
>   course deadline: **final zip 2026-11-25**, presentations Dec 2/9. Guard rails: kernels not correct on cuda2 by
>   Sat 11-21 18:00 are left out of the sweep; the open model and LoRA are time-boxed to Mon 11-23 and are the first
>   things cut; Tue 11-24 and Wed 11-25 are reserved for the report, readme.txt and submission. If the plan slips,
>   fall back to the reduced scope (~30–35 kernels) recorded in PROGRESS.md.

The best plan that is still doable is a single-GPU study (flavor C) on **cuda2's RTX 2080 Ti (Turing, sm_75)**, with cuda5's RTX 4070 (Ada, sm_89) as the fallback. It asks one sharp question: do LLMs predict CUDA kernel runtime better when they *read* the code (extracting FLOPs, bytes and the access pattern as symbolic functions of problem size) and a calibrated roofline or XGBoost model *computes* the time, than when they guess the runtime directly? No published work does exactly this for CUDA on NVIDIA. Bolet et al. stop at compute- vs. bandwidth-bound classification (about 64% accuracy from source code alone), gpuFLOPBench stops at FLOP counts, LLMPerf regresses OpenCL runtime with 46% MAPE out of distribution, and Omniwise predicts AMD counters rather than runtime. The dataset is modest but complete: about **50–60 kernels** (35–45 HeCBench programs plus 10–15 kernels you write yourself to control contamination), each swept over **about 6 problem sizes × 5 block sizes**, giving roughly 1,500–2,000 measured configurations. Runtime labels come from cudaEvent timing, and features come from a separate Nsight Compute pass. Evaluation uses kernel-grouped splits, log-error metrics, per-kernel Spearman/Kendall, and block-size regret, so the project answers "does the LLM get the *trend* right?", not just "is the pooled error small?". Three model tiers keep the API bill **well under $100**: a frontier model on a subset, a cheap model on everything, and an open model on a rented Vast.ai GPU. The two risks that can sink the project are on the first-day checklist: the profiling-permission check (ERR_NVGPUCTRPERM) and the installed ncu version. Treat both as go/no-go gates, not as details.

## Four families of predictors leave a CUDA runtime gap

The survey section should use a four-way taxonomy, with an optional fifth paragraph on LLM kernel generators as the motivating application.

**Analytical models** start with the roofline model (Williams, Waterman and Patterson, CACM 2009, [doi](https://doi.org/10.1145/1498765.1498785)). Next come Hong and Kim's MWP-CWP model, which accounts for memory- and thread-level parallelism (ISCA 2009, [doi](https://doi.org/10.1145/1555754.1555775)), Baghsorkhi et al.'s work-flow-graph model (PPoPP 2010, [doi](https://doi.org/10.1145/1693453.1693470)), and GPUMech's interval analysis (MICRO 2014, [doi](https://doi.org/10.1109/MICRO.2014.59)). These are cheap and interpretable. Their weakness is that someone has to supply the work and traffic counts.

**Simulation** is represented by GPGPU-Sim (ISPASS 2009, [doi](https://doi.org/10.1109/ISPASS.2009.4919648)) and Accel-Sim (ISCA 2020, [doi](https://doi.org/10.1109/ISCA45697.2020.00047)), with PPT-GPU as a hybrid. These are accurate but need traces and run orders of magnitude slower than native execution. The often-quoted 10^3–10^6× slowdown figure comes from background knowledge and should be checked before you print it.

**Classic ML** is the strongest cautionary tale. Braun et al. trained Extremely Randomized Trees on PTX instruction mix, memory traffic and launch configuration. They got **8.9–13.9% median MAPE under random cross-validation, but 218.6% when Polybench-GPU was held out** ([Braun et al. 2020](https://arxiv.org/pdf/2001.07104v3.pdf)). NeuSight bounds tile-level ML predictions with performance laws and reports 2.3% error for GPT-3 on an unseen H100 ([Lee et al.](https://arxiv.org/abs/2407.13853v3)). It is the best template for a "learned model bounded by physics" hybrid.

**LLM-based prediction** is where the project sits:

| Work | What it predicts | Setting | Headline result | What it leaves open |
|---|---|---|---|---|
| Bolet et al. ([arXiv 2505.03988](https://arxiv.org/html/2505.03988)) | Compute- vs. bandwidth-bound class | 340 HeCBench CUDA/OMP kernels, RTX 3080 | 64% accuracy zero-shot from source (o1, o3-mini-high); 100% when profiling data is given; 2-shot no gain; fine-tune collapsed | No runtime; no size or launch-configuration axis |
| gpuFLOPBench ([arXiv 2512.04355](https://arxiv.org/html/2512.04355v1)) | SP/DP FLOP counts, workload class | 577 HeCBench CUDA kernels, given source + launch config + argv | MCC 1.0 easy / about 0.81 hard (gpt-5-mini); SP errors about 10^6.5 on mixed-precision kernels | No bytes, no runtime |
| Omniwise ([arXiv 2506.20886](https://arxiv.org/html/2506.20886v1)) | Bandwidth, cache hit rates, GFLOP/s, arithmetic intensity | Fine-tuned Llama-3.2-3B, about 955K mostly synthetic HIP kernels, AMD MI250/MI300X | Over 90% of predictions within 10% | AMD only, no baselines, no runtime |
| LLMPerf ([arXiv 2503.11244](https://arxiv.org/html/2503.11244v1)) | log2 runtime | CodeGen 350M/2B regression head, OpenCL 1D kernels, V100S | 24.25% MAPE validation vs. **46.11% on 12 SHOC/Rodinia kernels**; reduce and scan worst | OpenCL, 1D only, small model |
| Regression LMs for code ([arXiv 2509.26476](https://arxiv.org/html/2509.26476); [PMLR](https://proceedings.mlr.press/v306/akhauri26b.html)) | Triton kernel latency (and other code metrics) | 300M T5Gemma encoder + digit decoder, 12,652 KernelBook kernels, A6000 | **Spearman about 0.5** on kernel latency; GPT-5-Thinking ICL trails the trained model | Triton, no hybrid |
| GPU Forecasters ([arXiv 2605.31464](https://arxiv.org/pdf/2605.31464)) | Distribution over 8 log-scaled speedup bins | 480 Triton kernels, A100 | Gemini-3 Flash recovers 93.1% of speedup as a search surrogate | Relative speedup, not runtime |

Adjacent systems use LLMs together with analytical bounds but do not predict runtime. SOLAR translates PyTorch/JAX code into a loop IR and computes speed-of-light lower bounds ([arXiv 2606.26383](https://arxiv.org/abs/2606.26383)). Opal feeds roofline and counter data into prompts to guide optimization ([arXiv 2510.00932](https://arxiv.org/abs/2510.00932)). KernelBench is the motivating application: the best models beat PyTorch in fewer than 20% of cases, and generate-and-measure loops would benefit from a cheap surrogate for runtime ([PMLR](https://proceedings.mlr.press/v267/ouyang25a.html)).

**The concrete gap** has five parts. No work predicts *wall-clock runtime* of *CUDA* kernels on an *NVIDIA* GPU with an LLM in the loop. None treats *problem size and block size as first-class axes* and scores trend and argmin fidelity. None uses the LLM as a *symbolic feature extractor for bytes and FLOPs* feeding a roofline or ML model; gpuFLOPBench did FLOPs only, and byte counting is explicitly untested ([gpuFLOPBench](https://arxiv.org/html/2512.04355v1)). None checks the intermediate features against Nsight Compute ground truth. None controls contamination with novel and obfuscated kernels.

Bolet et al. themselves list question decomposition and successive prompting as future work ([Bolet et al.](https://arxiv.org/html/2505.03988)), so the hybrid is a natural, citable next step rather than an arbitrary design. The novelty search covered about 20 tool calls. Before submitting, rerun a Semantic Scholar check for "LLM CUDA execution time" and look at 2026 items seen only as titles, such as TileSight ([arXiv 2607.22432](https://arxiv.org/pdf/2607.22432)) and PrETi ([arXiv 2503.13679](https://arxiv.org/pdf/2503.13679)).

## Six research questions center the hybrid against direct guessing

The research questions build on each other so that every experiment has a comparison point:

| RQ | Question | Primary evidence |
|---|---|---|
| RQ1 | How accurately can off-the-shelf LLMs predict absolute runtime from source + launch config + GPU specs? | Log error, MdAPE, within-X% vs. baselines |
| RQ2 | Which prompting strategy helps: zero-shot, chain-of-thought / reasoning mode, or retrieval-augmented few-shot (nearest kernels by code embedding, *from training folds only*)? | Paired comparison on the same kernels |
| RQ3 | Does the hybrid (LLM extracts symbolic FLOPs/bytes/access pattern → roofline or XGBoost computes time) beat direct prediction, and how close does it get to the same models fed ncu-measured features (oracle)? | End-to-end error plus feature error vs. ncu |
| RQ4 | Do predictions preserve *trends*: runtime-vs-N curves and the best block size? | Per-kernel Spearman/Kendall, top-1 block-size regret |
| RQ5 | How much does memorization help? | Error on novel kernels and obfuscated vs. original variants |
| RQ6 (optional) | Does a small LoRA fine-tune with a regression head help on this small dataset? | Same split, same metrics |

The literature points to specific design choices. Profiling-derived inputs are the dominant lever: Bolet et al. went from 64% to 90–100% once arithmetic intensity and roofline values were in the prompt ([Bolet et al.](https://arxiv.org/html/2505.03988v1)). Reasoning models count explicit FLOPs almost perfectly but miss implicit work, such as DP division lowering to extra SP instructions, intrinsics and type promotion ([gpuFLOPBench](https://arxiv.org/html/2512.04355v1)). Every successful code-to-number regressor works in log or exponent-aware space ([Akhauri et al.](https://arxiv.org/html/2509.26476)). For absolute error, the Bayes-optimal readout from sampled LLM outputs is the **median of K samples**, not greedy decoding ([RAIL, Lukasik et al.](https://arxiv.org/html/2403.04182v3)). Prompted in-context regression over numeric features rarely beats gradient boosting on real tabular data ([Vacareanu et al.](https://arxiv.org/html/2404.07544v3)). That is why the hybrid hands calibration to XGBoost or a roofline and keeps the LLM on what it does well: reading code.

**Direct prediction protocol.** Each prompt contains the kernel source (the extracted kernel plus its launch site), the GPU spec block (SM count, clocks, empirical bandwidth and FLOP/s ceilings, L2 size), and the *full grid* of (N, block) configurations. The model returns JSON with `log10_runtime_us` for each configuration, plus a low/high interval. Asking for the whole grid in one call lets the model reason about scaling and cuts cost by about 30×. Run a small per-configuration control on the cheap model to measure whether grid prompting biases the answers. Use K=3 samples for frontier models and K=5 for cheap and local ones, at moderate temperature, and take the median.

**Hybrid protocol.** One call per kernel, not per configuration, returns a schema like this:

```json
{"params": ["N", "BLOCK"],
 "flops": {"fp32": "2*N*N*N", "fp64": "0", "int": "..."},
 "dram_bytes_read": "8*N*N", "dram_bytes_written": "4*N*N",
 "access_pattern": "coalesced|strided|random|tiled_shared",
 "reuse_notes": "...", "uses_atomics": false, "sync_per_block": "N/16",
 "checklist": {"division": "...", "transcendentals": "...", "fma_counted_as_2": true}}
```

Parse the expressions with `sympy.sympify` against a whitelist of symbols; never call `eval`. Evaluate them at each size and feed three predictors:

- **(a) Roofline:** `t = max(F/P_emp, B/BW_emp) + t_launch`, with empirical ceilings.
- **(b) Calibrated roofline:** per-GPU efficiency factors fitted on training folds.
- **(c) XGBoost:** trained on log time with LLM features + launch features + static compiler features.

Block size needs one more ingredient, and it does not come from the LLM. The roofline in (a) is blind to block size except through occupancy and tail effects. Compute both deterministically: registers and shared memory from `ptxas -v`, then `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, then waves = ceil(blocks / (SMs × active blocks per SM)). Then fold them into (b) and (c). Be honest about this in the report: **the LLM's comparative advantage is the size-dependent work, traffic and access pattern; the block-size axis is mostly a compiler and occupancy story.** RQ4 measures whether the LLM's direct block-size guesses beat that deterministic machinery.

The checklist field in the JSON implements the gpuFLOPBench mitigation directly. Validating each LLM formula against ncu FLOP and DRAM-byte counts gives the report something no prior LLM predictor has: separate **feature error** and **time error** columns.

## Sixty kernels on one RTX 2080 Ti, timed by events and profiled by ncu

### Which CIMS GPUs are actually usable

CIMS lists five interactive RHEL 9 servers, reached through `access.cims.nyu.edu` ([CIMS compute servers](https://cims.nyu.edu/dynamic/systems/resources/computeservers/)):

| Host | GPU | Architecture (unverified mapping) | Current ncu? | Role in plan |
|---|---|---|---|---|
| cuda1 | 2× GTX TITAN Black 6 GB | Kepler sm_35 | No | Skip |
| cuda2 | 2× RTX 2080 Ti 11 GB | Turing sm_75 (confirmed in author's assignments: 68 SMs, 616 GB/s, CUDA 12.6) | **Yes** | **Primary measurement GPU (device 0)** |
| cuda3 | 2× TITAN V 12 GB | Volta sm_70 | Only older ncu/CUDA 12.x | Skip unless older ncu is installed |
| cuda4 | 2× GTX TITAN X 12 GB | Maxwell sm_52 | No | Skip |
| cuda5 | 1× "GTX 4070" 12 GB (almost certainly RTX 4070) | Ada sm_89 | **Yes** | Fallback measurement GPU |

Current Nsight Compute supports Turing, Ampere, Ada, Hopper and Blackwell, but not Maxwell, Pascal or Volta ([ncu GPU support](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/gpu-support.html)). CUDA 13 dropped those older architectures entirely ([Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/nvidia-to-drop-cuda-support-for-maxwell-pascal-and-volta-gpus-with-the-next-major-toolkit-release)). The CIMS CUDA page documents environment modules (`module avail cuda`) but no profiler versions ([CIMS CUDA page](https://cims.nyu.edu/dynamic/systems/resources/computeservers/cuda/)). Version discovery is therefore day-one work.

Since flavor C is single-GPU, use cuda2 device 0: the author has already compiled and timed CUDA code there (CUDA 12.6, nvcc -O3), and Turing is supported by current ncu. Pin it with `CUDA_VISIBLE_DEVICES=0`. Switch the whole study to cuda5 only if cuda2 is blocked or too crowded. Do not mix the two GPUs in one dataset.

### Profiling permission is the go/no-go gate

Since driver 418.43, performance counters can be restricted to admins. You can check with `cat /proc/driver/nvidia/params | grep RmProfilingAdminOnly`, where 1 means admin only. The fix needs root: set `NVreg_RestrictProfilingToAdminUsers=0`, or on R610+ drivers grant per-group access to `/dev/nvidia-caps` ([NVIDIA ERR_NVGPUCTRPERM](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)). Email Courant systems staff on day one if blocked.

The fallback plan keeps the project alive. Runtime labels come from cudaEvent timing, which needs no permission. Static features come from `ptxas -v`, `cuobjdump -sass` and the occupancy API. SASS-patched instruction-level source metrics "do not require profiling permissions" through the CLI ([Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)), which may still give FLOP counts. DRAM bytes would have to be computed analytically. In that case the "oracle" becomes analytic counts that you write by hand for your own kernels and a subset of HeCBench.

### cudaEvent is the label; ncu is the feature pass

Under ncu, host timers and CUDA events include tool overhead, so `gpu__time_duration` is the only valid duration inside a profile. By default ncu also flushes all caches before each replay pass ([Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)). Current ncu defaults to `--clock-control boost`, though older versions documented `base` ([ncu CLI docs](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)). The plan therefore uses two passes:

1. **Label pass (no profiler).** Run 5 warm-up launches, then 50 timed launches, each bracketed by `cudaEventRecord`. Kernels under about 10 µs are timed as one event pair around 100–1,000 back-to-back launches, divided by the count. Flush L2 between launches by writing a buffer larger than L2. This matches ncu's cold-cache semantics and makes "DRAM bytes" meaningful. Record the median, IQR and coefficient of variation (CV). Re-measure if CV exceeds 5%, and drop the configuration if it still fails. Log `nvidia-smi` processes, SM clock and temperature before and after each batch. `nvidia-smi -lgc` clock locking needs root and is probably unavailable, so randomize run order and repeat the full sweep on two different nights to quantify drift.
2. **Feature pass (ncu).** Use `--clock-control base --cache-control all`, filter with `-k regex:` / `-s` / `-c 1`, and export with `--csv --page raw`. Keep `gpu__time_duration.sum` as a secondary, profiler-condition label and report its correlation with the event label.

This mirrors BHive's lesson: unstable or mis-defined measurements make predictors look worse than they are ([Abel & Reineke](https://arxiv.org/pdf/2107.14210)). Braun et al. blamed dynamic clocks for 52% error on a GTX 1650 ([Braun et al.](https://arxiv.org/pdf/2001.07104v3.pdf)).

### Exact ncu metrics

Bolet et al.'s `gatherData.py` uses `--set roofline` with these confirmed names: `gpu__time_duration.sum`, `smsp__cycles_elapsed.avg.per_second`, `smsp__sass_thread_inst_executed_op_{fadd,fmul,dadd,dmul}_pred_on.sum`, the derived FMA×2 metrics, `smsp__sass_thread_inst_executed_op_integer_pred_on.sum` and `dram__bytes.sum.per_second` ([gatherData.py](https://raw.githubusercontent.com/Scientific-Computing-Lab/ParallelCodeEstimation/main/gatherData.py)). The theoretical-occupancy metrics `sm__maximum_warps_per_active_cycle_pct` and `sm__maximum_warps_avg_per_active_cycle` are documented in the Profiling Guide ([Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)).

The proposed full metric list is below. **Spellings marked † were not verified against the Metrics Reference; confirm them with `ncu --query-metrics` on cuda2 before coding the parser.**

```bash
ncu -k regex:'^KERNEL$' -s 5 -c 1 --clock-control base --cache-control all \
  --metrics gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second†,\
dram__bytes_read.sum†,dram__bytes_write.sum†,\
smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,\
smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__sass_thread_inst_executed_op_dadd_pred_on.sum,\
smsp__sass_thread_inst_executed_op_dmul_pred_on.sum,smsp__sass_thread_inst_executed_op_dfma_pred_on.sum,\
smsp__sass_thread_inst_executed_op_integer_pred_on.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active†,sm__maximum_warps_per_active_cycle_pct,\
sm__throughput.avg.pct_of_peak_sustained_elapsed†,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed†,\
launch__registers_per_thread†,launch__block_size†,launch__grid_size†,launch__occupancy_limit_registers† \
  --csv --page raw ./bench ARGS
```

SP FLOPs = fadd + fmul + 2·ffma, and the same pattern applies for DP. Arithmetic intensity = FLOPs / (DRAM read + write bytes). Measure empirical ceilings once with BabelStream (bandwidth) and mixbench (FLOP/s). Both tools are background knowledge and their current versions were not verified. Theoretical peaks are often not reached ([Bolet et al.](https://arxiv.org/html/2505.03988v1)).

### Dataset construction

HeCBench is the source: BSD-3, one `<name>-cuda` directory per program, built with `make ARCH=sm_XX run` ([HeCBench README](https://raw.githubusercontent.com/zjin-lcf/HeCBench/master/README.md)). Avoid the GPL-style exceptions (ace, ans, bitcracker, bm3d, bmf, bspline-vgh, car, ccs, che, contract, diamond, feynman-kac, lebesgue) if you plan to release the dataset.

Fork ParallelCodeEstimation (BSD-3) rather than rewriting it ([GitHub](https://github.com/Scientific-Computing-Lab/ParallelCodeEstimation)). It already provides Makefile argument extraction, kernel-name enumeration via `cuobjdump --list-text | cu++filt`, an ncu profile/export loop with timeouts, and `simpleScrapeKernels.py` to map kernels to source. It assumes clang builds, so switch it to nvcc. Bolet's team got 445 of 491 CUDA targets to build and run ([README](https://raw.githubusercontent.com/Scientific-Computing-Lab/ParallelCodeEstimation/main/README.md)), so expect roughly 10% attrition.

Pick **35–45 HeCBench programs** with one dominant kernel whose problem size is a CLI argument. Patch each block size into a `-DBLOCK_SIZE=` macro or a CLI flag. Template-heavy, multi-kernel, MPI and data-dependent programs are the hard cases; skip them.

Add **about 15 novel kernels**, never published, so no LLM can have memorized them.

#### Own coursework kernels (in `kernels/own_coursework/`)

The author's earlier assignments (all run on cuda2) provide five original kernels. Their old timings used `clock()` / whole-program wall time, so **they are not valid labels; everything is re-measured** with the harness. Each kernel is extracted into a standalone harness that generates its input in memory and takes problem size and block size from the command line. Mention the reuse in the report.

| Kernel | Source file | Character | Notes for extraction |
|---|---|---|---|
| `vecGPU` (c[i] = a[i]/b[i], grid-stride) | `vectors.cu` | Memory-bound; FP32 division lowers to several instructions (gpuFLOPBench blind spot) | Block/grid already via `-DBLOCKS -DTHREADS` |
| `jacobi_iteration` (warp per row, `__shfl_down_sync`) | `solve.cu` | Dense mat-vec, coalesced row reads, traffic ∝ n² | Generate diagonally dominant matrix in memory (no input file); time ONE iteration; blocks/threads already CLI args |
| `sieve_segments` (shared-memory bitmap, `atomicOr`) | `primenum.cu` | Integer-only, irregular, shared atomics; roofline in FLOPs does not apply | Make `THREADS` and `SEG_WORDS` parameters (SEG_WORDS changes smem → occupancy) |
| `count_chars` | `primenum.cu` | Bit tricks (`__ffs`), data-dependent loops → divergence | Needs a bitmap input: produce it with `sieve_segments` first, time only this kernel |
| `write_chars` | `primenum.cu` | Scattered byte writes (uncoalesced), divergence | Needs bitmap + offsets; compute offsets with a simple scan outside the timed region |

Exclude `thrust::exclusive_scan` (library code; source not available to the LLM).

**Contrasting variants to write** (cheap, and the best case-study material):

- `vecGPU`: divide vs. multiply; `/` vs. `__fdividef` (and `-use_fast_math`); grid-stride vs. one-element-per-thread.
- Jacobi: warp-per-row (original, coalesced) vs. **thread-per-row** (uncoalesced reads) — the headline coalescing case study.
- Sieve: shared-memory atomics (original) vs. global-memory atomics.

#### Additional new kernels (to reach ~15 own kernels)

- naive vs. shared-memory-tiled transpose
- naive vs. tiled SGEMM (small sizes only)
- atomic vs. privatized histogram
- an FP64 kernel with division
- a kernel with `expf`/`sinf` intrinsics

Tag every kernel in its `meta.yaml` with: `origin` (hecbench / own_coursework / own_new / obfuscated), `access_pattern`, `uses_shared`, `uses_atomics`, `divergence`, `precision`, `bound_expected`. These tags drive the error-by-category analysis.

Finally, produce **identifier-obfuscated copies** of 15–20 public kernels. Obfuscation cut execution-prediction pass@1 from 85.4 to 71.2 on LiveCodeBench ([Le et al.](https://arxiv.org/html/2510.03178v1)), so the original-vs-obfuscated delta is a cheap contamination probe.

**Sweep design.** Use 6 log-spaced sizes running from L2-resident to well into DRAM. Read the L2 size from `deviceQuery`, keep the largest input under about 8 GB, and drop sizes whose runtime is under 2 µs. Use 5 block sizes: {64, 128, 256, 512, 1024} for 1D kernels and {8×8, 16×16, 32×32, 16×8, 32×8} for 2D. The total is about 55 kernels × 30 = **about 1,650 configurations**. At 50 timed launches plus one ncu pass each, this fits in a few overnight runs.

## Strong baselines, three model tiers and a sub-$100 bill

The uiCA lesson is that a carefully engineered analytical model can beat learned ones: uiCA scored 0.45% MAPE vs. 8.28% for Ithemal ([Abel & Reineke](https://arxiv.org/pdf/2107.14210)). The baselines therefore have to be serious:

| Baseline | Inputs | Purpose |
|---|---|---|
| B0 Median-per-size | Training-fold runtimes | Floor any method must clear |
| B1 Roofline (oracle features) | ncu FLOPs/bytes + empirical ceilings + launch overhead | Upper bound of the analytical path |
| B2 Roofline + occupancy/waves, calibrated | B1 + ptxas registers/smem + occupancy API | Strong deterministic baseline |
| B3 XGBoost on static features | SASS opcode histogram, ptxas resources, launch config, log N, occupancy | Braun-style classic ML |
| B4 XGBoost on oracle features | B3 + ncu FLOPs/bytes | ML upper bound |
| B5 Nearest-size interpolation | Same kernel's measured times at other sizes | Shows what "already knowing the kernel" is worth; only valid in the size-extrapolation split |

### Models

Every model name and price below comes from provider pages fetched on 2026-11-19, except where marked aggregator. Re-check before spending.

**Frontier, on a 30-kernel subset.** Claude Opus 5.5 at $4/$20 per 1M tokens ($2/$10 batch) ([Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)), or gpt-6.2-sol at $2/$10 ([OpenAI pricing](https://developers.openai.com/api/docs/pricing.md)). Use reasoning mode. Bolet found non-reasoning models near chance from source alone ([Bolet et al.](https://arxiv.org/html/2505.03988v1)).

**Cheap, on all kernels and all variants.** Options are gpt-5-nano ($0.05/$0.40; batch $0.025/$0.20), Claude Haiku 5.5 ($0.10/$0.50; batch $0.05/$0.25), or Gemini 3.1 Flash-Lite ($0.25/$1.50, with a free tier) ([Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing)). NYU offers Gemini through AI Studio with an approved Google Cloud project ([NYU AI Studio](https://www.nyu.edu/life/information-technology/artificial-intelligence-at-nyu/generative-ai-services/ai-studio.html)), and the RT "Pythia" gateway hosts external LLMs for research ([NYU RT](https://services.rt.nyu.edu/docs/genai/getting_started/intro/)). Ask the instructor about both before using personal money. DeepSeek Flash prices come from an aggregator and are **unverified** ([benchlm.ai](https://benchlm.ai/deepseek/api-pricing)).

**Open model: run on a rented Vast.ai GPU (decided).** Rent a 24–48 GB GPU (RTX 4090 / A6000 / L40S) by the hour, serve Qwen3-Coder-30B-A3B-Instruct or gpt-oss-20b with vLLM's OpenAI-compatible server, and call it through `llm/clients/local_openai_compat.py` exactly like an API. Pin the Hugging Face revision hash. Do not measure kernels on Vast.ai (noisy, no clock control, profiling counters usually unavailable in containers). The report states: "LLM inference ran on a rented GPU; all kernel measurements and the evaluation pipeline run on CIMS." The notes below about running on cuda2 describe the CIMS-runnable fallback.

**CIMS fallback for the open model.** Current vLLM requires compute capability ≥7.5 ([vLLM install](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)), so the 2080 Ti qualifies and Volta, Maxwell and Kepler do not. vLLM supports JSON-schema constrained decoding through `response_format` / `structured_outputs` ([vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/)). A single 11 GB 2080 Ti caps you at roughly 14B parameters at 4-bit (about 8.5 GB per the Unsloth sizing table, [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md)). The best fit is a two-GPU llama.cpp split across cuda2's pair (22 GB):

- **Qwen3-Coder-30B-A3B-Instruct** (3.3B active parameters, Apache-2.0, non-thinking, [HF card](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)). About 15 GB at Q4 per an aggregator ([digitalapplied](https://www.digitalapplied.com/blog/best-open-weight-coding-models-self-host-hardware-match-2026)).
- **gpt-oss-20b** (MXFP4, "within 16GB", [HF card](https://huggingface.co/openai/gpt-oss-20b)).

The fallback is Qwen2.5-Coder-7B/14B at Q4 on cuda2 device 1. Never run LLM inference on the GPU you are timing, and never while a measurement sweep is running on the same machine.

### Cost estimate

Assumptions: grid prompts at about 6k input tokens, worst-case reasoning output of about 6k tokens, and batch pricing.

| Run | Calls | Input / output tokens | Model | Est. cost |
|---|---|---|---|---|
| All 55 kernels × 5 variants (zero-shot, CoT, retrieval few-shot, hybrid extraction, obfuscated) × K=3 | ~900 | 5.4M / 5.4M | gpt-5-nano batch | ~$1.2 |
| same | ~900 | 5.4M / 5.4M | Claude Haiku 5.5 batch | ~$1.6 |
| same | ~900 | 5.4M / 5.4M | Gemini 3.1 Flash-Lite batch | ~$4.7 |
| 30-kernel subset × 3 variants × K=3 | ~270 | 1.6M / 1.6M | Claude Opus 5.5 batch (standard 2×) | ~$19 ($38) |
| same | ~270 | 1.6M / 1.6M | gpt-6.2-sol batch | ~$10 |
| Per-configuration control, 300 configs × K=3 | ~900 | 2.7M / 0.5M | cheap model | ~$1 |

Reasoning tokens are billed as output and can dominate the bill, so set a hard cap of about **$75** and log tokens per call. Cache every raw response to disk keyed by a hash of (model ID, prompt, sample index). API models churn: Gemini 2.0 Flash shut down June 1, 2026, and DeepSeek silently rerouted `deepseek-v4-flash`. Temperature 0 is not deterministic, because server batch size varies ([Thinking Machines via Willison](https://simonwillison.net/2025/Sep/11/defeating-nondeterminism)). Pin dated model IDs and pin the Hugging Face revision hash for local models.

**Optional LoRA (RQ6).** Fine-tune Qwen2.5-Coder-1.5B or 7B with a single-output regression head on log time, using PEFT LoRA. QLoRA on a 7B model needs about 5 GB and Unsloth requires CC ≥7.0 ([Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md)), so it fits on a 2080 Ti. With only about 55 kernel groups the likely outcome is overfitting, as Bolet's collapse suggests. Frame it as a stretch goal with a clear negative-result story. OpenAI fine-tuning is closed to new users ([OpenAI pricing](https://developers.openai.com/api/docs/pricing.md)).

## Grouped splits, log errors and regret keep results honest

Braun's tenfold gap between random and held-out-application error ([Braun et al.](https://arxiv.org/pdf/2001.07104v3.pdf)) and LLMPerf's 24% → 46% drop ([LLMPerf](https://arxiv.org/html/2503.11244v1)) make the split the single most important protocol choice.

**Splits.** The primary split is **GroupKFold (k=5) by source program**: every size, block size and obfuscated variant of a kernel stays in the same fold. Report a random split alongside it only to show the leakage gap. Two further splits test specific questions. A **novel-kernel holdout** trains on HeCBench only and tests on your own kernels. A **size-extrapolation split** trains on the 4 smallest sizes and tests on the 2 largest; it is the only split where B5 and in-kernel few-shot examples are legal. Retrieval for few-shot prompting draws neighbors only from the training folds.

**Metrics.**

- **Primary:** median absolute log10 error. It is symmetric, scale-free and stable for tiny kernels; report it alongside the equivalent geometric-mean ratio.
- **For comparability:** MdAPE and MAPE, plus within-10/25/50% and within-2× rates.
- **Trend fidelity:** Spearman and Kendall τ computed *within each kernel* across its 30 configurations, then summarized as a median with IQR over kernels. Also report a global value.
- **Argmin fidelity:** for each (kernel, N), top-1 block-size regret = t(predicted-best block) / t(true-best block) − 1, reported as mean and 90th percentile. Add top-1 hit rate. TpuGraphs and uiCA both argue that rank metrics matter more for compiler and search use ([TpuGraphs](https://arxiv.org/html/2308.13490v3); [Abel & Reineke](https://arxiv.org/pdf/2107.14210)).
- **Interval coverage:** calibration of the LLM's low/high bounds.
- **Hybrid features:** log error of LLM FLOPs and bytes vs. ncu, per kernel.

**Tiny kernels.** Relative error is unstable near zero ([Omniwise](https://arxiv.org/html/2506.20886v1)). Report results separately for configurations under 10 µs, where launch overhead and timer noise dominate. Exclude configurations under 2 µs from headline numbers. Give the roofline a fitted launch-overhead intercept.

**Statistics.** Report repeated sampling as the median prediction plus the across-sample spread, in line with the 3-sample practice of gpuFLOPBench and GPU Forecasters. For confidence intervals, use a **cluster bootstrap** over kernels: resample kernel groups 2,000 times and give 95% CIs. Compare methods with paired Wilcoxon signed-rank tests on per-kernel median log errors. These are standard statistical practice, not prescribed by any cited paper.

## Seven weeks from first SSH to final slides

| Week | Work | Exit criterion |
|---|---|---|
| 1 | Day-one verification on cuda2 (and cuda5 as fallback); permission ticket if needed; extract the 5 coursework kernels into harnesses; fork ParallelCodeEstimation; build 10 HeCBench candidates with nvcc; write the timing harness; run BabelStream and mixbench | One kernel timed (CV < 5%) and profiled; ceilings stored |
| 2 | Select and patch 35–45 HeCBench kernels for BLOCK_SIZE/N; write 10–15 novel kernels and the obfuscator; static features (ptxas, SASS histogram, occupancy) | All kernels build and run at all 30 configurations |
| 3 | Overnight label sweeps (two nights, randomized order); ncu feature pass; QC; baselines B0–B5 under GroupKFold | `dataset.parquet` frozen with tagged version; baseline table |
| 4 | LLM harness (prompt templates, JSON schemas, caching, batch submission); cheap-model zero-shot / CoT / few-shot runs; local model on cuda2 | RQ1/RQ2 table for cheap and open models |
| 5 | Hybrid extraction + sympy evaluation + roofline/XGBoost; feature-vs-ncu validation; frontier subset runs | RQ3 table, feature-error plot |
| 6 | Trend/regret analysis, obfuscation and novel-kernel analysis, bootstrap CIs; optional LoRA | All figures generated by script |
| 7 | Write report and slides; reproducibility pass from a clean clone | Submission |

**Risks and mitigations.**

| Risk | Mitigation |
|---|---|
| ERR_NVGPUCTRPERM | Ticket on day 1; fall back to event timing + static + SASS-patched or analytic counts |
| ncu on cuda2 too old or missing | Check with `module avail`; install a user-space Nsight Compute if the module lacks one (license permitting; unverified); cuda5 as alternative |
| Vast.ai unavailable or too costly | CIMS fallback model (Qwen2.5-Coder-7B Q4 on cuda2 device 1, outside sweep hours) |
| Shared-GPU noise | CV gate, night runs, two full sweeps, `nvidia-smi` logging, drop unstable configurations |
| HeCBench build attrition (~10%) | Over-select candidates by 30% |
| LLM JSON failures | Constrained decoding locally; schema in prompt; retry once; log the failure rate as a result |
| Budget overrun from reasoning tokens | Batch APIs, a per-run token cap, frontier only on the subset |
| Small-N statistics | Cluster bootstrap; frame effect sizes, not just p-values |
| Novelty challenged | Late novelty check; position as "first CUDA runtime study with symbolic-feature hybrid + trend metrics" |

**Mapping to the required report.** The **Abstract** states the gap, the hybrid, and three headline numbers (best median log error, per-kernel Spearman, regret). The **Introduction** motivates with KernelBench-style search loops that need a cheap runtime surrogate. The **Survey** uses the analytical / simulation / classic ML / LLM-based taxonomy and the comparison table above. **Problem Definition and Challenges** formalizes the task, with input (source, N, block, GPU spec) and output (log runtime), and lists the challenges: orders-of-magnitude range, hidden work, cache effects, tiny kernels, contamination, nondeterminism. The **Proposed Idea** is the hybrid pipeline diagram plus the JSON schema. The **Experimental Setup** covers the cuda2 hardware, measurement protocol, dataset statistics, models, baselines and splits. **Experiments and Analysis** takes one subsection per RQ, plus error analysis by access pattern and by implicit-work category. The **Conclusions** cover what the LLM is good for, what it is not good for, and the next step.

The **8-slide presentation** runs as follows:

1. Problem and motivation
2. Related work and gap (the table)
3. Approach: direct vs. hybrid diagram
4. Dataset and measurement on cuda2
5. Accuracy results vs. baselines
6. Trend and block-size fidelity (per-kernel curve overlays + regret)
7. Feature fidelity and contamination findings
8. Conclusions and limitations

## Implementation plan

### Repository structure

```
cuda-llm-perf/
├── README.md                     # how to reproduce end-to-end on CIMS
├── env/ {environment.yml, requirements.txt, modules.sh}   # module loads, pinned versions
├── third_party/ {HeCBench@<sha>, ParallelCodeEstimation@<sha>}  # git submodules
├── kernels/
│   ├── hecbench_selected.yaml    # program, kernel regex, size arg, block macro, sizes, blocks
│   ├── own_coursework/           # ORIGINAL assignment files (read-only reference)
│   ├── novel/                    # own kernels incl. extracted coursework kernels + variants, each: k.cu + meta.yaml
│   └── obfuscated/               # generated variants
├── harness/
│   ├── timing.cuh                # warmup, event timing, L2 flush, batched-launch mode
│   ├── build.py                  # nvcc -O3 -arch=sm_75 -Xptxas -v; captures ptxas output
│   ├── run_sweep.py              # randomized (kernel,N,block) order, CV gate, nvidia-smi logs
│   ├── profile_ncu.py            # ncu pass + raw CSV parse (forked from gatherData.py)
│   ├── static_features.py        # SASS opcode histogram, resources, occupancy/waves
│   └── ceilings/                 # BabelStream, mixbench wrappers -> hw_spec.json
├── data/ {raw/, processed/dataset.parquet, splits.json, hw_spec.json}
├── llm/
│   ├── prompts/ {direct_zero.j2, direct_cot.j2, direct_fewshot.j2, hybrid_extract.j2}
│   ├── schemas/ {direct.json, hybrid.json}
│   ├── clients/ {openai.py, anthropic.py, gemini.py, local_openai_compat.py}
│   ├── cache/                    # sha256(model,prompt,sample) -> raw response
│   ├── retrieve.py               # code-embedding kNN restricted to train folds
│   ├── obfuscate.py
│   └── run_llm.py                # batch submission, token/cost ledger
├── models/
│   ├── baselines.py              # B0–B5
│   ├── hybrid.py                 # sympy eval -> roofline / calibrated / XGBoost
│   └── lora/ (optional)
├── eval/ {metrics.py, splits.py, bootstrap.py, analysis.ipynb}
├── figures/  report/  slides/
└── tests/                        # metric unit tests, sympy-parser safety tests, harness smoke test
```

### Ordered implementation checklist

| # | Task | Done when |
|---|---|---|
| 1 | `env/modules.sh` + conda env; record `nvcc`, driver and `ncu` versions into `hw_spec.json` | Script prints versions on cuda2 |
| 2 | `timing.cuh` + a vector-add smoke test with L2 flush and batched mode | Median/CV printed; CV < 5% at 3 sizes |
| 3 | `profile_ncu.py` against the smoke test; validate every metric with `--query-metrics` | Parsed CSV row with nonzero FLOPs/bytes |
| 4 | Ceilings: BabelStream + mixbench → `hw_spec.json` | Empirical BW and FP32/FP64 peaks stored |
| 5 | Extract the 5 coursework kernels (`kernels/own_coursework/`) into standalone harnesses + write their variants | All pass correctness checks vs. a CPU reference at 3 sizes |
| 6 | `hecbench_selected.yaml` + `build.py` (nvcc, sm_75, BLOCK_SIZE macro) | ≥35 programs build |
| 6b | Remaining new kernels + `meta.yaml` for every own kernel (tags + hand-derived FLOP/byte formulas as extra oracle) | ~15 own kernels pass correctness checks |
| 7 | `static_features.py` (ptxas, SASS histogram, occupancy API, waves) | Feature table for all configurations |
| 8 | `run_sweep.py` overnight ×2; QC report | `dataset.parquet` v1 tagged |
| 9 | `splits.py` (GroupKFold, novel, size-extrapolation) + `metrics.py` with unit tests | Tests pass |
| 10 | `baselines.py` B0–B5 | Baseline results table |
| 11 | LLM clients, schemas, cache, cost ledger; dry-run on 3 kernels | Valid JSON for 3 kernels from each tier |
| 12 | Direct runs (zero-shot, CoT, few-shot) on cheap + local models | RQ1/RQ2 results |
| 13 | `obfuscate.py` + rerun of best variant | RQ5 delta |
| 14 | Hybrid extraction + safe sympy eval + three time models + feature-vs-ncu | RQ3 results |
| 15 | Frontier subset runs | Frontier rows filled |
| 16 | Trend/regret analysis, bootstrap, Wilcoxon, figures | All figures from one `make figures` |
| 17 | (Optional) LoRA regression head | RQ6 results |
| 18 | Clean-clone reproduction; report and slides | Submission |

### First-day verification commands on CIMS

```bash
ssh NETID@access.cims.nyu.edu
ssh cuda2                       # primary; repeat on cuda5 only if cuda2 fails
nvidia-smi
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,clocks.sm,clocks.max.sm --format=csv
module avail cuda 2>&1 | tr ' ' '\n' | grep -i cuda
module load cuda-<newest>       # name from previous command
nvcc --version; which ncu nsys; ncu --version
ncu --help | grep -A3 clock-control        # confirm default (boost vs base)
ncu --list-sets
ncu --query-metrics | grep -E 'dram__bytes|sass_thread_inst_executed_op_(f|d)(add|mul|fma)|warps_active|maximum_warps|gpu__time_duration|launch__'
cat /proc/driver/nvidia/params | grep RmProfilingAdminOnly   # 1 = admin-only counters
ls -l /dev/nvidia-caps 2>/dev/null
cat > t.cu <<'EOF'
__global__ void k(float*a,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)a[i]=a[i]*2.f+1.f;}
int main(){int n=1<<24;float*a;cudaMalloc(&a,n*4);k<<<(n+255)/256,256>>>(a,n);cudaDeviceSynchronize();return 0;}
EOF
nvcc -O3 -arch=sm_75 -Xptxas -v t.cu -o t       # sm_89 on cuda5
ncu --metrics gpu__time_duration.sum,dram__bytes.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum ./t
# ERR_NVGPUCTRPERM here => email Courant systems staff the same day
python3 --version; quota -s 2>/dev/null; df -h $HOME /tmp
```

## Analysis plan: explain every error

A table of error numbers alone makes a mediocre project. Every error should be traced to a GPU-level cause. Build these into the code from the start:

1. **Error decomposition (enabled by the hybrid).** For each kernel, compare (a) LLM-extracted FLOPs/bytes → roofline, against (b) ncu-measured FLOPs/bytes → the same roofline. The gap between (a) and (b) is the **LLM's counting error**; the gap between (b) and the true time is the **performance model's error**. Produce one stacked-bar or scatter figure of this split.
2. **Error by GPU concept.** Group errors by the `meta.yaml` tags (coalesced/strided, shared memory, atomics, divergence, FP64, tiny/large). Explain each group with ncu evidence, e.g. "strided: LLM assumed 4 B/access, ncu shows 32 B sectors → 8× more traffic."
3. **3–4 case studies**, preferably the contrasting pairs (Jacobi warp-per-row vs. thread-per-row; tiled vs. naive transpose; `/` vs. `__fdividef`). For each: LLM prediction + short excerpt of its reasoning, ncu facts, explanation of the difference, and whether the LLM detected the optimization and its magnitude.
4. **Per-kernel curves.** Measured runtime vs. N with predictions overlaid, L2-capacity boundary marked.
5. **Ablations.** Remove GPU specs / launch config / few-shot examples one at a time; report error change.
6. **Lessons learned.** Turn each finding into one practical sentence for the Conclusions and the takeaway slide.

Implementation requirements: always save the LLM's full reasoning text (not just the number); keep `meta.yaml` tags fixed before collecting data; generate every figure from a script.

## Items that remain unverified

The following items must be confirmed before you rely on them:

- **ncu metric spellings and defaults.** The † metrics above, and whether the installed ncu defaults to `--clock-control boost` or `base`.
- **GPU details.** The architecture mapping for the CIMS GPUs, the cuda5 GPU name (the CIMS page says "GTX 4070"), and the last ncu release that supports Volta.
- **Software on CIMS.** Whether CIMS ships any ncu at all.
- **Open-model facts.** Open-weight model sizes, releases and Q4 footprints for Qwen3.6/3.8, Gemma 4 and Devstral (aggregator-sourced). Also llama.cpp JSON-grammar support, which was not fetched.
- **Prices.** DeepSeek prices (aggregator). All provider prices change frequently.
- **Citation details.** The [K]-tagged classic-paper numbers (MWP-CWP's 13.3%, Wu et al.'s 15%/10%, simulator slowdowns). The HPDC'25 AI4Sys venue for Bolet et al. and the ASPLOS'25 venue for NeuSight were inferred, not confirmed. The "Lee/Johnsson" reference could not be identified.
- **Throughput estimates.** Local-model throughput and LoRA timings are estimates; pilot them.

## Key references

Bolet et al. [arXiv 2505.03988](https://arxiv.org/abs/2505.03988) and [ParallelCodeEstimation](https://github.com/Scientific-Computing-Lab/ParallelCodeEstimation); gpuFLOPBench [arXiv 2512.04355](https://arxiv.org/html/2512.04355v1); Omniwise [arXiv 2506.20886](https://arxiv.org/abs/2506.20886); LLMPerf [arXiv 2503.11244](https://arxiv.org/html/2503.11244v1); Regression LMs for Code [PMLR](https://proceedings.mlr.press/v306/akhauri26b.html); GPU Forecasters [arXiv 2605.31464](https://arxiv.org/pdf/2605.31464); NeuSight [arXiv 2407.13853](https://arxiv.org/abs/2407.13853v3); SOLAR [arXiv 2606.26383](https://arxiv.org/abs/2606.26383); KernelBench [PMLR](https://proceedings.mlr.press/v267/ouyang25a.html); Braun et al. [arXiv 2001.07104](https://arxiv.org/pdf/2001.07104v3.pdf); uiCA/BHive [arXiv 2107.14210](https://arxiv.org/pdf/2107.14210); TpuGraphs [arXiv 2308.13490](https://arxiv.org/html/2308.13490v3); RAIL [arXiv 2403.04182](https://arxiv.org/html/2403.04182v3); Vacareanu et al. [arXiv 2404.07544](https://arxiv.org/html/2404.07544v3); When Names Disappear [arXiv 2510.03178](https://arxiv.org/html/2510.03178v1); Roofline [doi](https://doi.org/10.1145/1498765.1498785); MWP-CWP [doi](https://doi.org/10.1145/1555754.1555775); GPUMech [doi](https://doi.org/10.1109/MICRO.2014.59); GPGPU-Sim [doi](https://doi.org/10.1109/ISPASS.2009.4919648); Accel-Sim [doi](https://doi.org/10.1109/ISCA45697.2020.00047); HeCBench [GitHub](https://github.com/zjin-lcf/HeCBench); Nsight Compute [CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) and [Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html); [ERR_NVGPUCTRPERM](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters); [CIMS compute servers](https://cims.nyu.edu/dynamic/systems/resources/computeservers/).

## Conclusion

The project's strongest contribution is not a lower MAPE number. It is a *decomposition* result: showing where in the pipeline LLMs add value. Prior work suggests a clear hypothesis to test. LLMs read semantics well (explicit FLOPs, access patterns) and calibrate numbers badly. Block-size effects belong to deterministic occupancy machinery. Implicit work and cache reuse are where both LLMs and simple rooflines break. If the hybrid closes most of the gap to the ncu-oracle roofline while direct prediction does not, that is a publishable-quality finding. It also points to a practical recipe for KernelBench-style agents: ask the LLM for formulas, not for milliseconds.

The plan is also built to produce a useful result even if the headline hypothesis fails. Per-kernel trend metrics, feature-error columns, and the novel/obfuscated contamination probe all yield interpretable findings regardless of which method wins. The only failure mode the plan cannot absorb is losing the measurement GPU, so day one exists to rule that out first.
