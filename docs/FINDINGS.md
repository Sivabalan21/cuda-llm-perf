# Findings (step 16)

Source tables: `results/analysis/{headline,paired,by_tag,case_studies,write_check}.md`, `results/hybrid/`,
`results/obfuscation/`. Error = median |log10(pred/measured)| on the headline rows (status ok, label >= 2 us), 51 kernels.
"Significant" = Holm-corrected Wilcoxon p < 0.05 over the tests in `paired.md`. Not significant does NOT mean equal:
with 51 kernels the tests only resolve large differences.

## RQ1 direct prediction
- Best direct result: 3.1 Pro few-shot 0.182 [0.131, 0.250] (a factor of 1.5), against B2 0.135 and B4 0.160, which use
  ncu counts of the test kernel. The differences to B2/B4 are not significant.
- Stated 80% intervals contain the truth far less often than 80% (`results/llm/step12_summary`): overconfident.
## RQ2 prompting
- Few-shot and CoT improve the pooled error of some models, but no zero-shot vs CoT/few-shot test is significant.
## RQ3 hybrid
- H2 (LLM counts + calibrated roofline): Pro 0.160, 3.1 Flash-Lite 0.207, Gemma 0.211, 3.5 Flash-Lite 0.212.
  Not significantly different from direct few-shot of the same model. 3.5 Flash-Lite few-shot (0.186) is nominally
  better than its hybrid, so the hybrid is not uniformly better.
- Significant: XGBoost with LLM counts (H3) beats static-only XGBoost (B3) (Holm p < 0.001, Pro and 3.5 Flash-Lite).
- Counts (Pro): median FLOP error 0.023, DRAM read 0.001, integer instructions 0.176.
- Decomposition: swapping ncu for LLM counts moves the plain roofline by a median of 0.023-0.033; the roofline with ncu
  counts is itself off by 0.269. The max() in the roofline hides errors in the non-dominant term, so 0.023 is the
  effect on the prediction, not the accuracy of every count.
- DRAM writes: CONFIRMED that ncu sees only part of the writes while the output fits in the L2. With byte counts known
  exactly from the source: vec_div 2.7% at 0.25 MiB, 17% at 1 MiB, 94% at 16 MiB, 99.8% at 256 MiB. Above 2x the L2 the
  LLM formulas are within 2x on 97% of rows. Below 1% of the L2 the sign flips (ncu reads about 100x more than the
  formula): there ncu is dominated by something other than the kernel's own writes. So B1/B2/B4 also see biased inputs.
## RQ4 trends and block choice
- Rank correlation with runtime is about 0.97-0.99 for every method including B0; it does not separate them.
- Mean block regret: B4 5.1%, Pro few-shot 5.1%, H3 4.7-6.4%; roofline methods (B1, B2, H1, H2) 24-33%. Pro picks blocks
  well directly; the hybrid needs a learned model (H3).
## RQ5 memorization
- Renaming identifiers (20 kernels) gives no consistent change: -0.081, +0.008, -0.032, +0.030. One raw p = 0.044, in the
  "renamed is better" direction, 4 tests. With 20 kernels this cannot exclude a modest effect.
- Own kernels are harder for B2 as well (0.154 vs 0.112 on public), so the LLM gap does not isolate memorization.
## Ablations (zero-shot)
- No GPU specs: 3.5 Flash-Lite 0.257 -> 0.267; Pro 0.234 -> 0.276, worse on 38/51 kernels (raw p 0.018, Holm 0.39).
  The protocol text still said `-arch=sm_75`, so the GPU generation was not hidden. No grid column: no significant change.
## Open model
- Gemma 4 31B: zero-shot 0.268, few-shot 0.222, hybrid H2 0.211; its FLOP and read counts match Pro's closely.

## Where every method fails, with ncu evidence (median signed log10 error: B2 / B4 / Pro few-shot / Pro H2)
- hist_atomic -1.92 / -1.69 / -0.61 / -2.00. Median memory throughput 4.6%, SM throughput 0.5%: neither resource of a
  roofline is busy. Consistent with serialised atomics on few bins. The LLM is closest: it can read contention from code.
- sieve_shared, sieve_global: Pro few-shot -0.97 / -0.91 (too fast); irregular access, and SM throughput only 10-15%.
- hb_bsearch -0.30 / -0.46 / -0.62 / -0.53: random access, occupancy 95% but memory 43%, SM 13%: warps wait on loads.
- cs_recursive_gaussian: Pro few-shot -0.61; occupancy 25%, memory 4%, SM 4% (one thread per column: latency-bound).
- write_chars: all methods 0.5-0.8 too fast (scattered byte writes; memory throughput 70%).
These causes are consistent with the counters; contention itself was not measured directly.

## Case studies
- jacobi_thread vs jacobi_warp: same DRAM bytes and FLOPs, 3.5x apart; occupancy 25% vs 95%, memory 46% vs 90%.
- transpose naive vs tiled: same DRAM bytes, 5% apart; Pro zero-shot and few-shot predict naive about 3x too slow.
- sgemm naive vs tiled: Pro's naive byte formula is 2x too high (1.45e10 vs 7.34e9).
- trig accurate vs fast: 5.4x the FLOPs, 2.2x the time; Pro orders the pair correctly in every strategy.
- vec_div vs vec_fdividef: 10x fewer counted FLOPs, same runtime (memory 84%, SM 9%); Pro predicts them equal, correctly.

## Limitations
- One GPU; 51 kernels; Pro and Gemma K=3 vs K=5 for Flash-Lite; Gemma CoT not run; LoRA: see PROGRESS.md.
- 6 of the answers were unusable (2 renamed-code, 4 hybrid); the other samples of those kernels were used.
- $358.61 is a lower bound on list-price spend (calls stopped midway and a few overwritten ledger lines are not counted).

## Reproduction on CIMS (2026-11-24, cuda2, fresh clone at 640b1ae)
195 tests passed; baselines reproduced unchanged; all tables and figures rebuilt with `make`. Only results that fit a
model at evaluation time differ from the laptop: H3 (XGBoost) by 0.002-0.014, and H2 in trailing digits. The committed
hybrid results are the cuda2 ones.

## RQ6 fine-tuning (Qwen2.5-Coder-1.5B, LoRA + regression head, 5 folds, 1 seed, rented A100)
- Held-out error: LoRA 0.494 [0.383, 0.660], frozen control 0.604, B3 0.551, B4 0.160, Pro few-shot 0.182.
  LoRA beats the control (Holm p 0.007) and loses to B4 and Pro few-shot (Holm p < 0.001). Versus B3: not significant.
- Training kernels: 0.08-0.09. The models memorize about 41 kernels and do not generalize.
- Run 1 (0.727 / 1.007) fed sorted configuration lines at test time but shuffled ones in training. Found after scoring
  run 1; run 2 changes only the test order. Run 2 in sorted order reproduces run 1 (0.735 / 1.007); on training kernels
  sorting alone raises the LoRA error from about 0.09 to 0.50-0.64. Both runs are in results/finetune.

## Size of the differences (added after the main results; unadjusted 95% intervals, `paired.md`)
- H2 vs B2 (same time model, LLM vs ncu counts): +0.002 [-0.016, +0.018]. LLM counts can replace ncu counts here.
- Pro few-shot vs B2 +0.018 [-0.008, +0.107]; vs B4 -0.003 [-0.069, +0.102]: open, could be up to about 0.1 worse.
- H3 vs B3 -0.288 [-0.400, -0.194]. Pro without GPU specs +0.060 [+0.037, +0.108] (Holm p 0.39: suggestive).
