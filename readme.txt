Predicting CUDA kernel runtime with LLMs
Siva Balan Saravanan (ss21176), NYU GPUs: Architecture and Programming, Fall 2026, Project 2 (flavor C)

Everything below runs on the CIMS machine cuda2 (RTX 2080 Ti, device 0; CUDA 12.6; Python 3.12).
Run all commands from the top folder of this project.

1. SETUP (once, about 5 minutes)
     source env/modules.sh          # loads cuda-12.6 and python-3.12, selects GPU 0
     bash env/setup_venv.sh         # creates .venv with the pinned packages in env/requirements.txt
     source env/modules.sh          # again: activates .venv

2. REPRODUCE THE RESULTS (no GPU, no network, no API key)
     make test                      # unit tests
     make baselines                 # baselines B0-B5      -> results/baselines/
     make hybrid                    # hybrid H1-H3         -> results/hybrid/
     make obfuscation               # renamed-code test    -> results/obfuscation/
     make figures                   # all statistics and all figures -> results/analysis/, figures/
   These read the saved measurements (data/processed/dataset.csv) and the saved LLM answers
   (results/llm/, full responses in llm/cache/). The LLMs are not called.

3. COMPILE AND CHECK THE KERNELS (GPU)
     python harness/build.py                  # nvcc -O3 -arch=sm_75, all 51 kernels -> build/kernels/
     python harness/check_kernels.py --quick  # compare results with CPU references
     build/kernels/vec_div --n 1048576 --block 256    # time one kernel by hand
     python llm/obfuscate.py --build --check  # compile the 20 renamed kernels, compare with the originals

4. REPEAT THE MEASUREMENTS (optional, several hours of GPU time)
     python harness/ceilings/run_ceilings.py  # bandwidth / FLOP ceilings (updates data/hw_spec.json)
     nohup bash harness/overnight.sh mysweep > mysweep.log 2>&1 &    # timing + ncu + dataset (resumable)
   New measurements will differ slightly from the saved ones.

5. CALL AN LLM AGAIN (optional: needs network, an API key in .env, and may cost money)
     python llm/run_llm.py --model gemini-3.1-flash-lite-think --strategy direct_zero --dry-run
   Paid models refuse to run without --allow-spend and --budget. Saved answers are reused from llm/cache/.
   The models are hosted by Google and may change or disappear; the saved answers are the record.

6. FINE-TUNING (optional; ran on a rented A100, not on CIMS)
     python finetune/make_data.py             # writes finetune/data.jsonl from the saved measurements
     python finetune/train_lora.py --help     # needs torch, transformers 4.49.0 and peft 0.14.0 (not in .venv)
   The saved predictions are in results/finetune/ and are used by make figures.

7. REPORT
     python report/make_report.py             # rewrites report/latex/main.tex from the result tables

NAMING
   Scripts, logs and result folders are named after the stage of the pipeline that produced them
   (for example logs/step8 = measurement sweep, results/llm/step12* = direct prediction,
   step13* = renamed identifiers, step14* = hybrid, abl_* = ablations, gemma_* = Gemma runs).
   llm/ledger.jsonl is the raw log of every model call, including early test calls.

FOLDERS
  kernels/   own_coursework (original assignment files), novel (own kernels), public (HeCBench / CUDA samples
             extracts), obfuscated (renamed copies); sources and licenses are in each meta.yaml
  harness/   timing, ncu profiling, sweep, static features      data/    measurements, splits, GPU specification
  llm/       prompts, clients, cache, parsing                   models/  baselines and hybrid
  finetune/  LoRA training script and data               report/  LaTeX report
  eval/      metrics, statistics, case studies                  figures/ figure script and figures
                                                                tests/   unit tests
