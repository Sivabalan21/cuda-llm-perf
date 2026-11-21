#!/usr/bin/env python3
"""Step 11+: run LLM prompts over kernels, with cache, ledger and spending guard.

For each kernel and sample index 0..K-1: render the prompt, look it up in the
cache (llm/cache/), otherwise call the model, store the full response, log
tokens and cost in llm/ledger.jsonl, then parse and validate the answer.

Strategies: direct_zero, direct_cot (one call per kernel predicting the whole
configuration grid), hybrid_extract (one call per kernel returning formulas).

Spending guard: models with billing "paid" in llm/models.yaml run only with
--allow-spend and a --budget in USD (checked before every call against the
ledger). Free-tier and self-hosted models need neither.

    python llm/run_llm.py --keys                                   # which keys are set (never prints them)
    python llm/run_llm.py --model gemini-3.1-flash-lite --strategy direct_zero --kernels vec_div --dry-run
    python llm/run_llm.py --model gemini-3.1-flash-lite --strategy direct_zero --kernels vec_div cs_reduce6 -k 1 --run test
    python llm/run_llm.py --model claude-opus-5-5 --strategy direct_cot --allow-spend --budget 20 --run frontier1
Outputs: results/llm/<run>/samples.jsonl (one line per kernel x sample) and, for
direct strategies, results/llm/<run>/preds_<strategy>__<model>.csv (median of the
valid samples, in us).
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import statistics
import sys
import time
from pathlib import Path

import jinja2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "harness"))
from llm import clients as CL  # noqa: E402
from llm import context as CX  # noqa: E402
from llm import parse as P  # noqa: E402
from llm import store as ST  # noqa: E402
import build as B  # noqa: E402

PROMPTS = ROOT / "llm" / "prompts"
STRATEGIES = ["direct_zero", "direct_cot", "direct_fewshot", "hybrid_extract"]
CHARS_PER_TOKEN = 3.5          # rough estimate for code-heavy prompts (dry run only)


def env():
    return jinja2.Environment(loader=jinja2.FileSystemLoader(str(PROMPTS)), undefined=jinja2.StrictUndefined,
                              keep_trailing_newline=True, autoescape=False)


def render(strategy, ctx):
    system = (PROMPTS / "system.txt").read_text(encoding="utf-8").strip()
    return system, env().get_template(f"{strategy}.j2").render(**ctx)


def build_context(strategy, name, shots=2, variant=None):
    ctx = CX.context(name, variant=variant)
    if strategy == "direct_fewshot":
        from llm import retrieve
        ctx["example_names"] = retrieve.neighbors(name, k=shots)          # training folds only
        ctx["examples"] = [retrieve.example(e) for e in ctx["example_names"]]
    return ctx


ABLATIONS = {
    # step 16 ablations: remove one part of the prompt context
    "no_gpu": "GPU specifications and measured ceilings removed (generic 'an NVIDIA GPU')",
    "no_grid": "grid column removed from the configuration table (n and block only)",
}


def ablate(ctx, which):
    if which == "no_gpu":
        ctx["gpu"] = "- GPU: an NVIDIA GPU (model and specifications not given)"
    elif which == "no_grid":
        rows = ["| n | block |", "|---|---|"] + [f"| {n} | {b} |" for n, b, _ in ctx["configs"]]
        ctx["config_table"] = "\n".join(rows)
    elif which:
        raise ValueError(f"unknown ablation {which!r}")
    return ctx


def est_tokens(text):
    return int(len(text) / CHARS_PER_TOKEN) + 1


def parse_answer(strategy, text, cfgs):
    try:
        obj = P.extract_json(text)
    except (ValueError, json.JSONDecodeError) as e:
        return {"status": "unparsable", "problems": [str(e)[:200]]}
    if strategy.startswith("direct"):
        pred, interval, probs = P.validate_direct(obj, cfgs)
        ok = len(pred) == len(cfgs)
        return {"status": "ok" if ok else "incomplete", "problems": probs[:20],
                "pred_log10_us": {f"{n}|{b}": v for (n, b), v in pred.items()},
                "interval_log10_us": {f"{n}|{b}": list(v) for (n, b), v in interval.items()}}
    parsed, probs = P.validate_hybrid(obj, cfgs)
    # fatal: a formula is missing or does not parse; warnings: negative values, unknown enum labels
    fatal = [p for p in probs if p.startswith("missing ") or
             (p.split(":")[0] in P.HYBRID_FORMULAS and "negative" not in p)]
    return {"status": "ok" if not fatal else "invalid", "problems": probs[:20], "answer": obj}


def run_one(cfg, client, ledger, cache, system, prompt, sample, args, meta):
    params = {k: cfg.get(k) for k in ("temperature", "max_output_tokens", "effort", "generation_extra")}
    key = ST.cache_key(cfg["model_id"], system, prompt, sample, params)
    hit = cache.get(cfg["model_id"], key)
    if hit is not None:
        ledger.add(model=cfg["model_id"], key=key, cached=True, status="ok", input_tokens=0, output_tokens=0,
                   cost_usd=0.0, billed=False, **meta)
        return hit["response"], True
    est_cost = ST.cost_usd(cfg, est_tokens(system + prompt), args.assume_output_tokens)
    # with parallel workers, up to `workers` calls are in flight: reserve room for all of them
    ledger.check(cfg, None if est_cost is None else est_cost * getattr(args, "workers", 1), args.allow_spend,
                 args.budget)
    t0 = time.time()
    try:
        resp = CL.call_with_retries(client, system, prompt, json_mode=True)
    except CL.LLMError as e:
        ledger.add(model=cfg["model_id"], key=key, cached=False, status="error", error=str(e)[:500],
                   input_tokens=0, output_tokens=0, cost_usd=0.0, billed=False, **meta)
        raise
    latency = round(time.time() - t0, 2)
    cost = ST.cost_usd(cfg, resp.input_tokens, resp.output_tokens)
    ledger.add(model=cfg["model_id"], key=key, cached=False, status="ok", input_tokens=resp.input_tokens,
               output_tokens=resp.output_tokens, reasoning_tokens=resp.reasoning_tokens, cost_usd=cost,
               billed=cfg.get("billing") == "paid", latency_s=latency, finish_reason=resp.finish_reason, **meta)
    rd = resp.to_dict()
    rd["latency_s"] = latency
    request = {"model_id": cfg["model_id"], "model_version_config": cfg.get("version"), "system": system,
               "prompt": prompt, "sample": sample, "params": params}
    cache.put(cfg["model_id"], key, request, rd)
    return rd, False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keys", action="store_true", help="report which API keys are set and exit")
    ap.add_argument("--model", help="a name from llm/models.yaml")
    ap.add_argument("--strategy", choices=STRATEGIES)
    ap.add_argument("--kernels", nargs="*", help="default: all kernels")
    ap.add_argument("-k", "--samples", type=int, default=1, help="samples per prompt (median is taken)")
    ap.add_argument("--shots", type=int, default=2, help="direct_fewshot: number of retrieved training kernels")
    ap.add_argument("--run", default=None, help="output folder name under results/llm/")
    ap.add_argument("--dry-run", action="store_true", help="render prompts and estimate tokens/cost; no API calls")
    ap.add_argument("--count-tokens", action="store_true", help="dry run: exact token count via the free Gemini countTokens API")
    ap.add_argument("--assume-output-tokens", type=int, default=6000, help="output tokens per call for estimates")
    ap.add_argument("--allow-spend", action="store_true", help="required for billing: paid models")
    ap.add_argument("--budget", type=float, default=0.0, help="USD cap on billed cost in the whole ledger")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between uncached calls (free-tier rate limits)")
    ap.add_argument("--workers", type=int, default=1, help="parallel calls (keep 1 on the free tier)")
    ap.add_argument("--max-errors", type=int, default=3, help="stop after this many failed calls in a row")
    ap.add_argument("--key-env", default=None,
                    help="use the API key in this environment variable instead of the model's own (e.g. a credited "
                         "key); the model is then treated as billing: paid, so --allow-spend and --budget are needed")
    ap.add_argument("--variant", choices=["obfuscated"], default=None,
                    help="step 13: use kernels/obfuscated/<name> (renamed identifiers, neutral n meaning)")
    ap.add_argument("--ablate", choices=sorted(ABLATIONS), default=None, help="step 16: remove one prompt part")
    ap.add_argument("--save-prompt", default=None, help="dry run: write the first rendered prompt to this file")
    args = ap.parse_args(argv)

    if args.keys:
        for k, v in CL.key_status().items():
            print(f"{k}: {v}")
        return 0
    if not args.model or not args.strategy:
        ap.error("--model and --strategy are required")
    models = CL.load_models()
    if args.model not in models:
        ap.error(f"unknown model {args.model}; choose from {sorted(models)}")
    cfg = dict(models[args.model])
    if args.key_env:
        if cfg.get("price_in_per_m") is None:
            ap.error(f"{args.model} has no verified price in llm/models.yaml; cannot run it on a paid key")
        cfg.update(api_key_env=args.key_env, billing="paid")
    if args.variant == "obfuscated":
        if args.strategy == "direct_fewshot":
            ap.error("--variant obfuscated: use direct_zero or direct_cot (retrieval would key on the original code)")
        avail = sorted(p.name for p in CX.OBF_DIR.iterdir() if (p / "k.cu").exists())
        names = args.kernels or avail
        missing = sorted(set(names) - set(avail))
        if missing:
            ap.error(f"no obfuscated copy of {missing}; run python llm/obfuscate.py")
    else:
        names = args.kernels or B.kernel_names()

    if args.dry_run:
        tot_in = 0
        counter = CL.GeminiClient(cfg) if args.count_tokens and cfg["provider"] == "gemini" else None
        print(f"{'kernel':<24} {'configs':>7} {'prompt chars':>12} {'est. in tokens':>14}" +
              ("  exact tokens" if counter else ""))
        for i, name in enumerate(names):
            ctx = ablate(build_context(args.strategy, name, args.shots, args.variant), args.ablate)
            system, prompt = render(args.strategy, ctx)
            if i == 0 and args.save_prompt:
                Path(args.save_prompt).write_text(system + "\n\n" + prompt, encoding="utf-8")
            t = est_tokens(system + prompt)
            exact = counter.count_tokens(system, prompt) if counter else None
            tot_in += exact or t
            print(f"{name:<24} {len(ctx['configs']):>7} {len(system + prompt):>12} {t:>14}" +
                  (f"  {exact:>12}" if counter else ""))
        calls = len(names) * args.samples
        tot_in *= args.samples
        tot_out = calls * args.assume_output_tokens
        c = ST.cost_usd(cfg, tot_in, tot_out)
        print(f"\n{calls} calls, ~{tot_in:,} input + ~{tot_out:,} output tokens (output assumed "
              f"{args.assume_output_tokens}/call). Billing: {cfg['billing']}. List-price cost: "
              + (f"${c:.2f}" if c is not None else "unknown (no verified price)")
              + (" (nominal: free tier)" if cfg["billing"] == "free_tier" else ""))
        return 0

    run = args.run or f"{args.strategy}__{args.model}__{dt.datetime.now():%Y%m%d_%H%M%S}"
    out = ROOT / "results" / "llm" / run
    out.mkdir(parents=True, exist_ok=True)
    client = CL.make_client(cfg)
    ledger, cache = ST.Ledger(), ST.Cache()
    preds, consecutive_errors = {}, 0
    jobs = []                                       # (name, ctx, system, prompt, sample, meta)
    for name in names:
        ctx = ablate(build_context(args.strategy, name, args.shots, args.variant), args.ablate)
        system, prompt = render(args.strategy, ctx)
        for s in range(args.samples):
            meta = {"run": run, "model_cfg": args.model, "kernel": name, "strategy": args.strategy, "sample": s}
            if args.variant:
                meta["variant"] = args.variant
            if args.ablate:
                meta["ablation"] = args.ablate
            if "example_names" in ctx:
                meta["examples"] = ctx["example_names"]
            jobs.append((name, ctx, system, prompt, s, meta))

    def work(job):
        name, ctx, system, prompt, s, meta = job
        resp, cached = run_one(cfg, client, ledger, cache, system, prompt, s, args, meta)
        if not cached and args.sleep:
            time.sleep(args.sleep)
        return resp, cached

    # workers=1 keeps the old one-call-at-a-time behaviour (free tier); more workers for paid tiers
    pool = cf.ThreadPoolExecutor(max_workers=max(1, args.workers))
    futures = {pool.submit(work, j): j for j in jobs}
    code = 0
    with (out / "samples.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        for fut in cf.as_completed(futures):
            name, ctx, system, prompt, s, meta = futures[fut]
            try:
                resp, cached = fut.result()
            except ST.BudgetError as e:
                print(f"STOP: {e}", file=sys.stderr, flush=True)
                code = 2
                break
            except CL.DailyQuotaError as e:
                print(f"STOP: {e} (finished samples are cached; rerun the same command later)", flush=True)
                code = 4
                break
            except CL.LLMError as e:
                print(f"{name} sample {s}: ERROR {e}", flush=True)
                f.write(json.dumps({**meta, "status": "error", "error": str(e)[:500]}) + "\n")
                f.flush()
                consecutive_errors += 1
                if consecutive_errors >= args.max_errors:
                    print(f"STOP: {consecutive_errors} errors in a row (quota or outage?); rerun later to resume "
                          "(finished samples are cached)", file=sys.stderr, flush=True)
                    code = 3
                    break
                continue
            consecutive_errors = 0
            res = parse_answer(args.strategy, resp["text"], ctx["configs"])
            rec = {**meta, "model_version": resp.get("model_version"), "cached": cached,
                   "input_tokens": resp.get("input_tokens"), "output_tokens": resp.get("output_tokens"),
                   "reasoning_tokens": resp.get("reasoning_tokens"), "finish_reason": resp.get("finish_reason"),
                   **res}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            for k, v in res.get("pred_log10_us", {}).items():
                preds.setdefault((name, k), []).append(v)
            print(f"{name} sample {s}: {res['status']}{' (cached)' if cached else ''} "
                  f"in {resp.get('input_tokens')} out {resp.get('output_tokens')} tokens"
                  + (f"; problems: {res['problems'][:3]}" if res["problems"] else ""), flush=True)
    pool.shutdown(wait=code == 0, cancel_futures=True)   # on STOP: drop queued calls (in-flight ones finish)
    if code:
        return code
    if args.strategy.startswith("direct") and preds:
        rows = ["kernel,n,block,pred_us,samples"]
        for (name, k), vs in sorted(preds.items()):
            n, b = k.split("|")
            rows.append(f"{name},{n},{b},{10 ** statistics.median(vs):.6g},{len(vs)}")
        (out / f"preds_{args.strategy}__{args.model}.csv").write_text("\n".join(rows) + "\n")
    s = ST.Ledger().summary().get(cfg["model_id"], {})
    print(f"ledger for {cfg['model_id']}: {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
