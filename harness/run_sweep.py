#!/usr/bin/env python3
"""Step 8: the measurement sweep (every kernel x sweep_sizes x valid blocks).

Two passes, each resumable (configurations already in the output are skipped,
so an interrupted run continues where it stopped):

  --pass timing  runtime LABELS: the benchmark binary with its default timing
                 (5 warm-up + 50 timed launches, cold L2; batched too if < 10 us).
                 CV gate: if the label CV > 5 %, re-measure (up to --retries
                 times); if still unstable the config is kept with
                 status "unstable" (excluded from headline results later).
                 nvidia-smi is sampled before and after every configuration;
                 other processes on the GPU are recorded (other_procs).
  --pass ncu     FEATURES: one ncu-profiled launch per configuration
                 (harness/profile_ncu.py settings: base clocks, cache flush).

Order is randomised with a fixed seed (--seed), so the same run id always
visits configurations in the same order.

    source env/modules.sh
    python harness/run_sweep.py --run sweep1 --pass timing
    python harness/run_sweep.py --run sweep1 --pass ncu
    python harness/run_sweep.py --run sweep1 --pass timing --only vec_div --limit 5   # quick test
    python harness/run_sweep.py --run sweep1 --pass timing --only hb_silu --redo wrong error   # re-measure
Output: data/raw/sweep/<run>/timing.jsonl, ncu.jsonl (+ raw ncu CSVs in build/ncu_sweep/<run>/).
"""
import argparse
import datetime as dt
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import build as B  # noqa: E402

ALL_BLOCKS = [64, 128, 256, 512, 1024]
CV_LIMIT = 0.05


def meta(name):
    return yaml.safe_load((B.kernel_dir(name) / "meta.yaml").read_text())


def configs(names, seed):
    """All (kernel, n, block) configurations in a reproducible random order."""
    out = []
    for name in names:
        m = meta(name)
        for n in m["sweep_sizes"]:
            for b in m.get("valid_blocks", ALL_BLOCKS):
                out.append((name, int(n), int(b)))
    random.Random(seed).shuffle(out)
    return out


def done_keys(path, redo=()):
    """Configurations already in the output (last record wins), minus those whose
    status is in `redo` (they will be measured again; the new record supersedes)."""
    if not path.exists():
        return set()
    last = {}
    for ln in path.read_text().splitlines():
        try:
            r = json.loads(ln)
            last[(r["kernel"], r["n"], r["block"])] = r.get("status")
        except (json.JSONDecodeError, KeyError):
            continue  # a line cut off by an interruption
    return {k for k, st in last.items() if st not in redo}


def smi():
    """GPU-0 clocks/temperature/utilisation and the processes currently on it."""
    q = "clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,power.draw,memory.used"
    snap = {}
    try:
        out = subprocess.run(["nvidia-smi", "-i", "0", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        snap = dict(zip(q.split(","), [v.strip() for v in out.split(",")]))
        procs = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid,process_name,used_memory",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        snap["procs"] = [p for p in procs.splitlines() if p.strip()]
    except (OSError, subprocess.TimeoutExpired):
        snap["error"] = "nvidia-smi failed"
    return snap


def label_of(rows):
    """Label row: cold, unless a batched row exists (cold median < 10 us)."""
    batched = [r for r in rows if r["mode"] == "batched"]
    return batched[0] if batched else next(r for r in rows if r["mode"] == "cold")


def run_timing(name, n, block, timeout, retries):
    attempts = []
    for attempt in range(retries + 1):
        before = smi()
        t0 = time.time()
        try:
            p = subprocess.run([str(B.binary(name)), "--n", str(n), "--block", str(block)],
                               capture_output=True, text=True, timeout=timeout)
            rows = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
            rc, err = p.returncode, p.stderr.strip()[-300:]
        except subprocess.TimeoutExpired:
            rows, rc, err = [], -1, f"timeout after {timeout}s"
        after = smi()
        rec = {"attempt": attempt, "exit": rc, "stderr": err, "wall_s": round(time.time() - t0, 2),
               "rows": rows, "smi_before": before, "smi_after": after,
               "other_procs": sorted(set(before.get("procs", []) + after.get("procs", [])))}
        attempts.append(rec)
        if rc != 0 or not rows or not all(r["correct"] for r in rows):
            break                                  # error / wrong result: no point retrying
        if label_of(rows)["cv"] <= CV_LIMIT:
            break
    last = attempts[-1]
    out = {"kernel": name, "n": n, "block": block, "attempts": len(attempts), "exit": last["exit"],
           "stderr": last["stderr"], "wall_s": sum(a["wall_s"] for a in attempts),
           "smi_before": last["smi_before"], "smi_after": last["smi_after"],
           "other_procs": sorted({p for a in attempts for p in a["other_procs"]}),
           "rows": last["rows"], "cv_history": [label_of(a["rows"])["cv"] if a["rows"] else None for a in attempts]}
    if last["exit"] != 0 or not last["rows"]:
        out["status"] = "error"
    elif not all(r["correct"] for r in last["rows"]):
        out["status"] = "wrong"
    else:
        lab = label_of(last["rows"])
        out.update(label_mode=lab["mode"], label_us=lab["median_us"], label_cv=lab["cv"], grid=lab["grid"])
        out["status"] = "ok" if lab["cv"] <= CV_LIMIT else "unstable"
    return out


def run_ncu(name, n, block, run_id):
    import profile_ncu
    m = meta(name)
    app = [str(B.binary(name)), "--n", str(n), "--block", str(block), "--check"]
    t0 = time.time()
    out = {"kernel": name, "n": n, "block": block}
    try:
        feats = profile_ncu.profile(app, f"^{m['kernel_function']}", f"{name}_n{n}_b{block}",
                                    out_dir=ROOT / "build" / "ncu_sweep" / run_id)
        out.update(status="ok", **feats[0])
    except Exception as e:  # noqa: BLE001 - record and continue the sweep
        out.update(status="error", error=str(e)[-500:])
    out["wall_s"] = round(time.time() - t0, 2)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run id, e.g. sweep1")
    ap.add_argument("--pass", dest="which", choices=["timing", "ncu"], required=True)
    ap.add_argument("--seed", type=int, default=None, help="shuffle seed (default: derived from the run id)")
    ap.add_argument("--only", nargs="*", help="restrict to these kernels")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new configurations")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per run")
    ap.add_argument("--retries", type=int, default=2, help="re-measurements when label CV > 5%%")
    ap.add_argument("--redo", nargs="*", default=[], help="re-run configs whose status is one of these (e.g. wrong error)")
    args = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    names = args.only or B.kernel_names()
    for n in names:
        B.build(n)
    seed = args.seed if args.seed is not None else sum(map(ord, args.run))
    todo_all = configs(names, seed)
    out_dir = ROOT / "data" / "raw" / "sweep" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.which}.jsonl"
    done = done_keys(out_path, set(args.redo))
    todo = [c for c in todo_all if c not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"[{dt.datetime.now():%H:%M:%S}] {args.which} pass, run {args.run}: {len(todo_all)} configs, "
          f"{len(done)} already done, {len(todo)} to do (seed {seed})", flush=True)

    t_start, counts = time.time(), {}
    with out_path.open("a") as f:
        for i, (name, n, block) in enumerate(todo, 1):
            if args.which == "timing":
                rec = run_timing(name, n, block, args.timeout, args.retries)
            else:
                rec = run_ncu(name, n, block, args.run)
            rec.update(run=args.run, timestamp=dt.datetime.now().astimezone().isoformat(timespec="seconds"))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            el = time.time() - t_start
            eta = el / i * (len(todo) - i)
            extra = f"{rec.get('label_us', 0):.2f} us cv {rec.get('label_cv', 0):.3f}" if args.which == "timing" else ""
            flag = " OTHER-PROCS" if rec.get("other_procs") else ""
            print(f"[{i}/{len(todo)} eta {eta / 60:.0f} min] {name} n={n} b={block}: {rec['status']} {extra}{flag}",
                  flush=True)
    print(f"[{dt.datetime.now():%H:%M:%S}] finished {args.which}: {counts}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
