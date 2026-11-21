"""Response cache and token/cost ledger.

Cache: one JSON file per sample, llm/cache/<model>/<key>.json, where
  key = sha256({model_id, system, prompt, sample, params})
and the (large, shared) prompt text is stored once in llm/cache/prompts/<sha>.txt.
Each file keeps the full response: text, reasoning text, usage and the raw
provider JSON. Failed calls are not cached (they are retried), only logged.

Ledger: llm/ledger.jsonl, one line per call attempt (cached hits included,
marked cached=true, cost 0). cost_usd is the list-price cost of the tokens;
billed=true only for billing "paid" models, which is what the budget counts.
"""
import datetime as dt
import hashlib
import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "llm" / "cache"
LEDGER = ROOT / "llm" / "ledger.jsonl"


class BudgetError(RuntimeError):
    pass


def sha256(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def cache_key(model_id, system, prompt, sample, params=None):
    blob = json.dumps({"model": model_id, "system": system, "prompt": prompt, "sample": int(sample),
                       "params": params or {}}, sort_keys=True, ensure_ascii=False)
    return sha256(blob)


def _safe(model_id):
    return model_id.replace("/", "__").replace(":", "_")


class Cache:
    def __init__(self, root=CACHE):
        self.root = Path(root)

    def path(self, model_id, key):
        return self.root / _safe(model_id) / f"{key}.json"

    def get(self, model_id, key):
        p = self.path(model_id, key)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def put(self, model_id, key, request, response):
        psha = sha256(request["prompt"])
        pp = self.root / "prompts" / f"{psha}.txt"
        pp.parent.mkdir(parents=True, exist_ok=True)
        if not pp.exists():
            pp.write_text(request["prompt"], encoding="utf-8", newline="\n")
        req = {k: v for k, v in request.items() if k != "prompt"}
        req["prompt_sha256"] = psha
        rec = {"key": key, "request": req, "response": response,
               "cached_at": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
        p = self.path(model_id, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        tmp.replace(p)
        return rec

    def prompt(self, psha):
        return (self.root / "prompts" / f"{psha}.txt").read_text(encoding="utf-8")


def cost_usd(cfg, input_tokens, output_tokens):
    pin, pout = cfg.get("price_in_per_m"), cfg.get("price_out_per_m")
    if pin is None or pout is None:
        return None
    return input_tokens / 1e6 * pin + output_tokens / 1e6 * pout


_LOCK = threading.Lock()      # ledger appends from parallel workers in one process


class _FileLock:
    """Exclusive lock on <path>.lock across processes (several runs share one ledger).
    Without it, concurrent appends on Windows can overwrite each other's lines."""

    def __init__(self, path):
        self.path = Path(str(path) + ".lock")

    def __enter__(self):
        self.f = open(self.path, "a+b")
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    self.f.seek(0)
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_LOCK, 1)   # retries for ~10 s, then OSError
                    break
                except OSError:
                    continue
        else:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        if os.name == "nt":
            import msvcrt
            self.f.seek(0)
            msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


class Ledger:
    def __init__(self, path=LEDGER):
        self.path = Path(path)

    def records(self):
        if not self.path.exists():
            return []
        out = []
        for ln in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
        return out

    def billed_total(self):
        return sum(r.get("cost_usd") or 0 for r in self.records() if r.get("billed"))

    def add(self, **rec):
        rec.setdefault("ts", dt.datetime.now().astimezone().isoformat(timespec="seconds"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, _FileLock(self.path), self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.seek(0, os.SEEK_END)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

    def check(self, cfg, est_cost, allow_spend, budget):
        """Raise BudgetError unless this call may run."""
        if cfg.get("billing") != "paid":
            return
        if not allow_spend:
            raise BudgetError(f"{cfg['model_id']} is a paid model: pass --allow-spend and --budget USD")
        if est_cost is None:
            raise BudgetError(f"{cfg['model_id']} has no verified price in llm/models.yaml")
        spent = self.billed_total()
        if spent + est_cost > budget:
            raise BudgetError(f"budget ${budget:.2f} would be exceeded: spent ${spent:.4f} + next call ~${est_cost:.4f}")

    def summary(self):
        by = {}
        for r in self.records():
            m = by.setdefault(r.get("model", "?"), {"calls": 0, "cached": 0, "errors": 0, "input_tokens": 0,
                                                     "output_tokens": 0, "cost_usd": 0.0, "billed_usd": 0.0})
            m["calls"] += 1
            m["cached"] += bool(r.get("cached"))
            m["errors"] += r.get("status") == "error"
            m["input_tokens"] += r.get("input_tokens", 0) or 0
            m["output_tokens"] += r.get("output_tokens", 0) or 0
            m["cost_usd"] += r.get("cost_usd") or 0
            m["billed_usd"] += (r.get("cost_usd") or 0) if r.get("billed") else 0
        return by
