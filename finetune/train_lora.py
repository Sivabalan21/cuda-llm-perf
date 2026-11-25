#!/usr/bin/env python3
"""Step 17 (RQ6): LoRA fine-tuning of a small code model with a regression head for log10 runtime.

One sequence per kernel: size description + source + one line per configuration (n, block, grid).
The hidden state at the end of each configuration line, plus log n / block / grid, goes to a linear
head. 5-fold GroupKFold (same folds as everything else): a kernel is predicted only by a model that
never saw it or its group. Hyper-parameters are fixed in advance, nothing is tuned on test folds and
the last epoch is used. --no-lora trains only the head on frozen features (control).
Stand-alone: needs only this file and data.jsonl, plus torch, transformers, peft.

    python train_lora.py --data data.jsonl --out out_lora
    python train_lora.py --data data.jsonl --out out_frozen --no-lora
Outputs: <out>/preds.csv (mean over 8 random configuration orders, matching training), <out>/preds_sorted.csv
(sorted order, as in the first run), <out>/log.json (with the training-kernel error under both orders)
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path


EVAL_ORDERS = 8        # test-time predictions are averaged over this many random line orders, as in training


def cfg_line(c):
    return f"n={c['n']} block={c['block']} grid={c['grid']} ->\n"


def nums(c):
    return [math.log10(c["n"]), math.log2(c["block"]), math.log10(c["grid"])]


def encode(tok, k, configs, max_src):
    """-> token ids, position of the last token of every configuration line (labels are never in the input)."""
    head = f"// problem size n: {k['n_meaning']}\n{k['source']}\n\n// runtime on RTX 2080 Ti\n"
    ids = tok(head, add_special_tokens=False)["input_ids"][:max_src]
    pos = []
    for c in configs:
        ids = ids + tok(cfg_line(c), add_special_tokens=False)["input_ids"]
        pos.append(len(ids) - 1)
    return ids, pos


class ByteTok:
    """Byte-level tokenizer for --random-init."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data.jsonl")
    ap.add_argument("--out", default="out_lora")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-src", type=int, default=4096, help="source tokens kept")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-lora", action="store_true", help="frozen backbone, train the head only")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="default: all folds in the data")
    ap.add_argument("--random-init", action="store_true", help="plumbing test: tiny random model, no download")
    a = ap.parse_args(argv)
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer, Qwen2Config, Qwen2Model

    data = [json.loads(s) for s in Path(a.data).read_text(encoding="utf-8").splitlines()]
    folds = a.folds if a.folds is not None else sorted({k["fold"] for k in data})
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = ByteTok() if a.random_init else AutoTokenizer.from_pretrained(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = {"args": vars(a), "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "folds": {}}
    rows = {"shuffled": [], "sorted": []}
    for f in folds:
        t0 = time.time()
        random.seed(a.seed)
        torch.manual_seed(a.seed)
        if a.random_init:
            bb = Qwen2Model(Qwen2Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=2, num_key_value_heads=2))
        else:
            bb = AutoModel.from_pretrained(a.model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
            log["model_revision"] = getattr(bb.config, "_commit_hash", None)
        hs = bb.config.hidden_size
        bb.config.use_cache = False
        for p in bb.parameters():
            p.requires_grad_(False)
        if not a.no_lora:
            from peft import LoraConfig, get_peft_model
            bb = get_peft_model(bb, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
            bb.enable_input_require_grads()
            bb.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        bb.to(dev)
        tr = [k for k in data if k["fold"] != f]
        te = [k for k in data if k["fold"] == f]
        ok = [c for k in tr for c in k["configs"] if c["ok"]]            # scaling from training rows only
        y, X = torch.tensor([math.log10(c["label_us"]) for c in ok]), torch.tensor([nums(c) for c in ok])
        ym, ys, xm, xs = y.mean().item(), y.std().item(), X.mean(0).to(dev), X.std(0).to(dev)
        norm, head = nn.LayerNorm(hs).to(dev), nn.Linear(hs + 3, 1).to(dev)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        groups = [{"params": list(norm.parameters()) + list(head.parameters()), "lr": a.head_lr}]
        lp = [p for p in bb.parameters() if p.requires_grad]
        if lp:
            groups.append({"params": lp, "lr": a.lr})
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        steps = a.epochs * math.ceil(len(tr) / a.accum)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 10) * max(0.0, 1 - s / steps))

        def forward(k, cs):
            ids, pos = encode(tok, k, cs, a.max_src)
            h = bb(input_ids=torch.tensor([ids], device=dev)).last_hidden_state[0, pos].float()
            x = (torch.tensor([nums(c) for c in cs], device=dev) - xm) / xs
            return head(torch.cat([norm(h), x], 1))[:, 0]

        losses = []
        for ep in range(a.epochs):
            bb.train()
            random.shuffle(tr)
            tot = 0.0
            for i, k in enumerate(tr):
                cs = [c for c in k["configs"] if c["ok"]]
                random.shuffle(cs)
                t = torch.tensor([(math.log10(c["label_us"]) - ym) / ys for c in cs], device=dev)
                loss = nn.functional.smooth_l1_loss(forward(k, cs), t, beta=0.1)
                (loss / a.accum).backward()
                tot += loss.item()
                if (i + 1) % a.accum == 0 or i + 1 == len(tr):
                    nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
            losses.append(tot / len(tr))
            print(f"fold {f} epoch {ep + 1}/{a.epochs} train loss {losses[-1]:.4f} ({time.time() - t0:.0f} s)", flush=True)
        bb.eval()
        def predict(k, orders):
            """Mean log10 prediction per configuration over `orders` random line orders (0 = sorted order)."""
            m = len(k["configs"])
            acc = [0.0] * m
            for o in range(max(1, orders)):
                ix = list(range(m))
                if orders:
                    random.Random(1000 + o).shuffle(ix)
                for i, v in zip(ix, forward(k, [k["configs"][i] for i in ix]).tolist()):
                    acc[i] += (v * ys + ym) / max(1, orders)
            return acc

        diag = {}
        with torch.no_grad():
            for name, orders in (("shuffled", EVAL_ORDERS), ("sorted", 0)):
                errs = []                                  # TRAINING kernels only: diagnostic of the line order
                for k in tr:
                    errs += [v - math.log10(c["label_us"]) for c, v in zip(k["configs"], predict(k, orders)) if c["ok"]]
                diag[name] = {"train_median_abs_log10": sorted(map(abs, errs))[len(errs) // 2],
                              "train_bias_log10": sorted(errs)[len(errs) // 2]}
                for k in te:
                    for c, v in zip(k["configs"], predict(k, orders)):
                        rows[name].append([k["kernel"], c["n"], c["block"], f"{10 ** v:.6g}", f])
        print(f"fold {f} TRAIN-kernel error: {diag}", flush=True)
        log["folds"][f] = {"order_diagnostic": diag, "train_kernels": len(tr), "test_kernels": len(te), "seconds": round(time.time() - t0, 1),
                           "train_loss": losses}
        for name, fn in (("shuffled", "preds.csv"), ("sorted", "preds_sorted.csv")):    # rewritten after every fold
            with (out / fn).open("w", newline="") as fh:
                w = csv.writer(fh, lineterminator="\n")
                w.writerow(["kernel", "n", "block", "pred_us", "fold"])
                w.writerows(rows[name])
        (out / "log.json").write_text(json.dumps(log, indent=1) + "\n")
        del bb
        if dev == "cuda":
            torch.cuda.empty_cache()
    print(f"done: {len(rows['shuffled'])} predictions -> {out / 'preds.csv'}")


if __name__ == "__main__":
    main()
