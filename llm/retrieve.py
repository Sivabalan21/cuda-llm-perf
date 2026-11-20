"""Few-shot retrieval: the most similar kernels from the TRAINING folds only.

Similarity is TF-IDF cosine over the identifiers and keywords of the GPU code
only (__global__ / __device__ functions of the comment-stripped source; host
boilerplate would otherwise dominate). Plain Python, so it reruns on CIMS
without an embedding model. For a test kernel in fold f of the primary split
(group_kfold), candidates are kernels whose fold is not f, so no kernel of the
same source program (and no variant of it) can ever be an example.
"""
import math
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "harness"))
from llm import context as CX  # noqa: E402
import splits as S  # noqa: E402
import build as B  # noqa: E402

_TOK = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


_DEV = re.compile(r"__(global|device)__")


def device_code(src):
    """Text of every __global__ / __device__ function (signature + body, by brace matching)."""
    out, pos = [], 0
    while True:
        m = _DEV.search(src, pos)
        if not m:
            break
        i = src.find("{", m.end())
        semi = src.find(";", m.end())
        if i < 0 or (0 <= semi < i):          # declaration or __device__ variable: skip
            pos = m.end()
            continue
        depth, j = 0, i
        while j < len(src):
            depth += {"{": 1, "}": -1}.get(src[j], 0)
            if depth == 0:
                break
            j += 1
        out.append(src[m.start():j + 1])
        pos = j + 1
    return "\n".join(out)


@lru_cache(maxsize=None)
def _vectors():
    names = B.kernel_names()
    docs = {n: Counter(t for t in _TOK.findall(device_code(CX.kernel_source(n)))) for n in names}
    df = Counter(t for d in docs.values() for t in d)
    idf = {t: math.log(len(names) / c) for t, c in df.items()}
    vec = {}
    for n, d in docs.items():
        v = {t: (1 + math.log(c)) * idf[t] for t, c in d.items() if idf[t] > 0}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vec[n] = {t: x / norm for t, x in v.items()}
    return vec


def similarity(a, b):
    va, vb = _vectors()[a], _vectors()[b]
    if len(va) > len(vb):
        va, vb = vb, va
    return sum(x * vb.get(t, 0.0) for t, x in va.items())


def kernel_folds(split="group_kfold"):
    out = {}
    for rid, f in S.load()[split].items():
        out.setdefault(rid.split("|")[0], set()).add(f)
    return {k: v.pop() for k, v in out.items() if len(v) == 1}


def neighbors(name, k=2, split="group_kfold"):
    """k most similar kernels from the folds that do not contain `name`."""
    folds = kernel_folds(split)
    f = folds[name]
    if f < 0:
        raise ValueError(f"{name} is never tested in {split}; few-shot needs a k-fold split")
    cand = [c for c in folds if folds[c] != f]
    return sorted(cand, key=lambda c: (-similarity(name, c), c))[:k]


def example(name, dataset=CX.DATASET):
    """Prompt block for a training kernel: source, n meaning and its measured runtimes."""
    df = pd.read_csv(dataset, usecols=["kernel", "n", "block", "grid", "status", "label_us"])
    d = df[(df["kernel"] == name) & (df["status"] == "ok")].sort_values(["n", "block"])
    table = ["| n | block | grid (blocks) | measured runtime (us) |", "|---|---|---|---|"]
    table += [f"| {int(r.n)} | {int(r.block)} | {int(r.grid)} | {r.label_us:.4g} |" for r in d.itertuples()]
    return {"n_meaning": CX.meta(name)["n_meaning"], "source": CX.kernel_source(name), "table": "\n".join(table)}
