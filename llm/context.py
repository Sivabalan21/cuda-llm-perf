"""What the LLM is shown: kernel source, the GPU, the measurement protocol, the configurations.

Leak control:
- All comments are stripped from the source (they name the upstream origin and
  sometimes describe performance); local "../common/*.h" headers are inlined,
  also without comments. The harness header bench_util.cuh is not shown; the
  prompt explains what it does (it times one call of the `launch` lambda).
- No meta.yaml tags (access pattern, expected bound, ...) and no measured value
  (labels, ncu counters, static compiler features) are ever put in a prompt.
  Only the n meaning from meta.yaml is shown, because "n" means different
  things in different programs.
"""
import json
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "harness"))
import build as B  # noqa: E402

DATASET = ROOT / "data" / "processed" / "dataset.csv"
HW = ROOT / "data" / "hw_spec.json"
_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"\s*$')


def strip_comments(src):
    """Remove // and /* */ comments, keeping string and char literals intact."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1])
            i = j + 1
        elif src.startswith("//", i):
            while i < n and src[i] != "\n":
                i += 1
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            seg = src[i:(j + 2 if j >= 0 else n)]
            out.append("\n" * seg.count("\n"))
            i = j + 2 if j >= 0 else n
        else:
            out.append(c)
            i += 1
    return "".join(out)


def tidy(src):
    lines = [ln.rstrip() for ln in src.splitlines()]
    out, blank = [], 0
    for ln in lines:
        blank = blank + 1 if not ln.strip() else 0
        if blank <= 1:
            out.append(ln)
    return "\n".join(out).strip() + "\n"


def kernel_source(name):
    """Comment-free k.cu with local common headers inlined (bench_util.cuh omitted)."""
    d = B.kernel_dir(name)
    out = []
    for ln in (d / "k.cu").read_text(encoding="utf-8").splitlines():
        m = _INCLUDE.match(ln)
        if m and m.group(1).startswith("../common/"):
            hdr = (d / m.group(1)).resolve()
            out.append(f"// ---- {Path(m.group(1)).name} (inlined) ----")
            out.append(strip_comments(hdr.read_text(encoding="utf-8")).replace("#pragma once", ""))
            out.append(f"// ---- end {Path(m.group(1)).name} ----")
        elif m and m.group(1) == "bench_util.cuh":
            out.append('#include "bench_util.cuh"   // timing harness, described in the prompt')
        else:
            out.append(ln)
    src = "\n".join(out)
    # strip comments from k.cu but keep our two marker comments for inlined headers
    marked = re.sub(r"// ---- (end )?([\w.]+)( \(inlined\))? ----", lambda m: f"@@MARK {m.group(0)[3:]}@@", src)
    marked = marked.replace('// timing harness, described in the prompt', "@@HARNESS@@")
    clean = strip_comments(marked)
    clean = re.sub(r"@@MARK (.*?)@@", r"// \1", clean).replace("@@HARNESS@@", "// timing harness (see above)")
    return tidy(clean)


def meta(name):
    return yaml.safe_load((B.kernel_dir(name) / "meta.yaml").read_text())


def gpu_block(hw_path=HW):
    h = json.loads(Path(hw_path).read_text())
    d, c = h["device"], h["ceilings"]["label_conditions"]
    return "\n".join([
        f"- GPU: {d['name']} (Turing, compute capability {d['compute_capability']}, sm_75), "
        f"{d['sm_count']} SMs, SM clock 1350 MHz during all measurements",
        f"- Per SM: {d['max_threads_per_sm']} threads max ({d['max_threads_per_sm'] // 32} warps), "
        f"{d['max_blocks_per_sm']} blocks max, {d['regs_per_sm']} 32-bit registers, "
        f"{d['smem_per_sm_bytes'] // 1024} KiB shared memory (48 KiB max per block)",
        f"- L2 cache: {d['l2_bytes'] / 2 ** 20:.1f} MiB; DRAM: 11 GiB GDDR6, {d['mem_bus_width_bits']}-bit, "
        f"{d['theoretical_dram_bw_gbs']:.0f} GB/s theoretical",
        f"- Measured ceilings on this GPU: DRAM bandwidth {c['dram_bw_gbs']:.0f} GB/s (STREAM triad), "
        f"FP32 {c['fp32_gflops'] / 1000:.1f} TFLOP/s (FMA = 2 FLOPs), FP64 {c['fp64_gflops']:.0f} GFLOP/s",
        f"- Measured launch overhead of an empty kernel: {c['launch_overhead_cold_us']:.1f} us (single launch), "
        f"{c['launch_overhead_batched_us']:.1f} us (back-to-back launches)",
    ])


PROTOCOL = """\
- Built with nvcc 12.6, `-O3 -arch=sm_75`.
- The harness (bench_util.cuh, not shown) calls the `launch` lambda in main(). The runtime is the
  time of ONE call of `launch` (all kernel launches inside it), measured with CUDA events on a
  stream: 5 warm-up calls, then 50 timed calls, median reported. Host code outside `launch`
  (allocation, initialisation, copies, verification) is not timed.
- Before every timed call the L2 cache is flushed, so data starts in DRAM (cold cache).
- Exception: if that median is below 10 us, the reported runtime is instead the average over many
  back-to-back calls of `launch` without flushing (warm L2), which removes most launch overhead.
- `--block B` sets the block size used by the code (a.block); `--n N` sets the problem size (a.n)."""


def configs(name, dataset=DATASET):
    """All measured (n, block, grid) of a kernel, sorted. Only launch parameters are read."""
    df = pd.read_csv(dataset, usecols=["kernel", "n", "block", "grid"])
    d = df[df["kernel"] == name].sort_values(["n", "block"])
    return [(int(n), int(b), int(g)) for n, b, g in zip(d["n"], d["block"], d["grid"])]


def config_table(cfgs):
    lines = ["| n | block | grid (blocks) |", "|---|---|---|"]
    lines += [f"| {n} | {b} | {g} |" for n, b, g in cfgs]
    return "\n".join(lines)


OBF_DIR = ROOT / "kernels" / "obfuscated"


def context(name, dataset=DATASET, variant=None):
    """Prompt context. variant='obfuscated' uses kernels/obfuscated/<name> (renamed source, neutral n meaning);
    the configurations (and runtime labels) are those of the original kernel."""
    cfgs = configs(name, dataset)
    if variant == "obfuscated":
        d = OBF_DIR / name
        m = yaml.safe_load((d / "meta.yaml").read_text(encoding="utf-8"))
        source = (d / "k.cu").read_text(encoding="utf-8")
    elif variant is None:
        m, source = meta(name), kernel_source(name)
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return {"name": name, "n_meaning": m["n_meaning"], "source": source, "gpu": gpu_block(),
            "protocol": PROTOCOL, "configs": cfgs, "config_table": config_table(cfgs)}
