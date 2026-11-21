#!/usr/bin/env python3
"""Step 13: identifier-obfuscated copies of public kernels (contamination probe, RQ5).

For each selected public kernel, the source the LLM sees (llm/context.kernel_source:
comment-free k.cu with the local common headers inlined) is rewritten so that no
user-chosen name survives: every identifier declared in the program (kernels,
device/host functions, variables, parameters, macros, structs, namespaces) becomes
v1, v2, ... in order of first appearance. Comments are removed, string literals
that name the program are neutralised, and the prompt's description of n is
replaced by a neutral one (NEUTRAL below) that keeps the sizes and byte counts but
drops algorithm words ("bodies", "polygon", "hash", ...).

Never renamed: C++ keywords, the timing harness API (harness/*.cuh, stats.h),
CUDA built-ins and vector types, std:: / cg:: names, standard math functions and
vector member names (x, y, z, w). The code does exactly the same work, so the
runtime labels of the original kernel apply unchanged; --build/--check on cuda2
confirm it (same results, same ptxas register/shared-memory usage).

    python llm/obfuscate.py                   # write kernels/obfuscated/<name>/{k.cu,meta.yaml}
    python llm/obfuscate.py --show hb_softmax # print one obfuscated source
    python llm/obfuscate.py --build --check   # on cuda2 (module load cuda): compile + compare with the originals
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "harness"))
from llm import context as CX  # noqa: E402
import build as B  # noqa: E402

OUT = ROOT / "kernels" / "obfuscated"
BOUT = ROOT / "build" / "obfuscated"

# 20 public kernels (well-known CUDA-samples / HeCBench code a model may have seen), with a neutral n description
NEUTRAL = {
    "cs_black_scholes": "number of elements (even); 5 float arrays of n (3 inputs, 2 outputs)",
    "cs_conv_rows": "N for an N x N float input array and an N x N float output array (N multiple of 128)",
    "cs_fdtd3d": "inner edge N (multiple of 32) of an N^3 float volume with a 4-cell halo on every side; "
                 "input and output volumes",
    "cs_fwt_radix4": "array length (power of two >= 4096); one pass with stride n/4",
    "cs_nbody": "number of items (multiple of 1024); each item has two float4 values (position-like and "
                "velocity-like, 16 B each)",
    "cs_recursive_gaussian": "N for an N x N array of 4-byte values (4 x 8-bit channels); input and output arrays",
    "cs_reduce0": "number of int elements (4 bytes each)",
    "cs_reduce3": "number of int elements (4 bytes each)",
    "cs_reduce6": "number of int elements (4 bytes each)",
    "cs_scalar_prod": "number of pairs of 4096-float arrays",
    "cs_scan_shared": "total number of uint elements (multiple of 4096), processed as independent arrays of 256",
    "hb_bsearch": "length n of a float array with ascending values; 2n float inputs are processed against it "
                  "(4n + 8n + 16n = 28 B per n)",
    "hb_haversine": "number of elements (double4 in + double out = 40 B per element)",
    "hb_jenkins_hash": "number of records; each record is 64 bytes (0..60 bytes used) + two 4-byte ints in, "
                       "4 B out (76 B per record)",
    "hb_layernorm": "number of rows; each row has 768 floats (in + out = 6144 B per row, plus two floats per row)",
    "hb_lombscargle": "number of outputs (float in + float out = 8 B each); a fixed pair of 1000-element float "
                      "arrays (8 KB) is also input",
    "hb_mandelbrot": "N for an N x N int32 output array (4 N^2 bytes); at most 100 loop iterations per element",
    "hb_pnpoly": "number of float2 inputs, each tested against a fixed array of 600 float2 values "
                 "(float2 in + int out = 12 B per input)",
    "hb_softmax": "number of rows; each row has 784 floats (in + out = 6272 B per row)",
    "hb_spmv_csr": "rows of a square random sparse matrix with 16..48 (mean 32) nonzeros per row, CSR with 64-bit "
                   "indices (~400 B per row including the input and output vectors)",
}

KEYWORDS = set("""alignas alignof asm auto bool break case catch char const constexpr const_cast continue decltype
default delete do double dynamic_cast else enum explicit extern false float for friend goto if inline int long mutable
namespace new noexcept nullptr operator private protected public register reinterpret_cast return short signed sizeof
static static_assert static_cast struct switch template this throw true try typedef typename union unsigned using
virtual void volatile while define include pragma ifdef ifndef endif undef elif defined once main""".split())
BUILTINS = set("""RAND_MAX blockDim blockIdx gridDim threadIdx warpSize dim3 cg cooperative_groups this_thread_block
thread_block thread_block_tile tiled_partition thread_rank meta_group_rank meta_group_size shfl_down shfl shfl_xor
shfl_up sync reduce plus greater less cstdint initializer_list exp expf exp2 exp2f fabs fabsf rand srand rsqrt rsqrtf
sqrt sqrtf abs asin asinf acos acosf atan atanf atan2 atan2f cos cosf sin sinf sincos sincosf tan tanf log logf log2
log2f log10 log10f pow powf fma fmaf fmin fminf fmax fmaxf floor floorf ceil ceilf min max isfinite isnan isinf
default_random_engine normal_distribution uniform_real_distribution uniform_int_distribution mt19937 uint uchar ushort
uint8_t uint16_t uint32_t uint64_t int8_t int16_t int32_t int64_t size_t ptrdiff_t uintptr_t unroll std printf fprintf
snprintf sprintf stderr stdout malloc free memcpy memset exit x y z w data size resize begin end push_back assign fill
iota sort swap vector string numeric_limits lowest infinity epsilon round roundf trunc truncf erf erff erfc erfcf
hypot hypotf signbit copysign copysignf llabs labs M_PI M_PI_2 M_E""".split())
BUILTIN_RE = re.compile(r"^(__\w+|cuda\w+|make_\w+|(u?(char|short|int|long|longlong)|float|double)[1-4]|[A-Z]+_MAX)$")
NS_KEEP = ("std", "cg", "cooperative_groups", "bench", "timing")

TOKEN = re.compile(r'(?P<str>"(?:\\.|[^"\\\n])*")|(?P<chr>\'(?:\\.|[^\'\\\n])+\')|(?P<lc>//[^\n]*)'
                   r'|(?P<bc>/\*.*?\*/)|(?P<id>\b[A-Za-z_]\w*\b)|(?P<num>\b\d[\w.]*)', re.S)


def harness_names():
    """Identifiers used in the harness code (comments and strings excluded)."""
    txt = " ".join((ROOT / "harness" / h).read_text(encoding="utf-8") for h in ("bench_util.cuh", "timing.cuh", "stats.h"))
    return {m.group(0) for m in TOKEN.finditer(txt) if m.lastgroup == "id"}


def external(name, keep):
    return name in KEYWORDS or name in BUILTINS or name in keep or bool(BUILTIN_RE.match(name))


def obfuscate(src, kernel_name, keep=None):
    """-> (obfuscated source, {old: new}). Deterministic: names in order of first appearance."""
    keep = harness_names() if keep is None else keep
    mapping, out, pos = {}, [], 0
    lines_include = {m.start() for m in re.finditer(r"^[ \t]*#[ \t]*include[^\n]*", src, re.M)}
    include_spans = [(m.start(), m.end()) for m in re.finditer(r"^[ \t]*#[ \t]*include[^\n]*", src, re.M)]
    del lines_include

    def in_include(i):
        return any(a <= i < b for a, b in include_spans)

    for m in TOKEN.finditer(src):
        out.append(src[pos:m.start()])
        pos = m.end()
        tok, kind = m.group(0), m.lastgroup
        if in_include(m.start()) and kind != "lc":
            out.append(tok)
        elif kind in ("lc", "bc"):
            out.append("" if kind == "lc" else " ")
        elif kind == "str":
            # messages/JSON keys may name the algorithm ("pixel", "channels"): blank every word, keep format codes
            t = tok.replace(kernel_name, "prog")
            out.append(re.sub(r"(?<![%\\\w])[A-Za-z_]{3,}\w*", lambda w: w.group(0) if w.group(0) == "prog" else "txt", t))
        elif kind == "id":
            before = src[max(0, m.start() - 40):m.start()]
            qual = re.search(r"\b(\w+)\s*::\s*$", before)
            if external(tok, keep) or (qual and qual.group(1) in NS_KEEP):
                out.append(tok)
            else:
                mapping.setdefault(tok, f"v{len(mapping) + 1}")
                out.append(mapping[tok])
        else:
            out.append(tok)
    out.append(src[pos:])
    s = "".join(out)
    # the program's own description of n (2nd string of bench::parse) would leak the algorithm
    s = re.sub(r'(bench::parse\(\s*argc\s*,\s*argv\s*,\s*"prog"\s*,\s*)"(?:\\.|[^"\\])*"', r'\1"see the prompt"', s)
    s = s.replace('#include "bench_util.cuh"', '#include "bench_util.cuh"   // timing harness (see above)', 1)
    s = _hoist_includes(s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip() + "\n", mapping


def _hoist_includes(s):
    """Move #include lines that follow a #define above the first #define. Renamed macros (v1, v2, ...)
    would otherwise rewrite same-named identifiers inside CUDA headers (cuda_fp16.hpp uses v1, v2)."""
    lines = s.split("\n")
    first = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith("#define")), None)
    if first is None:
        return s
    late = [i for i, ln in enumerate(lines) if i > first and ln.lstrip().startswith("#include")]
    if not late:
        return s
    moved = [lines[i] for i in late]
    rest = [ln for i, ln in enumerate(lines) if i not in set(late)]
    return "\n".join(rest[:first] + moved + rest[first:])


def leaks(src, original_names):
    """Original identifiers of 4+ characters still present in the obfuscated source (for review)."""
    ids = set(re.findall(r"\b[A-Za-z_]\w*\b", TOKEN.sub(lambda m: m.group(0) if m.lastgroup == "id" else " ", src)))
    return sorted(i for i in ids & original_names if len(i) >= 4)


def write_all(names):
    keep = harness_names()
    for name in names:
        src = CX.kernel_source(name)
        obf, mapping = obfuscate(src, name, keep)
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "k.cu").write_text(obf, encoding="utf-8", newline="\n")
        m = CX.meta(name)
        meta = {"name": name, "original": name, "origin": "obfuscated", "original_origin": m["origin"],
                "n_meaning": NEUTRAL[name], "renamed": len(mapping), "mapping": mapping}
        (d / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8", newline="\n")
        left = leaks(obf, set(mapping) | {m.get("kernel_function", "")})
        print(f"{name:<24} renamed {len(mapping):>3} identifiers" + (f"  STILL PRESENT: {left}" if left else ""))


def ptxas_usage(text):
    """Sorted list of 'Used N registers, ...' lines (function names differ after renaming)."""
    return sorted(re.sub(r"\s+", " ", ln.split("Used", 1)[1]).strip() for ln in text.splitlines() if "Used" in ln)


def build_and_check(names, block=256):
    BOUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name in names:
        src = OUT / name / "k.cu"
        exe = BOUT / name
        p = subprocess.run(["nvcc", *B.NVCC_FLAGS, "-I", str(ROOT / "harness"), str(src), "-o", str(exe)],
                           capture_output=True, text=True)
        if p.returncode != 0:
            print(f"{name}: COMPILE FAILED\n{p.stderr[-2000:]}")
            bad += 1
            continue
        orig_ptx = (B.BDIR / f"{name}.ptxas.txt")
        if not B.binary(name).exists() or not orig_ptx.exists():
            B.build(name)
        same_res = ptxas_usage(p.stdout + p.stderr) == ptxas_usage(orig_ptx.read_text())
        m = CX.meta(name)
        oks = []
        for n in m.get("check_sizes", [])[:2]:
            for exe_i in (B.binary(name), exe):
                r = subprocess.run([str(exe_i), "--n", str(n), "--block", str(block), "--check"],
                                   capture_output=True, text=True)
                # read "correct" directly: blanked strings can make the program's extra JSON fields invalid
                oks.append(r.returncode == 0 and bool(re.search(r'"correct":\s*true', r.stdout)))
        ok = all(oks) and same_res
        bad += not ok
        print(f"{name:<24} correct {sum(oks)}/{len(oks)}  same ptxas usage: {same_res}  -> {'OK' if ok else 'CHECK'}")
    print(f"\n{len(names) - bad}/{len(names)} obfuscated kernels OK")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="default: the 20 selected kernels")
    ap.add_argument("--show", metavar="NAME", help="print one obfuscated source and exit")
    ap.add_argument("--build", action="store_true", help="compile kernels/obfuscated/* (needs nvcc, i.e. cuda2)")
    ap.add_argument("--check", action="store_true", help="with --build: run original and obfuscated --check, compare")
    ap.add_argument("--block", type=int, default=256)
    args = ap.parse_args(argv)
    names = args.names or list(NEUTRAL)
    if args.show:
        print(obfuscate(CX.kernel_source(args.show), args.show)[0])
        return 0
    if args.build:
        return build_and_check(names, args.block)
    write_all(names)
    return 0


if __name__ == "__main__":
    sys.exit(main())
