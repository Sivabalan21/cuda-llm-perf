#!/usr/bin/env python3
"""Step 7: static (compile-time) features of every compiled kernel function.

For each benchmark binary in build/kernels/:
  - ptxas resource usage (registers, static shared memory, spills, stack,
    barriers) parsed from build/kernels/<name>.ptxas.txt (written by build.py);
  - a static SASS opcode histogram from `cuobjdump -sass` (instruction counts
    in the code, not dynamic execution counts), plus opcode-family totals.
Features are keyed by FUNCTION KEY = demangled name + template arguments, e.g.
`vecGPU` or `sgemm_tiled<16>`, because templated kernels compile to a different
function per block size. The ncu pass reports the same key per launch
(kernel_key()), which joins configurations to these features in step 8.

    source env/modules.sh
    python harness/static_features.py               # -> data/static/functions.csv + sass_opcodes.json
    python harness/static_features.py --validate    # also compare occupancy.py with ncu launch stats
"""
import argparse
import csv
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import build as B  # noqa: E402
import occupancy as occ  # noqa: E402

OUT_DIR = ROOT / "data" / "static"
LOG_DIR = ROOT / "logs" / "step7"

# Opcode families for the histogram summary (base opcode = text before the first '.').
FAMILIES = {
    "fp32": {"FADD", "FMUL", "FFMA", "FMNMX", "FSETP", "FSEL", "FCHK", "FSET", "FRND", "FSWZADD"},
    "fp64": {"DADD", "DMUL", "DFMA", "DSETP", "DMNMX"},
    "sfu": {"MUFU"},
    "int": {"IMAD", "IADD3", "IADD", "LEA", "LOP3", "LOP", "SHF", "SHL", "SHR", "ISETP", "IMNMX", "POPC", "FLO",
            "BREV", "IABS", "SGXT", "PRMT", "IMUL", "BMSK", "IDP", "IMMA"},
    "conv": {"F2F", "F2I", "I2F", "I2I", "F2FP"},
    "ld_global": {"LDG", "LD"},
    "st_global": {"STG", "ST"},
    "ld_shared": {"LDS", "LDSM"},
    "st_shared": {"STS"},
    "local": {"LDL", "STL"},
    "const": {"LDC", "ULDC"},
    "atomic": {"ATOM", "ATOMS", "ATOMG", "RED"},
    "shfl_vote": {"SHFL", "VOTE", "VOTEU", "MATCH"},
    "barrier": {"BAR", "WARPSYNC", "MEMBAR", "ERRBAR", "CCTL"},
    "control": {"BRA", "BRX", "JMP", "JMX", "CALL", "RET", "EXIT", "BSSY", "BSYNC", "BREAK", "SSY", "SYNC", "YIELD", "BPT"},
    "move": {"MOV", "S2R", "CS2R", "S2UR", "UMOV", "SEL", "P2R", "R2P", "PLOP3"},
}
_SASS_LINE = re.compile(r"/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;")
_PRED = re.compile(r"^@!?U?P[T0-9]+\s+")


def function_key(demangled):
    """'void sgemm_tiled<16>(float const*, ...)' or 'sgemm_tiled<16>(const float *, ...)' -> 'sgemm_tiled<16>'."""
    s = demangled.strip()
    depth, cut = 0, len(s)
    for i, ch in enumerate(s):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0:
            cut = i
            break
    head = s[:cut].strip()
    # drop a leading return type ("void ") that sits outside template brackets
    depth, last_space = 0, -1
    for i, ch in enumerate(head):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == " " and depth == 0:
            last_space = i
    head = head[last_space + 1:]
    head = re.sub(r"\s+", "", head)
    head = head.replace("(bool)1", "1").replace("(bool)0", "0")
    head = re.sub(r"(?<=[<,])true(?=[,>])", "1", head)    # ncu prints bool template args as 0/1,
    head = re.sub(r"(?<=[<,])false(?=[,>])", "0", head)   # cu++filt as false/true
    head = re.sub(r"\((?:unsigned)?(?:int|long|char|short)\)", "", head)   # '(int)16' -> '16'
    head = re.sub(r"(?<=\d)[uU](?=[,>])", "", head)                        # '256u' / '64U' -> '256'
    return head


def kernel_key(ncu_kernel_name):
    """Key for an ncu 'Kernel Name' (same normalisation as function_key)."""
    return function_key(ncu_kernel_name)


def parse_ptxas(text):
    """Parse `-Xptxas -v` output -> {mangled_name: {regs, smem_static, cmem0, stack, spill_stores, spill_loads, barriers}}."""
    out, cur = {}, None
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = m.group(1)
            out[cur] = {"regs": 0, "smem_static": 0, "cmem0": 0, "stack": 0, "spill_stores": 0, "spill_loads": 0,
                        "barriers": 0}
            continue
        m = re.search(r"Function properties for (\S+)", line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, {"regs": 0, "smem_static": 0, "cmem0": 0, "stack": 0, "spill_stores": 0,
                                 "spill_loads": 0, "barriers": 0})
            continue
        if cur is None:
            continue
        d = out[cur]
        for pat, key in ((r"(\d+) bytes stack frame", "stack"), (r"(\d+) bytes spill stores", "spill_stores"),
                         (r"(\d+) bytes spill loads", "spill_loads"), (r"Used (\d+) registers", "regs"),
                         (r"used (\d+) barriers", "barriers"), (r"(\d+) bytes smem", "smem_static"),
                         (r"(\d+) bytes cmem\[0\]", "cmem0")):
            m = re.search(pat, line)
            if m:
                d[key] = int(m.group(1))
    return out


def parse_sass(text):
    """Parse `cuobjdump -sass` output -> {mangled_name: Counter(base opcode -> count)}."""
    out, cur = {}, None
    for line in text.splitlines():
        m = re.search(r"Function\s*:\s*(\S+)", line)
        if m:
            cur = m.group(1)
            out[cur] = Counter()
            continue
        if cur is None:
            continue
        m = _SASS_LINE.search(line)
        if not m:
            continue
        instr = _PRED.sub("", m.group(1).strip())
        if not instr:
            continue
        op = instr.split()[0].split(".")[0]
        out[cur][op] += 1
    return out


def families(counter):
    fam = {f"sass_{k}": 0 for k in FAMILIES}
    fam["sass_other"] = 0
    for op, c in counter.items():
        hit = [k for k, ops in FAMILIES.items() if op in ops]
        if hit:
            fam[f"sass_{hit[0]}"] += c
        else:
            fam["sass_other"] += c
    fam["sass_total"] = sum(counter.values())
    return fam


def demangle(names):
    if not names:
        return {}
    p = subprocess.run(["cu++filt"], input="\n".join(names) + "\n", capture_output=True, text=True, check=True)
    return dict(zip(names, p.stdout.splitlines()))


def collect(names):
    rows, sass_all = [], {}
    for name in names:
        binary = B.binary(name)
        if not binary.exists():
            raise FileNotFoundError(f"{binary} missing: run harness/build.py first")
        ptx = parse_ptxas((B.BDIR / f"{name}.ptxas.txt").read_text())
        sass = parse_sass(subprocess.run(["cuobjdump", "-sass", str(binary)], capture_output=True, text=True,
                                         check=True).stdout)
        dem = demangle(sorted(set(ptx) | set(sass)))
        for mangled in sorted(set(ptx) | set(sass)):
            key = function_key(dem.get(mangled, mangled))
            row = {"program": name, "function_key": key, "mangled": mangled}
            row.update(ptx.get(mangled, {}))
            if "regs" in row:
                row["regs_alloc"] = occ.allocated_regs(row["regs"])
            row.update(families(sass.get(mangled, Counter())))
            rows.append(row)
            sass_all[f"{name}::{key}"] = dict(sorted(sass.get(mangled, Counter()).items()))
    return rows, sass_all


def write(rows, sass_all):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT_DIR / "functions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / "sass_opcodes.json").write_text(json.dumps(sass_all, indent=1) + "\n")


def validate(names, rows):
    """Profile each program once per block size (smallest check size) and compare
    occupancy.py (with ncu's register count) against ncu's launch statistics."""
    import yaml
    import profile_ncu
    by_key = {(r["program"], r["function_key"]): r for r in rows}
    out = []
    for name in names:
        m = yaml.safe_load((B.kernel_dir(name) / "meta.yaml").read_text())
        blocks = m.get("valid_blocks", [64, 128, 256, 512, 1024])
        for blk in (min(blocks), max(blocks)):
            app = [str(B.binary(name)), "--n", str(m["check_sizes"][0]), "--block", str(blk), "--check"]
            try:
                f = profile_ncu.profile(app, f"^{m['kernel_function']}", f"step7_{name}_b{blk}",
                                        out_dir=ROOT / "build" / "ncu_step7")[0]
            except Exception as e:  # noqa: BLE001 - report and continue
                out.append({"program": name, "block": blk, "error": str(e)[:200]})
                continue
            key = kernel_key(f["kernel_name"])
            st = by_key.get((name, key), {})
            calc = occ.occupancy(int(f["block_size"]), int(f["regs_per_thread"]),
                                 int(f["smem_per_block_bytes"] or 0))
            ncu_blocks = min(f["occ_limit_blocks"], f["occ_limit_registers"], f["occ_limit_shared_mem"],
                             f["occ_limit_warps"])
            out.append({
                "program": name, "block": blk, "function_key": key, "key_found_in_static": bool(st),
                "ptxas_regs": st.get("regs"), "regs_alloc": st.get("regs_alloc"), "ncu_regs": f["regs_per_thread"],
                "ptxas_smem": st.get("smem_static"), "ncu_smem": f["smem_per_block_bytes"],
                "calc_blocks_per_sm": calc.blocks_per_sm, "ncu_blocks_per_sm": ncu_blocks,
                "calc_waves": round(occ.waves(f["grid_size"], calc.blocks_per_sm), 3), "ncu_waves": f["waves_per_sm"],
                "match": calc.blocks_per_sm == ncu_blocks and bool(st),
            })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="programs to VALIDATE (default: all); the table always covers all")
    ap.add_argument("--validate", action="store_true", help="compare occupancy.py with ncu launch stats (needs GPU)")
    args = ap.parse_args(argv)
    all_names = B.kernel_names()
    names = args.names or all_names
    rows, sass_all = collect(all_names)
    write(rows, sass_all)
    print(f"wrote {OUT_DIR.relative_to(ROOT)}/functions.csv ({len(rows)} functions from {len(all_names)} programs)")
    spills = [r for r in rows if r.get("spill_stores") or r.get("spill_loads")]
    print(f"functions with register spills: {[(r['program'], r['function_key']) for r in spills] or 'none'}")
    if not args.validate:
        return 0
    res = validate(names, rows)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if not args.names else "_" + "_".join(args.names)[:80]
    (LOG_DIR / f"occupancy_validation{suffix}.json").write_text(json.dumps(res, indent=1) + "\n")
    errs = [r for r in res if "error" in r]
    ok = [r for r in res if r.get("match")]
    bad = [r for r in res if "error" not in r and not r.get("match")]
    reg_diff = [r for r in res if "error" not in r and r["ptxas_regs"] is not None
                and occ.allocated_regs(r["ptxas_regs"]) != r["ncu_regs"]]
    print(f"validation: {len(ok)} match, {len(bad)} mismatch, {len(errs)} ncu errors "
          f"(saved {LOG_DIR.relative_to(ROOT)}/occupancy_validation{suffix}.json)")
    print(f"allocated registers (max(ptxas, 16)) differ from ncu in {len(reg_diff)} of {len(res) - len(errs)} launches")
    for r in bad[:15]:
        print("  MISMATCH", {k: r[k] for k in ("program", "block", "function_key", "key_found_in_static",
                                               "ptxas_regs", "ncu_regs", "calc_blocks_per_sm", "ncu_blocks_per_sm")})
    for r in errs[:10]:
        print("  NCU ERROR", r["program"], r["block"], r["error"])
    return 0 if not bad and not errs else 1


if __name__ == "__main__":
    sys.exit(main())
