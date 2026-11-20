"""Parsing and validating LLM answers. LLM output is never passed to eval/exec.

Formulas are first checked token by token with Python's tokenizer: only numbers,
the variables n and block, a fixed list of function names and arithmetic
operators may appear. Only a string that passes this check is handed to
sympy.sympify (with an explicit symbol table), so no attribute access, call of
an unknown name, string, lambda or import can get through.
"""
import io
import json
import math
import re
import tokenize

import sympy

N, BLOCK = sympy.Symbol("n", positive=True), sympy.Symbol("block", positive=True)
FUNCS = {"log": sympy.log, "log2": lambda x: sympy.log(x, 2), "sqrt": sympy.sqrt, "ceil": sympy.ceiling,
         "ceiling": sympy.ceiling, "floor": sympy.floor, "min": sympy.Min, "max": sympy.Max,
         "Min": sympy.Min, "Max": sympy.Max}
NAMES = {"n": N, "block": BLOCK, **FUNCS}
OPS = {"+", "-", "*", "/", "**", "(", ")", ","}
MAX_LEN = 400
ACCESS = {"coalesced", "strided", "random", "tiled_shared", "mixed"}
ATOMICS = {"none", "shared", "global"}
HYBRID_FORMULAS = ["fp32_flops", "fp64_flops", "int_ops", "dram_bytes_read", "dram_bytes_written", "launches",
                   "syncs_per_block"]


class FormulaError(ValueError):
    pass


def extract_json(text):
    """The JSON object in a reply (tolerates ```json fences and text around it)."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    i, j = t.find("{"), t.rfind("}")
    candidates = [t] + ([t[i:j + 1]] if 0 <= i < j else [])
    for c in candidates:
        for fix in (lambda s: s, _escape_stray_backslashes):
            try:
                return json.loads(fix(c))
            except json.JSONDecodeError:
                pass
    if i < 0 or j <= i:
        raise ValueError("no JSON object in the reply")
    return json.loads(t[i:j + 1])                  # re-raise the original error


def _escape_stray_backslashes(s):
    """LaTeX-like text in free-text fields (e.g. '\\times') is not valid JSON: escape backslashes
    that do not start a valid JSON escape. Numbers and keys are not affected."""
    # consume escape sequences left to right, so runs like '\\\ln' are handled pair by pair
    return re.sub(r"\\(.)", lambda m: m.group(0) if m.group(1) in '"\\/bfnrtu' else "\\\\" + m.group(1),
                  s, flags=re.S)


def safe_formula(expr):
    """Parse a formula string into a sympy expression in n and block, or raise FormulaError."""
    if not isinstance(expr, (str, int, float)) or isinstance(expr, bool):
        raise FormulaError(f"not a formula: {expr!r}")
    s = str(expr).strip().replace("^", "**")
    if not s or len(s) > MAX_LEN:
        raise FormulaError("empty or too long")
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(s).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError) as e:
        raise FormulaError(f"cannot tokenize: {e}") from e
    prev = None
    for t in toks:
        if t.type in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER, tokenize.INDENT, tokenize.DEDENT):
            continue
        if t.type == tokenize.NUMBER:
            if re.search(r"[jJ]|^0[xXoObB]", t.string):
                raise FormulaError(f"number form not allowed: {t.string}")
        elif t.type == tokenize.NAME:
            if t.string not in NAMES:
                raise FormulaError(f"name not allowed: {t.string}")
        elif t.type == tokenize.OP:
            if t.string not in OPS:
                raise FormulaError(f"operator not allowed: {t.string}")
            if t.string == "(" and prev is not None and prev.type == tokenize.NAME and prev.string in ("n", "block"):
                raise FormulaError("a variable cannot be called")
        else:
            raise FormulaError(f"token not allowed: {t.string!r}")
        prev = t
    try:
        e = sympy.sympify(s, locals=dict(NAMES), evaluate=True)
    except (sympy.SympifyError, TypeError, SyntaxError) as ex:
        raise FormulaError(f"sympy could not parse {s!r}: {ex}") from ex
    if not isinstance(e, sympy.Expr) or e.free_symbols - {N, BLOCK}:
        raise FormulaError(f"unexpected result {e!r}")
    return e


def eval_formula(e, n, block):
    v = float(e.subs({N: n, BLOCK: block}))
    if not math.isfinite(v):
        raise FormulaError(f"not finite at n={n}, block={block}")
    return v


def validate_direct(obj, cfgs):
    """-> ({(n, block): log10_us}, {(n, block): (lo, hi)}, problems)."""
    problems, pred, interval = [], {}, {}
    rows = obj.get("predictions") if isinstance(obj, dict) else None
    if not isinstance(rows, list):
        return pred, interval, ["no 'predictions' list"]
    want = {(n, b) for n, b, _ in cfgs}
    for r in rows:
        try:
            key = (int(r["n"]), int(r["block"]))
            v = float(r["log10_runtime_us"])
        except (KeyError, TypeError, ValueError):
            problems.append(f"bad row {str(r)[:80]}")
            continue
        if key not in want:
            problems.append(f"unknown configuration {key}")
            continue
        if not (math.isfinite(v) and -3 <= v <= 8):
            problems.append(f"{key}: log10_runtime_us {v} out of range")
            continue
        if key in pred:
            problems.append(f"{key}: duplicate")
        pred[key] = v
        try:
            lo, hi = float(r["log10_low_us"]), float(r["log10_high_us"])
            if lo <= v <= hi:
                interval[key] = (lo, hi)
            else:
                problems.append(f"{key}: interval does not contain the estimate")
        except (KeyError, TypeError, ValueError):
            problems.append(f"{key}: no interval")
    missing = want - set(pred)
    if missing:
        problems.append(f"{len(missing)} configurations missing")
    return pred, interval, problems


def validate_hybrid(obj, cfgs=()):
    """-> (parsed dict with sympy expressions, problems). Formulas are evaluated at every config."""
    problems, out = [], {}
    if not isinstance(obj, dict):
        return out, ["not a JSON object"]
    for k in HYBRID_FORMULAS:
        if k not in obj:
            problems.append(f"missing {k}")
            continue
        try:
            out[k] = safe_formula(obj[k])
            for n, b, _ in cfgs:
                if eval_formula(out[k], n, b) < 0:
                    problems.append(f"{k} negative at n={n}, block={b}")
                    break
        except FormulaError as e:
            problems.append(f"{k}: {e}")
    if obj.get("access_pattern") not in ACCESS:
        problems.append(f"access_pattern {obj.get('access_pattern')!r} not one of {sorted(ACCESS)}")
    if obj.get("uses_atomics") not in ATOMICS:
        problems.append(f"uses_atomics {obj.get('uses_atomics')!r} not one of {sorted(ATOMICS)}")
    out.update({k: obj.get(k) for k in ("access_pattern", "uses_atomics", "reuse_notes", "checklist")})
    return out, problems
