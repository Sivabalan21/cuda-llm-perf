#!/usr/bin/env bash
# Create the project Python environment on a CIMS cuda machine.
#
# Usage (from the repo root):
#     source env/modules.sh        # loads python-3.12, sets PIP_CACHE_DIR
#     bash env/setup_venv.sh       # creates .venv and installs env/requirements.txt
#     bash env/setup_venv.sh --help
#
# Safe to re-run: an existing .venv is reused and requirements are re-checked.

set -euo pipefail
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,9p' "$0"; exit 0
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$(command -v python3.12 || command -v python3)"
ver="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [[ "$("$PY" -c 'import sys; print(sys.version_info >= (3, 10))')" != "True" ]]; then
  echo "ERROR: need Python >= 3.10 but $PY is $ver. Run 'source env/modules.sh' first." >&2
  exit 1
fi

echo "Using $PY (Python $ver)"
[[ -d "$ROOT/.venv" ]] || "$PY" -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/python" -m pip install --quiet --upgrade pip
"$ROOT/.venv/bin/python" -m pip install --quiet -r "$ROOT/env/requirements.txt"
"$ROOT/.venv/bin/python" - <<'EOF'
import importlib
for m in ["numpy", "scipy", "pandas", "sklearn", "xgboost", "sympy", "matplotlib", "yaml", "jinja2", "requests", "pytest"]:
    mod = importlib.import_module(m)
    print(f"{m:12s} {getattr(mod, '__version__', 'ok')}")
EOF
du -sh "$ROOT/.venv"
echo "OK: .venv ready. Now run:  source env/modules.sh   (activates .venv in this shell)"
