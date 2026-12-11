#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ "$(uname -s)" != Linux ]]; then
  echo 'Use Linux or WSL2 Ubuntu: the existing compiler uses Linux process limits.' >&2
  exit 1
fi
PY=python3
if ! "$PY" -c 'import numpy,sympy; assert numpy.__version__=="2.3.5" and sympy.__version__=="1.14.0"' 2>/dev/null; then
  VENV="${XDG_CACHE_HOME:-$HOME/.cache}/fold-synthesis-studio/venv"
  if [[ ! -x "$VENV/bin/python" ]]; then
    python3 -m venv "$VENV" || { echo 'Install python3-venv in Ubuntu: sudo apt install python3-venv'; exit 1; }
  fi
  PY="$VENV/bin/python"
  if ! "$PY" -c 'import numpy,sympy; assert numpy.__version__=="2.3.5" and sympy.__version__=="1.14.0"' 2>/dev/null; then
    "$PY" -m pip install -r stage_2/requirements.txt
  fi
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$PY" -m studio.server "$@"
