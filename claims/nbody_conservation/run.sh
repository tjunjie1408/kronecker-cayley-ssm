#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
cd -- "$(dirname -- "$(dirname -- "$PWD")")"

upstream="$PWD/data/upstream/kronecker-cayley"
if [[ ! -f "$upstream/kc/cayley.py" ]]; then
    echo "Missing pinned upstream checkout under data/upstream/kronecker-cayley. Run bash data/fetch.sh first." >&2
    exit 1
fi

export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export PYTHONPATH="$upstream${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

if [[ $# -eq 0 ]]; then
    exec "$PYTHON_BIN" -u claims/nbody_conservation/src/audit_kc.py --mode self_check
fi
exec "$PYTHON_BIN" -u claims/nbody_conservation/src/audit_kc.py "$@"
