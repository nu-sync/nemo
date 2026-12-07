#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS="${MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS:-1000}"

# Resolve script directory without spawning an external `dirname` subprocess.
DIR="${0%/*}"
if [ "$DIR" = "$0" ]; then
    DIR="."
fi
DIR="$(cd -P -- "$DIR" && pwd)"

# Resolve the pre-synced offline Python 3.12 + MLX 0.32.4 environment (zero network!).
if [ -n "${NEMO_TWIN_PYTHON:-}" ] && [ -x "$NEMO_TWIN_PYTHON" ]; then
    PY="$NEMO_TWIN_PYTHON"
elif [ -f "$DIR/twin-engine.py.lock" ]; then
    uv sync --quiet --offline --locked --script "$DIR/twin-engine.py"
    PY="$(uv python find --offline --script "$DIR/twin-engine.py")"
else
    echo "missing twin-engine.py.lock and NEMO_TWIN_PYTHON is unset" >&2
    exit 1
fi

exec "$PY" -B "$DIR/twin-engine.py" "$@"
