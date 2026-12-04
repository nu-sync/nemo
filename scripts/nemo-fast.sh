#!/bin/sh
# Share the bundled runner's offline setup and direct interpreter lifecycle.
set -eu
root=$(cd "$(dirname "$0")" && pwd)
export NEMO_MLX_SCRIPT="$root/nemo-fast.py"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
exec "$root/mlx-runner.sh" "$@"
