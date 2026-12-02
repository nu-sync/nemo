#!/bin/sh
# The public entry point passes only HOME, the fixed PATH and the helper arguments.
set -eu
profile=$(CDPATH='' cd "$(dirname "$0")" && pwd)
mlx_lib="$profile/.venv/lib/python3.12/site-packages/mlx/lib"
usage() { echo 'Usage: run-helper.sh serve [options] | --nemo-prepare-runtime | --help'; }
case "${1:-}" in
    --help|-h) usage; exit 0 ;;
    --nemo-prepare-runtime)
        [ "$#" -eq 1 ] || { usage >&2; exit 64; }
        test -x "$profile/.venv/bin/python" && test -x "$profile/bin/worker" && test -f "$mlx_lib/libmlx.dylib"
        exit ;;
    serve)
        case "${2:-}" in --help|-h) usage; exit 0 ;; esac ;;
    *) usage >&2; exit 64 ;;
esac
# Match the same service cap as the bundled MLX runner.
if [ "$(pgrep -f 'bin/python .*mlx-serve\.py' | wc -l)" -ge 2 ]; then
    echo 'continuation: two inference helpers are already running' >&2
    exit 75
fi
export DYLD_LIBRARY_PATH="$profile/lib:$mlx_lib"
export MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=1000
export NEMO_MLX_CACHE=1000000000
export PYTHONDONTWRITEBYTECODE=1
export NEMO_MLX_AUDIO_BANK="$profile/acoustic-bank"
export NEMO_MLX_AUDIO_LIB="$profile/lib/libnemo_mlx_audio.dylib"
export NEMO_MLX_AUDIO_PREVIEW_FFT=1
export NEMO_MLX_AUDIO_WARMUP=1
export NEMO_MLX_PREFIX_BANK_DIR="$profile/prefix-bank"
export NEMO_MLX_PREFIX_TRACE=1
export NEMO_MLX_SCRIPT="$profile/scripts/mlx-serve.py"
export NEMO_RUST_SCHEDULED_PARTIAL=1
export NEMO_RUST_VERIFIER="$profile/bin/worker"
export NEMO_RUST_VERIFIER_SHARED_EXPERT_N8=1
export NEMO_RUST_VERIFIER_CONCURRENT=1
export NEMO_RUST_VERIFIER_DUAL=1
export NEMO_RUST_VERIFIER_EXPERT_WAVES=1
export NEMO_RUST_VERIFIER_FUSE_EXPERT_WAVE_STAGING=1
export NEMO_RUST_VERIFIER_FUSE_ROUTED_ACTIVATION=1
export NEMO_RUST_VERIFIER_MAMBA_DT_LIBRARY="$profile/mamba-dt/fd53ebccfa44061a153166731bc02394c48c428dca89b6735ed75515204a4837.metal"
export NEMO_RUST_VERIFIER_MLX_C="$profile/lib/libmlxc.dylib"
export NEMO_RUST_VERIFIER_MLX_METALLIB="$mlx_lib/mlx.metallib"
export NEMO_RUST_VERIFIER_MLX_SSM=repair
export NEMO_RUST_VERIFIER_MLX_SSM_ASYNC=1
export NEMO_RUST_VERIFIER_MLX_SSM_DENSE=1
export NEMO_RUST_VERIFIER_MLX_SSM_INSTREAM=1
export NEMO_RUST_VERIFIER_NATIVE_MAMBA_DENSE=1
export NEMO_RUST_VERIFIER_PACKED_SHARED="$profile/packed"
export NEMO_RUST_VERIFIER_PARALLEL_ROUTING=1
export NEMO_RUST_VERIFIER_PINNED_SDPA=1
export NEMO_RUST_VERIFIER_PINNED_SHORT_EXPERTS=1
export NEMO_RUST_VERIFIER_PREFIX_EMBEDDINGS="$profile/fixed-prefix.bf16"
export NEMO_RUST_VERIFIER_PREFIX_ROWS=129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,185,186,187,188,189,190,191,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,249,250,251,252,253,254,255,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,272,273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,288,289,290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,306,307,308,309,310,311,313,314,315,316,317,318,319,321,322,323,324,325,326,327,328,329,330,331,332,333,334,335,336
export NEMO_RUST_VERIFIER_PREPARED_EXPERT_WAVES=1
export NEMO_RUST_VERIFIER_PREPARED_GEOMETRY=1
export NEMO_RUST_VERIFIER_PREPARED_PREFIX="$profile/fixed-prefix.bf16"
export NEMO_RUST_VERIFIER_PRUNE_LAST_EXPERT=1
export NEMO_RUST_VERIFIER_REQUIRE_PREFIX=1
export NEMO_RUST_VERIFIER_RESIDENCY=1
export NEMO_RUST_VERIFIER_ROUTED_SCALE_LUT=1
export NEMO_RUST_VERIFIER_SCRATCH_ARENA=1
export NEMO_RUST_VERIFIER_SCRATCH_ARENA_PRIME=1
export NEMO_RUST_VERIFIER_SHARE_EXPERT_WAVE_CAST=1
export NEMO_RUST_VERIFIER_SILU_TABLE=1
export NEMO_RUST_VERIFIER_STATIC_TILE_DESCRIPTORS=1
export NEMO_RUST_VERIFIER_TERMINAL_EXPERT_SCRATCH_BANKS=1
export NEMO_RUST_VERIFIER_TERMINAL_SCAN=vector
export NEMO_RUST_VERIFIER_VECTOR_PREFILL_SCAN=1
export NEMO_RUST_VERIFIER_WEIGHTS="$profile/weights"
exec "$profile/.venv/bin/python" "$NEMO_MLX_SCRIPT" "$@"
