#!/usr/bin/env python3
"""Gate 0/1/2 cold-SLC 48-layer Cohere encoder benchmark & parity harness.

Compares Nemo's locked Python MLX 48L `w8a8` encoder against the native Rust+Metal
`nemo-metal-bench` binary under honest read-only SLC eviction (>128 MB), verifies
numerical parity on identical BF16 inputs and W8A8 weights, and optionally captures
an Xcode `.gputrace` for hardware counter inspection.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(REPO_ROOT / "engine"))

from frontier_budget import supervise_script

DEFAULT_MODEL_DIR = (
    Path.home()
    / "Library"
    / "Application Support"
    / "Nemo"
    / "models"
    / "48365bd792a8542f8a833ee468c261106a9dc80d"
)
DEFAULT_LENGTHS = (37, 62, 100, 125, 150, 187, 375)
WEIGHT_BYTES_W8A8 = 1_966_080_000  # ~1.966 GB across 48L FastConformer
DRAM_PEAK_GBS = 531.0


def _evict_slc(mx, scratch) -> None:
    """Read-only >128 MB reduction to evict Apple Silicon SLC without dirty writebacks."""
    mx.eval(mx.sum(scratch))


def _run_mlx_encoder_layers(mx, encoder, x_bf16, lengths=None):
    """Run all 48 encoder layers + final out_norm on pre-subsampled [1, T, 1280] BF16."""
    if lengths is None:
        lengths = mx.array([x_bf16.shape[1]], dtype=mx.int32)
    h = x_bf16
    for layer in encoder.layers:
        h = layer(h, None, None, None, lengths=lengths, use_metal=True)
    return encoder.out_norm(h)


def _make_deterministic_input(mx, np, t_len: int, hidden: int = 1280, seed: int = 42):
    rng = np.random.default_rng(seed + t_len)
    arr = rng.standard_normal((1, t_len, hidden), dtype=np.float32) * 0.5
    x = mx.array(arr).astype(mx.bfloat16)
    mx.eval(x)
    return x


def _find_w8a8_cache_file(model_dir: Path) -> Path | None:
    from nemo_engine import cohere_v2, cohere_decoder

    cache_dir = cohere_v2.resolve_w8a8_cache_dir(None)
    eff_enc = cohere_v2.resolve_encoder_quant("auto")
    eff_dec = cohere_decoder.resolve_decoder_mode(cohere_v2.resolve_decoder_q8(None))
    eff_heads = cohere_v2.resolve_load_alignment_heads(None)
    key = cohere_v2._compute_w8a8_cache_key(
        model_dir,
        encoder_quant=eff_enc,
        decoder_mode=eff_dec,
        load_alignment_heads=eff_heads,
    )
    cand = cache_dir / f"{key}.safetensors"
    return cand if cand.is_file() else None


def _time_mlx(mx, encoder, x_bf16, scratch, *, rounds: int, warmup: int) -> tuple[list[float], object]:
    for _ in range(warmup):
        y = _run_mlx_encoder_layers(mx, encoder, x_bf16)
        mx.eval(y)

    times_ms: list[float] = []
    y_last = None
    for _ in range(rounds):
        _evict_slc(mx, scratch)
        t0 = time.perf_counter()
        y_last = _run_mlx_encoder_layers(mx, encoder, x_bf16)
        mx.eval(y_last)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return times_ms, y_last


def _dump_fixture(mx, np, encoder, model_dir: Path, out_dir: Path, lengths: list[int]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _find_w8a8_cache_file(model_dir)
    manifest: dict[str, object] = {
        "model_dir": str(model_dir),
        "w8a8_cache": str(cache_path) if cache_path else None,
        "hidden_size": 1280,
        "num_layers": len(encoder.layers),
        "cases": {},
    }
    for t_len in lengths:
        x = _make_deterministic_input(mx, np, t_len)
        lengths = mx.array([t_len], dtype=mx.int32)
        y = _run_mlx_encoder_layers(mx, encoder, x, lengths=lengths)
        mx.eval(y)
        x_f32 = np.asarray(x.astype(mx.float32), dtype=np.float32)
        y_f32 = np.asarray(y.astype(mx.float32), dtype=np.float32)
        # Also save layer-0 output for fast single-layer debugging.
        l0 = encoder.layers[0](x, None, None, None, lengths=lengths, use_metal=True)
        mx.eval(l0)
        l0_f32 = np.asarray(l0.astype(mx.float32), dtype=np.float32)

        x_path = out_dir / f"x_T{t_len}.f32"
        y_path = out_dir / f"y_T{t_len}.f32"
        l0_path = out_dir / f"l0_T{t_len}.f32"
        x_f32.tofile(x_path)
        y_f32.tofile(y_path)
        l0_f32.tofile(l0_path)
        manifest["cases"][str(t_len)] = {
            "T": t_len,
            "x_f32": str(x_path),
            "y_f32": str(y_path),
            "l0_f32": str(l0_path),
            "y_rms": float(np.sqrt(np.mean(y_f32 * y_f32))),
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote fixture manifest to {out_dir / 'manifest.json'}")


def _capture_gputrace(mx, np, encoder, trace_path: Path, t_len: int) -> None:
    if os.environ.get("MTL_CAPTURE_ENABLED") != "1":
        raise SystemExit("Set MTL_CAPTURE_ENABLED=1 in the environment to capture a .gputrace")
    x = _make_deterministic_input(mx, np, t_len)
    scratch = mx.ones((36_000_000,), dtype=mx.float32)
    mx.eval(scratch)
    for _ in range(2):
        mx.eval(_run_mlx_encoder_layers(mx, encoder, x))
    _evict_slc(mx, scratch)
    if trace_path.exists():
        import shutil
        shutil.rmtree(trace_path)
    mx.metal.start_capture(str(trace_path))
    y = _run_mlx_encoder_layers(mx, encoder, x)
    mx.eval(y)
    mx.metal.stop_capture()
    print(f"Captured Metal GPU trace for T={t_len} -> {trace_path}")


def _run_abab(
    mx,
    np,
    encoder,
    model_dir: Path,
    candidate_bin: Path,
    lengths: list[int],
    rounds: int,
    warmup: int,
    fixture_dir: Path,
) -> dict:
    _dump_fixture(mx, np, encoder, model_dir, fixture_dir, lengths)
    cache_path = _find_w8a8_cache_file(model_dir)
    if cache_path is None:
        raise SystemExit("Pre-quantized w8a8 safetensors cache not found")

    scratch = mx.ones((36_000_000,), dtype=mx.float32)  # 144 MB read-only SLC eviction
    mx.eval(scratch)

    results: dict[str, dict] = {}
    print(
        f"\n{'T':>5} {'Clip':>5} | {'MLX med':>9} {'Rust med':>9} {'GPU med':>9} | "
        f"{'Speedup':>8} {'GB/s':>7} | {'max_diff':>9} {'cos_sim':>9}"
    )
    print("-" * 88)

    for t_len in lengths:
        x = _make_deterministic_input(mx, np, t_len)
        x_path = fixture_dir / f"x_T{t_len}.f32"
        y_ref_path = fixture_dir / f"y_T{t_len}.f32"
        y_out_path = fixture_dir / f"y_rust_T{t_len}.f32"

        # Warmup MLX
        for _ in range(warmup):
            mx.eval(_run_mlx_encoder_layers(mx, encoder, x))

        # Run candidate once to verify parity and warm up shaders/cache
        cmd = [
            str(candidate_bin),
            "--weights",
            str(cache_path),
            "--input",
            str(x_path),
            "--output",
            str(y_out_path),
            "--t-len",
            str(t_len),
            "--rounds",
            str(rounds),
            "--warmup",
            str(warmup),
        ]
        # Interleaved ABAB: run MLX rounds and candidate rounds
        mlx_ms, _ = _time_mlx(mx, encoder, x, scratch, rounds=rounds, warmup=0)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        cand = json.loads(proc.stdout)

        y_ref = np.fromfile(y_ref_path, dtype=np.float32)
        y_rust = np.fromfile(y_out_path, dtype=np.float32)
        max_diff = float(np.max(np.abs(y_ref - y_rust)))
        cos_sim = float(
            np.dot(y_ref, y_rust)
            / (np.linalg.norm(y_ref) * np.linalg.norm(y_rust) + 1e-12)
        )

        mlx_med = statistics.median(mlx_ms)
        rust_med = float(cand["wall_median_ms"])
        gpu_med = float(cand["gpu_median_ms"])
        speedup = mlx_med / rust_med if rust_med > 0 else 0.0
        gbs = (WEIGHT_BYTES_W8A8 / 1e9) / (rust_med / 1000.0) if rust_med > 0 else 0.0

        print(
            f"{t_len:5d} {t_len / 12.5:4.1f}s | {mlx_med:7.2f}ms {rust_med:7.2f}ms "
            f"{gpu_med:7.2f}ms | {speedup:7.2f}x {gbs:6.1f} | {max_diff:9.5f} {cos_sim:9.6f}"
        )
        results[str(t_len)] = {
            "T": t_len,
            "mlx_median_ms": round(mlx_med, 3),
            "mlx_samples_ms": [round(v, 3) for v in mlx_ms],
            "rust_wall_median_ms": round(rust_med, 3),
            "rust_gpu_median_ms": round(gpu_med, 3),
            "speedup": round(speedup, 3),
            "achieved_gbs": round(gbs, 1),
            "max_abs_diff": max_diff,
            "cosine_similarity": cos_sim,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("baseline", "abab", "dump-fixture", "capture-gputrace"),
        default="baseline",
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--lengths", type=str, default=",".join(map(str, DEFAULT_LENGTHS)))
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--fixture-dir", type=Path, default=Path("/tmp/nemo-metal-fixture"))
    parser.add_argument("--candidate", type=Path, default=None)
    parser.add_argument("--gputrace", type=Path, default=Path("/tmp/cohere-t125.gputrace"))
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    import mlx.core as mx
    import numpy as np
    from nemo_engine import cohere_v2

    lengths = [int(s.strip()) for s in args.lengths.split(",") if s.strip()]

    t_load0 = time.perf_counter()
    model = cohere_v2.load_model(args.model_dir, encoder_quant="auto", fuse_encoder=True)
    t_load = (time.perf_counter() - t_load0) * 1000.0
    encoder = model.model["encoder"]
    print(
        f"Loaded Cohere Transcribe 2 (encoder_quant={model.encoder_quant_mode}, "
        f"w8a8_cache_hit={model.w8a8_cache_hit}) in {t_load:.1f} ms"
    )

    if args.mode == "dump-fixture":
        _dump_fixture(mx, np, encoder, args.model_dir, args.fixture_dir, lengths)
        return

    if args.mode == "capture-gputrace":
        _capture_gputrace(mx, np, encoder, args.gputrace, lengths[0])
        return

    if args.mode == "abab":
        if args.candidate is None:
            raise SystemExit("--candidate is required for --mode abab")
        res = _run_abab(
            mx,
            np,
            encoder,
            args.model_dir,
            args.candidate,
            lengths,
            args.rounds,
            args.warmup,
            args.fixture_dir,
        )
        if args.output_json:
            args.output_json.write_text(json.dumps(res, indent=2) + "\n")
        return

    # Baseline mode: cold-SLC sweep + optional fixture dump
    scratch = mx.ones((36_000_000,), dtype=mx.float32)  # 144 MB read-only SLC eviction
    mx.eval(scratch)

    results: dict[str, dict] = {}
    print(f"\n{'T':>5} {'Clip':>5} | {'Med (ms)':>9} {'Min (ms)':>9} {'Max (ms)':>9} | {'GB/s':>7} {'%Peak':>6}")
    print("-" * 64)
    for t_len in lengths:
        x = _make_deterministic_input(mx, np, t_len)
        ms, _ = _time_mlx(mx, encoder, x, scratch, rounds=args.rounds, warmup=args.warmup)
        med = statistics.median(ms)
        gbs = (WEIGHT_BYTES_W8A8 / 1e9) / (med / 1000.0)
        pct = 100.0 * gbs / DRAM_PEAK_GBS
        print(
            f"{t_len:5d} {t_len / 12.5:4.1f}s | {med:9.2f} {min(ms):9.2f} {max(ms):9.2f} | "
            f"{gbs:7.1f} {pct:5.1f}%"
        )
        results[str(t_len)] = {
            "T": t_len,
            "median_ms": round(med, 3),
            "min_ms": round(min(ms), 3),
            "max_ms": round(max(ms), 3),
            "samples_ms": [round(v, 3) for v in ms],
            "achieved_gbs": round(gbs, 1),
            "pct_dram_peak": round(pct, 1),
        }

    if args.fixture_dir:
        _dump_fixture(mx, np, encoder, args.model_dir, args.fixture_dir, [37, 62, 125, 187])

    if args.output_json:
        args.output_json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    supervise_script()
    main()
