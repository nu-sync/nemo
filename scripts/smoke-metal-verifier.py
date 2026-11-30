"""Replay one dictation through stock and shape-specialized M5 Max verification.

Use a saved 5–15 s mono 48 kHz PCM16 WAV and the provisioned MLX helper environment:
    uv run --no-project --python "$(uv python find --script scripts/mlx-serve.py)" \
        python scripts/smoke-metal-verifier.py recording.wav --export-rust artifacts/metal-smoke
    cargo run --locked --example metal-verifier -- artifacts/metal-smoke/1856
    cargo run --locked --example metal-verifier -- artifacts/metal-smoke/2688
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np

import mlx.core as mx
from mlx_audio.stt import load
import nemo_mtp as mtp
import nemo_registers as registers


def export_projection(directory, x, weight, scales, factor, starts, expected):
    """Capture a projection for replay by cargo run --example metal-verifier -- DIR."""
    directory.mkdir(parents=True, exist_ok=False)
    experts, width, _ = weight.shape
    for name, value in (("x", x.view(mx.uint16)), ("w", weight), ("scales", scales),
                        ("factor", factor), ("offsets", starts), ("expected", expected.view(mx.uint16))):
        np.asarray(value).tofile(directory / name)
    (directory / "width").write_text(str(width))
    (directory / "projection.metal").write_text(registers.standalone_source(x.shape[-1], width))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--export-rust", type=Path, help="write one fixture per projection width")
    args = parser.parse_args()
    if mx.device_info()["device_name"] != "Apple M5 Max":
        raise SystemExit("This probe requires an Apple M5 Max")
    helper = runpy.run_path(str(Path(__file__).with_name("mlx-serve.py")))
    audio = helper["resample_capture"](str(args.recording), 16000)
    if isinstance(audio, str) or not 5 <= len(audio) / 16000 <= 15:
        raise SystemExit("Use a 5–15 s mono 48 kHz PCM16 WAV")
    mx.set_cache_limit(1_000_000_000)
    model = helper["load_local_model"](helper["weights"](""), load)
    model.perception.encoder = mtp.SingleWindowEncoder(model.perception.encoder)
    draft = mtp.prepare_draft_head(model)
    mtp.prepare_routed_kernels()
    mtp._prepare_registers()
    if draft is None or not (mtp._routes_ready and mtp._registers_ready):
        raise SystemExit("The draft head or routed Metal kernels are unavailable")

    def decode(waveform, hint=()):
        return list(mtp.audio_tokens(model, waveform, draft, 8, 256, hint))

    hint = [token for token in decode(audio[:-1600]) if token not in model.config.eos_token_id]
    reference = decode(audio, hint)
    calls = Counter()
    multiply = registers._multiply

    def specialized(x, weight, scales, factor, starts):
        calls[f"{x.shape[-1]}x{weight.shape[1]}"] += 1
        if args.export_rust and calls[f"{x.shape[-1]}x{weight.shape[1]}"] == 1:
            stock = multiply(x, weight, scales, factor, starts)
            export_projection(args.export_rust / str(weight.shape[1]), x, weight, scales, factor, starts, stock)
        return multiply(x, weight, scales, factor, starts, specialize=True)

    with patch.object(registers, "_multiply", specialized):
        candidate = decode(audio, hint)
    if not hint or set(calls) != {"2688x1856", "1856x2688"} or candidate != reference:
        raise SystemExit(f"Verifier smoke failed: calls={dict(calls)}, token_match={candidate == reference}")
    print(json.dumps({"hint_tokens": len(hint), "projection_calls": calls,
                      "matching_tokens": len(reference),
                      "text": model._tokenizer.decode(candidate, skip_special_tokens=True)}))


if __name__ == "__main__":
    main()
