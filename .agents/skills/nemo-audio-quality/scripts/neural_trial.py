# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "sherpa-onnx==2.0.4"]
# ///
"""Run a pinned, local speech enhancer with sample-accurate tail handling."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import audio_lab as lab
import numpy as np
import sherpa_onnx as sherpa
from scipy import signal
from scipy.io import wavfile

# Validate the export, not just the filename. Delay differs across architectures.
# (label, rate, frame shift, algorithmic output offset in whole hops)
MODELS = {
    "e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534": ("GTCRN", 16000, 256, 0),
    "ce35d6025fc71df0ef10d1540e1b7916837bbfe5f6896deb744508d2cad487a9": ("DPDFNet2", 16000, 160, 4),
    "2751c1f5a4e849d23a07c675b4c838158b249b42152f10cc318522dd339134f0": ("DPDFNet8", 16000, 160, 4),
    "7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b": (
        "DPDFNet2 HR",
        48000,
        480,
        4,
    ),
    "7b3afbb260a08fe9af3d16e3bda992971be1e7e951d1dee7c2d235f5c43f5631": (
        "DPDFNet8 HR",
        48000,
        480,
        4,
    ),
}


class Enhancer:
    def __init__(self, model):
        model = Path(model).resolve(strict=True)
        if not model.is_file() or model.stat().st_size > 16_000_000:
            raise ValueError("Select a supported local ONNX model")
        self.sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
        if self.sha256 not in MODELS:
            raise ValueError(
                "Unknown model digest. Check the pinned exports in the experiment guide."
            )
        self.label, self.rate, self.hop, hops = MODELS[self.sha256]
        self.delay = self.hop * hops
        cfg = sherpa.OfflineSpeechDenoiserModelConfig(num_threads=1, provider="cpu")
        if self.label == "GTCRN":
            cfg.gtcrn.model = str(model)
        else:
            cfg.dpdfnet.model = str(model)
        self.session = sherpa.OnlineSpeechDenoiser(sherpa.OnlineSpeechDenoiserConfig(model=cfg))
        if self.rate != self.session.sample_rate or self.hop != self.session.frame_shift_in_samples:
            raise ValueError("Model geometry changed. Remeasure delay before comparing.")

    def process(self, x, rate, *, batch=30):
        """Use state within a take only. Group API calls for offline rendering."""
        if rate != self.rate or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError(f"Use a finite mono recording at {self.rate} Hz")
        if type(batch) is not int or batch < 1:
            raise ValueError("Batch must contain at least one whole frame")
        self.session.reset()
        # flush() alone cannot recover samples still delayed inside the model.
        pad = (-len(x)) % self.hop + self.delay + 2 * self.hop
        block = np.pad(x.astype("f", copy=False), (0, pad))
        step = self.hop * batch
        parts = []
        for i in range(0, len(block), step):
            chunk = self.session.run(block[i : i + step], rate)
            parts.append(np.asarray(chunk.samples, dtype="f"))
        parts.append(np.asarray(self.session.flush().samples, dtype="f"))
        out = np.concatenate(parts)
        if len(out) != len(block) or not np.isfinite(out).all():
            raise ValueError("Enhancer changed the sample count or returned invalid samples")
        return out[self.delay : self.delay + len(x)].copy()


def blend(original, processed, amount):
    if not (0 < amount <= 1) or original.shape != processed.shape:
        raise ValueError("Blend needs aligned inputs and a processed fraction in (0, 1]")
    return ((1 - amount) * original + amount * processed).astype("f")


def preserve_high_band(original, candidate, rate):
    """Offline 48 kHz probe. Centering this FIR requires 48 samples of lookahead."""
    if (
        rate != 48000
        or original.shape != candidate.shape
        or original.ndim != 1
        or not len(original)
    ):
        raise ValueError("High-band comparison requires aligned 48 kHz mono audio")
    taps = signal.firwin(97, 2500, fs=rate, window="hann").astype("f")
    residual = signal.convolve(candidate - original, taps, mode="same", method="direct")
    return (original + residual).astype("f")


def write_pair(out, x, y, rate, reference):
    """Produce two aligned ASR inputs. Never apply a listening gain to only one arm."""
    if rate not in (16000, 48000) or x.shape != y.shape:
        raise ValueError("Expected equal-length 16 or 48 kHz waveforms")
    if not reference.strip():
        raise ValueError("Provide a human-checked, nonempty reference")
    pair = np.stack([x, y])
    if rate != 16000:
        pair = signal.resample_poly(pair, 1, 3, axis=1)
    if not np.isfinite(pair).all():
        raise ValueError("Nonfinite samples in recognition input")
    gain = min(1.0, 0.97 / max(float(np.abs(pair).max()), 1e-10))
    variants = {"original": "original-16k.wav", "candidate": "candidate-16k.wav"}
    for filename, samples in zip(variants.values(), pair, strict=True):
        with (out / filename).open("xb") as f:
            wavfile.write(f, 16000, np.rint(samples * gain * 32767).astype("<i2"))
    case = {
        "id": "take-1",
        "speaker": "speaker-1",
        "condition": "single",
        "reference": reference.strip(),
        "variants": variants,
    }
    with (out / "case.json").open("x") as f:
        f.write(json.dumps([case], indent=2) + "\n")
    return {"asr_shared_gain": gain, "asr_frames": pair.shape[1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="New private results directory")
    ap.add_argument(
        "--mix", type=float, default=1, help="Processed fraction. Try 0.5 for partial suppression."
    )
    ap.add_argument(
        "--reference-text",
        type=Path,
        help="Also prepare 16 kHz speech pairs and a private case.json using this text file",
    )
    ap.add_argument(
        "--keep-highs",
        action="store_true",
        help="Experimental 48 kHz crossover. Retain original high frequencies, including high noise.",
    )
    args = ap.parse_args()
    os.umask(0o077)
    if args.out.exists():
        ap.error("--out must be a new directory")
    if not math.isfinite(args.mix) or not 0 < args.mix <= 1:
        ap.error("Choose a mix above 0 and at most 1")
    reference = args.reference_text.read_text() if args.reference_text else None
    if reference is not None and not reference.strip():
        ap.error("Reference text cannot be empty")
    x, rate, _ = lab.decode(args.source)
    if args.keep_highs and rate != 48000:
        ap.error("--keep-highs requires a 48 kHz source and model")
    start = time.perf_counter()
    model = Enhancer(args.model)
    opened = time.perf_counter()
    y = model.process(x, rate)
    output = blend(x, y, args.mix)
    if args.keep_highs:
        output = preserve_high_band(x, output, rate)
    finished = time.perf_counter()
    facts = {
        "label": model.label,
        "model_sha256": model.sha256,
        "rate": rate,
        "samples": len(x),
        "wet_fraction": args.mix,
        "original_high_band": args.keep_highs,
        "additional_fir_lookahead_frames": 48 if args.keep_highs else 0,
        "compensated_delay_frames": model.delay,
        "init_ms": (opened - start) * 1000,
        "render_ms": (finished - opened) * 1000,
        "render_rtf": (finished - opened) * rate / len(x),
        "peak_dbfs": lab.db(float(max(abs(output))) ** 2),
    }
    args.out.mkdir(mode=0o700)
    with (args.out / "processed.wav").open("xb") as f:
        wavfile.write(f, rate, output.astype("<f4"))
    if reference is not None:
        facts.update(write_pair(args.out, x, output, rate, reference))
    (args.out / "processing.json").write_text(json.dumps(facts, indent=2, allow_nan=False) + "\n")
    print(json.dumps(facts, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc)) from exc
