# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "sherpa-onnx==2.0.4"]
# ///
"""Render a local blinded listening test and separate answer key. No upload."""

import argparse
import hashlib
import json
import os
import secrets
import subprocess
from pathlib import Path

import audio_lab as lab
import numpy as np
from neural_trial import Enhancer, preserve_high_band
from scipy import signal
from scipy.io import wavfile

RATE = 48000
CORPUS = Path(__file__).resolve().parents[4] / "benchmarks/speech"
FIXTURE = "005s-lunch"
SOURCE_DIGEST = "1e10121a388f53d05f3d2d6ab5270fd4a288f1053361a15d4b900f7c1df0b581"
REFERENCE_DIGEST = "e1fca3dc58d4ec4401cead141613612282528c3697614e767b15d91f8b2debe5"
TONES = [(3.28, 1175), (3.88, 659)]
TAPS = [5.29, 5.65, 6.01]


def synthesize(source):
    """Use only the verified synthetic clip. Add a gap between the two phrases."""
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_DIGEST:
        raise ValueError("Expected the pinned five-second synthetic lunch fixture")
    x, sr, _ = lab.decode(source)
    x = signal.sosfiltfilt(signal.butter(3, 55, fs=sr, btype="highpass", output="sos"), x)
    point = int(2.5 * sr)
    x = np.r_[np.zeros(sr), x[:point], np.zeros(sr), x[point:], np.zeros(sr)]
    voice = signal.resample_poly(x, 3, 1)
    voice /= lab.power(voice) ** 0.5
    rng = np.random.default_rng(61431)
    t = np.arange(len(voice)) / RATE
    hum = 0.28 * np.sin(2 * np.pi * 119 * t) + 0.18 * np.sin(2 * np.pi * 238 * t + 0.73)
    air = signal.sosfilt(
        signal.butter(2, 3100, btype="lowpass", fs=RATE, output="sos"), rng.normal(size=len(t))
    )
    air *= 0.14 / np.std(air)
    bells = np.zeros_like(t)
    for start, freq in TONES:
        u = t - start
        a = (u > 0) & (u < 0.33)
        bells[a] = (
            1.65
            * np.sin(u[a] * 2 * np.pi * freq)
            * np.exp(-u[a] / 0.118)
            * np.minimum(u[a] * 110, 1)
        )
    clicks = np.zeros_like(t)
    for start in TAPS:
        u = t - start
        a = (u > 0) & (u < 0.125)
        clicks[a] = np.exp(-u[a] * 74) * (
            2 * np.sin(u[a] * 2 * np.pi * 2021) + 3 * rng.normal(size=a.sum())
        )
    raw = voice + hum + air + bells + clicks
    gain = 0.72 / np.max(abs(raw))
    return (raw * gain).astype("f"), voice * gain, (bells + clicks) * gain


def render(source_dir, model, out, order, *, keep_highs=False):
    ref = source_dir / "text" / (FIXTURE + ".txt")
    if hashlib.sha256(ref.read_bytes()).hexdigest() != REFERENCE_DIGEST:
        raise ValueError("The test reference changed")
    raw, voice, events = synthesize(source_dir / "audio" / (FIXTURE + ".flac"))
    wet = model.process(raw, RATE)
    if keep_highs:
        wet = preserve_high_band(raw, wet, RATE)
    marks = lab.marks_for(
        {
            "voice": [[1.13, 2.8], [4.61, 5.23], [6.2, 6.65]],
            "room": [[0.11, 0.97], [7.3, 7.89]],
            "event": [[3.28, 3.6], [3.88, 4.2], [5.29, 5.39], [5.65, 5.75], [6.01, 6.11]],
        },
        len(raw),
        RATE,
    )
    energy = lab.spectrum(raw, RATE)
    selected = lab.voice_frames(energy, RATE, marks["voice"])
    wet, stats = lab.compare(raw, wet, RATE, marks, energy, selected, voice)
    # "clean" above is speech for SI-SDR. Event measurements need the injected effects.
    stats.pop("reference_event_gain_db")
    gain = 0.82 / max(np.max(np.abs(raw)), np.max(np.abs(wet)))
    first = secrets.choice([False, True]) if order == "random" else order == "enhanced-first"
    pair = (wet, raw) if first else (raw, wet)
    out.mkdir(mode=0o700)
    for name, samples in zip(("A", "B"), pair, strict=True):
        wavfile.write(out / (name + ".wav"), RATE, np.rint(samples * gain * 32767).astype("<i2"))
    dest = out / "Pair.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(out / "A.wav"),
            "-i",
            str(out / "B.wav"),
            "-filter_complex",
            "[0:a]apad=pad_dur=1[a];[a][1:a]concat=n=2:v=0:a=1[out]",
            "-map",
            "[out]",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            "-n",
            str(dest),
        ],
        check=True,
        timeout=30,
    )
    decoded, rate, _ = lab.decode(dest)
    if rate != RATE or abs(len(decoded) - 17 * RATE) > 1024:
        raise ValueError("Unexpected audio timeline after AAC encoding")
    checks = {}
    for name, offset, reference in zip(("A", "B"), (0, 9), pair, strict=True):
        audio = decoded[offset * RATE : (offset + 8) * RATE]
        if len(audio) != len(reference) or not np.corrcoef(audio, reference)[0, 1] >= 0.98:
            raise ValueError("Check AAC delay and alignment before submitting the pair")
        checks[name] = {
            "version": "enhanced" if reference is wet else "original",
            "start_s": offset,
            # A matched projection can be contaminated by speech or phase changes.
            # It measures similarity to the injected waveform, never event audibility.
            "event_projections": [
                float(np.dot(audio[a:b], events[a:b]) / (gain * np.dot(events[a:b], events[a:b])))
                for a, b in marks["event"]
            ],
            "tone_window_dbfs": [lab.level(audio, [r]) for r in marks["event"][:2]],
        }
    key = {
        "expected_words": ref.read_text().strip(),
        "tone_offsets_s_hz": TONES,
        "click_offsets_s": TAPS,
        "hum_hz": [119, 238],
        "model": model.label,
        "original_high_band": keep_highs,
        "model_sha256": model.sha256,
        "enhancement": stats,
        "timeline": checks,
        "m4a_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }
    (out / "key.json").write_text(json.dumps(key, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Pinned 48 kHz ONNX model")
    parser.add_argument("--out", type=Path, required=True, help="New private directory")
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument(
        "--order", choices=("random", "enhanced-first", "original-first"), default="random"
    )
    parser.add_argument(
        "--keep-highs",
        action="store_true",
        help="Retain the original high band above the 2.5 kHz crossover",
    )
    args = parser.parse_args()
    os.umask(0o077)
    if args.out.exists():
        parser.error("Use a new output directory")
    render(args.corpus, Enhancer(args.model), args.out, args.order, keep_highs=args.keep_highs)
    print("Local test ready. Keep key.json hidden until the listener has answered.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc)) from exc
