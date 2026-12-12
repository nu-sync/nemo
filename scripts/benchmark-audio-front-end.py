#!/usr/bin/env python3
"""Score paired mono WAVs with Nemo's fixed whole-audio model, independently of live capture."""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import wave
import zlib
from pathlib import Path

from frontier_budget import supervise_script
from speech_corpus import (
    SAMPLE_RATE,
    distribution,
    local_file,
    sha256,
    word_errors,
    words,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = "original"
SEED = 20261212


def read_pcm(path):
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels(), f.getcomptype()) != (
            SAMPLE_RATE,
            2,
            1,
            "NONE",
        ):
            raise ValueError("Use mono 16 kHz PCM16 WAVs")
        n = f.getnframes()
        if not 0 < n <= 121 * SAMPLE_RATE:
            raise ValueError("Expected 0–121 seconds of audio")
        data = f.readframes(n)
        if len(data) != n * 2:
            raise ValueError("Truncated PCM data")
        return data


def check_manifest(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON list")
    seen = set()
    groups = {}
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip()
            for k in ("id", "speaker", "condition", "reference")
        ):
            raise ValueError("Provide id, speaker, condition and reference text")
        if not words(row["reference"]) or row["id"] in seen:
            raise ValueError("Use unique case IDs and nonempty word references")
        seen.add(row["id"])
        variants = row.get("variants")
        if (
            not isinstance(variants, dict)
            or BASE not in variants
            or len(variants) < 2
            or not all(k and isinstance(v, str) and v for k, v in variants.items())
        ):
            raise ValueError("Include original and at least one named WAV candidate per case")
        if groups.setdefault(row["condition"], set(variants)) != set(variants):
            raise ValueError("Keep the same variants throughout a condition")


def interval(deltas, draws, seed):
    """Resample speakers as whole clusters. Both arms always use the same draw."""
    if len(deltas) < 2:
        return None
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        sample = rng.choices(deltas, k=len(deltas))
        values.append(100 * sum(x for x, _ in sample) / sum(n for _, n in sample))
    values.sort()
    return [values[math.ceil(p * draws) - 1] for p in (0.025, 0.975)]


def summarize(rows, draws=10000, seed=SEED):
    """Pool edits and reference words. Repeated utterances never become new speakers."""
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Require unique paired cases")
    report = {}
    for condition in sorted({r["condition"] for r in rows}):
        group = [r for r in rows if r["condition"] == condition]
        labels = sorted(group[0]["results"])
        speakers = sorted({r["speaker"] for r in group})
        stats = {}
        if BASE not in labels or any(sorted(r["results"]) != labels for r in group):
            raise ValueError("Incomplete pair")
        for name in labels:
            delta = {key: [0, 0] for key in speakers}
            tally = {
                key: 0
                for key in ("reference_words", "substitutions", "deletions", "insertions", "errors")
            }
            improved = worse = 0
            for row in group:
                arm = row["results"][name]
                baseline = row["results"][BASE]
                if (
                    arm["reference_words"] != baseline["reference_words"]
                    or arm["reference_words"] <= 0
                ):
                    raise ValueError("Reference length mismatch")
                change = arm["errors"] - baseline["errors"]
                totals = delta[row["speaker"]]
                totals[0] += change
                totals[1] += arm["reference_words"]
                improved += change < 0
                worse += change > 0
                for key in tally:
                    tally[key] += arm[key]
            stats[name] = {
                **tally,
                "wer_pct": 100 * tally["errors"] / tally["reference_words"],
                "change_pp": 100 * sum(x for x, _ in delta.values()) / tally["reference_words"],
                "change_ci95_pp": interval(list(delta.values()), draws, seed)
                if name != BASE
                else None,
                "improved": improved,
                "worse": worse,
                "tied": len(group) - improved - worse,
                "inference_ms": distribution([r["results"][name]["ms"] for r in group]),
            }
        report[condition] = {"cases": len(group), "speakers": len(speakers), "arms": stats}
    return report


def recognize(runtime, pcm, session, clean):
    import numpy as np

    buf = (np.frombuffer(pcm, dtype="<i2").astype("<f4") / 32768).tobytes()
    crc = zlib.crc32(buf)
    started = time.perf_counter()
    text, _ = runtime.finish_full(session, len(buf) // 4, crc, memoryview(buf), clean_mode=clean)
    return text, (time.perf_counter() - started) * 1000


def run_cases(root, rows, runtime, clean, with_text, seed):
    rng = random.Random(seed)
    records = []
    session = 0
    shuffled = list(rows)
    rng.shuffle(shuffled)
    for row in shuffled:
        data = {k: read_pcm(local_file(root, v)) for k, v in row["variants"].items()}
        if len(set(map(len, data.values()))) != 1:
            raise ValueError("Frame count differs inside a pair")
        if not session:
            # A/A checks equality after independent sessions. Exclude both from the experiment.
            left, first_ms = recognize(runtime, data[BASE], 1, clean)
            right, repeat_ms = recognize(runtime, data[BASE], 2, clean)
            if left != right:
                raise ValueError("A/A transcripts differed")
            control = {
                "id": row["id"],
                "equal": True,
                "first_ms": first_ms,
                "repeat_ms": repeat_ms,
                **word_errors(row["reference"], left),
            }
            session = 2
        order = sorted(data)
        rng.shuffle(order)
        result = {}
        for key in order:
            session += 1
            text, ms = recognize(runtime, data[key], session, clean)
            result[key] = {
                **word_errors(row["reference"], text),
                "ms": ms,
                "pcm_sha256": hashlib.sha256(data[key]).hexdigest(),
            }
            if with_text:
                result[key]["text"] = text
        item = {k: row[k] for k in ("id", "speaker", "condition")}
        item["reference_sha256"] = hashlib.sha256(row["reference"].encode()).hexdigest()
        item["seconds"] = len(data[BASE]) / (2 * SAMPLE_RATE)
        item["results"] = result
        records.append(item)
        if len(records) % 20 == 0:
            print(f"Completed {len(records)} / {len(rows)} paired cases", flush=True)
    return records, control


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path, help="Cases with WAV paths relative to this JSON file")
    ap.add_argument("--output", type=Path, required=True, help="New private JSON file")
    ap.add_argument(
        "--model-dir", type=Path, required=True, help="Existing local Cohere Transcribe 2 directory"
    )
    ap.add_argument(
        "--verbatim", action="store_true", help="Disable Nemo clean transcript mode for every arm"
    )
    ap.add_argument(
        "--include-text", action="store_true", help="Keep hypotheses in private results"
    )
    args = ap.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        ap.error("Use a new output file in an existing private directory")
    os.umask(0o077)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["NEMO_COHERE_REPLAY_PROFILE"] = "0"
    source = args.manifest.read_bytes()
    rows = json.loads(source)
    check_manifest(rows)
    sys.path.insert(0, str(ROOT / "engine"))
    from nemo_engine.server import create_runtime

    started = time.perf_counter()
    runtime = create_runtime(args.model_dir)
    try:
        runtime.warm(lazy=True)
        initialized = (time.perf_counter() - started) * 1000
        results, aa = run_cases(
            args.manifest.parent, rows, runtime, not args.verbatim, args.include_text, SEED
        )
    finally:
        runtime.cancel_all()
        runtime.executor.shutdown(wait=True)
    meta = {
        "manifest_sha256": hashlib.sha256(source).hexdigest(),
        "seed": SEED,
        "model": args.model_dir.name,
        "decoder_q8": runtime.decoder_q8,
        "language": runtime.language,
        "clean": not args.verbatim,
        "warmup_ms": initialized,
        "bootstrap_draws": 10000,
        "script_sha256": sha256(__file__),
        "scorer_sha256": sha256(ROOT / "scripts/speech_corpus.py"),
        "engine_sha256": {
            p.name: sha256(p) for p in sorted((ROOT / "engine/nemo_engine").glob("*.py"))
        },
    }
    summary = summarize(results)
    payload = {"settings": meta, "aa": aa, "summary": summary, "records": results}
    encoded = json.dumps(payload, allow_nan=False, indent=2)
    with args.output.open("x") as f:
        f.write(encoded + "\n")
    for key, val in summary.items():
        print(key, {label: round(r["wer_pct"], 2) for label, r in val["arms"].items()})


if __name__ == "__main__":
    supervise_script()
    main()
