"""Compare packaged speech engines or replay the same recordings across Fast projections."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import wave

from frontier_budget import supervise_script
from speech_corpus import DEFAULT_CORPUS, distribution, load_corpus, sha256, word_errors, words


def fixtures(folder):
    by_length = {f["target_seconds"]: f for f in load_corpus(DEFAULT_CORPUS)["fixtures"]}
    cases = []
    for seconds in (1, 2.5, 5, 10, 20):
        item = by_length[1 if seconds == 2.5 else seconds]
        path = folder / f"{seconds}.wav"
        subprocess.run(["afconvert", DEFAULT_CORPUS / item["audio"], path, "-f", "WAVE",
                        "-d", "LEI16@48000", "-c", "1"], check=True)
        with wave.open(str(path)) as audio:
            params = audio.getparams()
            pcm = audio.readframes(params.nframes)
        if seconds == 2.5:
            # Same words with a later release, exercising the stable ending.
            pcm += bytes(72000 * 2)
            with wave.open(str(path), "wb") as audio:
                audio.setparams(params)
                audio.writeframes(pcm)
        if len(pcm) != seconds * 96000:
            raise ValueError(f"Unexpected duration for {path.name}")
        cases.append((path, (DEFAULT_CORPUS / item["text"]).read_text()))
    return cases


def long_cases(source, folder):
    """Reconstruct the fixed LibriSpeech inputs. Keep these optional imports off the default path."""
    import hashlib

    import miniaudio
    import numpy as np
    import pyarrow.parquet as pq
    from scipy.signal import resample_poly

    manifest = Path(__file__).resolve().parents[1] / "docs/nemo-fast-long-cases.json"
    rows = json.loads(manifest.read_text())
    parts = {}
    for split in sorted({row["split"] for row in rows}):
        wanted = {key for row in rows if row["split"] == split for key in row["ids"]}
        parquet = pq.ParquetFile(source / f"{split}.parquet")
        for batch in parquet.iter_batches(32, columns=["id", "audio", "text"]):
            for row in batch.to_pylist():
                if row["id"] in wanted:
                    audio = miniaudio.decode(row["audio"]["bytes"], nchannels=1, sample_rate=16000)
                    parts[row["id"]] = np.asarray(audio.samples, dtype=np.float64), row["text"].strip()
    cases = []
    for row in rows:
        joined = np.concatenate([parts[key][0] for key in row["ids"]])
        pcm = np.clip(np.rint(resample_poly(joined, 3, 1)), -32768, 32767).astype("<i2").tobytes()
        if hashlib.sha256(pcm).hexdigest() != row["pcm_sha256"]:
            raise ValueError(f"Changed input for {row['clip']}")
        path = folder / row["clip"]
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 48000, 0, "NONE", ""))
            audio.writeframes(pcm)
        cases.append((path, " ".join(parts[key][1] for key in row["ids"])))
    return cases


def replay(binary, models, folder, profile, cases, *, warmup=None, timeout=120):
    data = folder / profile
    data.mkdir()
    (data / "models").symlink_to(models, target_is_directory=True)
    if profile == "mlx-audio":
        (data / "config.toml").write_text('backend = "mlx-audio"\n')
    # The Fast arm deliberately has no config. It tests the shipped default.
    env = dict(os.environ, NEMO_DATA_DIR=str(data), NEMO_APP_PATH=str(binary.parents[2]))
    env.pop("NEMO_RUNTIME", None)
    visits = [warmup or cases[0], *cases]
    run = subprocess.run([binary, "transcribe", "--json", "--replay-recording",
                          *(p for p, _ in visits)], cwd=data, env=env, text=True,
                         capture_output=True, timeout=timeout)
    if run.returncode:
        raise RuntimeError(f"{profile} replay failed: {run.stderr[-1500:]}")
    return score(profile, visits, run.stdout, run.stderr)


def score(profile, visits, stdout, stderr):
    events = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]
    if any(e.get("event") == "backend_demoted" for e in events):
        raise ValueError(f"Unexpected fallback in {profile}")
    timings = [e for e in events if e.get("event") == "transcription"]
    replies = [json.loads(line) for line in stdout.splitlines()]
    rows = []
    for (path, reference), event, reply in zip(visits, timings, replies, strict=True):
        if Path(reply["file"]).name != path.name:
            raise ValueError(f"Unexpected recording order in {profile}")
        if not (event["success"] and event["runtime_profile"] == profile and event["reused_model"]):
            raise ValueError(f"Unexpected serving path in {profile}")
        rows.append(dict(clip=path.name, ms=reply["stop_to_text_ms"], mode=event.get("nemo_fast_mode"),
                         updates=event.get("preview_updates"), text=reply["text"], formatted=reply["formatted"],
                         final_word=words(reference)[-1:] == words(reply["text"])[-1:],
                         **word_errors(reference, reply["text"])))
    scored = rows[1:]
    if profile == "nemo-fast" and not any(r["mode"] == "streamed" for r in scored):
        raise ValueError("No scored request exercised streaming")
    times = distribution([r["ms"] for r in scored])
    report = dict(warmup=rows[0], rows=scored, stop_to_text_ms=times,
                  wer=sum(r["errors"] for r in scored) / sum(r["reference_words"] for r in scored))
    print(f"{profile}: n={times['n']}, median {times['p50']:.1f} ms, max {times['max']:.1f} ms, "
          f"WER {report['wer']:.2%}")
    if times["n"] < 20:
        print("Fewer than 20 requests. Nearest-rank p95 and p99 both equal the maximum.")
    else:
        print(f"Sample p95 {times['p95']:.1f} ms, p99 {times['p99']:.1f} ms")
    if profile == "nemo-fast":
        report["by_mode_ms"] = {}
        for mode in ("whole", "streamed"):
            group = distribution([r["ms"] for r in scored if r["mode"] == mode])
            if group:
                report["by_mode_ms"][mode] = group
                print(f"  {mode}: n={group['n']}, range {group['min']:.1f}–{group['max']:.1f} ms")
        if sum(g["n"] for g in report["by_mode_ms"].values()) != len(scored):
            raise ValueError("Missing or unknown Fast serving mode")
    return report


def compare(report):
    pairs = list(zip(report["mlx-audio"]["rows"], report["nemo-fast"]["rows"], strict=True))
    if any(a["clip"] != b["clip"] for a, b in pairs):
        raise ValueError("Mismatched recording order")
    report["matches"] = {k: sum(a[k] == b[k] for a, b in pairs) for k in ("text", "formatted")}
    report["complete"] = True


def omit_text(report):
    for profile in ("mlx-audio", "nemo-fast"):
        if profile in report:
            arm = report[profile]
            for row in [arm["warmup"], *arm["rows"]]:
                del row["text"], row["formatted"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("models", type=Path, help="Prepared Nemo models directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--long-corpus", type=Path,
                        help="Compare both engines on 20 long clips using the pinned development parquet files")
    parser.add_argument("--projections", nargs="+", choices=("mlx", "direct", "packed"),
                        help="Run isolated Fast visits in this order on the frozen Stop workload")
    parser.add_argument("--retained", type=Path, help="Also replay finalized local WAVs, hashing text")
    parser.add_argument("--quick", action="store_true", help="Screen one typical and one short clip")
    args = parser.parse_args()
    binary = args.app.resolve() / "Contents/MacOS/nemo"
    if args.projections:
        if args.long_corpus:
            parser.error("--long-corpus compares engines")
        import fast_projection_replay
        fast_projection_replay.run(args, binary)
        return
    if args.quick or args.retained:
        parser.error("--quick and --retained require --projections")
    report = dict(binary_sha256=sha256(binary), complete=False)
    with args.output.open("x") as out, tempfile.TemporaryDirectory() as folder:
        try:
            cases = fixtures(Path(folder))
            models = args.models.resolve(strict=True)
            warmup, timeout = cases[0], 120
            profiles = ("mlx-audio", "nemo-fast")
            if args.long_corpus:
                warmup = next(case for case in cases if case[0].name == "5.wav")
                cases = long_cases(args.long_corpus, Path(folder))
                profiles = ("nemo-fast", "mlx-audio")
                timeout = 660
            for profile in profiles:
                report[profile] = replay(binary, models, Path(folder), profile, cases,
                                         warmup=warmup, timeout=timeout)
            compare(report)
        finally:
            if args.long_corpus:
                omit_text(report)
            json.dump(report, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    supervise_script()
    main()
