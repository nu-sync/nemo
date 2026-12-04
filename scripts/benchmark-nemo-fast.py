"""Compare the old default and a fresh installation on five paced app requests."""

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


def replay(binary, models, folder, profile, cases):
    data = folder / profile
    data.mkdir()
    (data / "models").symlink_to(models, target_is_directory=True)
    if profile == "mlx-audio":
        (data / "config.toml").write_text('backend = "mlx-audio"\n')
    # The Fast arm deliberately has no config. It tests the shipped default.
    env = dict(os.environ, NEMO_DATA_DIR=str(data), NEMO_APP_PATH=str(binary.parents[2]))
    env.pop("NEMO_RUNTIME", None)
    visits = [cases[0], *cases]
    run = subprocess.run([binary, "transcribe", "--json", "--replay-recording",
                          *(p for p, _ in visits)], cwd=data, env=env, text=True,
                         capture_output=True, timeout=120)
    if run.returncode:
        raise RuntimeError(f"{profile} replay failed: {run.stderr[-1500:]}")
    events = [json.loads(line) for line in run.stderr.splitlines() if line.startswith("{")]
    if any(e["event"] == "backend_demoted" for e in events):
        raise ValueError(f"Unexpected fallback in {profile}")
    timings = [e for e in events if e["event"] == "transcription"]
    replies = [json.loads(line) for line in run.stdout.splitlines()]
    rows = []
    for (path, reference), event, reply in zip(visits, timings, replies, strict=True):
        if not (event["success"] and event["runtime_profile"] == profile and event["reused_model"]):
            raise ValueError(f"Unexpected serving path in {profile}")
        rows.append(dict(clip=path.name, ms=reply["stop_to_text_ms"], mode=event.get("nemo_fast_mode"),
                         updates=event.get("preview_updates"), text=reply["text"], formatted=reply["formatted"],
                         final_word=words(reference)[-1:] == words(reply["text"])[-1:],
                         **word_errors(reference, reply["text"])))
    scored = rows[1:]
    if profile == "nemo-fast" and not any(r["mode"] == "streamed" for r in scored):
        raise ValueError("No scored request exercised streaming")
    return dict(warmup=rows[0], rows=scored, stop_to_text_ms=distribution([r["ms"] for r in scored]),
                wer=sum(r["errors"] for r in scored) / sum(r["reference_words"] for r in scored))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("models", type=Path, help="Prepared Nemo models directory containing both profiles")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    binary = args.app.resolve() / "Contents/MacOS/nemo"
    report = dict(binary_sha256=sha256(binary), complete=False)
    with args.output.open("x") as out, tempfile.TemporaryDirectory() as folder:
        try:
            cases = fixtures(Path(folder))
            for profile in ("mlx-audio", "nemo-fast"):
                report[profile] = replay(binary, args.models.resolve(strict=True), Path(folder), profile, cases)
                print(profile, report[profile]["stop_to_text_ms"], "WER", report[profile]["wer"], flush=True)
            pairs = list(zip(report["mlx-audio"]["rows"], report["nemo-fast"]["rows"], strict=True))
            report["matches"] = {k: sum(a[k] == b[k] for a, b in pairs) for k in ("text", "formatted")}
            report["complete"] = True
        finally:
            json.dump(report, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    supervise_script()
    main()
