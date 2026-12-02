#!/usr/bin/env python3
"""Show where the MLX helper spends each request, on frozen recordings replayed through Nemo.

`nemo transcribe --replay-recording` feeds each recording at recording speed, so the
helper serves the same previews and final request it serves during dictation. A launcher
written into the output directory sets `NEMO_MLX_STAGES=1`, which makes the helper log
its stage times to `inference.log`. Nothing is installed and the app's own engine keeps
running.

Each round also replays the same recordings with the clock off. The clock only reads the
time where the decoder already waits for the GPU, but it still adds bookkeeping and a log
line, so the uninstrumented `request_ms` is the latency to quote and the stage times
explain its shape.

    uv run --no-project scripts/profile-mlx-stages.py --output artifacts/performance/mlx-stages-1
"""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import threading
import time

from frontier_budget import supervise_script
from nemo_status import control
from speech_corpus import DEFAULT_CORPUS, load_corpus, local_file

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("resample", "encode", "audio_embed", "verify_hint", "prefill", "draft", "verify", "repair", "emit")
COUNTS = ("prompt_positions", "hint_offered", "hint_accepted", "passes", "proposed", "accepted", "tokens")
LOG_PREFIX = "[mlx-serve] stages "


def dictation_busy(data):
    """Whether the live app reports work. A socket nobody listens on is left by an app that
    quit without cleaning up, so nothing can be dictating."""
    if not (data / "run/control.sock").exists():
        return False
    try:
        return json.loads(control(data, "readiness"))["activity"] != "idle"
    except (FileNotFoundError, ConnectionRefusedError):
        return False
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f"Nemo did not report readiness: {error}") from error


def quiet(data, competitor=None):
    """Refuse battery power, a busy app and a named GPU competitor.

    Returns what must stay unchanged during a replay.
    """
    power = subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True).splitlines()[0]
    if "AC Power" not in power:
        raise RuntimeError("Reconnect AC power before timing the laptop")
    if competitor and subprocess.run(["/usr/bin/pgrep", "-f", competitor], capture_output=True).stdout:
        raise RuntimeError(f"A competing GPU process is running: {competitor}")
    if dictation_busy(data):
        raise RuntimeError("Dictation is busy. Leave it running and retry later.")
    log = data / "daemon.log"
    return power, log.stat().st_mtime_ns if log.exists() else None


def settle(data, competitor):
    """Wait up to ten minutes for the conditions `quiet` requires."""
    deadline = time.monotonic() + 600
    while True:
        try:
            return quiet(data, competitor)
        except RuntimeError:
            if time.monotonic() > deadline:
                raise
            time.sleep(5)


def undisturbed(data, competitor, before):
    try:
        return quiet(data, competitor) == before
    except RuntimeError:
        return False


class CompetitorWatch(threading.Thread):
    """Notice a named GPU competitor that starts and finishes inside one replay."""

    def __init__(self, competitor):
        super().__init__(daemon=True)
        self.competitor, self.done, self.seen = competitor, threading.Event(), False

    def run(self):
        while self.competitor and not self.seen and not self.done.wait(.5):
            self.seen = bool(subprocess.run(["/usr/bin/pgrep", "-f", self.competitor],
                                            capture_output=True).stdout)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.join()


def stage_lines(log):
    """Group the helper's stage lines by recording: its previews, then its final request."""
    recordings, previews = [], []
    for line in log.read_text().splitlines():
        if line.startswith(LOG_PREFIX):
            entry = json.loads(line.removeprefix(LOG_PREFIX))
            if entry["request"] == "final":
                recordings.append({"final": entry, "previews": previews})
                previews = []
            else:
                previews.append(entry)
    return recordings


def replay(nemo, data, wavs, previews):
    """One `nemo` process: a model load, then every recording on the same warm helper."""
    mode = ["--replay-recording"] if previews else []
    process = subprocess.Popen(
        [str(nemo), "transcribe", "--json", *mode, *map(str, wavs)], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
        env={"HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin", "NEMO_DATA_DIR": str(data)})
    try:
        stdout, stderr = process.communicate(timeout=1800)
    except BaseException:
        # Killing nemo outright would orphan its helper. Ask it to stop, so it stops the helper.
        process.terminate()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    if process.returncode:
        raise RuntimeError(stderr.strip()[-400:] or f"nemo exited {process.returncode}")
    rows = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    events = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]
    if any(event["event"] == "backend_demoted" for event in events):
        raise RuntimeError("The MLX engine was demoted, so another engine served the replay")
    requests = [event for event in events if event["event"] == "transcription"]
    if not len(rows) == len(requests) == len(wavs):
        raise RuntimeError(f"expected {len(wavs)} transcripts, got {len(rows)} rows and {len(requests)} requests")
    return [{"text": row["text"], "request_ms": request["request_ms"],
             "stop_to_text_ms": row.get("stop_to_text_ms"), "preview_tokens": request["preview_tokens"]}
            for row, request in zip(rows, requests)]


def summarize(records, fixtures):
    """Per recording: median stage times and counts, and what the clock itself cost."""
    summary = []
    for name in fixtures:
        mine = [record for record in records if record["fixture"] == name]
        timed = [record for record in mine if record["mode"] == "stages"]
        plain = [record["request_ms"] for record in mine if record["mode"] == "plain"]
        finals = [record["stages"]["final"] for record in timed]
        if not finals or not plain:
            continue
        helper = median(final["total_ms"] for final in finals)
        request = median(record["request_ms"] for record in timed)
        summary.append({
            "fixture": name, "rounds": len(finals),
            "plain_request_ms": median(plain), "staged_request_ms": request,
            "clock_overhead_percent": 100 * (request / median(plain) - 1),
            "outside_helper_stages_ms": request - helper,
            "stages_ms": {stage: median(final["ms"].get(stage, 0.0) for final in finals) for stage in STAGES},
            "counts": {count: median(final["counts"].get(count, 0) for final in finals) for count in COUNTS},
            "previews": median(len(record["stages"]["previews"]) for record in timed),
            "preview_ms": median(sum(preview["total_ms"] for preview in record["stages"]["previews"])
                                 for record in timed),
            "transcripts": len({record["text"] for record in mine})})
    return summary


def table(summary):
    head = ["Recording", "Request", *STAGES, "Outside", "Passes", "Accepted/proposed", "Hint"]
    lines = ["| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1)]
    for row in summary:
        counts = row["counts"]
        lines.append("| " + " | ".join([
            row["fixture"], f"{row['plain_request_ms']:.0f} ms",
            *(f"{row['stages_ms'][stage]:.0f}" for stage in STAGES),
            f"{row['outside_helper_stages_ms']:.0f}", f"{counts['passes']:g}",
            f"{counts['accepted']:g}/{counts['proposed']:g}",
            f"{counts['hint_accepted']:g}/{counts['hint_offered']:g}"]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, type=Path, help="new evidence directory")
    parser.add_argument("--nemo", type=Path, default=ROOT / "target/release/nemo")
    parser.add_argument("--runner", type=Path, default=ROOT / "scripts/mlx-runner.sh",
                        help="launcher beside the helper to profile")
    parser.add_argument("--seconds", type=int, nargs="+", default=[1, 5, 10, 20, 30],
                        help="frozen fixture durations")
    parser.add_argument("--rounds", type=int, default=5, help="alternating staged and plain replays")
    parser.add_argument("--competitor", help="pgrep -f pattern of another GPU workload to refuse")
    parser.add_argument("--no-previews", action="store_true",
                        help="submit each file once, without recording previews")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    live = Path(os.environ.get("NEMO_DATA_DIR", Path.home() / "Library/Application Support/Nemo")).resolve()
    if not (live / "models/main/model.safetensors.index.json").is_file():
        parser.error(f"expected a provisioned MLX model under {live / 'models'}")
    by_seconds = {fixture["target_seconds"]: fixture for fixture in load_corpus(DEFAULT_CORPUS)["fixtures"]}
    if missing := [seconds for seconds in args.seconds if seconds not in by_seconds]:
        parser.error(f"--seconds must select durations in the frozen corpus, not {missing}")
    fixtures = [by_seconds[seconds] for seconds in args.seconds]
    nemo, runner = args.nemo.resolve(), args.runner.resolve()
    quiet(live, args.competitor)
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=False)

    wavs = []
    for fixture in fixtures:
        wavs.append(run / (fixture["id"] + ".wav"))
        subprocess.run(["/usr/bin/afconvert", local_file(DEFAULT_CORPUS, fixture["audio"]), wavs[-1],
                        "-f", "WAVE", "-d", "LEI16@48000", "-c", "1"], check=True)
    staged = run / "stage-runner.sh"
    staged.write_text(f'#!/bin/sh\nexport NEMO_MLX_STAGES=1\nexec "{runner}" "$@"\n')
    staged.chmod(0o755)
    data = {}
    for mode, launcher in (("stages", staged), ("plain", runner)):
        data[mode] = run / "data" / mode
        data[mode].mkdir(parents=True)
        (data[mode] / "models").symlink_to(live / "models", target_is_directory=True)
        (data[mode] / "config.toml").write_text(
            f'backend = "mlx-audio"\nmlx_runtime = {json.dumps(str(launcher))}\npaste = false\n')

    names = [fixture["id"] for fixture in fixtures]
    report = {"state": "running", "nemo": str(nemo), "runner": str(runner), "previews": not args.no_previews,
              "chip": subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
              "records": [], "discarded": []}
    path = run / "results.json"

    def save():
        path.write_text(json.dumps(report, indent=2) + "\n")

    try:
        for index in range(args.rounds):
            for mode in (("stages", "plain") if index % 2 == 0 else ("plain", "stages")):
                before = settle(live, args.competitor)
                # The first recording pays the model load and warms the helper.
                with CompetitorWatch(args.competitor) as watch:
                    rows = replay(nemo, data[mode], [wavs[0], *wavs], not args.no_previews)[1:]
                if watch.seen or not undisturbed(live, args.competitor, before):
                    report["discarded"].append({"round": index + 1, "mode": mode})
                    print(f"round {index + 1} {mode}: discarded, the GPU was shared or power changed", flush=True)
                    continue
                stages = stage_lines(data[mode] / "inference.log")[1:] if mode == "stages" else [None] * len(rows)
                if len(stages) != len(rows):
                    raise RuntimeError(f"expected {len(rows)} staged final requests, found {len(stages)}")
                for name, row, logged in zip(names, rows, stages):
                    report["records"].append({"round": index + 1, "mode": mode, "fixture": name,
                                              **row, "stages": logged})
                    print(f"round {index + 1} {mode} {name}: request {row['request_ms']:.0f} ms", flush=True)
                save()
        report["state"] = "complete"
    except Exception as error:
        report.update(state="incomplete", reason=str(error))
        raise
    finally:
        report["summary"] = summarize(report["records"], names)
        save()
    text = table(report["summary"])
    (run / "summary.md").write_text(text + "\n")
    print(text)
    if any(row["transcripts"] != 1 for row in report["summary"]):
        sys.exit("Transcripts differed between replays. Inspect results.json before using these times.")


if __name__ == "__main__":
    supervise_script()
    main()
