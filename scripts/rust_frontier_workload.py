#!/usr/bin/env python3
"""Prepare the frozen Rust frontier workload or run the stock/Rust paced comparison."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import tempfile
import time

from frontier_budget import BUDGET_ENV, supervise_script
from speech_corpus import DEFAULT_CORPUS, distribution, load_corpus, sha256
from stop_workload import CAPTURE_RATE, capture_recordings, captured, wav_bytes

WORKLOAD = DEFAULT_CORPUS / "rust-frontier-workload.json"
VISITS = (("1-stock", "stock"), ("1-candidate", "rust"),
          ("2-candidate", "rust"), ("2-stock", "stock"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare(out, workload):
    clips = workload["clips"]
    require(workload["sample_rate"] == CAPTURE_RATE, "expected 48 kHz source frame offsets")
    require(len({clip["id"] for clip in clips}) == len(clips), "duplicate clip identity")
    require(Counter(clip["cohort"] for clip in clips) == {"speech_ending": 10, "holdout": 8},
            "expected ten speech-ending and eight holdout clips")
    fixtures = {clip["fixture"] for clip in clips}
    sources = [fixture for fixture in load_corpus(DEFAULT_CORPUS)["fixtures"] if fixture["id"] in fixtures]
    with tempfile.TemporaryDirectory() as tmp:
        recordings = capture_recordings(DEFAULT_CORPUS, sources, Path(tmp))
    out.mkdir()
    for clip in clips:
        samples = recordings[clip["fixture"]]
        start, end = clip["start_frame"], clip["end_frame"]
        require(0 <= start < end <= len(samples), f"invalid source window for {clip['id']}")
        # The December reference WAVs already contain one capture conversion. Match their
        # recorded file digests before replaying through the controller's normal capture path.
        wav = wav_bytes(captured(samples[start:end]))
        require(hashlib.sha256(wav).hexdigest() == clip["wav_sha256"], f"WAV differs: {clip['id']}")
        (out / f"{clip['id']}.wav").write_bytes(wav)


def check_acoustics(qualified, staged, workload):
    original = read(qualified / "manifest.json")
    candidate = read(staged / "manifest.json")
    require(original["files"] == candidate["files"] and original["wavs"] == candidate["wavs"],
            "candidate acoustic assets differ from the qualified bank")
    payload = {"files": original["files"], "wavs": sorted(original["wavs"].values(), key=lambda v: v["samples"])}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    require(original["shapes"] == candidate["shapes"] == 38 and
            hashlib.sha256(encoded).hexdigest() == workload["acoustic_payload_sha256"],
            "expected the frozen 38-key acoustic payload")
    for name, entry in original["files"].items():
        # The stager normally links both profiles to one payload, but verified copies also work.
        for file in {(qualified / name).resolve(), (staged / name).resolve()}:
            require(sha256(file) == entry["sha256"], f"acoustic payload differs: {file}")


def profile_assets(directory, controller, workload):
    receipt = read(directory / "identities.json")
    require(receipt["protocol"] == "NVR3" and receipt["target_hidden"] == "rust" and
            receipt["stage_timing"] is False and receipt["experimental_trace"] is None,
            "stage an NVR3 Rust-target profile with synchronized timing and debug capture disabled")
    files = receipt["sha256"]
    for path, expected in files.items():
        require(sha256(Path(path)) == expected, f"staged file differs: {path}")
    qualified = Path(receipt["qualified_profile_receipt"])
    stock = qualified / "runner.sh"
    rust = directory / "run-helper.sh"
    for path in (controller, stock, rust):
        require(str(path) in files and os.access(path, os.X_OK), f"unsealed executable: {path}")
    reference = read(qualified / "identities.json")
    model = Path(reference["model"])
    require(sha256(model / "model.safetensors.index.json") == reference["model_index_sha256"] ==
            workload["model_index_sha256"] and reference["mlx"] == workload["mlx"] and
            reference["mlx_audio_revision"] == workload["mlx_audio_revision"], "model or MLX revision differs")
    require(sha256(stock) == reference["launcher_sha256"] and
            sha256(Path(reference["runner"])) == reference["runner_sha256"],
            "stock launcher differs from the qualified reference")
    for name, expected in workload["stock_sources"].items():
        require(sha256(Path(reference["runner"]).parent / name) == expected, f"stock helper differs: {name}")
    check_acoustics(Path(reference["audio_bank"]), directory / "acoustic-bank", workload)
    return model, {"stock": stock, "rust": rust}, bool(receipt.get("mamba_dt_source"))


def run_visit(dest, arm, controller, model, launcher, paths):
    rust = arm == "rust"
    dest.mkdir()
    (dest / "models").mkdir()
    (dest / "models/main").symlink_to(model, target_is_directory=True)
    key = "rust_metal_runtime" if rust else "mlx_runtime"
    (dest / "config.toml").write_text(
        f'backend = "mlx-audio"\npaste = false\nrust_metal = {str(rust).lower()}\n{key} = {json.dumps(str(launcher))}\n'
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NEMO_", "MLX_"))}
    env.update(NEMO_DATA_DIR=str(dest), NEMO_APP_PATH=str(dest / "Nemo.app"))
    command = [str(controller), "transcribe", "--replay-recording", "--json", *map(str, paths)]
    write(dest / "invocation.json", {"command": command, "controller_sha256": sha256(controller),
                                     "launcher": str(launcher), "launcher_sha256": sha256(launcher)})
    with (dest / "controller.log").open("x") as log, (dest / "output.jsonl").open("x") as out:
        with subprocess.Popen(command, env=env, stdout=out, stderr=log, start_new_session=True) as process:
            try:
                status = process.wait(timeout=300)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                # The controller's SIGINT handler shuts down its helper and native worker.
                try:
                    process.send_signal(signal.SIGINT)
                    remaining = float(os.environ.get(BUDGET_ENV, "inf")) - time.monotonic()
                    process.wait(timeout=max(0, min(0.5, remaining / 3)))
                except subprocess.TimeoutExpired:
                    pass
                finally:
                    kill_visit_session(process.pid)
                raise
            if status:
                kill_visit_session(process.pid)
                raise subprocess.CalledProcessError(status, command)


def kill_visit_session(session):
    # The helper has its own process group within our isolated session. A group kill
    # limited to the controller would leave an unresponsive scorer and model resident.
    for entry in subprocess.check_output(["/bin/ps", "-axo", "pid="], text=True).split():
        pid = int(entry)
        try:
            if os.getsid(pid) == session:
                os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            continue


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]


def decoder_routes(helper, arm):
    finals = []
    markers = []
    acoustic = []
    for line in helper.splitlines():
        if line.startswith("[rust-audio] applied rows="):
            acoustic.append("rust")
        elif line == "[rust-audio] fallback input":
            acoustic.append("mlx")
        if line.startswith("[rust-verifier] "):
            markers.append(line.removeprefix("[rust-verifier] "))
        if not line.startswith("[prefix-bank] "):
            continue
        scores = []
        if arm == "stock":
            require(not markers and not acoustic, "stock unexpectedly invoked the native path")
            route = "stock"
        else:
            require(len(acoustic) == 1, "missing or duplicate Rust acoustic route")
            ended = [re.fullmatch(r"(?:continuation )?final passes=(\d+) ids=\d+", marker)
                     for marker in markers if "final passes=" in marker]
            if ended:
                require(len(ended) == 1 and ended[0], f"ambiguous native final: {markers}")
                route = "first_score" if int(ended[0][1]) == 1 else "continuation"
                traces = [json.loads(m.removeprefix("continuation trace ")) for m in markers
                          if m.startswith("continuation trace ")]
                require(len(traces) == 1 and len(traces[0]) == int(ended[0][1]) and
                        traces[0][-1]["eos"] and all(s["target_hidden_source"] == "rust" for s in traces[0]),
                        "native final requires an exact Rust target trajectory ending at EOS")
                scores = [s["native_score_ipc_ms"] for s in traces[0]]
            else:
                require(markers in (["no hint"], ["prefix bypass"]), f"unexpected fallback: {markers}")
                route = markers[0]
        finals.append({"route": route, "acoustic": acoustic[0] if acoustic else "mlx",
                       "native_score_ipc_ms": scores})
        markers = []
        acoustic = []
    require(not markers and not acoustic, "unmatched native log records")
    return finals


def read_visit(dest, arm, clips, launcher, registered):
    profile = "mlx-audio" if arm == "stock" else "rust-metal"
    events = json_lines(dest / "controller.log")
    loads = [e for e in events if e.get("event") == "model_load"]
    timings = [e for e in events if e.get("event") == "transcription"]
    replay = [e for e in events if e.get("event") == "recording_replay"]
    require(len(loads) == 1 and loads[0]["identity"]["runtime"] == str(launcher) and
            len(timings) == len(clips) and
            all(e.get("success") and e.get("speech_profile") == e.get("runtime_profile") == profile
                for e in loads + timings), f"unexpected runtime or failed request in {dest}")
    require(len(replay) == len(clips) and all(e["speech_profile"] == profile for e in replay) and
            not any(e.get("event") == "backend_demoted" for e in events), f"invalid paced replay in {dest}")
    helper = (dest / "inference.log").read_text()
    require("[mlx-serve] stages " not in helper, "synchronized stage timers were enabled")
    if arm == "stock":
        require(not any(tag in helper for tag in ("[rust-verifier]", "[rust-audio]", "[nvr3-prefix]",
                                                  "[mlx-serve] scheduled partial", "[mamba-dt-library]")),
                "stock unexpectedly exercised a Rust or scheduled partial path")
    if registered and arm == "rust":
        start = helper.split("HTTP API listening", 1)
        require(len(start) == 2 and "[mamba-dt-library] mode=source ready_ms=" in start[0],
                "time-step library was not registered before readiness")
    routes = decoder_routes(helper, arm)
    records = json_lines(dest / "output.jsonl")
    require(len(routes) == len(records) == len(clips), f"missing or extra output in {dest}")
    result = {}
    for clip, row, route, event in zip(clips, records, routes, replay):
        name = clip["id"]
        require(sha256(Path(row["file"])) == clip["wav_sha256"], f"unexpected WAV for {name}")
        require(row["text"] == row["formatted"] == clip["reference"], f"transcript differs for {name}")
        require(arm == "stock" or not clip["native_final"] or route["route"] in ("first_score", "continuation"),
                f"lost native final for {name}")
        require(arm == "stock" or not clip["native_audio"] or route["acoustic"] == "rust",
                f"lost native acoustic route for {name}")
        elapsed = row["stop_to_text_ms"]
        require(math.isfinite(elapsed) and elapsed > 0 and event["stop_to_text_ms"] == elapsed,
                f"invalid Stop latency for {name}")
        result[name] = {"stop_to_text_ms": elapsed, **route}
    return result


def summarize(clips, visits):
    result = {}
    for cohort in ("speech_ending", "holdout"):
        ids = [c["id"] for c in clips if c["cohort"] == cohort and
               5 * CAPTURE_RATE <= c["end_frame"] - c["start_frame"] <= 15 * CAPTURE_RATE]
        require(len(ids) == (7 if cohort == "speech_ending" else 8), f"unexpected typical cohort: {cohort}")
        pooled = {"stock": [], "rust": []}
        orders = []
        for order in (1, 2):
            stock = [visits[f"{order}-stock"][key]["stop_to_text_ms"] for key in ids]
            rust = [visits[f"{order}-candidate"][key]["stop_to_text_ms"] for key in ids]
            before, after = distribution(stock), distribution(rust)
            # The controller converts integer nanoseconds to f64 milliseconds. Recover the
            # source precision before enforcing a strict 0.50 ms boundary and tail equality.
            saving_ns = statistics.median(round(a * 1_000_000) - round(b * 1_000_000)
                                          for a, b in zip(stock, rust))
            saving = saving_ns / 1_000_000
            passed = saving_ns > 500_000 and all(round(after[q] * 1_000_000) <= round(before[q] * 1_000_000)
                                                  for q in ("p95", "p99"))
            orders.append({"order": order, "stock": before, "rust": after, "paired_saving_ms": saving,
                           "passed": passed})
            pooled["stock"].extend(stock)
            pooled["rust"].extend(rust)
        result[cohort] = {"orders": orders, "pooled": {k: distribution(v) for k, v in pooled.items()},
                          "passes_both_orders": all(o["passed"] for o in orders)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new evidence directory")
    parser.add_argument("--profile", type=Path, help="staged native continuation profile with identities.json")
    parser.add_argument("--controller", type=Path, help="release controller recorded in the profile receipt")
    args = parser.parse_args()
    if bool(args.profile) != bool(args.controller):
        parser.error("provide both --profile and --controller to run a paced comparison")
    workload = read(WORKLOAD)
    clips = workload["clips"]
    if args.profile:
        controller = args.controller.resolve()
        profile = args.profile.resolve()
        model, launchers, registered = profile_assets(profile, controller, workload)
    out = args.output.resolve()
    out.mkdir(parents=True)
    wav_dir = out / "wavs"
    prepare(wav_dir, workload)
    paths = [str(wav_dir / (clip["id"] + ".wav")) for clip in clips]
    write(out / "orders.json", {"forward": paths, "reverse": paths[::-1], "workload_sha256": sha256(WORKLOAD)})
    if not args.profile:
        print(f"Verified {len(paths)} public WAVs in {wav_dir}")
        return
    visits = {}
    for label, arm in VISITS:
        reverse = label.startswith("2-")
        run_visit(out / label, arm, controller, model, launchers[arm], paths[::-1] if reverse else paths)
        visit = read_visit(out / label, arm, clips[::-1] if reverse else clips, launchers[arm], registered)
        visits[label] = visit
        write(out / label / "verified.json", visit)
    result = summarize(clips, visits)
    routes = {label: Counter(row["route"] for row in visit.values()) for label, visit in visits.items()}
    write(out / "summary.json", {"cohorts": result, "verified_routes": routes,
                                 "profile_receipt_sha256": sha256(profile / "identities.json"),
                                 "workload_sha256": sha256(WORKLOAD)})
    for cohort, stats in result.items():
        print(f"{cohort}: passes both orders = {stats['passes_both_orders']}")


if __name__ == "__main__":
    supervise_script()
    main()
