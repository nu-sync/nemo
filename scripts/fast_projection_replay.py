"""Paired packaged Fast replay. Each visit owns one helper and a private data directory."""

from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import tempfile
import time
import wave

import stop_workload
from speech_corpus import DEFAULT_CORPUS, distribution, sha256, word_errors


def cases(folder, retained, quick):
    workload, sources = stop_workload.load_workload()
    clips = stop_workload.prepare(DEFAULT_CORPUS, workload, sources, stop_workload.SUITES)
    if quick:
        clips = [clips[0], next(c for c in clips if c["suite"] == "short")]
    result = []
    for clip in clips:
        path = folder / (clip["id"] + ".wav")
        path.write_bytes(stop_workload.wav_bytes(clip["pcm"]))
        result.append((path, clip["suite"], clip["text"]))
    if retained:
        files = sorted(retained.glob("*.wav"))
        if not files:
            raise ValueError("No retained WAVs")
        for i, source in enumerate(files):
            path = folder / f"retained-{i}.wav"
            shutil.copyfile(source, path)
            result.append((path, "retained", None))
    return result


def usage(pid):
    # Darwin rusage_info_v6 includes a UUID followed by uint64 fields.
    data = (ctypes.c_uint64 * 58)()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 6, ctypes.byref(data)):
        return None
    return dict(energy_j=data[42] / 1e9, peak_bytes=data[30], footprint_bytes=data[9])


def events(path):
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            if line.startswith("{"):
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue  # A running helper may still be writing the last line.


def visit(binary, models, data, mode, inputs):
    data.mkdir()
    (data / "models").symlink_to(models, target_is_directory=True)
    env = dict(os.environ, NEMO_DATA_DIR=str(data), NEMO_APP_PATH=str(binary.parents[2]),
               NEMO_FAST_PROJECTION=mode)
    env.pop("NEMO_RUNTIME", None)
    visits = [inputs[0], *inputs]
    cmd = [binary, "transcribe", "--json", "--replay-captured-wav", *(p for p, _, _ in visits)]
    stdout, stderr = data / "answers", data / "events"
    selection = first = last = None
    power = subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0]
    with stdout.open("w") as out, stderr.open("w") as err, subprocess.Popen(
            cmd, cwd=data, env=env, stdout=out, stderr=err) as proc:
        try:
            while proc.poll() is None:
                if selection is None:
                    selection = next((e for e in events(data / "inference.log")
                                      if e.get("event") == "fast_projection"), None)
                    if selection and selection["selected"] != mode:
                        raise ValueError(f"Requested {mode}, got {selection}")
                if selection:
                    sample = usage(selection["helper_pid"])
                    if sample:
                        first = first or sample
                        last = sample
                time.sleep(.1)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if proc.returncode:
            raise RuntimeError(f"{mode} replay failed (exit {proc.returncode})")
    if not selection or not last:
        raise ValueError("Missing helper identity or resource samples")
    selections = [e for e in events(data / "inference.log") if e.get("event") == "fast_projection"]
    if selections != [selection] or selection["requested"] != mode:
        raise ValueError("Projection changed or the requested override was lost")
    if subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0] != power:
        raise ValueError("Power source changed")
    log = list(events(stderr))
    loads = [e for e in log if e.get("event") == "model_load"]
    if len(loads) != 1 or any(e.get("event") == "backend_demoted" for e in log):
        raise ValueError("Unexpected reload or engine fallback")
    timings = [e for e in log if e.get("event") == "transcription"]
    rows = []
    for (path, suite, ref), event, reply in zip(visits, timings, events(stdout), strict=True):
        if (Path(reply["file"]) != path or not event["success"] or not event["reused_model"]
                or event["runtime_profile"] != "nemo-fast"):
            raise ValueError("Invalid replay path")
        with wave.open(str(path)) as audio:
            seconds = audio.getnframes() / audio.getframerate()
        if event.get("nemo_fast_decision") not in ("words", "speaker", "score", "whole", "segmented"):
            raise ValueError("Unknown Fast ending decision")
        row = dict(clip=path.stem, suite=suite, audio_sha256=sha256(path), seconds=seconds,
                   finished_at=event["ts"],
                   ms=reply["stop_to_text_ms"], mode=event["nemo_fast_mode"],
                   decision=event["nemo_fast_decision"], preview_ms=event["preview_work_ms"],
                   pending_ms=event["pending_ms"], updates=event["preview_updates"])
        for key in ("text", "formatted"):
            row[key] = hashlib.sha256(reply[key].encode()).hexdigest()
        if ref:
            row.update(word_errors(ref, reply["text"]))
        rows.append(row)
    warmup, *rows = rows
    if not any(r["mode"] == "streamed" for r in rows):
        raise ValueError("No streamed results")
    summary = {}
    for suite in sorted({r["suite"] for r in rows}):
        group = [r for r in rows if r["suite"] == suite]
        summary[suite] = {field: distribution([r[field] for r in group])
                          for field in ("ms", "pending_ms", "preview_ms")}
        summary[suite]["decisions"] = dict(Counter(r["decision"] for r in group))
        if suite != "retained":
            summary[suite]["wer"] = sum(r["errors"] for r in group) / sum(r["reference_words"] for r in group)
    return dict(selection=selection, power=power, load_ms=loads[0]["load_ms"],
                peak_bytes=last["peak_bytes"], ready_bytes=first["footprint_bytes"],
                sampled_replay_j=last["energy_j"] - first["energy_j"],
                warmup=warmup, rows=rows, summary=summary)


def paired(control, candidate):
    """Bootstrap recordings together across visits, preserving the order pairs."""
    if len(control) != len(candidate):
        raise ValueError("Unbalanced visits")
    pairs = []
    for left, right in zip(control, candidate, strict=True):
        a = [r for r in left["rows"] if r["suite"] == "typical"]
        b = [r for r in right["rows"] if r["suite"] == "typical"]
        if not a or [r["audio_sha256"] for r in a] != [r["audio_sha256"] for r in b]:
            raise ValueError("Unpaired typical recordings")
        pairs.append(list(zip(a, b)))

    def delta(indices):
        draws = [visit[i] for visit in pairs for i in indices]
        before = distribution([a["ms"] for a, _ in draws])
        after = distribution([b["ms"] for _, b in draws])
        return {p: after[p] - before[p] for p in ("p50", "p95", "p99")}

    indices = range(len(pairs[0]))
    observed = delta(indices)
    rng = random.Random(2718)
    samples = [delta(rng.choices(indices, k=len(indices))) for _ in range(10000)]
    result = {}
    for p, change in observed.items():
        values = sorted(s[p] for s in samples)
        result[p] = dict(delta_ms=change, ci95_ms=[values[249], values[9749]])
    return result


def comparisons(visits):
    groups = {}
    for visit_result in visits:
        mode = visit_result["selection"]["selected"]
        groups.setdefault(mode, []).append(visit_result)
    result = {}
    for mode, group in groups.items():
        if len(group) == 2:
            result[f"{mode}_repeat"] = paired(group[:1], group[1:])
        if mode != "packed" and len(groups.get("packed", [])) == len(group):
            result[f"{mode}_minus_packed"] = paired(groups["packed"], group)
    return result


def run(args, binary):
    runtime = binary.parents[1] / "Resources/runtime"
    sources = [runtime / "nemo-fast.py.lock", *sorted((runtime / "nemo_fast").glob("*.py"))]
    report = dict(binary_sha256=sha256(binary), helper_sha256={p.name: sha256(p) for p in sources},
                  complete=False, visits=[])
    with args.output.open("x") as out, tempfile.TemporaryDirectory() as directory:
        def save():
            out.seek(0)
            json.dump(report, out, indent=2)
            out.truncate()
            out.flush()
        save()
        folder = Path(directory)
        inputs = cases(folder, args.retained, args.quick)
        for i, mode in enumerate(args.projections):
            print(f"Visit {i+1}: {mode}, {len(inputs)} recordings", flush=True)
            try:
                result = visit(binary, args.models.resolve(strict=True), folder / str(i), mode, inputs)
            except Exception as exc:
                report["failed_visit"] = dict(index=i, mode=mode, error=str(exc))
                save()
                raise
            if report["visits"] and result["power"] != report["visits"][0]["power"]:
                raise ValueError("Power source differs across visits")
            report["visits"].append(result)
            pairs = list(zip(report["visits"][0]["rows"], result["rows"], strict=True))
            if any(a["audio_sha256"] != b["audio_sha256"] for a, b in pairs):
                raise ValueError("Changed audio")
            result["matches_first"] = {key: sum(a[key] == b[key] for a, b in pairs)
                                       for key in ("text", "formatted")}
            save()
            print(result["summary"]["typical"]["ms"], result["matches_first"], flush=True)
        report["typical_comparisons"] = comparisons(report["visits"])
        report["complete"] = True
        save()
