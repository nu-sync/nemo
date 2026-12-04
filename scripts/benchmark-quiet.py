"""Paired, paced Nemo Fast pause tests. Use the locked nemo-fast.py interpreter."""

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

from frontier_budget import supervise_script

ROOT = Path(__file__).resolve().parents[1]
RATE = 48000
CLOCK = time.perf_counter


def energy():
    # macOS sys/resource.h, rusage_info_v6. Process accounting, not battery draw.
    usage = (ctypes.c_uint64 * 58)()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 6, ctypes.byref(usage)):
        raise RuntimeError("Cannot read process energy")
    return usage[42] / 1e9


def sample(seconds):
    import numpy as np

    folder = ROOT / "benchmarks/speech"
    path = next((folder / "audio").glob(f"{seconds:03}s-*.flac"))
    pcm = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    )
    return np.frombuffer(pcm, "<i2"), (folder / "text" / (path.stem + ".txt")).read_text().strip()


def fixture(name):
    import numpy as np

    speech, text = sample(5)
    gap = 0
    resume = False
    noise = False
    extra = None
    if name.startswith("tail"):
        gap = float(name[4:])
        if not math.isfinite(gap) or gap < 0 or not (gap * 20).is_integer():
            raise ValueError("Use a nonnegative pause in 50 ms steps")
    elif name in ("garden", "project"):
        speech, text = sample(10 if name == "garden" else 30)
        gap = 5
    elif name == "mid-sentence":
        full, text = sample(20)
        speech, extra = full[: 10 * RATE], full[10 * RATE :]
        gap, resume = 5, True
    elif name == "leading":
        extra = speech
        speech = speech[:0]
        gap, resume = 5, True
    elif name == "continuous":
        speech, text = sample(10)
    elif name in ("resume", "soft-resume", "noise-resume", "late"):
        gap = 5
        resume = True
        noise = name == "noise-resume"
    elif name in ("noise", "soft"):
        gap = 5
        noise = name == "noise"
        if name == "soft":
            speech = np.rint(speech / 16).astype("<i2")
    elif name in ("silent", "room"):
        speech, text, gap = speech[:0], "", 5
        noise = name == "room"
    else:
        raise ValueError(name)
    start = len(speech) / RATE
    audio = np.concatenate([speech, np.zeros(round(gap * RATE), dtype="<i2")])
    if resume:
        if extra is None:
            extra, words = sample(1 if name == "late" else 5)
            text += " " + words
        if name == "soft-resume":
            extra = np.rint(extra / 16)
        audio = np.concatenate([audio, extra])
    if noise:
        audio = np.rint(audio.astype(float) + np.random.default_rng(17).normal(0, 104, len(audio)))
    pcm = np.clip(audio, -32768, 32767).astype("<i2").tobytes()
    return pcm, text, start, start + gap, resume


def errors(ref, result):
    def words(s):
        return re.findall(r"[^\W_]+(?:'[^\W_]+)*", s.casefold().replace("’", "'"))

    actual = words(result)
    row = list(range(len(actual) + 1))
    for i, expected in enumerate(words(ref), 1):
        nxt = [i]
        for j, word in enumerate(actual, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (expected != word)))
        row = nxt
    return row[-1], len(words(ref))


def run(engine, case, arm, data, jobs):
    pcm, ref, begin, end, resume = data
    engine.quiet_previews = arm != "control"
    engine.start(RATE, show_draft=True)
    jobs.clear()
    lag = 0
    draft = ""
    resumed = None
    last_busy = None
    quiet_spinner = 0
    push_ms = 0
    wall_start = time.time()
    initial = left = right = energy()
    start = CLOCK()
    for offset in range(0, len(pcm), RATE // 10):
        chunk = pcm[offset : offset + RATE // 10]
        t = (offset + len(chunk)) / (2 * RATE)
        time.sleep(max(0, start + t - CLOCK()))
        if t == begin:
            left = energy()
        if t == end:
            right = energy()
        before = CLOCK()
        lag = max(lag, before - start - t)
        engine.push_audio(chunk)
        push_ms += (CLOCK() - before) * 1000
        current, busy = engine.draft()
        if busy:
            last_busy = t
        if begin + 1.5 < t <= end and last_busy is not None and t - last_busy < 0.6:
            quiet_spinner += 1
        if resume and t > end and current != draft and resumed is None:
            resumed = round((t - end) * 1000)
        draft = current
    stop = CLOCK()
    result = engine.submit_finish(pcm, RATE).result()
    latency = (CLOCK() - stop) * 1000
    total_j = energy() - initial
    work = sum(max(0, min(b, start + end) - max(a, start + begin)) for a, b, _ in jobs)
    err, words = errors(ref, result.text)
    return {
        "case": case,
        "arm": arm,
        "started": wall_start,
        "ended": time.time(),
        "seconds": t,
        "pause": end - begin,
        "pause_j": round(right - left, 4),
        "total_j": round(total_j, 4),
        "pause_ms": round(work * 1000, 2),
        "push_ms": round(push_ms, 2),
        "stop_ms": round(latency, 2),
        "lag_ms": round(lag * 1000, 2),
        "resume_ms": resumed,
        "spinner_samples": quiet_spinner,
        "errors": err,
        "words": words,
        "exact": result.text.strip() == ref,
        "text_sha": hashlib.sha256(result.text.encode()).hexdigest(),
        "pcm_sha": hashlib.sha256(pcm).hexdigest(),
        "decision": result.decision,
        "mode": result.mode,
        "stages": result.stages_ms,
        "jobs": [(ms, round((b - a) * 1000, 2)) for a, b, ms in jobs],
    }


def summarize(rows):
    if not rows or len(rows) % 2:
        raise ValueError("Expected complete control and quiet pairs")
    pairs = list(zip(rows[::2], rows[1::2]))
    for a, b in pairs:
        if a["pcm_sha"] != b["pcm_sha"] or {a["arm"], b["arm"]} != {"control", "quiet"}:
            raise ValueError("Unpaired fixtures")
    report = {
        "pairs": len(pairs),
        "changed_transcripts": [a["case"] for a, b in pairs if a["text_sha"] != b["text_sha"]],
    }
    for arm in ("control", "quiet"):
        selected = [r for r in rows if r["arm"] == arm]
        # Zero-reference inputs measure false positives separately. Keep them
        # visible without mixing their latency or insertions into speech WER.
        report[arm + "_no_speech"] = [
            {
                "unexpected_text": not r["exact"],
                **{k: r[k] for k in ("case", "errors", "stop_ms", "pause_ms", "pause_j")},
            }
            for r in selected
            if not r["words"]
        ]
        selected = [r for r in selected if r["words"]]
        if not selected:
            continue
        pauses = [r for r in selected if r["pause"] >= 2]
        times = sorted(r["stop_ms"] for r in selected)
        report[arm] = {
            "stop_median_ms": statistics.median(times),
            "stop_p95_ms": times[math.ceil(0.95 * len(times)) - 1],
            "stop_p99_ms": times[math.ceil(0.99 * len(times)) - 1],
            "errors": sum(r["errors"] for r in selected),
            "words": sum(r["words"] for r in selected),
            "pauses_ge_2s": len(pauses),
            "pause_work_ms": sum(r["pause_ms"] for r in pauses),
            "pause_process_j": sum(r["pause_j"] for r in pauses),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000")
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from nemo_fast import Engine

    fixtures = {name: fixture(name) for name in args.cases}
    with args.output.open("x") as log:
        print("Loading", flush=True)
        engine = Engine.from_model_path(args.model)
        try:
            print("Warming", flush=True)
            engine.warm()
            print("Ready", flush=True)
            jobs = []
            update = engine._update

            def timed(recording, pcm, ms, conversion):
                start = CLOCK()
                try:
                    return update(recording, pcm, ms, conversion)
                finally:
                    jobs.append((start, CLOCK(), -ms if conversion else ms))

            engine._update = timed
            rows = []
            for i, case in enumerate(args.cases):
                arms = ["control", "quiet"]
                if bool(i % 2) != args.reverse:
                    arms.reverse()
                for arm in arms:
                    row = run(engine, case, arm, fixtures[case], jobs)
                    rows.append(row)
                    print(json.dumps(row), file=log, flush=True)
                    print(
                        *(
                            row[k]
                            for k in (
                                "case",
                                "arm",
                                "pause_ms",
                                "stop_ms",
                                "errors",
                                "decision",
                                "resume_ms",
                                "spinner_samples",
                            )
                        ),
                        flush=True,
                    )
            print(json.dumps(summarize(rows)), flush=True)
        finally:
            engine.close()


if __name__ == "__main__":
    supervise_script()
    main()
