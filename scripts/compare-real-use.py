#!/usr/bin/env python3
"""Check a replay result against your own recent dictations of the same length.

    uv run --no-project scripts/compare-real-use.py RESULT.json
    uv run --no-project scripts/compare-real-use.py RESULT.json --since 2026-12-15
    uv run --no-project scripts/compare-real-use.py RESULT.json --all-builds

Reads a `benchmark-replay.py` result and Nemo's local log. Prints medians, the gap and sample
sizes, never a single dictation. Both sides end at formatted text, before the paste. Each warm
dictation of 5-15 s is compared with the three replayed clips closest to its length, at most
one second away. The gap is the median of those differences, real minus replay. Stops that
finished instantly ran no model, so the gap leaves them out and the shares count them.

Only the newest build in the log counts, because older ones may have run another engine. The
log does not name the engine, so check that the replayed one is the one this build contains.
"""

import argparse
from bisect import bisect_left
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

from replay_conditions import STALL_MS, instant

LOG = Path.home() / "Library/Application Support/Nemo/daemon.log"
MEASURES = {
    "Stop to text": ("stop_to_formatted_text_ms", "stop_to_text_ms"),
    "  encode": ("encode_ms", "encode_ms"),
    "  decode check": ("score_ms", "score_ms"),
    "  wait for the engine": ("pending_ms", "pending_ms"),
}
SHORTEST, LONGEST = 5, 15
NEAREST, REACH_SECONDS = 3, 1.0
# Fewer matches would say more about single dictations than about the benchmark.
MIN_MATCHES = 10


def load_telemetry():
    path = Path(__file__).with_name("telemetry-report.py")
    spec = importlib.util.spec_from_file_location("telemetry_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def newest_build(lines):
    """The build that logged last, even when it has no dictation to compare yet."""
    events, _ = load_telemetry().stamped_events(lines)
    return next((event["build"] for event in reversed(events) if event.get("build")), None)


def real_rows(lines, since, build=None):
    """Delivered warm dictations of 5-15 s that the current engine measured."""
    telemetry = load_telemetry()
    events, _ = telemetry.stamped_events(lines)
    rows = telemetry.dictation_rows([event for event in events if event["ts"] >= since])
    for row in rows:
        if "stop_to_dispatch_ms" in row and "delivery_ms" in row:
            # Older builds log only the paste. The two add up to it exactly where all three exist.
            row.setdefault("stop_to_formatted_text_ms", row["stop_to_dispatch_ms"] - row["delivery_ms"])
    return [row for row in rows
            if row["outcome"] == "delivered" and not row["cold"] and row.get("decision")
            and row.get("session_kind") not in ("setup", "dry_run")
            and SHORTEST <= row.get("audio_seconds", 0) <= LONGEST
            and (build is None or (row.get("build") or "").startswith(build))
            and all(row.get(real) is not None for real, _replay in MEASURES.values())]


def replay_rows(reports, arm, mac="all"):
    return [row for report in reports for row in (report.get(arm) or {}).get("rows", ())
            if SHORTEST <= row["audio_seconds"] <= LONGEST and mac in ("all", row.get("mac"))]


def matches(real, replay):
    """For each dictation its closest clips by length. Those without one in reach are left out."""
    clips = sorted(replay, key=lambda row: row["audio_seconds"])
    lengths = [row["audio_seconds"] for row in clips]
    pairs = []
    for row in real:
        seconds = row["audio_seconds"]
        at = bisect_left(lengths, seconds)
        near = sorted(clips[max(0, at - NEAREST):at + NEAREST], key=lambda clip: abs(clip["audio_seconds"] - seconds))
        near = [clip for clip in near[:NEAREST] if abs(clip["audio_seconds"] - seconds) <= REACH_SECONDS]
        if near:
            pairs.append((row, near))
    return pairs


def gap(pairs, real_field, replay_field):
    real = [row[real_field] for row, _near in pairs]
    replay = [median(clip[replay_field] for clip in near) for _row, near in pairs]
    return {"real_median": median(real), "replay_median": median(replay),
            "gap": median(a - b for a, b in zip(real, replay))}


def compare(real, replay, resamples=300, seed=42):
    all_real, all_replay = real, replay
    real, replay = ([row for row in rows if not instant(row)] for rows in (real, replay))
    pairs = matches(real, replay)
    if len(pairs) < MIN_MATCHES:
        raise ValueError(f"only {len(pairs)} dictations have a replayed clip of similar length. "
                         f"At least {MIN_MATCHES} are needed. Try an earlier --since, a longer replay or, "
                         "if older engines may count, --all-builds.")
    measures = {name: gap(pairs, *fields) for name, fields in MEASURES.items()}
    # Draw both sides again. Either could have been a lucky set.
    rng, spreads = random.Random(seed), {name: [] for name in MEASURES}
    for _ in range(resamples):
        drawn = matches(rng.choices(real, k=len(real)), rng.choices(replay, k=len(replay)))
        if drawn:
            for name, fields in MEASURES.items():
                spreads[name].append(gap(drawn, *fields)["gap"])
    result = {"matched_dictations": len(pairs), "dictations": len(real), "replayed_stops": len(replay),
              "replayed_clips": len({row["clip"] for row in replay})}
    for name, values in measures.items():
        spread = sorted(spreads[name])
        interval = [spread[int(0.025 * len(spread))], spread[math.ceil(0.975 * len(spread)) - 1]] if spread else None
        measures[name] = {**{key: round(value, 2) for key, value in values.items()},
                          "gap_ci95": [round(value, 2) for value in interval] if interval else None}
    share = lambda rows, test: round(sum(map(test, rows)) / len(rows), 4)
    return {**result, "measures": measures,
            "shares": {name: {"real": share(all_real, left), "replay": share(all_replay, right)} for name, left, right in (
                ("finished instantly", instant, instant),
                (f"over {STALL_MS:.0f} ms", lambda row: row["stop_to_formatted_text_ms"] > STALL_MS,
                 lambda row: row["stop_to_text_ms"] > STALL_MS),
                ("11 s or longer", *[lambda row: row["audio_seconds"] >= 11] * 2))}}


def render(result):
    lines = [f"{result['matched_dictations']} of {result['dictations']} real dictations since {result['since'][:10]} "
             f"({result['real_builds']}) matched by length to {result['replayed_stops']} replayed Stops "
             f"of {result['replayed_clips']} clips", "",
             f"{'median, ms':<24}{'real':>8}{'replay':>8}{'gap':>8}   95% interval"]
    for name, values in result["measures"].items():
        low, high = values["gap_ci95"] or (math.nan, math.nan)
        lines.append(f"{name:<24}{values['real_median']:>8.1f}{values['replay_median']:>8.1f}{values['gap']:>+8.1f}"
                     f"   {low:+.1f} to {high:+.1f}")
    lines += ["", f"{'share of Stops':<24}{'real':>8}{'replay':>8}"]
    lines += [f"{name:<24}{values['real']:>8.1%}{values['replay']:>8.1%}" for name, values in result["shares"].items()]
    notes = [f"Engine started from: {result['launch']}. Suite: {result['suite']}. Mac during replay: {result['mac']}."]
    notes += [f"Note: {note}" for note in result["notes"]]
    return "\n".join([*lines, "", *notes])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+", help="results of benchmark-replay.py, pooled")
    parser.add_argument("--arm", choices=("candidate", "baseline"), default="candidate")
    parser.add_argument("--mac", choices=("all", "quiet", "busy"), default="all", help="use only replayed Stops on such a Mac")
    parser.add_argument("--since", help="first UTC day or timestamp of real use (default: 7 days ago)")
    builds = parser.add_mutually_exclusive_group()
    builds.add_argument("--build", help="dictations of this build, by the start of its digest (default: the newest)")
    builds.add_argument("--all-builds", action="store_true", help="pool every build, older engines included")
    parser.add_argument("--log", type=Path, default=LOG)
    parser.add_argument("--output", type=Path, help="also write the aggregates as JSON")
    args = parser.parse_args(argv)
    since = args.since or (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%S")
    reports = [json.loads(path.read_text()) for path in args.results]
    if any(report.get("unpaced") for report in reports):
        parser.error("an unpaced result measures whole files, not Stop")
    with args.log.open(errors="replace") as log:
        lines = log.readlines()
    build = None if args.all_builds else args.build or newest_build(lines)
    real = real_rows(lines, since, build)
    replay = replay_rows(reports, args.arm, args.mac)
    try:
        result = compare(real, replay)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    launches = sorted({report.get("launch", "shell (before launches were recorded)") for report in reports})
    states = {row.get("mac", "unknown") for row in replay}
    notes = []
    if launches != ["app"]:
        notes.append("real engines are started by an app. A shell start runs them at a higher clock.")
    if result["replayed_stops"] < MIN_MATCHES:
        notes.append(f"only {result['replayed_stops']} replayed Stops ran the model. Replay more clips before quoting the gap.")
    if states - {"quiet"}:
        notes.append("the Mac was not quiet for every replayed Stop. --mac quiet leaves the others out.")
    builds = len({row.get("build") for row in real})
    if builds > 1:
        notes.append("real use pools several builds, so older engines may be part of the gap.")
    real_builds = f"{builds} builds" if builds > 1 else "one build" if args.build or args.all_builds else "newest build"
    result.update(since=since, builds=builds, real_builds=real_builds, launch=", ".join(launches),
                  suite=", ".join(sorted({report["suite"] for report in reports})), mac=", ".join(sorted(states)), notes=notes)
    print(render(result))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
