#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Cut the Stop workload from the frozen speech corpus: clips sized like real dictations.

A dictation ends where the speaker pauses, so every clip starts and ends inside a pause of
a corpus recording, or at the recording's first or last frame. Clip lengths are quantiles
of real recording lengths, which puts Stop at realistic distances from the recording
previews. Nothing is recorded or played.

    uv run scripts/stop_workload.py              # verify the workload
    uv run --no-project scripts/telemetry-report.py --rows | \\
        uv run scripts/stop_workload.py targets  # lengths from real use
    uv run scripts/stop_workload.py build        # choose the clips again
"""

import argparse
import array
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from speech_corpus import DEFAULT_CORPUS, SAMPLE_RATE, load_corpus, local_file, prepare_audio

WORKLOAD = "stop-workload.json"
CAPTURE_RATE = 48000
SCALE = CAPTURE_RATE // SAMPLE_RATE
# Recording lengths in seconds, and how many clips stand for each range.
SUITES = {"typical": (5, 15, 24), "short": (1, 5, 8), "long": (15, 30, 6)}
WINDOW = SAMPLE_RATE // 100
QUIET = 0.004  # the level the daemon counts as a pause, src/audio.rs
MIN_PAUSE = SAMPLE_RATE * 15 // 100
MARGIN = SAMPLE_RATE // 50  # keep a cut this far from the neighbouring speech
# Shortest, preferred and longest silence kept before the first word and after the last,
# for a cut inside a pause. A clip at a recording's edge keeps what is there: its
# `lead_seconds` or `tail_seconds` is 0.0.
LEAD = tuple(round(seconds * SAMPLE_RATE) for seconds in (0.05, 0.15, 0.30))
TAIL = tuple(round(seconds * SAMPLE_RATE) for seconds in (0.10, 0.30, 0.80))


def quiet_runs(pcm):
    """(start, end) frames of each pause. Silence that reaches the end counts at any length."""
    limit = (QUIET * 32768) ** 2 * WINDOW
    runs, start = [], None
    for index in range(0, len(pcm) - WINDOW + 1, WINDOW):
        if sum(value * value for value in pcm[index:index + WINDOW]) < limit:
            start = index if start is None else start
            continue
        if start is not None and index - start >= MIN_PAUSE:
            runs.append((start, index))
        start = None
    if start is not None:
        runs.append((start, len(pcm)))
    return runs


def openings(frames, runs):
    """Where a clip may start: (earliest, latest, first speech frame)."""
    result = [] if runs and runs[0][0] == 0 else [(0, 0, 0)]
    for start, end in runs:
        earliest = max(start + MARGIN if start else 0, end - LEAD[2])
        if end < frames and earliest <= end - LEAD[0]:
            result.append((earliest, end - LEAD[0], end))
    return result


def closings(frames, runs):
    """Where a clip may end: (earliest, latest, last speech frame)."""
    result = [] if runs and runs[-1][1] == frames else [(frames, frames, frames)]
    for start, end in runs:
        latest = min(frames if end == frames else end - MARGIN, start + TAIL[2])
        if start and start + TAIL[0] <= latest:
            result.append((start + TAIL[0], latest, start))
    return result


def choose(recordings, targets):
    """One clip per target length, spread over the recordings, overlapping only when forced.

    `recordings` maps a fixture id to (frames, pauses). Returns clips in target order.
    """
    chosen, uses = {}, Counter()
    for index in sorted(range(len(targets)), key=lambda index: -targets[index]):
        length, best = round(targets[index] * SAMPLE_RATE), None
        for name, (frames, runs) in sorted(recordings.items()):
            taken = [clip for clip in chosen.values() if clip["fixture"] == name]

            def shared(start):
                return sum(max(0, min(start + length, clip["end_frame"]) - max(start, clip["start_frame"]))
                           for clip in taken)

            for open_from, open_to, onset in openings(frames, runs):
                for close_from, close_to, offset in closings(frames, runs):
                    earliest, latest = max(open_from, close_from - length), min(open_to, close_to - length)
                    if offset <= onset or earliest > latest:
                        continue
                    preferred = min(max(onset - LEAD[1], earliest), latest)
                    starts = [preferred]
                    if shared(preferred):
                        # The same pauses may still fit beside a clip already taken.
                        starts += [edge for clip in taken
                                   for edge in (clip["end_frame"], clip["start_frame"] - length)
                                   if earliest <= edge <= latest]
                    for start in starts:
                        key = (shared(start), start != preferred, uses[name],
                               abs(start + length - offset - TAIL[1]), name, start)
                        if best is None or key < best[0]:
                            best = key, {"fixture": name, "start_frame": start, "end_frame": start + length,
                                         "seconds": length / SAMPLE_RATE,
                                         "lead_seconds": (onset - start) / SAMPLE_RATE,
                                         "tail_seconds": (start + length - offset) / SAMPLE_RATE}
        if best is None:
            raise ValueError(f"no pause-to-pause clip of {targets[index]} s in the corpus")
        chosen[index] = best[1]
        uses[best[1]["fixture"]] += 1
    return [chosen[index] for index in range(len(targets))]


def quantile_targets(lengths, clips):
    """`clips` lengths at evenly spaced quantiles, so the clips are sized like `lengths`."""
    lengths = sorted(lengths)
    return [round(lengths[int((index + .5) / clips * len(lengths))], 2) for index in range(clips)]


def captured(pcm):
    """The samples Nemo sends for this audio.

    Nemo keeps a recording as floats (`value / 32768` in src/replay.rs) and writes
    `(float * 32767) as i16` (`wav` in src/audio.rs), which moves every nonzero sample one
    step toward zero.
    """
    return array.array("h", [value - (value > 0) + (value < 0) for value in pcm])


def wav_bytes(pcm, rate=CAPTURE_RATE):
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "NONE"))
        audio.writeframes(pcm)
    return output.getvalue()


def recording_replay_wav(clip):
    """Original 48 kHz PCM for nemo transcribe --replay-recording, which performs capture conversion."""
    if "source" not in clip:
        raise ValueError("recording replay needs the original source PCM from prepare(..., cache=None)")
    return wav_bytes(clip["source"])


def read_pcm(path, rate):
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, rate):
            raise ValueError(f"expected mono {rate} Hz PCM16: {path}")
        return array.array("h", audio.readframes(audio.getnframes()))


def capture_recordings(root, fixtures, destination):
    """Each fixture as the 48 kHz mono PCM16 a microphone would have delivered."""
    result = {}
    for fixture in fixtures:
        path = destination / f"{fixture['id']}-48k.wav"
        subprocess.run(["/usr/bin/afconvert", str(local_file(root, fixture["audio"])), str(path),
                        "-f", "WAVE", "-d", f"LEI16@{CAPTURE_RATE}", "-c", "1"],
                       check=True, capture_output=True, timeout=60)
        result[fixture["id"]] = read_pcm(path, CAPTURE_RATE)
        path.unlink()
        if len(result[fixture["id"]]) != fixture["frames"] * SCALE:
            raise ValueError(f"48 kHz decode has an unexpected length: {fixture['id']}")
    return result


def clip_source(recording, clip):
    """One clip's 48 kHz samples, as a microphone would have delivered them."""
    return recording[clip["start_frame"] * SCALE:clip["end_frame"] * SCALE]


def clip_capture(recording, clip):
    """The 48 kHz PCM bytes of one clip, as Nemo would send them."""
    return captured(clip_source(recording, clip)).tobytes()


def load_workload(root=DEFAULT_CORPUS, path=None):
    """The workload and the corpus fixtures it cuts from, with every clip's bounds checked."""
    root = Path(root)
    fixtures = {fixture["id"]: fixture for fixture in load_corpus(root)["fixtures"]}
    workload = json.loads((Path(path) if path is not None else root / WORKLOAD).read_text())
    if workload.get("schema_version") != 1 or not workload.get("clips"):
        raise ValueError("unsupported or empty Stop workload")
    ids = set()
    for clip in workload["clips"]:
        fixture = fixtures.get(clip["fixture"])
        if clip["id"] in ids or clip["suite"] not in SUITES or fixture is None:
            raise ValueError(f"invalid clip: {clip['id']}")
        ids.add(clip["id"])
        if not 0 <= clip["start_frame"] < clip["end_frame"] <= fixture["frames"]:
            raise ValueError(f"clip lies outside its recording: {clip['id']}")
    return workload, fixtures


def prepare(root, workload, fixtures, suites, cache=None):
    """The chosen suites' clips, checked against the manifest.

    "pcm" is what Nemo sends for the clip, and "source" is the recording to replay through
    Nemo itself, which applies the same conversion. Decoding takes seconds, so with a
    `cache` directory the "pcm" of every clip is kept there and read back next time. Clips
    read back have no "source".
    """
    clips = [dict(clip) for clip in workload["clips"] if clip["suite"] in suites]
    if cache is not None:
        try:
            for clip in clips:
                clip["pcm"] = (cache / f"{clip['capture_sha256']}.pcm").read_bytes()
                if hashlib.sha256(clip["pcm"]).hexdigest() != clip["capture_sha256"]:
                    raise ValueError(clip["id"])
            return clips
        except (OSError, ValueError):
            pass  # absent or damaged: decode everything again
    with tempfile.TemporaryDirectory(prefix="nemo-stop-workload-") as directory:
        recordings = capture_recordings(
            root, [fixtures[name] for name in sorted({clip["fixture"] for clip in clips})], Path(directory))
    for clip in clips:
        clip["source"] = clip_source(recordings[clip["fixture"]], clip).tobytes()
        clip["pcm"] = clip_capture(recordings[clip["fixture"]], clip)
        if hashlib.sha256(clip["pcm"]).hexdigest() != clip["capture_sha256"]:
            raise ValueError(f"{clip['id']} decodes to different audio than the workload records. "
                             "Run `stop_workload.py build`, then accept new transcripts.")
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        for clip in clips:
            (cache / f"{clip['capture_sha256']}.pcm").write_bytes(clip["pcm"])
    return clips


def build(root, suites):
    """Choose every clip again. A clip keeps its accepted transcript only if its audio is unchanged."""
    root = Path(root)
    corpus = load_corpus(root)
    fixtures = {fixture["id"]: fixture for fixture in corpus["fixtures"]}
    with tempfile.TemporaryDirectory(prefix="nemo-stop-workload-") as directory:
        paths = prepare_audio(root, corpus["fixtures"], Path(directory))
        pauses = {name: quiet_runs(read_pcm(path, SAMPLE_RATE)) for name, path in paths.items()}
        recordings = capture_recordings(root, corpus["fixtures"], Path(directory))
    accepted = {}
    if (root / WORKLOAD).is_file():
        accepted = {clip["capture_sha256"]: clip.get("text")
                    for clip in json.loads((root / WORKLOAD).read_text()).get("clips", [])}
    # One selection for every suite, so clips of different suites do not share audio either.
    order = [(suite, target) for suite, settings in suites.items() for target in settings["targets"]]
    cut = choose({name: (fixtures[name]["frames"], runs) for name, runs in pauses.items()},
                 [target for _suite, target in order])
    clips = []
    for suite in suites:
        mine = sorted((clip for (owner, _target), clip in zip(order, cut) if owner == suite),
                      key=lambda clip: clip["seconds"])
        for rank, clip in enumerate(mine, 1):
            digest = hashlib.sha256(clip_capture(recordings[clip["fixture"]], clip)).hexdigest()
            clips.append({"id": f"{suite}-{rank:02d}-{fixtures[clip['fixture']]['topic']}", "suite": suite,
                          **clip, "capture_sha256": digest, "text": accepted.get(digest)})
    for index, clip in enumerate(clips):
        for other in clips[index + 1:]:
            if (clip["fixture"] == other["fixture"] and clip["start_frame"] < other["end_frame"]
                    and other["start_frame"] < clip["end_frame"]):
                raise ValueError(f"{clip['id']} and {other['id']} would share audio: "
                                 "the corpus has too few pauses for these lengths")
    return {"schema_version": 1, "corpus_id": corpus["corpus_id"], "suites": suites, "clips": clips}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", nargs="?", choices=("check", "build", "targets"), default="check")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--targets", type=Path, help="build: lengths written by the targets action")
    args = parser.parse_args()
    if args.action == "targets":
        lengths = [row["audio_seconds"] for row in map(json.loads, filter(str.strip, sys.stdin))
                   if row.get("outcome") == "delivered" and row.get("audio_seconds")]
        suites = {}
        for suite, (shortest, longest, clips) in SUITES.items():
            band = [length for length in lengths if shortest <= length < longest]
            if len(band) < clips:
                parser.error(f"only {len(band)} recordings of {shortest}-{longest} s; {clips} are needed")
            suites[suite] = {"seconds": [shortest, longest], "recordings": len(band),
                             "targets": quantile_targets(band, clips)}
        print(json.dumps(suites, indent=2))
        return 0
    if args.action == "build":
        source = args.targets or args.corpus / WORKLOAD
        suites = json.loads(source.read_text())
        workload = build(args.corpus, suites.get("suites", suites))
        (args.corpus / WORKLOAD).write_text(json.dumps(workload, indent=2) + "\n")
    workload, fixtures = load_workload(args.corpus)
    for clip in prepare(args.corpus, workload, fixtures, SUITES):
        state = "transcript accepted" if clip["text"] else "no accepted transcript"
        print(f"{clip['id']}: {clip['seconds']:.2f} s of {clip['fixture']}, audio verified, {state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
