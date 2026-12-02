#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Time the final request after Stop on dictation-sized clips: silent, and done in minutes.

Each clip's final request is sent with the hint its recording previews would have left.
The benchmark compares a candidate helper with a baseline on the same clips and fails
when a transcript differs from the accepted one. It has two paces:

- Warm, the default: requests follow each other with no idle wait, and each helper gets
  `--budget` seconds from launch to last sample. This is the pace for trying changes. It
  cannot see anything that depends on how long the GPU sat idle, and its requests are
  faster than real dictation's. Clips and preview hints are kept between runs.
- `--real-time`: replays what the helper sees from the last preview to Stop as it happens:
  the preview request, the idle wait, then the final request with whichever hint was
  ready. This is the number that counts against the Stop-to-paste goal, and the run that
  confirms a change before it is kept.

No microphone, speaker, clipboard or keystroke is used. The helper under test is started
from its launcher, in the app's local-only sandbox, and stopped afterwards. The installed
app keeps running. A run refuses to start on battery power or a busy machine. Once
started it waits while the app dictates or other work needs the machine, and repeats a
sample that such work disturbed.

    uv run scripts/benchmark-stop.py --candidate installed --save-reference   # once, 15 s
    uv run scripts/benchmark-stop.py --reference                              # each change, 15 s
    uv run scripts/benchmark-stop.py --baseline installed                     # both loaded now, 30 s
    uv run --no-project scripts/frontier_budget.py checkpoint --reason qualification --seconds 900 -- \
      uv run scripts/benchmark-stop.py --baseline installed --real-time       # before keeping it

Limits. It times the helper's request, not the whole path: building the recording and
pasting are outside it, and `--outside-request-ms` is their measured share of the goal.
It sends the GPU hold the daemon asks for when a recording starts and after each preview,
but not the one at a pause in speech. A clip whose length
equals a preview time is replayed without that preview, as `nemo transcribe
--replay-recording` does. `--calibrate` checks this replay against that command.
"""

import argparse
import ctypes
from datetime import datetime, timezone
from functools import partial
import hashlib
import http.client
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import shlex
import signal
import socket
from statistics import median
import subprocess
import sys
import threading
import time

import gpu_state
from frontier_budget import supervise_script
from speech_corpus import DEFAULT_CORPUS, distribution
from stop_workload import CAPTURE_RATE, SUITES, WORKLOAD, load_workload, prepare, recording_replay_wav, wav_bytes

ROOT = Path(__file__).resolve().parents[1]
# The daemon's recording previews and what it does with them: src/audio.rs, src/backend.rs.
PREVIEW_SECONDS = (*range(2, 17), 18, 24)
PREVIEW_TIMEOUT = 3
# What the daemon asks of the helper after a preview, a pause and the start of a recording:
# keep the GPU at speed this long, or until the next request. Mirrors GPU_HOLD_MS.
HOLD_MS = 2500
# How the daemon starts the helper: src/network.rs.
HELPER_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
SANDBOX = ROOT / "scripts/local-only.sb"
IDENTITY_FILES = ("mlx-runner.sh", "mlx-serve.py", "mlx-serve.py.lock", "nemo_mtp.py", "nemo_registers.py", "nemo_native_verifier.py",
                  "nemo_prefix.py", "nemo_prefix_storage.py", "nemo_prepare_prompt_banks.py")
PERCENTILES = ("p50", "p95", "p99")
JUDGED = ("total", *PERCENTILES)
MEASURES = (("typical", "Typical clip"), ("total", "Total time"), *((name, name) for name in PERCENTILES))
FEWEST_CLIPS = 6  # below this the interval covers far less than 95%
# A change must exceed this many times the spread between one helper's own rounds. That
# spread is a single draw of the noise, so a change equal to it is still likely chance.
NOISE_MARGIN = 2
NOISE_FLOOR = .005  # two passes can agree by luck, so no run claims to resolve less than twice this
AGREE = .03  # warm passes within this of a load's fastest are its true speed; slower ones were disturbed
# A warm pass counts when the GPU spent this share of its working time in its fastest state.
# Sustained load makes macOS cap the GPU's frequency after about 15 seconds: a capped pass
# held the fastest state for 8-57% of the time and ran 3-10% slower, an uncapped one 97-99%.
TOP_SPEED = .90
COOL_SECONDS = 15  # the first rest after a capped pass; each later one in a load is twice as long
REST_LIMIT = 20  # between warm loads the machine rests as long as the last load's passes took, up to this
MACHINE_SHIFT = .25  # the probe repeats within 3% on a free machine and doubles beside sustained GPU work
STALE_MINUTES = 30  # a saved reference older than this is from a different machine state


def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guards = load_script("profile-mlx-stages")


def processor_ticks():
    """Total and idle processor ticks since boot, summed over every core."""
    info, count = (ctypes.c_uint * 4)(), ctypes.c_uint(4)
    libc = ctypes.CDLL(None)
    libc.mach_host_self.restype = ctypes.c_uint
    if libc.host_statistics(libc.mach_host_self(), 3, info, ctypes.byref(count)):  # HOST_CPU_LOAD_INFO
        raise OSError("the kernel did not report processor load")
    return sum(info), info[2]


def processor_busy(before, after):
    """The share of all processor time between two readings that was not idle."""
    total = (after[0] - before[0]) & 0xFFFFFFFF
    return 1 - ((after[1] - before[1]) & 0xFFFFFFFF) / total if total else 0.0


def gpu_busy():
    """The GPU's utilisation right now, in percent. None when the driver does not report it."""
    listing = subprocess.run(["/usr/sbin/ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
                             capture_output=True, text=True).stdout
    match = re.search(r'"Device Utilization %"=(\d+)', listing)
    return int(match.group(1)) if match else None


# A fixed GPU job, timed in a process of its own: how fast the machine is, whatever helper is loaded.
PROBE = """
import time
import mlx.core as mx
a = mx.random.normal((2048, 2048)).astype(mx.bfloat16)
b = mx.random.normal((2048, 2048)).astype(mx.bfloat16)
big = mx.random.normal((1 << 26,))
mx.eval(a, b, big)
for _ in range(5):
    mx.eval(mx.matmul(a, b), mx.sum(big))
times = []
for _ in range(40):
    started = time.perf_counter()
    mx.eval(mx.matmul(a, b), mx.sum(big))
    times.append(time.perf_counter() - started)
print(sorted(times)[4] * 1000)  # a low quantile: one redraw must not move it
"""


def probe_python():
    """The interpreter of this checkout's helper environment, which has MLX. None when it is not set up."""
    try:
        found = subprocess.run(["uv", "python", "find", "--offline", "--script", str(ROOT / "scripts/mlx-serve.py")],
                               capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return found.stdout.strip() if found.returncode == 0 and found.stdout.strip() else None


def machine_speed(python):
    """Milliseconds the fixed GPU job takes right now, or None when it could not run.

    Sustained GPU work in another process, or a machine that is throttling, raises it. Two
    measurements taken at different machine speeds cannot be compared.
    """
    if python is None:
        return None
    try:
        return float(subprocess.run([python, "-c", PROBE], capture_output=True, text=True, timeout=30).stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def calm(live, args, wait=600):
    """Wait until nothing else needs the machine, then return what must stay unchanged.

    The helper under test must be idle: the GPU reading falls within 0.1 s of its last
    request. One high GPU reading is a redraw; two in a row are other GPU work.
    """
    deadline = time.monotonic() + wait
    while True:
        reason = None
        try:
            before = guards.quiet(live, args.competitor)
        except RuntimeError as error:
            reason = str(error).rstrip(".")
            if "AC power" in reason:
                raise RuntimeError(reason + ".") from None  # waiting will not plug the charger in
            if reason.startswith("Dictation is busy"):
                reason = "Nemo is dictating"
        if reason is None:
            started = processor_ticks()
            time.sleep(.15)
            share = processor_busy(started, processor_ticks())
            if share > args.max_processor_busy:
                reason = f"The processors are {100 * share:.0f}% busy with other work"
            elif (gpu_busy() or 0) > args.max_gpu_busy:
                time.sleep(.1)
                if (gpu_busy() or 0) > args.max_gpu_busy:
                    reason = "Another process is using the GPU"
            elif (gpu_state.thermal_level() or 0) > 0:
                reason = "The machine is hot and macOS is slowing it down"
        if reason is None:
            return before
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{reason}. Run the benchmark again when the machine is free.")
        time.sleep(2)


def gpu_trouble(top_share, neighbours, seconds, most_other):
    """Why the GPU's own readings rule out a warm pass of `seconds`: a kind and a reason, or None.

    "capped" is a GPU that left its fastest state, and resting cures it. "shared" is other
    processes' GPU time, from `gpu_state.others`, above `most_other` of the pass.
    """
    if top_share is not None and top_share < TOP_SPEED:
        return "capped", f"the GPU spent {100 * (1 - top_share):.0f}% of it below its fastest state"
    other = sum(ms for _name, ms in neighbours)
    if other > most_other * seconds * 1000:
        return "shared", (f"{neighbours[0][0]}{' and others' if len(neighbours) > 1 else ''} "
                          f"used the GPU for {other:.0f} ms")
    return None


def cool(earlier):
    """Rest after a capped pass, twice as long for each one this load has already had.

    A short burst of requests does not tell whether the cap has lifted: after a 15-second
    rest two requests ran at full speed and the pass that followed was capped for 88% of
    its time. So the rest is a fixed 15, 30 and then 60 seconds, and the next pass is judged.
    """
    seconds = COOL_SECONDS * 2 ** earlier
    time.sleep(seconds)
    return seconds


def token_limit(seconds):
    return 80 if seconds == 24 else 64


def publish(published, seconds, tokens):
    """Keep a finished preview the way the daemon does (`RecordingPreview::publish`)."""
    if not tokens or len(tokens) > token_limit(seconds):
        return
    previous = published.get(12)
    if seconds == 18 and (previous is None or tokens[:len(previous)] != previous):
        return
    published[seconds] = tokens


def hint_at_stop(published, seconds):
    """The hint the daemon holds at Stop (`RecordingPreview::ready`, `ReadyPreview::for_frames`)."""
    standard, before_24s = [], None
    for threshold in sorted(published, reverse=True):
        if threshold == 18:
            before_24s = published[threshold]
        else:
            standard = published[threshold]
            break
    return before_24s if before_24s is not None and seconds < 24 else standard


def form(wav):
    """The multipart body the daemon posts for a final request."""
    boundary = "nemo-stop-" + secrets.token_hex(8)
    edge = b"--" + boundary.encode()
    body = b"".join([
        edge, b'\r\nContent-Disposition: form-data; name="file"; filename="recording.wav"\r\n',
        b"Content-Type: audio/wav\r\n\r\n", wav, b"\r\n",
        edge, b'\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n', edge, b"--\r\n"])
    return body, f"multipart/form-data; boundary={boundary}"


def with_requests(clip, schedule):
    """A clip with the request bodies the daemon would send for it.

    A recording that ends exactly on a preview time gets no preview for it, as in
    src/replay.rs.
    """
    body, content_type = form(wav_bytes(clip["pcm"]))
    previews = {seconds: wav_bytes(clip["pcm"][:seconds * CAPTURE_RATE * 2])
                for seconds in schedule if seconds < clip["seconds"]}
    return {**clip, "form": body, "content_type": content_type, "previews": previews}


def identity(runner, environment, schedule=PREVIEW_SECONDS):
    """What is being measured: the helper's files, its environment, and a preview schedule that is not the daemon's."""
    digest = hashlib.sha256()
    for name in IDENTITY_FILES:
        path = runner.parent / name
        digest.update(path.read_bytes() if path.is_file() else b"")
    if executable := environment.get("NEMO_RUST_VERIFIER"):
        digest.update(Path(executable).read_bytes())
        bank = Path(environment["NEMO_RUST_VERIFIER_WEIGHTS"])
        for name in ("source.json", "1856.metal", "2688.metal", "blocks"):
            digest.update((bank / name).read_bytes())
    digest.update(json.dumps(environment, sort_keys=True).encode())
    if tuple(schedule) != PREVIEW_SECONDS:
        digest.update(json.dumps(list(schedule)).encode())
    return digest.hexdigest()[:12]


class Helper:
    """One MLX helper process: the daemon's sandbox, arguments and environment, always stopped."""

    def __init__(self, runner, model, environment, log):
        self.runner, self.model, self.environment, self.log = runner, model, environment, log
        self.key = secrets.token_hex(24)
        self.process = self.port = None

    def __enter__(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            self.port = listener.getsockname()[1]
        environment = {"PATH": HELPER_PATH, "HOME": os.environ["HOME"], **self.environment}
        if "UV_CACHE_DIR" in os.environ:
            environment["UV_CACHE_DIR"] = os.environ["UV_CACHE_DIR"]
        started = time.perf_counter()
        with self.log.open("wb") as log:
            self.process = subprocess.Popen(
                ["/usr/bin/sandbox-exec", "-p", SANDBOX.read_text(), str(self.runner),
                 "serve", "--asr-model", str(self.model), "--host", "127.0.0.1",
                 "--port", str(self.port), "--api-key", self.key, "--mtp-draft", "8"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=environment)
        try:
            while self.health() is None:
                if self.process.poll() is not None:
                    raise RuntimeError(f"The helper exited with {self.process.returncode}: "
                                       + self.log.read_text(errors="replace").strip()[-400:])
                if time.perf_counter() - started > 180:
                    raise RuntimeError(f"The helper did not become ready. See {self.log}")
                time.sleep(.1)
        except BaseException:
            self.__exit__()
            raise
        self.load_ms = (time.perf_counter() - started) * 1000
        return self

    def __exit__(self, *_):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def gpu_processes(self):
        # The experimental native verifier is a direct child of the exec'd helper.
        pid = self.process.pid
        children = subprocess.run(["/usr/bin/pgrep", "-P", str(pid)],
                                  capture_output=True, text=True, check=False).stdout
        return {pid, *(int(value) for value in children.split())}

    def health(self):
        try:
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=.5)
            try:
                connection.request("GET", "/health")
                response = connection.getresponse()
                return json.loads(response.read()) if response.status == 200 else None
            finally:
                connection.close()
        except (OSError, ValueError, http.client.HTTPException):
            return None

    def post(self, path, body, headers, timeout):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            connection.request("POST", path, body, {"Authorization": f"Bearer {self.key}", **headers})
            response = connection.getresponse()
            payload = response.read()
        finally:
            connection.close()
        if response.status != 200:
            raise RuntimeError(f"{path} answered {response.status}: {payload[:200]!r}")
        return json.loads(payload)

    def preview(self, wav):
        headers = {"Content-Type": "audio/wav", "X-Nemo-Hold-Ms": str(HOLD_MS)}
        return self.post("/v1/audio/preview", wav, headers, PREVIEW_TIMEOUT)["tokens"]

    def hold(self):
        """What the daemon sends when a recording starts: the helper answers, then holds the GPU."""
        self.post("/v1/gpu/wake", b"", {"X-Nemo-Hold-Ms": str(HOLD_MS)}, PREVIEW_TIMEOUT)


def wait_until(deadline):
    time.sleep(max(0.0, deadline - time.perf_counter()))


def previews_kept(helper, clip, thresholds, known=None):
    """The previews the daemon would hold among `thresholds`, newest first, and how long each took.

    Older previews are requested only while none is kept, and to judge the 18-second one.
    `known` holds answers already in hand.
    """
    raw, durations, published = dict(known or {}), [], {}

    def tokens_of(seconds):
        if seconds not in raw:
            started = time.perf_counter()
            raw[seconds] = helper.preview(clip["previews"][seconds])
            durations.append({"clip": clip["id"], "preview_seconds": seconds,
                              "preview_ms": (time.perf_counter() - started) * 1000})
        return raw[seconds]

    for seconds in thresholds:
        if seconds == 18 and 12 in clip["previews"]:
            publish(published, 12, tokens_of(12))
        publish(published, seconds, tokens_of(seconds))
        if seconds in published and seconds != 18:
            break
    return published, durations


def prime(helper, clips):
    """Per clip, the previews that finished long before Stop and would be held, and their durations."""
    earlier, durations = {}, []
    for clip in clips:
        earlier[clip["id"]], took = previews_kept(helper, clip, sorted(clip["previews"], reverse=True)[1:])
        durations += took
    return earlier, durations


def lazy_hint(helper, clip):
    """One clip's hint at Stop, from as few previews as it takes, and how long each took.

    The last preview counts when the recording outlasts it by more than it took to answer.
    """
    thresholds = sorted(clip["previews"], reverse=True)
    if not thresholds:
        return {"tokens": [], "last": None, "ready": None}, []
    last = thresholds[0]
    started = time.perf_counter()
    tokens = helper.preview(clip["previews"][last])
    took = time.perf_counter() - started
    ready = clip["seconds"] - last > took
    published, durations = previews_kept(helper, clip, thresholds if ready else thresholds[1:], {last: tokens})
    first = {"clip": clip["id"], "preview_seconds": last, "preview_ms": took * 1000}
    return {"tokens": hint_at_stop(published, clip["seconds"]), "last": last, "ready": ready}, [first, *durations]


def warm_hints(helper, clips, saved, fresh, seed, schedule=PREVIEW_SECONDS):
    """Each clip's hint at Stop, and where it came from: "saved" or "computed".

    Hints saved by an earlier run are reused once three of them match what this helper
    answers. A helper whose previews differ gets its own, which are not saved.
    """
    known = {}
    if saved.is_file() and not fresh:
        stored = json.loads(saved.read_text())
        if stored.get("preview_seconds") == list(schedule):
            known = stored["hints"]
    durations, differs = [], False
    if clips and all(clip["capture_sha256"] in known for clip in clips):
        for clip in random.Random(seed).sample(clips, min(3, len(clips))):
            hint, took = lazy_hint(helper, clip)
            durations += took
            differs = differs or hint["tokens"] != known[clip["capture_sha256"]]["tokens"]
        if not differs:
            return {clip["id"]: known[clip["capture_sha256"]] for clip in clips}, durations, "saved"
        print("This helper's previews differ from the saved hints, so it computes its own.", flush=True)
    hints = {}
    for clip in clips:
        hints[clip["id"]], took = lazy_hint(helper, clip)
        durations += took
    if not differs:
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps({"preview_seconds": list(schedule), "hints": {
            **known, **{clip["capture_sha256"]: hints[clip["id"]] for clip in clips}}}) + "\n")
    return hints, durations, "computed"


def warm_request(helper, clip, hint):
    """One final request, sent as soon as the previous one returned."""
    headers = {"Content-Type": clip["content_type"]}
    if hint["tokens"]:
        headers["X-Nemo-Preview"] = json.dumps(hint["tokens"])
    began = time.perf_counter()
    text = helper.post("/v1/audio/transcriptions", clip["form"], headers, 300)["text"].strip()
    return {"request_ms": (time.perf_counter() - began) * 1000, "text": text,
            "hint_tokens": len(hint["tokens"]), "last_preview_seconds": hint["last"],
            "preview_ready": hint["ready"], "preview_error": None, "preview_ms": None, "idle_ms": None}


def stop_instant(helper, clip, earlier, finalization_ms):
    """Replay one clip from its last preview to Stop, in real time, and time the final request.

    `preview_ready` says the last preview answered before Stop. `preview_error` says it
    answered with a failure, which the daemon drops, so the earlier hint is sent.
    """
    last = max(clip["previews"], default=None)
    outcome = {}

    def preview():
        started = time.perf_counter()
        try:
            outcome["tokens"] = helper.preview(clip["previews"][last])
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as error:
            outcome["tokens"], outcome["error"] = [], repr(error)
        outcome["ms"] = (time.perf_counter() - started) * 1000
        outcome["finished"] = time.perf_counter()

    started = time.perf_counter()
    thread = None
    if last is not None:
        thread = threading.Thread(target=preview, daemon=True)
        thread.start()
    else:
        # A recording too short for a preview still has the hold sent when it started.
        helper.hold()
    wait_until(started + clip["seconds"] - (last or 0))
    stopped = time.perf_counter()
    # The daemon chooses the hint at Stop, builds the recording and sends it. It closes the
    # microphone afterwards.
    published = dict(earlier)
    ready = "finished" in outcome
    if ready:
        publish(published, last, outcome["tokens"])
    hint = hint_at_stop(published, clip["seconds"])
    wait_until(stopped + finalization_ms / 1000)
    headers = {"Content-Type": clip["content_type"]}
    if hint:
        headers["X-Nemo-Preview"] = json.dumps(hint)
    began = time.perf_counter()
    text = helper.post("/v1/audio/transcriptions", clip["form"], headers, 300)["text"].strip()
    request_ms = (time.perf_counter() - began) * 1000
    if thread:
        thread.join(PREVIEW_TIMEOUT + 2)
    return {"request_ms": request_ms, "text": text, "hint_tokens": len(hint),
            "last_preview_seconds": last, "preview_ready": ready if last is not None else None,
            "preview_error": outcome.get("error") if ready else None,
            "preview_ms": outcome["ms"] if ready else None,
            "idle_ms": (began - outcome["finished"]) * 1000 if ready else None}


def visit(args, side, round_index, clips, live, report, save):
    """One helper process: load, prime, warm up, then pass after pass over the clips.

    A warm load records passes until `--budget` seconds have gone since it was launched.
    A pass is set aside when other work used the processors or the GPU, or when the GPU left
    its fastest state, and after that last one the load rests before it goes on. Of the
    rest it keeps the passes within 3% of its fastest, and needs two: other work only ever
    makes a pass slower, so the passes that agree are the helper's own speed. In real time
    each clip is replayed `--passes` times, and a sample taken while other work used the
    machine is set aside and replayed later in the pass.
    """
    launched = time.perf_counter()
    order = list(clips)
    random.Random(args.seed + round_index).shuffle(order)
    log = args.output / f"round{round_index + 1}-{side['name']}.log"
    with Helper(side["runner"], args.model, side["environment"], log) as helper:
        record = {"side": side["name"], "round": round_index + 1, "load_ms": helper.load_ms,
                  "machine_ms": [machine_speed(args.probe)]}
        report["visits"].append(record)
        if not args.real_time:
            named = "" if side["schedule"] == PREVIEW_SECONDS else "-" + "-".join(map(str, side["schedule"]))
            hints, durations, record["hints"] = warm_hints(
                helper, clips, args.cache / f"hints{named}.json", args.fresh_hints, args.seed + round_index,
                side["schedule"])
        else:
            earlier, durations = prime(helper, clips)
        report["previews"] += [{"side": side["name"], "round": round_index + 1, **row} for row in durations]
        if not args.real_time:
            for clip in order[:args.warm_up]:  # unrecorded: the first requests after a load run slow
                warm_request(helper, clip, hints[clip["id"]])
            owned_gpu = helper.gpu_processes()
            passes, took = [], 0.0
            meter = gpu_state.meter()
            record.update(capped_passes=0, shared_passes=0, pass_seconds=0.0)

            def agreeing():
                fastest = min(total for total, _rows in passes)
                return [entry for entry in passes if entry[0] <= fastest * (1 + AGREE)]

            while True:
                settled = len(passes) >= 2 and len(agreeing()) >= 2
                wanted = args.passes or 2
                if len(passes) >= wanted + 6:
                    break
                if settled and (len(passes) >= args.passes if args.passes
                                else time.perf_counter() + took > launched + args.budget):
                    break
                started = time.perf_counter()
                for attempt in range(1, 5):
                    before = calm(live, args)
                    ticks = processor_ticks()
                    used = gpu_state.clients()
                    if meter:
                        meter.read()
                    began = time.perf_counter()
                    with guards.CompetitorWatch(args.competitor) as watch:
                        rows = [{"side": side["name"], "round": round_index + 1, "clip": clip["id"],
                                 **warm_request(helper, clip, hints[clip["id"]])} for clip in order]
                    seconds = time.perf_counter() - began
                    record["pass_seconds"] += seconds
                    top_share = meter.read()["top_share"] if meter else None
                    busy = processor_busy(ticks, processor_ticks())
                    neighbours = gpu_state.others(used, gpu_state.clients(), owned_gpu)
                    rows = [{**row, "processor_busy": busy, "gpu_top_share": top_share,
                             "other_gpu_ms": sum(ms for _name, ms in neighbours)} for row in rows]
                    if (watch.seen or busy > args.max_processor_busy
                            or not guards.undisturbed(live, args.competitor, before)):
                        trouble = None, f"other work used the machine (processors {100 * busy:.0f}% busy)"
                    else:
                        trouble = gpu_trouble(top_share, neighbours, seconds, args.max_other_gpu)
                    if trouble is None:
                        break
                    report["discarded"] += rows
                    print(f"{side['name']}: a pass was set aside, {trouble[1]}", flush=True)
                    if attempt == 4:
                        raise RuntimeError(
                            f"Four passes in a row were disturbed, the last because {trouble[1]}. "
                            + ("macOS is capping the GPU after sustained load: leave the machine idle for a few "
                               "minutes, and prefer short runs." if trouble[0] == "capped"
                               else "Run the benchmark again when the machine is free."))
                    if trouble[0]:
                        record[f"{trouble[0]}_passes"] += 1
                    if trouble[0] == "capped":
                        rested = cool(record["capped_passes"] - 1)
                        print(f"{side['name']}: rested {rested} s for the GPU to cool", flush=True)
                passes.append((sum(row["request_ms"] for row in rows), rows))
                took = time.perf_counter() - started
            kept = agreeing()
            if len(kept) < 2:
                raise RuntimeError(f"No two of this load's {len(passes)} passes agree within {100 * AGREE:.0f}%: "
                                   "other work is using the machine. Run the benchmark again when it is free.")
            for index, (_total, rows) in enumerate(kept, 1):
                report["samples"] += [{**row, "pass": index} for row in rows]
            report["discarded"] += [row for entry in passes if entry not in kept for row in entry[1]]
            record["machine_ms"].append(machine_speed(args.probe))
            record.update(passes=len(kept), slower_passes=len(passes) - len(kept),
                          seconds=time.perf_counter() - launched, memory=(helper.health() or {}).get("memory"))
            save()
            print(f"round {round_index + 1} {side['name']}: {len(kept)} agreeing warm passes of {len(passes)} over "
                  f"{len(order)} clips, {record['seconds']:.0f} s from launch", flush=True)
            return
        stop_instant(helper, order[0], earlier[order[0]["id"]], args.finalization_ms)
        for pass_index in range(args.passes):
            queue = [(clip, 1) for clip in order]
            while queue:
                clip, attempt = queue.pop(0)
                before = calm(live, args)
                ticks = processor_ticks()
                with guards.CompetitorWatch(args.competitor) as watch:
                    sample = stop_instant(helper, clip, earlier[clip["id"]], args.finalization_ms)
                busy = processor_busy(ticks, processor_ticks())
                row = {"side": side["name"], "round": round_index + 1, "pass": pass_index + 1,
                       "clip": clip["id"], "processor_busy": busy, **sample}
                if sample["preview_error"]:
                    print(f"{side['name']} {clip['id']}: the last preview failed, {sample['preview_error']}",
                          flush=True)
                if (watch.seen or busy > args.max_processor_busy
                        or not guards.undisturbed(live, args.competitor, before)):
                    report["discarded"].append(row)
                    print(f"{side['name']} {clip['id']}: set aside, other work used the machine "
                          f"(processors {100 * busy:.0f}% busy)", flush=True)
                    if attempt == 4:
                        raise RuntimeError(f"{clip['id']} was disturbed {attempt} times. "
                                           "Run the benchmark again when the machine is free.")
                    queue.append((clip, attempt + 1))
                    continue
                report["samples"].append(row)
            save()
            print(f"round {round_index + 1} {side['name']} pass {pass_index + 1}: "
                  f"{len(order)} clips", flush=True)
        record["machine_ms"].append(machine_speed(args.probe))
        record["memory"] = (helper.health() or {}).get("memory")


def bootstrap(values, statistic, seed, draws=2000):
    """A 95% interval for `statistic` over `values`, resampled with replacement."""
    generator = random.Random(seed)
    results = sorted(statistic(generator.choices(values, k=len(values))) for _ in range(draws))
    return results[int(.025 * draws)], results[int(.975 * draws) - 1]


def summarize(samples, clips, budget_ms):
    """Per side: the request distribution, how often it met the budget, each load and each clip."""
    result = {}
    for side in sorted({sample["side"] for sample in samples}):
        mine = [sample for sample in samples if sample["side"] == side]
        times = [sample["request_ms"] for sample in mine]
        per_clip = {}
        for clip in clips:
            rows = [sample for sample in mine if sample["clip"] == clip["id"]]
            if rows:
                per_clip[clip["id"]] = {
                    "seconds": clip["seconds"], "samples": len(rows),
                    "request_ms": median(row["request_ms"] for row in rows),
                    "slowest_ms": max(row["request_ms"] for row in rows),
                    "hint_tokens": median(row["hint_tokens"] for row in rows),
                    "preview_ready": sum(bool(row["preview_ready"]) for row in rows) / len(rows)
                    if rows[0]["last_preview_seconds"] is not None else None}
        rounds = {}
        for round_index in sorted({sample["round"] for sample in mine}):
            rows = [sample for sample in mine if sample["round"] == round_index]
            rounds[round_index] = {
                "samples": len(rows), "request_ms": median(row["request_ms"] for row in rows),
                "processor_busy": median(row.get("processor_busy", 0.0) for row in rows)}
        shares = {(sample["round"], sample.get("pass")): sample["gpu_top_share"]
                  for sample in mine if sample.get("gpu_top_share") is not None}
        result[side] = {"request_ms": distribution(times),
                        "within_budget": sum(value <= budget_ms for value in times),
                        "rounds": rounds, "clips": per_clip, "gpu_top_share": sorted(shares.values())}
    return result


def repeat_spread(samples):
    """How far one helper's own repeats lie apart, per judged measure: the run's noise.

    A repeat is one pass over the clips in one load, so a helper's repeats differ only by
    noise. The result is the larger side's (highest repeat / lowest repeat) - 1, over the
    clips every one of that side's repeats kept. None unless every side has two repeats.
    """
    worst = {}
    for side in {sample["side"] for sample in samples}:
        repeats = {}
        for sample in samples:
            if sample["side"] == side:
                repeats.setdefault((sample["round"], sample["pass"]), {})[sample["clip"]] = sample["request_ms"]
        shared = set.intersection(*(set(times) for times in repeats.values()))
        if len(repeats) < 2 or not shared:
            return None
        observations = [[times[clip] for clip in shared] for times in repeats.values()]
        percentiles = [distribution(times) for times in observations]
        values = {name: [row[name] for row in percentiles] for name in PERCENTILES}
        values["total"] = [sum(times) for times in observations]
        for name, per_repeat in values.items():
            worst[name] = max(worst.get(name, 0.0), max(per_repeat) / min(per_repeat) - 1)
    return worst or None


def compare(samples, baseline, candidate, seed, noise=None, clip_slowdown=.20):
    """Candidate against baseline on the same clip in the same round and pass.

    Every ratio is candidate / baseline, so below 1 is faster. The typical clip is
    the median of per-clip ratios. Each percentile compares the corresponding ranks
    of the paired request times. Bootstrap entire clips to keep their repeats together.
    """
    paired = {}
    for sample in samples:
        paired.setdefault((sample["clip"], sample["round"], sample["pass"]), {})[sample["side"]] = sample["request_ms"]
    pairs, passes = {}, {}
    for (clip, round_index, pass_index), pair in sorted(paired.items()):
        if baseline in pair and candidate in pair:
            row = pair[baseline], pair[candidate]
            pairs.setdefault(clip, []).append(row)
            passes.setdefault((round_index, pass_index), []).append(row)
    if not pairs:
        return None
    per_clip = {clip: median(after / before for before, after in rows) for clip, rows in pairs.items()}

    def typical(clips):
        return median(per_clip[clip] for clip in clips)

    def total(clips):
        return (sum(after for clip in clips for _before, after in pairs[clip])
                / sum(before for clip in clips for before, _after in pairs[clip]))

    def percentile(clips, rank):
        before, after = zip(*(row for clip in clips for row in pairs[clip]))
        return distribution(after)[rank] / distribution(before)[rank]

    clips = sorted(pairs)
    statistics = {"typical": typical, "total": total}
    statistics.update({rank: partial(percentile, rank=rank) for rank in PERCENTILES})
    measures = {name: {"ratio": statistic(clips), "interval": list(bootstrap(clips, statistic, seed))}
                for name, statistic in statistics.items()}
    # A rare slow clip can disappear from a bootstrap draw. It still belongs to
    # every complete visit to this fixed workload. Compare the same clips on both sides.
    full_passes = []
    for rows in passes.values():
        if len(rows) == len(clips):
            before, after = zip(*rows)
            full_passes.append((distribution(before), distribution(after)))
    if len(full_passes) >= 2:
        for rank in PERCENTILES:
            measures[rank]["smallest_pass_ratio"] = min(after[rank] / before[rank] for before, after in full_passes)
    # Resampling clips cannot show a change confined to two or three of them, so clips are
    # also judged one by one: every pair must agree, by more than the run's noise.
    margin = max(clip_slowdown, NOISE_MARGIN * (noise or {}).get("total", 0.0))  # per clip
    slower = sorted(clip for clip, rows in pairs.items()
                    if len(rows) > 1 and all(after > before * (1 + margin) for before, after in rows))
    faster = sorted(clip for clip, rows in pairs.items()
                    if len(rows) > 1 and all(after < before * (1 - margin) for before, after in rows))
    return {"pairs": sum(map(len, pairs.values())), "clips": len(clips), **measures,
            "slower_clips": slower, "faster_clips": faster, "per_clip": per_clip}


def transcripts(samples, clips):
    """Clips whose transcript differs from the accepted one, varies, or has none accepted."""
    result = {"changed": {}, "unstable": {}, "unaccepted": []}
    for clip in clips:
        by_side = {}
        for sample in samples:
            if sample["clip"] == clip["id"]:
                by_side.setdefault(sample["side"], set()).add(sample["text"])
        texts = sorted(set().union(*by_side.values())) if by_side else []
        if len(texts) > 1:
            result["unstable"][clip["id"]] = {side: sorted(seen) for side, seen in sorted(by_side.items())}
        if clip["text"] is None:
            result["unaccepted"].append(clip["id"])
        elif any(text != clip["text"] for text in texts):
            result["changed"][clip["id"]] = {
                "accepted": clip["text"],
                "got": {side: sorted(seen) for side, seen in sorted(by_side.items())
                        if seen != {clip["text"]}}}
    return result


def accept(manifest, clips, samples):
    """`manifest` with this run's transcripts accepted, and how many clips that changed.

    Only clips this run replayed, whose audio is still what the manifest records. A clip
    whose samples disagree is refused: an unstable transcript cannot be the reference.
    """
    texts = {}
    for sample in samples:
        texts.setdefault(sample["clip"], set()).add(sample["text"])
    if unstable := sorted(clip for clip, seen in texts.items() if len(seen) > 1):
        raise ValueError(f"transcripts varied between samples for {', '.join(unstable)}")
    audio = {clip["id"]: clip["capture_sha256"] for clip in clips}
    updated, changed = [], 0
    for clip in manifest["clips"]:
        if clip["id"] in texts and audio.get(clip["id"]) == clip["capture_sha256"]:
            (text,) = texts[clip["id"]]
            changed += text != clip["text"]
            clip = {**clip, "text": text}
        updated.append(clip)
    return {**manifest, "clips": updated}, changed


def machine_shift(readings):
    """How far apart the machine-speed probes of a comparison lie: (slowest / fastest) - 1."""
    readings = [value for value in readings if value]
    return max(readings) / min(readings) - 1 if len(readings) > 1 else 0.0


def verdict(comparison, quality, noise, minimum_gain, shift=0.0, same_helper=False, paired_paced=False):
    """What a hill-climbing loop needs: is the text intact, and is the candidate faster?

    A balanced paced replay can resolve a total saving above the required gain
    with its paired confidence interval. Each goal percentile must hold for release.
    Other comparisons use the reported repeat spread to screen for changes.
    A repeated slowdown on the complete frozen cohort also counts when a bootstrap
    sample can omit its slowest clip. A clip that is slower or faster
    in every pair counts too, because a change confined to a few clips moves neither
    interval. Slower on anything is slower. The gate also needs a gain of `minimum_gain`.
    Nothing is judged when the machine-speed probes differ, because a machine that sped up
    looks exactly like a faster helper.
    """
    result = {"quality": "fail" if quality["changed"] or quality["unstable"]
              else "unaccepted" if quality["unaccepted"] else "pass"}
    if not comparison:
        return result
    result["change_percent"] = {name: 100 * (comparison[name]["ratio"] - 1) for name, _label in MEASURES}
    if noise is None or comparison["clips"] < FEWEST_CLIPS or shift > MACHINE_SHIFT or same_helper:
        return {**result, "speed": "not judged", "meets_gate": False,
                "reason": "the candidate is the reference helper itself, so any difference is the machine's"
                if same_helper else "one pass shows no noise" if noise is None
                else f"fewer than {FEWEST_CLIPS} clips" if comparison["clips"] < FEWEST_CLIPS
                else f"the machine's own speed differed by {100 * shift:.0f}% between the measurements; run it again"}
    margin = {name: NOISE_MARGIN * max(noise[name], NOISE_FLOOR) for name in JUDGED}
    slower = [name for name in JUDGED if comparison[name]["ratio"] - 1 > margin[name]
              and (comparison[name]["interval"][0] > 1
                   or comparison[name].get("smallest_pass_ratio", 1) - 1 > margin[name])]
    gains = {name: comparison[name]["ratio"] for name in JUDGED
             if comparison[name]["interval"][1] < 1 and 1 - comparison[name]["ratio"] > margin[name]}
    total = comparison["total"]
    if paired_paced and total["ratio"] < 1 - minimum_gain and total["interval"][1] < 1:
        gains["total"] = total["ratio"]
    if comparison["slower_clips"]:
        slower.append(f"{len(comparison['slower_clips'])} clips")
    if comparison["faster_clips"]:
        gains[f"{len(comparison['faster_clips'])} clips"] = total["ratio"]
    speed_gate = not slower and any(1 - ratio >= minimum_gain for ratio in gains.values())
    if paired_paced:
        # Compare ratios directly so an exact 1% gain at .99 is not rounded above the threshold.
        speed_gate = not slower and any(ratio < 1 - minimum_gain for ratio in gains.values())
        increases = [rank for rank in PERCENTILES if comparison[rank]["ratio"] > 1]
        if increases:
            speed_gate = False
            result["reason"] = f"paced {', '.join(increases)} increased"
    return {**result, "speed": "slower" if slower else "faster" if gains else "no measurable difference",
            "slower_on": slower, "faster_on": sorted(gains), "meets_speed_gate": speed_gate,
            "meets_gate": speed_gate and result["quality"] == "pass"}


def paired_paced_run(report):
    """Every scored clip must have a pair in every pass, with both live visit orders represented."""
    if report["pace"] != "real-time" or report.get("reference") or not report.get("comparison"):
        return False
    rounds = range(1, report["rounds"] + 1)
    visits = report["visits"]
    if [v["round"] for v in visits] != [r for r in rounds for _ in range(2)]:
        return False
    orders = {(a["side"], b["side"]) for a, b in zip(visits[::2], visits[1::2])}
    if orders != {("baseline", "candidate"), ("candidate", "baseline")}:
        return False
    expected = {(side, clip, r, p) for side in ("baseline", "candidate") for clip in report["clip_ids"]
                for r in rounds for p in range(1, report["passes"] + 1)}
    samples = report["samples"]
    actual = {(s["side"], s["clip"], s["round"], s["pass"]) for s in samples}
    return actual == expected and len(samples) == len(expected) == 2 * report["comparison"]["pairs"]


def run_verdict(report):
    """Apply the same policy to a live run and to its saved measurements."""
    sides, comparison = report["sides"], report["comparison"]
    paired = paired_paced_run(report)
    same = len(sides) == 2 and sides[0]["identity"] == sides[1]["identity"]
    result = verdict(comparison, report["quality"], report["noise"], report["minimum_gain"],
                     machine_shift(report["machine_ms"]), same, paired_paced=paired)
    if report["pace"] == "real-time" and comparison and not paired and result.get("speed") != "not judged":
        result.update(meets_gate=False, meets_speed_gate=False,
                      reason="confirm against a live baseline in both visit orders")
    return result


def reevaluate(run, output):
    """Read a completed comparison and optionally save the new verdict in a fresh directory."""
    source = run / "results.json"
    data = source.read_bytes()
    report = json.loads(data)
    if report.get("state") != "complete" or not report.get("comparison"):
        raise ValueError("reevaluation needs a complete comparison")
    if any(rank not in report["comparison"] for rank in PERCENTILES):
        raise ValueError("the saved comparison is missing a goal percentile")
    previous = report["verdict"]
    report["verdict"] = run_verdict(report)
    provenance = {"source": str(source.resolve()), "sha256": hashlib.sha256(data).hexdigest(), "previous": previous}
    if output:
        output.mkdir(parents=True, exist_ok=False)
        report["reevaluated_from"] = provenance
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        (output / "summary.md").write_text(scorecard(report) + "\n")
    return {**provenance, "current": report["verdict"]}


def rank_note(count):
    """Which sample a nearest-rank percentile is, while there are too few for it to be stable."""
    def slowest(fraction):
        place = count - math.ceil(fraction * count) + 1
        return "the slowest" if place == 1 else f"number {place} from the slowest"
    return f"Of {count} samples, p95 is {slowest(.95)} and p99 is {slowest(.99)}."


def scorecard(report):
    """The run as Markdown: the distribution against the budget, the comparison, each load, each clip."""
    budget, sides, real_time = report["budget_ms"], report["summary"], report["pace"] == "real-time"
    if real_time:
        lines = [f"Final request after Stop, replayed in real time: {report['suites']} clips, budget {budget:.0f} ms "
                 f"({report['goal_ms']:.0f} ms goal less {report['outside_request_ms']:.0f} ms outside the request)"]
    else:
        lines = [f"Final request, warm: {report['suites']} clips, each request sent as the last one returned. "
                 "Real dictation waits between the last preview and Stop, and its requests are slower. "
                 f"Use these numbers to compare helpers, and `--real-time` against the {report['goal_ms']:.0f} ms goal."]
    if reference := report.get("reference"):
        lines += ["", f"The baseline is the reference saved {reference['minutes']:.0f} minutes ago "
                  f"(helper {reference['identity']}). A machine that changed speed since then looks like a "
                  "changed helper, so confirm a difference with `--baseline`."
                  + (" That is old enough for the machine to have changed: save a fresh one."
                     if reference["minutes"] > STALE_MINUTES else "")]
    lines += ["", "| Helper | Samples | p50 | p95 | p99 | Slowest |" + (" Within budget |" if real_time else ""),
              "| --- | ---: | ---: | ---: | ---: | ---: |" + (" ---: |" if real_time else "")]
    for side, summary in sides.items():
        times = summary["request_ms"]
        lines.append(f"| {side} | {times['n']} | {times['p50']:.0f} ms | {times['p95']:.0f} ms | "
                     f"{times['p99']:.0f} ms | {times['max']:.0f} ms |"
                     + (f" {summary['within_budget']} of {times['n']} |" if real_time else ""))
    fewest = min(summary["request_ms"]["n"] for summary in sides.values())
    if fewest < 300:
        lines += ["", rank_note(fewest) + " Raise `--rounds` for a steadier tail."]
    comparison, verdict = report.get("comparison"), report.get("verdict") or {}
    if comparison:
        lines += ["", f"Candidate against baseline, {comparison['pairs']} pairs on {comparison['clips']} clips "
                  "(negative is faster):", "",
                  "| Measure | Change | 95% interval | Noise |", "| --- | ---: | ---: | ---: |"]
        noise = report.get("noise") or {}
        for name, label in MEASURES:
            if name not in comparison:  # Reports saved before all three ranks were compared.
                continue
            low, high = comparison[name]["interval"]
            lines.append(f"| {label} | {100 * (comparison[name]['ratio'] - 1):+.1f}% | "
                         f"{100 * (low - 1):+.1f}% to {100 * (high - 1):+.1f}% | "
                         + (f"{100 * noise[name]:.1f}%" if name in noise else "") + " |")
        judged = verdict.get("slower_on") or verdict.get("faster_on")
        lines += ["", "Noise shows the repeat spread. In a complete paced comparison in both visit orders, "
                  f"a total gain above {100 * report.get('minimum_gain', .01):g}% with a 95% interval excluding zero "
                  "can qualify if p50, p95 and p99 hold. Screens use twice the spread and the 1% floor. "
                  f"Verdict: {verdict.get('speed', 'not judged')}"
                  + (f" on {' and '.join(judged)}" if judged else "")
                  + (f" ({verdict['reason']})" if verdict.get("reason") else "")
                  + f". Slower in every pair: {', '.join(comparison['slower_clips']) or 'no clip'}."
                  + f" Faster in every pair: {', '.join(comparison['faster_clips']) or 'no clip'}."]
    probes = [value for value in report.get("machine_ms", []) if value]
    if probes:
        lines += ["", f"Machine speed probe: {min(probes):.2f} to {max(probes):.2f} ms."]
    if gpu := gpu_note(report):
        lines += ["", gpu]
    quality = report["quality"]
    lines += ["", f"Transcripts: {len(quality['changed'])} changed, {len(quality['unstable'])} unstable, "
              f"{len(quality['unaccepted'])} without an accepted transcript.",
              "", "| Round | Helper | Samples | Median | Processors busy |", "| ---: | --- | ---: | ---: | ---: |"]
    for side, summary in sides.items():
        for round_index, row in summary["rounds"].items():
            lines.append(f"| {round_index} | {side} | {row['samples']} | {row['request_ms']:.0f} ms | "
                         f"{100 * row['processor_busy']:.0f}% |")
    names = list(sides)
    lines += ["", "| Clip | Length | Since last preview | Hint tokens | " + " | ".join(names) + " |",
              "| --- | ---: | ---: | ---: |" + " ---: |" * len(names)]
    for clip, row in sides[names[0]]["clips"].items():
        since = min((row["seconds"] - seconds for seconds in report["preview_seconds"]
                     if seconds < row["seconds"]), default=None)
        rows = [sides[name]["clips"].get(clip) for name in names]
        hints = [f"{other['hint_tokens']:g}" for other in rows if other]
        lines.append(f"| {clip} | {row['seconds']:.2f} s | "
                     + ("none" if since is None else f"{since:.2f} s")
                     + f" | {hints[0] if len(set(hints)) == 1 else ' / '.join(hints)} | "
                     + " | ".join(f"{other['request_ms']:.0f} ms" if other else "" for other in rows) + " |")
    return "\n".join(lines)


def rest_between_loads(visits):
    """Before another warm load, rest as long as the last load's passes took, and return the seconds.

    Warm passes draw about 60 W on the GPU. Loads run one after another kept the machine
    hot enough for macOS to cap the GPU from the second round on.
    """
    seconds = min(REST_LIMIT, visits[-1].get("pass_seconds", 0.0)) if visits else 0.0
    if seconds:
        print(f"resting {seconds:.0f} s so the GPU stays cool", flush=True)
        time.sleep(seconds)
    return seconds


def gpu_note(report):
    """One line on the GPU's speed in the recorded warm passes and on the passes set aside for it."""
    shares = sorted(share for side in report["summary"].values() for share in side.get("gpu_top_share", []))
    capped, shared = (sum(visit.get(key, 0) for visit in report.get("visits", []))
                      for key in ("capped_passes", "shared_passes"))
    if not (shares or capped or shared):
        return None
    return ((f"GPU: in its fastest state for {100 * shares[0]:.0f}% to {100 * shares[-1]:.0f}% of its working "
             "time in each recorded pass. " if shares else "GPU: no recorded pass has a reading of its states. ")
            + f"Set aside: {capped} passes in which macOS had capped its speed, {shared} with other GPU work.")


def calibrate(args, side, clips, live, report):
    """Every clip through `nemo transcribe --replay-recording`, to check this replay against it.

    Nemo replays each whole recording at recording speed, so one round takes as long as the
    clips do.
    """
    directory = args.output / "calibration"
    data = directory / "data"
    data.mkdir(parents=True)
    runner = side["runner"]
    if side["environment"]:
        # Nemo clears the helper's environment, so the candidate's settings ride in a launcher.
        runner = directory / "runner.sh"
        runner.write_text("#!/bin/sh\n" + "".join(
            f"export {key}={shlex.quote(value)}\n" for key, value in side["environment"].items())
            + f'exec {shlex.quote(str(side["runner"]))} "$@"\n')
        runner.chmod(0o755)
    (data / "models").symlink_to(args.model.parent, target_is_directory=True)
    (data / "config.toml").write_text(
        f'backend = "mlx-audio"\nmlx_runtime = {json.dumps(str(runner))}\npaste = false\n')
    wavs = []
    for clip in clips:
        wavs.append(directory / f"{clip['id']}.wav")
        wavs[-1].write_bytes(recording_replay_wav(clip))
    rows = []
    for index in range(args.calibrate):
        order = list(range(len(clips)))
        random.Random(args.seed + index).shuffle(order)
        before = calm(live, args)
        ticks = processor_ticks()
        with guards.CompetitorWatch(args.competitor) as watch:
            # The first recording pays the model load and warms the helper.
            replayed = guards.replay(args.nemo, data, [wavs[order[0]], *(wavs[item] for item in order)], True)[1:]
        busy = processor_busy(ticks, processor_ticks())
        if (watch.seen or busy > args.max_processor_busy
                or not guards.undisturbed(live, args.competitor, before)):
            report["discarded"].append({"calibration_round": index + 1, "processor_busy": busy})
            print(f"calibration round {index + 1}: set aside, other work used the machine", flush=True)
            continue
        rows += [{"clip": clips[item]["id"], "round": index + 1, "text": row["text"],
                  "request_ms": row["request_ms"], "hint_tokens": row["preview_tokens"]}
                 for item, row in zip(order, replayed)]
        print(f"calibration round {index + 1}: {len(order)} clips", flush=True)
    if not rows:
        raise RuntimeError("Every calibration round was disturbed")
    return rows


def calibration_summary(replayed, summary, samples):
    """How this benchmark's clips compare with the daemon's own replay of them."""
    per_clip = {}
    for clip in sorted({row["clip"] for row in replayed}):
        rows = [row for row in replayed if row["clip"] == clip]
        texts = {sample["text"] for sample in samples if sample["clip"] == clip}
        per_clip[clip] = {
            "replay_ms": median(row["request_ms"] for row in rows),
            "benchmark_ms": summary[clip]["request_ms"],
            "replay_hint": median(row["hint_tokens"] for row in rows),
            "benchmark_hint": summary[clip]["hint_tokens"],
            "same_text": {row["text"] for row in rows} == texts}
    ratios = [row["benchmark_ms"] / row["replay_ms"] for row in per_clip.values()]
    return {"clips": len(per_clip), "median_ratio": median(ratios), "range": [min(ratios), max(ratios)],
            "different_hint": sorted(clip for clip, row in per_clip.items()
                                     if row["replay_hint"] != row["benchmark_hint"]),
            "different_text": sorted(clip for clip, row in per_clip.items() if not row["same_text"]),
            "per_clip": per_clip}


def reference_of(report, side):
    """What a later run needs to compare itself with this one."""
    return {"saved": report["started"], "pace": report["pace"], "suites": report["suites"],
            "clip_ids": report["clip_ids"], "chip": report["chip"], "identity": side["identity"],
            "runner": str(side["runner"]), "environment": side["environment"],
            "machine_ms": [value for visit in report["visits"] if visit["side"] == side["name"]
                           for value in visit["machine_ms"]],
            "samples": [sample for sample in report["samples"] if sample["side"] == side["name"]]}


def clip_total(samples):
    """The sum of each clip's median request: one number for how fast a set of samples is."""
    clips = {}
    for sample in samples:
        clips.setdefault(sample["clip"], []).append(sample["request_ms"])
    return sum(median(times) for times in clips.values())


def truer_reference(old, new):
    """Which of two references to keep. Other work only slows a run, so the faster run of one helper is truer."""
    same = old and all(old.get(key) == new[key] for key in ("identity", "pace", "suites", "clip_ids", "chip"))
    return old if same and clip_total(old["samples"]) < clip_total(new["samples"]) / (1 + AGREE) else new


def baseline_from(reference, report, now):
    """A saved reference as this run's baseline side and samples. Raises when it measured something else."""
    for key in ("pace", "suites", "clip_ids", "chip"):
        if reference[key] != report[key]:
            raise RuntimeError(f"The saved reference has a different {key.replace('_', ' ')}. "
                               "Save a new one with --save-reference.")
    minutes = (now - datetime.fromisoformat(reference["saved"])).total_seconds() / 60
    side = {"name": "baseline", "runner": reference["runner"], "environment": reference["environment"],
            "identity": reference["identity"], "reference": True}
    return side, [{**sample, "side": "baseline"} for sample in reference["samples"]], {
        "saved": reference["saved"], "minutes": minutes, "identity": reference["identity"],
        "machine_ms": reference.get("machine_ms", [])}


def revision():
    def git(*arguments):
        return subprocess.run(["/usr/bin/git", "-C", str(ROOT), *arguments],
                              capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def launcher(value, installed):
    """The helper launcher a side names: a path, or `installed` for the app bundle's."""
    if value == "installed":
        return (installed / "Contents/Resources/runtime/mlx-runner.sh").resolve()
    return Path(value).resolve()


def assignment(text):
    key, separator, value = text.partition("=")
    if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        raise argparse.ArgumentTypeError("expected NAME=VALUE")
    return key, value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path,
                        help="new evidence directory (default: artifacts/performance/stop-DATE-TIME)")
    parser.add_argument("--reevaluate", type=Path, metavar="RUN",
                        help="reevaluate a saved comparison without running the model; --output saves a new copy")
    parser.add_argument("--candidate", default=str(ROOT / "scripts/mlx-runner.sh"),
                        help="launcher beside the helper to measure, or `installed` (default: this checkout's)")
    parser.add_argument("--baseline", help="launcher to load and compare against, or `installed` for the app's")
    parser.add_argument("--reference", action="store_true",
                        help="compare against the saved reference instead of loading a baseline")
    parser.add_argument("--save-reference", action="store_true",
                        help="save this run's candidate as the reference later runs compare against")
    parser.add_argument("--preview-seconds", type=int, nargs="+", metavar="SECONDS",
                        help="try another recording-preview schedule for the candidate "
                             f"(the daemon's is {' '.join(map(str, PREVIEW_SECONDS))})")
    parser.add_argument("--env", type=assignment, action="append", default=[], metavar="NAME=VALUE",
                        help="extra environment for the candidate helper")
    parser.add_argument("--baseline-env", type=assignment, action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--suite", choices=(*SUITES, "all"), default="typical",
                        help="typical is 5-15 s recordings; short and long are guards")
    parser.add_argument("--real-time", action="store_true",
                        help="replay the wait from the last preview to Stop: slower, and what real dictation does")
    parser.add_argument("--quick", action="store_true", help="every other clip, for a first look")
    parser.add_argument("--budget", type=float, default=15,
                        help="seconds a warm helper load may take from launch to last sample (at least two passes)")
    parser.add_argument("--rounds", type=int, help="helper loads per side (default 1; 2 with --baseline or --real-time)")
    parser.add_argument("--passes", type=int,
                        help="passes per load (default: what fits the budget when warm; in real time 1, or 2 alone)")
    parser.add_argument("--warm-up", type=int, default=6, metavar="CLIPS",
                        help="unrecorded warm requests after a load; a slow first pass is set aside anyway")
    parser.add_argument("--fresh-hints", action="store_true", help="compute the preview hints again and save them")
    parser.add_argument("--cache", type=Path, default=ROOT / "artifacts/performance/stop-cache",
                        help="where decoded clips, preview hints and the reference are kept between runs")
    parser.add_argument("--goal-ms", type=float, default=50, help="the Stop-to-paste goal")
    parser.add_argument("--outside-request-ms", type=float, default=3,
                        help="median Stop-to-paste time outside the request, from telemetry-report.py")
    parser.add_argument("--finalization-ms", type=float, default=1,
                        help="wait between Stop and the final request, as building the recording takes")
    parser.add_argument("--minimum-gain", type=float, default=.01,
                        help="gain a kept change needs: small gains count, once a longer run resolves them")
    parser.add_argument("--clip-slowdown", type=float, default=.20,
                        help="a clip counts as slower or faster when every pair differs by more than this share")
    parser.add_argument("--max-processor-busy", type=float, default=.30,
                        help="share of all processor time above which other work is disturbing the run")
    parser.add_argument("--max-other-gpu", type=float, default=.03,
                        help="set a warm pass aside when other processes used the GPU for more than this share of it")
    parser.add_argument("--max-gpu-busy", type=float, default=50,
                        help="GPU utilisation percent, between samples, that counts as other GPU work")
    parser.add_argument("--competitor", help="pgrep -f pattern of another GPU workload to wait for")
    parser.add_argument("--accept-transcripts", action="store_true",
                        help="record this run's transcripts as the accepted ones")
    parser.add_argument("--calibrate", type=int, default=0, metavar="ROUNDS",
                        help="also replay every clip through nemo this many times and compare")
    parser.add_argument("--nemo", type=Path, default=ROOT / "target/release/nemo")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--workload", type=Path, help="Stop workload JSON to replay with the corpus audio")
    parser.add_argument("--ledger", type=Path, default=ROOT / "artifacts/performance/stop-ledger.jsonl")
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if args.reevaluate:
        try:
            result = reevaluate(args.reevaluate, args.output)
        except (ValueError, OSError, KeyError) as error:
            parser.error(f"could not reevaluate saved run: {error}")
        print(json.dumps(result, indent=2))
        return
    if not 0 <= args.minimum_gain < 1:
        parser.error("--minimum-gain must be a fraction from 0 up to (but excluding) 1")
    if any(value is not None and value < 1 for value in (args.rounds, args.passes)) or args.calibrate < 0:
        parser.error("--rounds and --passes must be positive")
    if args.reference and (args.baseline or args.save_reference):
        parser.error("--reference stands in for --baseline, and a run cannot be compared with itself")
    if args.save_reference and args.baseline:
        parser.error("--save-reference saves the candidate of a run without a baseline")
    # A loaded baseline is measured twice, around the candidate, so a machine that changes speed shows as noise.
    args.rounds = args.rounds or (2 if args.real_time or args.baseline else 1)
    if args.real_time:
        args.passes = args.passes or (1 if args.baseline or args.reference else 2)
    if args.calibrate and not args.real_time:
        parser.error("--calibrate compares with nemo's real-time replay, so it needs --real-time")
    if args.calibrate and not args.nemo.is_file():
        parser.error(f"--calibrate needs a nemo binary; none at {args.nemo}")
    live = Path(os.environ.get("NEMO_DATA_DIR", Path.home() / "Library/Application Support/Nemo")).resolve()
    args.model = live / "models/main"
    if not (args.model / "model.safetensors.index.json").is_file():
        parser.error(f"expected a provisioned MLX model at {args.model}")
    installed = Path(os.environ.get("NEMO_APP_PATH", Path.home() / "Applications/Nemo.app"))
    sides = []
    for name, runner, environment in (("baseline", args.baseline, args.baseline_env),
                                      ("candidate", args.candidate, args.env)):
        if runner is None:
            continue
        runner = launcher(runner, installed)
        if not runner.is_file():
            parser.error(f"no helper launcher at {runner}")
        schedule = tuple(sorted(set(args.preview_seconds or ()))) if name == "candidate" else ()
        schedule = schedule or PREVIEW_SECONDS
        sides.append({"name": name, "runner": runner, "environment": dict(environment), "schedule": schedule,
                      "identity": identity(runner, dict(environment), schedule)})
    suites = tuple(SUITES) if args.suite == "all" else (args.suite,)
    workload_path = args.workload or args.corpus / WORKLOAD
    workload, fixtures = load_workload(args.corpus, workload_path)
    if args.workload is not None:
        # Separate saved references and preview hints even if two workloads reuse clip IDs.
        fingerprint = hashlib.sha256(json.dumps(workload, sort_keys=True).encode()).hexdigest()
        args.cache = args.cache / fingerprint
        args.cache.mkdir(parents=True, exist_ok=True)
    # Calibration replays the undecoded source through nemo, which the cache does not keep.
    decoded = sorted(prepare(args.corpus, workload, fixtures, suites, None if args.calibrate else args.cache),
                     key=lambda clip: clip["seconds"])[::2 if args.quick else 1]
    if not decoded:
        parser.error(f"no {args.suite} clips in {workload_path}")
    for side in sides:
        side["clips"] = [with_requests(clip, side["schedule"]) for clip in decoded]
    clips = sides[-1]["clips"]
    args.probe = probe_python()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    calm(live, args, wait=60)
    now = datetime.now(timezone.utc)
    args.output = (args.output or ROOT / f"artifacts/performance/stop-{now.astimezone():%Y%m%d-%H%M%S}").resolve()
    args.output.mkdir(parents=True, exist_ok=False)

    budget = args.goal_ms - args.outside_request_ms
    report = {
        "state": "running", "started": now.isoformat(timespec="seconds"),
        "pace": "real-time" if args.real_time else "warm",
        "suites": "+".join(suites), "clip_ids": [clip["id"] for clip in clips], "quick": args.quick,
        "rounds": args.rounds, "passes": args.passes, "budget_seconds": args.budget, "goal_ms": args.goal_ms,
        "outside_request_ms": args.outside_request_ms, "budget_ms": budget,
        "finalization_ms": args.finalization_ms, "minimum_gain": args.minimum_gain,
        "clip_slowdown": args.clip_slowdown, "max_processor_busy": args.max_processor_busy,
        "max_gpu_busy": args.max_gpu_busy, "accept_transcripts": args.accept_transcripts,
        "preview_seconds": sides[-1]["schedule"],
        "sides": [{key: str(value) if key == "runner" else value for key, value in side.items() if key != "clips"}
                  for side in sides], "revision": revision(),
        "chip": subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "visits": [], "previews": [], "samples": [], "discarded": []}
    path = args.output / "results.json"
    if args.workload is not None:
        report["workload_sha256"] = fingerprint
    saved = args.cache / ("reference-real-time.json" if args.real_time else "reference.json")
    if args.reference:
        if not saved.is_file():
            parser.error(f"no saved reference at {saved}; make one with --save-reference")
        side, report["samples"], report["reference"] = baseline_from(json.loads(saved.read_text()), report, now)
        sides.insert(0, side)
        report["sides"].insert(0, side)

    def save():
        path.write_text(json.dumps(report, indent=2) + "\n")

    def judge():
        report["summary"] = summarize(report["samples"], clips, budget)
        report["noise"] = repeat_spread(report["samples"])
        report["machine_ms"] = [value for visit in report["visits"] for value in visit["machine_ms"]] + (
            report.get("reference") or {}).get("machine_ms", [])
        report["comparison"] = (compare(report["samples"], "baseline", "candidate", args.seed, report["noise"],
                                        args.clip_slowdown) if len(sides) == 2 else None)
        report["quality"] = transcripts(report["samples"], clips)

    try:
        for round_index in range(args.rounds):
            for side in (sides if round_index % 2 == 0 else sides[::-1]):
                if not side.get("reference"):
                    rest_between_loads(report["visits"])
                    calm(live, args)
                    visit(args, side, round_index, side["clips"], live, report, save)
        judge()
        report["verdict"] = run_verdict(report)
        report["state"] = "complete"
    except BaseException as error:
        report.update(state="incomplete", reason=str(error) or type(error).__name__)
        if report["samples"]:
            judge()  # what was measured, without a verdict
        raise
    finally:
        save()

    failure = None
    if args.calibrate:
        try:
            report["calibration_replay"] = calibrate(args, sides[-1], clips, live, report)
            report["calibration"] = calibration_summary(
                report["calibration_replay"], report["summary"]["candidate"]["clips"],
                [sample for sample in report["samples"] if sample["side"] == "candidate"])
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            failure = report["calibration_error"] = f"Calibration failed: {error}"
        save()

    text = scorecard(report)
    (args.output / "summary.md").write_text(text + "\n")
    print("\n" + text)
    if calibration := report.get("calibration"):
        low, high = calibration["range"]
        print(f"\nAgainst nemo's own replay: request time {100 * (calibration['median_ratio'] - 1):+.1f}% at the "
              f"median ({100 * (low - 1):+.1f}% to {100 * (high - 1):+.1f}% per clip), "
              f"{len(calibration['different_hint'])} of {calibration['clips']} clips with a different hint, "
              f"{len(calibration['different_text'])} with a different transcript.")
    quality = report["quality"]
    for clip, change in quality["changed"].items():
        print(f"\n{clip}: the transcript changed\n  accepted: {change['accepted']}")
        for side, texts in change["got"].items():
            print("\n".join(f"  {side}: {text}" for text in texts))
    for clip, by_side in quality["unstable"].items():
        print(f"\n{clip}: the transcript varied")
        for side, texts in by_side.items():
            print("\n".join(f"  {side}: {text}" for text in texts))
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    with args.ledger.open("a") as ledger:
        ledger.write(json.dumps({
            "started": report["started"], "output": str(args.output), "pace": report["pace"],
            "suites": report["suites"], "quick": args.quick, "rounds": args.rounds, "clips": len(clips),
            "samples": len(report["samples"]), "reference": report.get("reference"),
            "discarded": len(report["discarded"]), "revision": report["revision"],
            "budget_ms": budget, "minimum_gain": args.minimum_gain,
            "accept_transcripts": args.accept_transcripts, "verdict": report["verdict"],
            "noise": report["noise"], "machine_ms": report["machine_ms"],
            "comparison": report["comparison"] and {
                key: report["comparison"][key]
                for key in ("pairs", "typical", "total", "p95", "slower_clips", "faster_clips")},
            "sides": {side["name"]: {"identity": side["identity"], "environment": side["environment"],
                                     "within_budget": report["summary"][side["name"]]["within_budget"],
                                     **report["summary"][side["name"]]["request_ms"]} for side in sides}}) + "\n")
    mine = reference_of(report, sides[-1])
    if args.save_reference and not (quality["changed"] or quality["unstable"]):
        kept = truer_reference(json.loads(saved.read_text()) if saved.is_file() else None, mine)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(kept) + "\n")
        print(f"\nSaved as the reference: {saved}" if kept is mine else
              "\nKept the earlier reference: it is the same helper, measured faster, so this run was disturbed.")
    elif args.reference and sides[-1]["identity"] == report["reference"]["identity"]:
        # The reference helper again. A clearly faster run means the saved one was disturbed.
        if clip_total(mine["samples"]) < clip_total(json.loads(saved.read_text())["samples"]) / (1 + AGREE):
            saved.write_text(json.dumps(mine) + "\n")
            print("\nThe saved reference was measured on a slower machine. Replaced it with this run.")
    if args.accept_transcripts:
        try:
            manifest, changed = accept(json.loads(workload_path.read_text()), clips, report["samples"])
        except ValueError as error:
            sys.exit(f"Not accepted: {error}.")
        workload_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"\nAccepted this run's transcripts into {workload_path}: {changed} clips changed.")
    elif quality["changed"] or quality["unstable"]:
        sys.exit("\nTranscripts changed. A faster result with different text is a quality decision, not a win.")
    if failure:
        sys.exit("\n" + failure)


if __name__ == "__main__":
    supervise_script()
    try:
        main()
    except RuntimeError as error:
        sys.exit(f"benchmark-stop: {error}")
