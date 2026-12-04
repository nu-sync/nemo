"""Exercise timeout and cancellation with real Fast streaming and an injected stall.

Run via the bounded command in README.md. Only the disposable runtime copy
contains the stall. The published helper never accepts fault-injection flags.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
INJECT = """
import time
from nemo_fast.live import LiveEngine

_original_start = LiveEngine.start

def stalled_update(*args, **kwargs):
    print("fixture: preview stalled", flush=True)
    time.sleep(150)
    raise RuntimeError("fixture expired")

def start(self, *args, **kwargs):
    self._runtime.update = stalled_update
    return _original_start(self, *args, **kwargs)

LiveEngine.start = start
"""


def run(binary, models, output, cancel):
    output.mkdir(parents=True)
    app = output / "Fixture.app"
    runtime = app / "Contents/Resources/runtime"
    runtime.mkdir(parents=True)
    scripts = ROOT / "scripts"
    for name in ("nemo-fast.sh", "nemo-fast.py.lock", "mlx-runner.sh",
                 "mlx-serve.py", "mlx-serve.py.lock"):
        shutil.copy2(scripts / name, runtime)
    for module in scripts.glob("nemo_*.py"):
        shutil.copy2(module, runtime)
    shutil.copytree(scripts / "nemo_fast", runtime / "nemo_fast",
                    ignore=shutil.ignore_patterns("__pycache__"))
    source = (scripts / "nemo-fast.py").read_text()
    marker = 'if __name__ == "__main__":'
    if source.count(marker) != 1:
        raise RuntimeError("Fast entry point changed")
    (runtime / "nemo-fast.py").write_text(source.replace(marker, INJECT + "\n" + marker))
    data = output / "data"
    data.mkdir()
    (data / "models").symlink_to(models, target_is_directory=True)
    env = dict(os.environ, NEMO_DATA_DIR=str(data), NEMO_APP_PATH=str(app))
    env.pop("NEMO_RUNTIME", None)
    wav = output / "speech.wav"
    subprocess.run(["afconvert", ROOT / "benchmarks/speech/audio/005s-lunch.flac",
                    wav, "-f", "WAVE", "-d", "LEI16@48000", "-c", "1"], check=True)
    log = data / "inference.log"
    with (output / "events").open("w") as events, subprocess.Popen(
        [binary, "transcribe", "--json", "--replay-recording", wav],
        env=env, stdout=subprocess.PIPE, stderr=events, text=True
    ) as child:
        try:
            deadline = time.monotonic() + 115
            while child.poll() is None and time.monotonic() < deadline:
                trace = log.read_text(errors="replace") if log.exists() else ""
                if "fixture: preview stalled" in trace and '"final_queued"' in trace:
                    break
                time.sleep(0.02)
            else:
                raise RuntimeError(f"Did not reach the stalled preview. Inspect {output}")
            start = time.monotonic()
            if cancel:
                child.send_signal(signal.SIGINT)
            result, _ = child.communicate(timeout=140)
            elapsed = time.monotonic() - start
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                child.wait(timeout=10)
    rows = [json.loads(line) for line in (output / "events").read_text().splitlines()
            if line.startswith("{")]
    retries = [row for row in rows if row.get("event") == "backend_demoted"]
    starts = [i for i, row in enumerate(rows) if row.get("event") == "helper_started"]
    if len(starts) != (1 if cancel else 2):
        raise RuntimeError(f"Unexpected helper count. Inspect {output}")
    first = rows[starts[0]]["helper_pid"]
    exits = [i for i, row in enumerate(rows) if row.get("event") == "helper_exit"
             and row.get("helper_pid") == first and row.get("confirmed")]
    if len(exits) != 1 or (not cancel and exits[0] >= starts[1]):
        raise RuntimeError(f"Missing retirement before reuse. Inspect {output}")
    diagnostic = log if cancel else data / "inference.1.log"
    stages = [json.loads(line)["event"] for line in diagnostic.read_text().splitlines()
              if line.startswith("{") and '"event"' in line]
    if "final_queued" not in stages or "final_started" in stages:
        raise RuntimeError(f"Expected preserved evidence of a queued final. Inspect {output}")
    if cancel:
        if (output / "events").read_text().splitlines()[-1] != "Canceled":
            raise RuntimeError(f"Cancellation was reported as a failure. Inspect {output}")
        if child.returncode == 0 or result.strip() or retries or elapsed > 3:
            raise RuntimeError(f"Cancellation failed or retried. Inspect {output}")
    else:
        if (child.returncode or len(retries) != 1 or retries[0]["fallback_profile"] != "mlx-audio"
                or "timed out" not in retries[0]["reason"] or not json.loads(result)["text"].strip()):
            raise RuntimeError(f"Expected one successful recovery. Inspect {output}")
        (output / "reply.json").write_text(result)
    print(f"{'Cancel' if cancel else 'Timeout recovery'} completed in {elapsed:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cancel", action="store_true")
    args = parser.parse_args()
    run(args.binary.resolve(strict=True), args.models.resolve(strict=True),
        args.output.resolve(), args.cancel)
