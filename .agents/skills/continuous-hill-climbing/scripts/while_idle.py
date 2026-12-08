"""Run a frontier budget while the installed Nemo stays idle (or paused via lease).

Pass the usual frontier_budget.py arguments, e.g. screen -- COMMAND ...
Pass --pause-live (or --preempt-live to cancel an in-flight dictation with a warning cue)
to acquire a crash-safe PID+TTL pause lease on the live daemon and release it on exit.
Exit 75 means discard this visit. Polling limits contention but cannot prevent it.
Use a foreground workload whose helpers follow the supervisor's cleanup rules.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


SUPERVISOR = Path(__file__).resolve().parents[4] / "scripts/frontier_budget.py"
LIVE_DATA = Path.home() / "Library/Application Support/Nemo"


class YieldVisit(Exception):
    pass


def send_control(path, command):
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(1.5)
        client.connect(str(path))
        client.sendall((command.strip() + "\n").encode("utf-8"))
        with client.makefile("rb") as response:
            return response.readline(16384).decode("utf-8", errors="replace").strip()


def infer_lease_seconds(budget_args):
    # Extract --seconds N from frontier_budget args when present; default 1800 s + 120 s margin.
    for idx, tok in enumerate(budget_args):
        if tok == "--seconds" and idx + 1 < len(budget_args):
            try:
                return max(60, int(float(budget_args[idx + 1])) + 120)
            except ValueError:
                pass
    if budget_args and budget_args[0] == "screen":
        return 180
    return 1920


def acquire_pause_lease(path, budget_args, *, preempt):
    ttl = infer_lease_seconds(budget_args)
    cmd = f"pause --seconds {ttl} --pid {os.getpid()}"
    if preempt:
        cmd += " --preempt"
    cmd += " --reason benchmarks running"
    try:
        reply = send_control(path, cmd)
    except OSError as exc:
        raise YieldVisit("live pause unavailable") from exc
    if reply == "ERR:busy":
        raise YieldVisit("live app busy")
    if reply not in ("paused", "paused:preempted"):
        raise YieldVisit(f"live pause rejected ({reply})")
    if reply == "paused:preempted":
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                idle_marker(path)
                return
            except YieldVisit:
                time.sleep(0.05)
        raise YieldVisit("live app did not finish canceling after preempt")


def release_pause_lease(path):
    try:
        send_control(path, "resume")
    except OSError:
        pass


def idle_marker(path):
    # The same read-only request as nemo status --json. Ignore the candidate's
    # NEMO_DATA_DIR. Socket replacement or a completed dictation between polls
    # invalidates the visit even when both snapshots look idle.
    try:
        inode = path.stat().st_ino
        status = json.loads(send_control(path, "status-json"))
        if status["activity"] != "idle" or status["active_dictation_id"] is not None:
            raise YieldVisit("live app busy")
        last = status["last_completed"]
        return inode, None if last is None else int(last["id"])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise YieldVisit("live status unavailable") from exc


def run(path, args, interrupted, *, pause_live=False, preempt_live=False):
    lease_held = False
    if pause_live or preempt_live:
        acquire_pause_lease(path, args, preempt=preempt_live)
        lease_held = True
    try:
        initial = idle_marker(path)
        if interrupted():
            return 130
        # Let the normal supervisor own deadlines, signals and descendant cleanup.
        with subprocess.Popen([sys.executable, str(SUPERVISOR), *args], start_new_session=True) as job:
            try:
                while True:
                    if interrupted():
                        return 130
                    try:
                        code = job.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        code = None
                    if idle_marker(path) != initial:
                        raise YieldVisit("live app changed during visit")
                    if code is not None:
                        return code
            finally:
                if job.poll() is None:
                    job.terminate()
    finally:
        if lease_held:
            release_pause_lease(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-data-dir", type=Path, default=LIVE_DATA)
    parser.add_argument(
        "--pause-live",
        action="store_true",
        help="Acquire a crash-safe pause lease on the live Nemo daemon during this visit",
    )
    parser.add_argument(
        "--preempt-live",
        action="store_true",
        help="Acquire a pause lease and cancel any in-flight live dictation with a warning cue",
    )
    parser.add_argument("budget", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.budget:
        parser.error("supply screen or checkpoint followed by budget arguments")
    interrupted = False

    def interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        return run(
            args.live_data_dir / "run/control.sock",
            args.budget,
            lambda: interrupted,
            pause_live=args.pause_live,
            preempt_live=args.preempt_live,
        )
    except YieldVisit as exc:
        print(json.dumps({"outcome": "inconclusive", "reason": str(exc), "exit_code": 75}),
              file=sys.stderr)
        return 75


if __name__ == "__main__":
    sys.exit(main())
