"""Run a frontier budget while the installed Nemo stays idle.

Pass the usual frontier_budget.py arguments, e.g. screen -- COMMAND ...
Exit 75 means discard this visit. Polling limits contention but cannot prevent it.
Use a foreground workload whose helpers follow the supervisor's cleanup rules.
"""
import argparse
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys


SUPERVISOR = Path(__file__).resolve().parents[4] / "scripts/frontier_budget.py"
LIVE_DATA = Path.home() / "Library/Application Support/Nemo"


class YieldVisit(Exception):
    pass


def idle_marker(path):
    # The same read-only request as nemo status --json. Ignore the candidate's
    # NEMO_DATA_DIR. Socket replacement or a completed dictation between polls
    # invalidates the visit even when both snapshots look idle.
    try:
        inode = path.stat().st_ino
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(0.5)
            client.connect(str(path))
            client.sendall(b"status-json\n")
            with client.makefile("rb") as response:
                status = json.loads(response.readline(16384))
        if status["activity"] != "idle" or status["active_dictation_id"] is not None:
            raise YieldVisit("live app busy")
        last = status["last_completed"]
        return inode, None if last is None else int(last["id"])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise YieldVisit("live status unavailable") from exc


def run(path, args, interrupted):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-data-dir", type=Path, default=LIVE_DATA)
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
        return run(args.live_data_dir / "run/control.sock", args.budget, lambda: interrupted)
    except YieldVisit as exc:
        print(json.dumps({"outcome": "inconclusive", "reason": str(exc), "exit_code": 75}),
              file=sys.stderr)
        return 75


if __name__ == "__main__":
    sys.exit(main())
