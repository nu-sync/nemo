#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Supervise one complete frontier check under one monotonic deadline."""
import argparse
import json
import math
import os
import select
import signal
import subprocess
import sys
import threading
import time


BUDGET_ENV = "NEMO_FRONTIER_DEADLINE"
SUPERVISOR_ENV = "NEMO_FRONTIER_SUPERVISOR"
SCREEN_SECONDS = 60


def supervise_script():
    """Enter the supervisor once, preserving the original arguments and interpreter."""
    if BUDGET_ENV in os.environ:
        return
    args = [sys.executable, __file__, "screen"]
    os.execv(sys.executable, args + ["--", sys.executable, *sys.argv])


def stop_with_supervisor():
    """Interrupt this benchmark, as Ctrl-C would, if kill -9 takes its supervisor.

    A killed supervisor cannot retire the session it started, so the session has to notice.
    """
    if SUPERVISOR_ENV not in os.environ:
        return
    supervisor = int(os.environ[SUPERVISOR_ENV])

    def watch():
        try:
            exits = select.kqueue()
            exits.control([select.kevent(supervisor, select.KQ_FILTER_PROC, select.KQ_EV_ADD, select.KQ_NOTE_EXIT)], 0)
            exits.control(None, 1)
        except ProcessLookupError:
            pass  # it was gone before we looked
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=watch, daemon=True).start()


def signal_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass  # macOS denies the signal when only exited, uncollected processes are left


def run(command, seconds, cancelled):
    start = time.monotonic()
    deadline = start + seconds
    # Leave time inside the budget for a supervisor to retire its helpers.
    cutoff = deadline - min(2.0, seconds / 5)
    proc = None
    outcome, code = "launch_error", 125
    try:
        env = dict(os.environ, **{BUDGET_ENV: str(deadline), SUPERVISOR_ENV: str(os.getpid())})
        proc = subprocess.Popen(command, env=env, start_new_session=True)
        while True:
            remaining = cutoff - time.monotonic()
            if cancelled():
                outcome, code = "interrupted", 130
                break
            if remaining <= 0:
                outcome, code = "inconclusive_timeout", 124
                break
            try:
                status = proc.wait(timeout=min(0.05, remaining))
            except subprocess.TimeoutExpired:
                continue
            if cancelled() or time.monotonic() >= cutoff:
                continue
            outcome = "completed" if status == 0 else "failed"
            code = 128 - status if status < 0 else status
            break
    except OSError as exc:
        print(exc, file=sys.stderr)
    finally:
        if proc is not None:
            if outcome in ("interrupted", "inconclusive_timeout"):
                signal_group(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=min(1.8, max(0, deadline - time.monotonic() - 0.1)))
                except subprocess.TimeoutExpired:
                    pass
            # Also retire same-group helpers left behind by an exited leader.
            signal_group(proc.pid, signal.SIGKILL)
            try:
                proc.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
    elapsed = time.monotonic() - start
    if outcome == "completed" and elapsed >= seconds:
        outcome, code = "inconclusive_timeout", 124
    return outcome, code, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["screen", "checkpoint"])
    parser.add_argument("--seconds", type=float, help="total wall budget including cleanup (screen default: 60)")
    parser.add_argument("--reason", choices=["qualification", "regression", "promotion"])
    args_list = sys.argv[1:]
    if "--" not in args_list:
        if args_list in (["-h"], ["--help"]):
            parser.print_help()
            return 0
        parser.error("supply -- COMMAND [ARG ...]")
    split = args_list.index("--")
    args = parser.parse_args(args_list[:split])
    command = args_list[split + 1:]
    seconds = args.seconds if args.seconds is not None else SCREEN_SECONDS
    if not command or not math.isfinite(seconds) or seconds <= 0:
        parser.error("provide a positive budget and one command following --")
    if args.mode == "screen" and (seconds > SCREEN_SECONDS or args.reason):
        parser.error("routine screens have a maximum total budget of 60 seconds")
    if args.mode == "checkpoint" and (not args.reason or args.seconds is None):
        parser.error("checkpoint requires --reason and --seconds")
    if BUDGET_ENV in os.environ:
        parser.error("a frontier supervisor is already active; use the original budget")
    interrupted = False

    def interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    outcome, code, elapsed = run(command, seconds, lambda: interrupted)
    print(json.dumps(dict(mode=args.mode, reason=args.reason, seconds=seconds,
                          elapsed_seconds=round(elapsed, 3), outcome=outcome, exit_code=code)),
          file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
