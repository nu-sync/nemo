"""Record Experiment Cycle Time v2 in a campaign-local SQLite event log."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import math
import os
import signal
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys
import time
import tempfile

PHASES = ("design", "implement", "build", "queue", "screen", "review")
OUTCOMES = ("advance", "drop", "inconclusive")
SCHEMA = """CREATE TABLE IF NOT EXISTS events
    (candidate TEXT, time_ns INTEGER, utc_ns INTEGER, label TEXT, note TEXT)"""


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path, help="one local database per campaign")
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("start", "phase", "run", "gpu", "stop", "reopen", "report", "history"):
        cmd = actions.add_parser(name)
        if name != "report":
            cmd.add_argument("candidate")
        if name == "start":
            cmd.add_argument("hypothesis")
            cmd.add_argument("--qualifies", nargs="+", metavar="ID", default=[])
        elif name in ("phase", "run"):
            cmd.add_argument("phase", choices=PHASES)
            if name == "run":
                cmd.add_argument("command", nargs=argparse.REMAINDER)
        elif name == "gpu":
            cmd.add_argument("command", nargs=argparse.REMAINDER, help="supervised benchmark CLI")
        elif name == "reopen":
            cmd.add_argument("reason")
        elif name == "stop":
            cmd.add_argument("outcome", choices=OUTCOMES)
            cmd.add_argument("receipt", type=Path)
    return parser.parse_args()


def durations(values):
    if not values:
        return {"n": 0, "p50_s": None, "p95_s": None}
    return {"n": len(values), "p50_s": statistics.median(values),
            "p95_s": sorted(values)[math.ceil(.95 * len(values)) - 1]}


def report(rows, now):
    histories = defaultdict(list)
    for row in rows:
        histories[row["candidate"]].append(row)
    end = max((h[-1]["utc_ns"] for h in histories.values()), default=now)
    if any(h[-1]["label"] not in OUTCOMES for h in histories.values()):
        end = now
    elapsed = (end - min((h[0]["utc_ns"] for h in histories.values()), default=end)) / 1e9
    summary = {}
    waits = []
    waiting = {}
    for kind in ("experiment", "qualification"):
        counts = Counter()
        phases = Counter()
        open_ages = {}
        closed, decisive = [], []
        active_closed, active_decisive, active_open = [], [], {}
        for candidate, events in histories.items():
            if events[0]["label"] != ("qualify" if kind == "qualification" else "design"):
                continue
            last = events[-1]
            finished = last["label"] in OUTCOMES
            until = last["utc_ns"] if finished else now
            age = (until - events[0]["utc_ns"]) / 1e9
            counts[last["label"] if finished else "open"] += 1
            inactive_s = 0
            for i, event in enumerate(events):
                stop = events[i + 1]["utc_ns"] if i + 1 < len(events) else until
                phase = event["label"]
                if phase in OUTCOMES:
                    phase = "awaiting_reopen"
                elif phase in ("qualify", "reopen"):
                    phase = "design"
                duration = (stop - event["utc_ns"]) / 1e9
                phases[phase] += duration
                if phase in ("queue", "awaiting_reopen"):
                    inactive_s += duration
                if phase == "queue":
                    if i == len(events) - 1:
                        waiting[candidate] = duration
                    else:
                        waits.append(duration)
            if finished:
                closed.append(age)
                active_closed.append(age - inactive_s)
                if last["label"] != "inconclusive":
                    decisive.append(age)
                    active_decisive.append(age - inactive_s)
            else:
                open_ages[candidate] = age
                active_open[candidate] = age - inactive_s
        summary[kind] = dict(counts=counts, all_closed=durations(closed), decisive=durations(decisive),
                             active_ect=durations(active_closed), active_decisive=durations(active_decisive),
                             active_open_s=active_open, open_age_s=open_ages, oldest_open_s=max(open_ages.values(), default=None),
                             inconclusive_fraction=counts["inconclusive"] / len(closed) if closed else None,
                             candidate_seconds_by_phase=phases)
    summary["campaign_gpu_queue"] = dict(depth=len(waiting), oldest_wait_s=max(waiting.values(), default=None),
                                         waiting_s=waiting, completed_waits=durations(waits))
    summary["campaign_elapsed_s"] = elapsed
    summary["decisive_experiments_per_hour"] = (
        summary["experiment"]["decisive"]["n"] * 3600 / elapsed if elapsed else None)
    qual = summary["qualification"]
    summary["qualified_fraction_of_closed_stacks"] = (
        qual["counts"]["advance"] / qual["all_closed"]["n"] if qual["all_closed"]["n"] else None)
    return {"contract_version": 2, **summary}


def receipt_note(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("a nonempty evidence file is required")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return json.dumps({"receipt": str(path.resolve()), "sha256": digest})


def write_event(db, candidate, label, note, *, start=False, expected=None, admission=False):
    with db:
        db.execute("BEGIN IMMEDIATE")
        events = db.execute("SELECT rowid, label FROM events WHERE candidate=? ORDER BY rowid",
                            (candidate,)).fetchall()
        last = events[-1] if events else None
        if expected is not None and (not last or last["rowid"] != expected):
            return None  # Another owner has already moved the critical path.
        if admission and last and last["label"] in ("queue", "screen"):
            raise ValueError("candidate already queued or screening")
        if start:
            if last:
                raise ValueError("candidate already exists; use reopen for the same hypothesis")
            if label == "qualify":
                for member in json.loads(note)["members"]:
                    row = db.execute("SELECT label FROM events WHERE candidate=? ORDER BY rowid DESC LIMIT 1",
                                     (member,)).fetchone()
                    if not row or row["label"] != "advance":
                        raise ValueError(f"stack member has no current advance: {member}")
        elif label == "reopen":
            if not last or last["label"] not in OUTCOMES:
                raise ValueError("only a closed hypothesis can be reopened")
        elif not last or last["label"] in OUTCOMES:
            raise ValueError("candidate must be open")
        if label in ("advance", "drop"):
            since_reopen = [e["rowid"] for e in events if e["label"] == "reopen"]
            if not any(e["label"] == "screen" and e["rowid"] > max(since_reopen, default=0) for e in events):
                raise ValueError("a decisive verdict requires a screen in this attempt")
        stamp = time.time_ns()
        previous = db.execute("SELECT utc_ns FROM events ORDER BY rowid DESC LIMIT 1").fetchone()
        if previous and stamp < previous["utc_ns"]:
            raise ValueError("campaign wall clock moved backwards")
        return db.execute("INSERT INTO events VALUES (?,?,?,?,?)",
                          (candidate, time.monotonic_ns(), stamp, label, note)).lastrowid


def gpu_lock_path():
    return Path.home() / "Library/Caches/Nemo/frontier/gpu.lock"


@contextmanager
def waiting_ticket(directory, candidate):
    # Readers see a complete ticket; the OS drops its lease if a waiter dies.
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".ticket-", delete=False) as ticket:
        temporary = Path(ticket.name)
        published = temporary.with_suffix(".waiting")
        try:
            fcntl.flock(ticket, fcntl.LOCK_EX)
            ticket.write(json.dumps(dict(candidate=candidate, pid=os.getpid(), utc_ns=time.time_ns())).encode())
            ticket.flush()
            temporary.rename(published)
            yield
        finally:
            published.unlink(missing_ok=True)
            temporary.unlink(missing_ok=True)


def host_queue(directory):
    now = time.time_ns()
    waiting = []
    for path in directory.glob("*.waiting"):
        try:
            with path.open("rb") as ticket:
                try:
                    fcntl.flock(ticket, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    data = json.load(ticket)
                    waiting.append(dict(candidate=data["candidate"], pid=data["pid"],
                                        wait_s=max(0, (now-data["utc_ns"]) / 1e9)))
        except FileNotFoundError:
            continue
    return dict(depth=len(waiting), oldest_wait_s=max((w["wait_s"] for w in waiting), default=None),
                waiting=waiting)


def gpu_command(db, candidate, command, lock_path):
    """Serialize cooperating runs across campaigns. The supervisor inherits the lease."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        token = write_event(db, candidate, "queue", json.dumps({"pid": os.getpid(), "lock": str(lock_path)}), admission=True)
        try:
            with waiting_ticket(lock_path.parent, candidate):
                fcntl.flock(lock, fcntl.LOCK_EX)
            token = write_event(db, candidate, "screen", json.dumps(command), expected=token)
            if token is None:
                raise ValueError("queue entry superseded before admission")
            # On interruption, let the supervisor terminate its own worker group
            # and finish cleanup before releasing the slot or starting review.
            proc = subprocess.Popen(command, pass_fds=(lock.fileno(),))
            try:
                return proc.wait()
            except (KeyboardInterrupt, SystemExit):
                proc.send_signal(signal.SIGTERM)
                proc.wait()
                raise
        finally:
            lock.close()
            if token is not None:
                write_event(db, candidate, "review", "GPU slot released or wait cancelled", expected=token)


def main():
    args = arguments()
    if args.action != "start" and not args.db.is_file():
        raise ValueError("campaign database does not exist")
    with closing(sqlite3.connect(args.db, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute(SCHEMA)
        if args.action == "report":
            rows = db.execute("SELECT * FROM events ORDER BY rowid").fetchall()
            result = report(rows, time.time_ns())
            result["host_gpu_queue"] = host_queue(gpu_lock_path().parent)
            print(json.dumps(result, indent=2))
        elif args.action == "history":
            rows = db.execute("SELECT * FROM events WHERE candidate=? ORDER BY rowid", (args.candidate,))
            print(json.dumps([dict(r) for r in rows], indent=2))
        elif args.action == "start":
            label = "qualify" if args.qualifies else "design"
            note = json.dumps({"hypothesis": args.hypothesis, "members": args.qualifies})
            write_event(db, args.candidate, label, note, start=True)
        elif args.action == "stop":
            write_event(db, args.candidate, args.outcome, receipt_note(args.receipt))
        elif args.action == "reopen":
            write_event(db, args.candidate, "reopen", args.reason)
        elif args.action == "phase":
            write_event(db, args.candidate, args.phase, "")
        else:
            if args.command[:1] == ["--"]:
                args.command = args.command[1:]
            if not args.command:
                raise ValueError("run requires a command after the phase")
            if args.action == "gpu":
                def terminate(signum, frame):
                    raise SystemExit(128 + signum)
                signal.signal(signal.SIGTERM, terminate)
                status = gpu_command(db, args.candidate, args.command, gpu_lock_path())
                return status if status >= 0 else 128 - status
            token = write_event(db, args.candidate, args.phase, json.dumps(args.command))
            try:
                status = subprocess.run(args.command).returncode
            finally:
                write_event(db, args.candidate, "review", "command ended", expected=token)
            return status if status >= 0 else 128 - status
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, sqlite3.Error) as exc:
        sys.exit(str(exc))
