"""Record Experiment Cycle Time v1 in a campaign-local SQLite event log."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys
import time

PHASES = ("design", "implement", "build", "queue", "screen", "review")
OUTCOMES = ("advance", "drop", "inconclusive")
SCHEMA = """CREATE TABLE IF NOT EXISTS events
    (candidate TEXT, time_ns INTEGER, utc_ns INTEGER, label TEXT, note TEXT)"""


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path, help="one local database per campaign")
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("start", "phase", "run", "stop", "reopen", "report", "history"):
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
    for kind in ("experiment", "qualification"):
        counts = Counter()
        phases = Counter()
        open_ages = {}
        closed, decisive = [], []
        for candidate, events in histories.items():
            if events[0]["label"] != ("qualify" if kind == "qualification" else "design"):
                continue
            last = events[-1]
            finished = last["label"] in OUTCOMES
            until = last["utc_ns"] if finished else now
            age = (until - events[0]["utc_ns"]) / 1e9
            counts[last["label"] if finished else "open"] += 1
            for i, event in enumerate(events):
                stop = events[i + 1]["utc_ns"] if i + 1 < len(events) else until
                phase = event["label"]
                if phase in OUTCOMES:
                    phase = "awaiting_reopen"
                elif phase in ("qualify", "reopen"):
                    phase = "design"
                phases[phase] += (stop - event["utc_ns"]) / 1e9
            if finished:
                closed.append(age)
                if last["label"] != "inconclusive":
                    decisive.append(age)
            else:
                open_ages[candidate] = age
        summary[kind] = dict(counts=counts, all_closed=durations(closed), decisive=durations(decisive),
                             open_age_s=open_ages, oldest_open_s=max(open_ages.values(), default=None),
                             inconclusive_fraction=counts["inconclusive"] / len(closed) if closed else None,
                             candidate_seconds_by_phase=phases)
    summary["campaign_elapsed_s"] = elapsed
    summary["decisive_experiments_per_hour"] = (
        summary["experiment"]["decisive"]["n"] * 3600 / elapsed if elapsed else None)
    qual = summary["qualification"]
    summary["qualified_fraction_of_closed_stacks"] = (
        qual["counts"]["advance"] / qual["all_closed"]["n"] if qual["all_closed"]["n"] else None)
    return {"contract_version": 1, **summary}


def receipt_note(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("a nonempty evidence file is required")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return json.dumps({"receipt": str(path.resolve()), "sha256": digest})


def write_event(db, candidate, label, note, *, start=False, expected=None):
    with db:
        db.execute("BEGIN IMMEDIATE")
        events = db.execute("SELECT rowid, label FROM events WHERE candidate=? ORDER BY rowid",
                            (candidate,)).fetchall()
        last = events[-1] if events else None
        if expected is not None and (not last or last["rowid"] != expected):
            return None  # Another owner has already moved the critical path.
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


def main():
    args = arguments()
    if args.action != "start" and not args.db.is_file():
        raise ValueError("campaign database does not exist")
    with closing(sqlite3.connect(args.db, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute(SCHEMA)
        if args.action == "report":
            rows = db.execute("SELECT * FROM events ORDER BY rowid").fetchall()
            print(json.dumps(report(rows, time.time_ns()), indent=2))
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
