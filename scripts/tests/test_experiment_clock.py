import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import experiment_clock as clock


class ExperimentClockTests(unittest.TestCase):
    def test_parallel_candidates_and_reopened_decisions(self):
        with sqlite3.connect(":memory:") as db:
            db.row_factory = sqlite3.Row
            db.execute(clock.SCHEMA)

            def event(second, candidate, phase, note="", **opts):
                with patch.object(clock.time, "time_ns", return_value=second * 10**9):
                    return clock.write_event(db, candidate, phase, note, **opts)

            event(0, "a", "design", start=True)
            with self.assertRaises(ValueError):
                event(1, "a", "design", start=True)
            event(1, "b", "design", start=True)
            event(2, "a", "screen")
            event(4, "a", "advance")
            event(5, "a", "reopen")
            with self.assertRaises(ValueError):
                event(6, "a", "advance")
            event(6, "a", "screen")
            event(8, "a", "drop")
            with self.assertRaises(ValueError):
                event(9, "stack", "qualify", '{"members":["a"]}', start=True)
            rows = db.execute("SELECT * FROM events ORDER BY rowid").fetchall()
            report = clock.report(rows, 10 * 10**9)
            self.assertEqual(report["decisive_experiments_per_hour"], 360)
            results = report["experiment"]
            self.assertEqual(results["oldest_open_s"], 9)
            self.assertEqual(results["all_closed"], dict(n=1, p50_s=8, p95_s=8))
            self.assertEqual(results["candidate_seconds_by_phase"]["awaiting_reopen"], 1)
            self.assertEqual(sum(results["candidate_seconds_by_phase"].values()), 17)

    def test_cli_commands_receipts_and_stack_linkage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def cli(*args, code=0):
                proc = subprocess.run([sys.executable, SCRIPTS / "experiment_clock.py",
                                       "--db", root / "clock.db", *args], capture_output=True, text=True)
                self.assertEqual(proc.returncode, code, proc.stderr)
                return proc.stdout

            cli("start", "one", "skip input copy")
            cli("run", "one", "build", "--", sys.executable, "-c", "raise SystemExit(17)", code=17)
            receipt = root / "receipt.json"
            cli("stop", "one", "advance", receipt, code=1)
            receipt.write_text('{"result":"verified"}')
            cli("stop", "one", "advance", receipt, code=1)
            cli("run", "one", "screen", "--", sys.executable, "-c", "pass")
            cli("stop", "one", "advance", receipt)
            cli("start", "combined", "paced qualification", "--qualifies", "one")
            cli("phase", "combined", "screen")
            cli("stop", "combined", "inconclusive", receipt)
            results = json.loads(cli("report"))
            self.assertEqual(results["qualified_fraction_of_closed_stacks"], 0)
            self.assertEqual(results["experiment"]["all_closed"]["n"], 1)
            events = json.loads(cli("history", "one"))
            self.assertEqual([row["label"] for row in events],
                             ["design", "build", "review", "screen", "review", "advance"])
            self.assertEqual(len(json.loads(events[-1]["note"])["sha256"]), 64)
