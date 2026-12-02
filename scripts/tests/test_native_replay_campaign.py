import fcntl
import json
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from experiment_clock import host_queue, report
from native_replay import digest, load_cases, review


class ReplayCampaignTests(unittest.TestCase):
    def test_two_pass_replay_keeps_only_the_accepted_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def seal(name, contents):
                path = root / name
                path.write_bytes(contents)
                return {"path": str(path), "sha256": digest(path)}

            def capture(name, tokens, ids, proposal, accepted, committed, current):
                payload = b"".join(bytes([token]) * 5376 for token in tokens)
                frame = seal(name + ".nvr1", struct.pack("<II", len(tokens), len(ids)) + payload)
                meta = {"rows": len(tokens), "scored_rows": len(ids), "mlx_ids": ids, "proposal": proposal,
                        "accepted": accepted, "committed_before": committed, "current": current, "eos": [99],
                        "mlx_pass_rows": len(tokens) if current is None else len(ids)}
                return {"frame": frame, "meta": seal(name + ".json", json.dumps(meta).encode())}

            stock = {"rows": [{"clip": "clip", "decoder": "pinned-mlx", "text": "text", "formatted": "Text"}]}
            suite = {"stock_visit": seal("stock.json", json.dumps(stock).encode())}
            for label, accepted, ids in (("affected", [1], [1, 9, 8]), ("guard", [1, 2], [1, 2, 9])):
                first = capture(label + "-first", [30, 31, 1, 2], ids,
                                [1, 2], len(accepted), [], None)
                second = capture(label + "-second", [30, 31, *accepted, 9, 10], [10, 99],
                                 [10], 1, accepted, 9)
                suite[label] = {"clip": "clip", "passes": [first, second]}

            cases = load_cases(suite)
            for label, prefix in (("affected", 3), ("guard", 4)):
                frame = cases[label]["frames"][1]
                self.assertEqual((frame["rows"], frame["heads"], frame["prefix"]), (2, 2, prefix))
                self.assertEqual(frame["payload"], b"\x09" * 5376 + b"\x0a" * 5376)

            # Re-seal a frame with one corrupted retained row. Only the rejected suffix may change.
            suite["affected"]["passes"][1] = capture("corrupt", [30, 32, 1, 9, 10], [10, 99],
                                                      [10], 1, [1], 9)
            with self.assertRaisesRegex(ValueError, "capture geometry, prefix or acceptance differs"):
                load_cases(suite)

    def test_queue_is_excluded_from_active_ect_and_visible_while_waiting(self):
        rows = [dict(candidate="example", utc_ns=t*10**9, label=label)
                for t,label in [(0,"design"), (5,"queue"), (25,"screen"), (32,"review"), (35,"advance")]]
        waiting = report(rows[:2], 17*10**9)
        self.assertEqual(waiting["campaign_gpu_queue"]["oldest_wait_s"], 12)
        self.assertEqual(waiting["campaign_gpu_queue"]["depth"], 1)
        self.assertEqual(waiting["experiment"]["active_open_s"]["example"], 5)
        finished = report(rows, 100*10**9)
        self.assertEqual(finished["experiment"]["active_ect"]["p50_s"], 15)
        self.assertEqual(finished["experiment"]["all_closed"]["p50_s"], 35)
        self.assertEqual(finished["campaign_gpu_queue"]["completed_waits"]["p50_s"], 20)
        self.assertEqual(finished["campaign_gpu_queue"]["depth"], 0)

    def test_real_lock_wait_precedes_supervisor_and_timeout_releases_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            db = home/"test.sqlite"
            env = dict(os.environ, HOME=tmp)
            command = [sys.executable, SCRIPTS/"experiment_clock.py", "--db", db]
            subprocess.run([*command, "start", "trial", "timeout test"], env=env, check=True)
            lock_path = home/"Library/Caches/Nemo/frontier/gpu.lock"
            lock_path.parent.mkdir(parents=True)
            child = [sys.executable, SCRIPTS/"frontier_budget.py", "screen", "--seconds", "0.5", "--",
                     sys.executable, "-c", "import time; time.sleep(8)"]
            with lock_path.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with subprocess.Popen([*command, "gpu", "trial", "--", *child], env=env,
                                      stderr=subprocess.PIPE, text=True) as process:
                    try:
                        with sqlite3.connect(db) as reader:
                            until = time.monotonic()+5
                            while not reader.execute("SELECT 1 FROM events WHERE label='queue'").fetchone():
                                self.assertLess(time.monotonic(), until)
                                time.sleep(.01)
                        while not host_queue(lock_path.parent)["depth"]:
                            self.assertLess(time.monotonic(), until)
                            time.sleep(.01)
                        self.assertEqual(host_queue(lock_path.parent)["waiting"][0]["candidate"], "trial")
                        self.assertIsNone(process.poll())
                    finally:
                        fcntl.flock(lock, fcntl.LOCK_UN)
                    _, stderr = process.communicate(timeout=6)
                    self.assertEqual(process.returncode, 124, stderr)
                    self.assertEqual(json.loads(stderr.splitlines()[-1])["outcome"], "inconclusive_timeout")
                self.assertEqual(host_queue(lock_path.parent)["depth"], 0)
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with sqlite3.connect(db) as reader:
                self.assertEqual([r[0] for r in reader.execute("SELECT label FROM events ORDER BY rowid")],
                                 ["design", "queue", "screen", "review"])

    def test_no_advancement_on_bad_tail_or_timeout(self):
        events = []
        for case in ("affected", "guard"):
            for order in ("AB", "BA"):
                for candidate in (8, 8, 11):
                    events.append(dict(type="pair", case=case, order=order, control_ms=10,
                                       candidate_ms=candidate))
        events.extend([dict(type="planned_complete"), dict(type="cleaned",children=dict(control=0,candidate=0))])
        success = dict(outcome="completed",exit_code=0)
        self.assertEqual(review(events, success)["reason"], "screen tail regression")
        for event in events:
            if event["type"] == "pair":
                event["candidate_ms"] = 8
        self.assertEqual(review(events, success)["outcome"], "advance")
        self.assertEqual(review(events, dict(outcome="inconclusive_timeout", exit_code=124))["outcome"],
                         "inconclusive")
        self.assertEqual(review(events[:-1], success)["outcome"], "inconclusive")
