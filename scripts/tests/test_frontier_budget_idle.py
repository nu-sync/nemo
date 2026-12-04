import json
import os
from pathlib import Path
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest


ROOT = Path(__file__).resolve().parents[2]
GUARD = ROOT / ".agents/skills/continuous-hill-climbing/scripts/while_idle.py"


class IdleGuardTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.started = self.root / "started"
        self.status = lambda: dict(activity="idle", active_dictation_id=None, last_completed=None)
        path = self.root / "run/control.sock"
        path.parent.mkdir()

        class Handler(socketserver.StreamRequestHandler):
            def handle(handler):
                if handler.rfile.readline() == b"status-json\n":
                    handler.wfile.write(json.dumps(self.status()).encode() + b"\n")

        server = socketserver.UnixStreamServer(str(path), Handler)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def visit(self, action="", seconds=4):
        command = [sys.executable, str(GUARD), "--live-data-dir", str(self.root),
                   "screen", "--seconds", str(seconds), "--", sys.executable, "-c",
                   f"import os, time, pathlib; pathlib.Path({str(self.started)!r}).write_text(str(os.getpid())); {action}"]
        env = dict(os.environ, NEMO_DATA_DIR=str(self.root / "candidate"))
        env.pop("NEMO_FRONTIER_DEADLINE", None)
        return subprocess.run(command, capture_output=True, timeout=8,
                              env=env)

    def test_idle_preserves_workload_exit(self):
        self.assertEqual(self.visit().returncode, 0)
        self.assertEqual(self.visit("raise SystemExit(3)").returncode, 3)

    def test_idle_still_enforces_the_budget(self):
        self.assertEqual(self.visit("time.sleep(20)", seconds=0.5).returncode, 124)

    def test_busy_or_missing_status_prevents_launch(self):
        for status in (dict(activity="recording"), {}):
            self.status = lambda: status
            self.assertEqual(self.visit().returncode, 75)
            self.assertFalse(self.started.exists())

    def test_live_activity_retires_owned_workload(self):
        self.status = lambda: dict(activity="recording" if self.started.exists() else "idle",
                                   active_dictation_id=None, last_completed=None)
        result = self.visit("time.sleep(20)")
        self.assertEqual(result.returncode, 75, result.stderr)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(self.started.read_text()), 0)

    def test_completed_dictation_invalidates_even_successful_visit(self):
        self.status = lambda: dict(activity="idle", active_dictation_id=None,
                                   last_completed={"id": 1} if self.started.exists() else None)
        result = self.visit()
        self.assertEqual(result.returncode, 75)
        self.assertEqual(json.loads(result.stderr.splitlines()[-1])["outcome"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
