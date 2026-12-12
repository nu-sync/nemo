import fcntl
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

    def visit(self, action="", seconds=4, *, stopped=False):
        command = [sys.executable, str(GUARD), "--live-data-dir", str(self.root),
                   *(["--require-stopped"] if stopped else []),
                   "screen", "--seconds", str(seconds), "--", sys.executable, "-c",
                   f"import os, time, pathlib; pathlib.Path({str(self.started)!r}).write_text(str(os.getpid())); {action}"]
        env = dict(os.environ, NEMO_DATA_DIR=str(self.root / "candidate"))
        env.pop("NEMO_FRONTIER_DEADLINE", None)
        return subprocess.run(command, capture_output=True, timeout=8,
                              env=env)

    def test_idle_preserves_workload_exit(self):
        self.assertEqual(self.visit().returncode, 0)
        self.assertEqual(self.visit("raise SystemExit(3)").returncode, 3)

    @unittest.skipUnless(sys.platform == "darwin", "Darwin lock query")
    def test_stopped_visit_requires_absent_socket_and_unheld_daemon_lock(self):
        lock = self.root / "run/daemon.lock"
        self.assertEqual(self.visit(stopped=True).returncode, 75)
        (self.root / "run/control.sock").unlink()
        self.assertEqual(self.visit(stopped=True).returncode, 75)
        lock.touch()
        with lock.open("rb") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            self.assertEqual(self.visit(stopped=True).returncode, 75)
        self.assertFalse(self.started.exists())
        self.assertEqual(self.visit(stopped=True).returncode, 0)

    @unittest.skipUnless(sys.platform == "darwin", "Darwin lock query")
    def test_launch_during_stopped_visit_yields_without_blocking_startup(self):
        path = self.root / "run/control.sock"
        path.unlink()
        lock = self.root / "run/daemon.lock"
        lock.touch()
        result = self.visit(
            f"import fcntl; f=open({str(lock)!r},'rb'); "
            f"fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); pathlib.Path({str(path)!r}).touch(); "
            "time.sleep(20)", stopped=True)
        self.assertEqual(result.returncode, 75, result.stderr)
        self.assertTrue(path.exists())
        with self.assertRaises(ProcessLookupError):
            os.kill(int(self.started.read_text()), 0)

    @unittest.skipUnless(sys.platform == "darwin", "Darwin lock query")
    def test_brief_launch_invalidates_even_successful_stopped_visit(self):
        path = self.root / "run/control.sock"
        path.unlink()
        path.with_name("daemon.lock").touch()
        os.utime(path.parent, (1, 1))
        result = self.visit(
            f"p=pathlib.Path({str(path)!r}); p.touch(); p.unlink()", stopped=True)
        self.assertTrue(self.started.exists())
        self.assertEqual(result.returncode, 75, result.stderr)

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
