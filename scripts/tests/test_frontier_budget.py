import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frontier_budget import signal_group  # noqa: E402

RUNNER = [sys.executable, str(Path(__file__).resolve().parents[1] / "frontier_budget.py")]


class FrontierBudgetTests(unittest.TestCase):
    def test_screen_cap_and_explicit_checkpoint(self):
        for options in (["screen", "--seconds", "61"], ["checkpoint", "--seconds", "90"],
                        ["checkpoint", "--reason", "promotion"], ["screen", "--seconds", "nan"],
                        ["checkpoint", "--reason", "regression", "--seconds", "inf"]):
            self.assertEqual(subprocess.run(RUNNER + options + ["--", "/usr/bin/true"],
                                            capture_output=True).returncode, 2)
        run = subprocess.run(RUNNER + ["checkpoint", "--reason", "regression", "--seconds", "90",
                                       "--", "/usr/bin/true"], capture_output=True)
        self.assertEqual(run.returncode, 0)
        self.assertEqual(json.loads(run.stderr)["outcome"], "completed")

    def test_signalling_a_group_that_already_exited_is_no_error(self):
        # Until someone collects its status, macOS answers "not permitted", not "no such process".
        process = subprocess.Popen(["/usr/bin/true"], start_new_session=True, stdout=subprocess.PIPE)
        process.stdout.read()
        time.sleep(0.1)
        signal_group(process.pid, signal.SIGKILL)
        process.communicate()
        signal_group(process.pid, signal.SIGKILL)

    def test_command_failure_preserves_status(self):
        run = subprocess.run(RUNNER + ["screen", "--", sys.executable, "-c", "raise SystemExit(7)"],
                             capture_output=True)
        self.assertEqual(run.returncode, 7)
        self.assertEqual(json.loads(run.stderr)["outcome"], "failed")

    def test_direct_entry_wraps_once_and_respects_shorter_outer_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "screen.py"
            script.write_text(
                "import os, sys\n"
                f"sys.path.insert(0, {str(Path(RUNNER[1]).parent)!r})\n"
                "from frontier_budget import BUDGET_ENV, supervise_script\n"
                "supervise_script()\n"
                "print(os.environ[BUDGET_ENV])\n"
            )
            for prefix, budget in (([], 60), (RUNNER + ["screen", "--seconds", "2.5", "--"], 2.5)):
                run = subprocess.run(prefix + [sys.executable, str(script)], capture_output=True,
                                     check=True, timeout=5)
                self.assertGreater(float(run.stdout), time.monotonic())
                self.assertEqual(json.loads(run.stderr)["seconds"], budget)

    def test_timeout_kills_stubborn_grandchild(self):
        with tempfile.TemporaryDirectory() as directory:
            pidfile = Path(directory) / "child"
            child = ("import os,signal,time,pathlib;signal.signal(signal.SIGINT,signal.SIG_IGN);"
                     f"pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid()));time.sleep(30)")
            parent = ("import subprocess,sys,time,signal;signal.signal(signal.SIGINT,signal.SIG_IGN);"
                      f"subprocess.Popen([sys.executable,'-c',{child!r}]);time.sleep(30)")
            run = subprocess.run(RUNNER + ["screen", "--seconds", "1", "--", sys.executable,
                                           "-c", parent], capture_output=True, timeout=3)
            self.assertEqual(run.returncode, 124)
            self.assertEqual(json.loads(run.stderr)["outcome"], "inconclusive_timeout")
            pid = int(pidfile.read_text())
            for _ in range(50):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(.01)
            else:
                self.fail("child survived timeout")

    def test_interrupt_returns_without_waiting_for_full_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory) / "ready"
            proc = subprocess.Popen(RUNNER + ["screen", "--", sys.executable, "-c",
                                    f"import pathlib,time;pathlib.Path({str(ready)!r}).touch();time.sleep(30)"],
                                    stderr=subprocess.PIPE)
            try:
                for _ in range(200):
                    if ready.exists():
                        break
                    time.sleep(.01)
                self.assertTrue(ready.exists())
                proc.send_signal(signal.SIGTERM)
                _, err = proc.communicate(timeout=3)
                self.assertEqual(proc.returncode, 130)
                self.assertEqual(json.loads(err.splitlines()[-1])["outcome"], "interrupted")
            finally:
                proc.kill()
                proc.wait()
