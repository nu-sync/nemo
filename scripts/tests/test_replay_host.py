"""The app start through `open`, with a stand-in replay. No model, GPU or window.

Skipped where the host is not built or no one is logged in to the desktop.
"""

import json
import os
from pathlib import Path
import plistlib
import signal
import subprocess
import sys
import tempfile
import time
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from frontier_budget import BUDGET_ENV  # noqa: E402
import replay_host  # noqa: E402

BENCHMARK = SCRIPTS / "benchmark-replay.py"

# Speaks like nemo-replay and starts a worker the way it starts an engine. Writes both process
# IDs and its parent to a file, then behaves as MODE says.
REPLAY = """#!{python}
import json, os, signal, subprocess, sys, time
worker = subprocess.Popen(["/bin/sleep", "120"])
parent = subprocess.run(["/bin/ps", "-o", "command=", "-p", str(os.getppid())], capture_output=True, text=True).stdout
with open({pids!r} + ".part", "w") as out:
    json.dump({{"replay": os.getpid(), "worker": worker.pid, "host": os.getppid(), "parent": parent}}, out)
os.rename({pids!r} + ".part", {pids!r})
files = [a for a in sys.argv[1:] if a.endswith(".wav")]
for index, name in enumerate(files):
    if {mode!r} == "fail" and index == 1:
        sys.exit("the engine broke")
    if {mode!r} == "hang" and index == 1:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        time.sleep(120)
    print(json.dumps({{
        "file": name, "text": "hello", "formatted": "hello", "stop_to_text_ms": 20.0 + 100 * (index == 2),
        "rust_finalize_ms": 0.01, "mode": "streamed", "decision": "speaker" if index == 3 else "score",
        "metrics": {{"encode_ms": 0.0 if index == 3 else 10.0, "ctc_ms": 0.0, "score_ms": 0.0 if index == 3 else 2.0,
                    "pending_ms": 0.1, "pulse_updates": 4, "commit_updates": 2, "preview_work_ms": 50.0,
                    "phys_footprint_mb": 100.0}},
        "conditions": {{"recording": {{"cpu_ms": 50, "kernel_ms": 20, "ghz": 2.0, "fastest_core_share": 0.1}},
                       "stop": {{"cpu_ms": 10, "kernel_ms": 4, "ghz": 2.0, "fastest_core_share": 0.0}},
                       "other_load": {{"fastest_cores": 6, "fastest_busy": 0.5, "other_cores": 12,
                                      "other_busy": 9.0 if index == 1 else 1.0}}}},
    }}), flush=True)
worker.kill()
"""


def desktop_session():
    try:
        name = subprocess.run(["/bin/launchctl", "managername"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return name.strip() == "Aqua"


def built():
    try:
        return replay_host.find_host()
    except replay_host.HostError:
        return None


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def wait_for(test, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if test():
            return True
        time.sleep(0.02)
    return False


class BundleTests(unittest.TestCase):
    def test_the_app_can_never_show_anything(self):
        with tempfile.TemporaryDirectory() as temp:
            program = Path(temp) / replay_host.HOST_NAME
            program.write_text("")
            app = replay_host.make_bundle(program)
            self.assertEqual(replay_host.make_bundle(program), app, "one app for one host, not one per run")
            self.assertEqual(len(list(Path(temp).iterdir())), 2)
            info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
            self.assertTrue(info["LSBackgroundOnly"])
            self.assertTrue((app / "Contents/MacOS" / info["CFBundleExecutable"]).is_file())

    def test_a_missing_host_names_both_ways_out(self):
        with tempfile.TemporaryDirectory() as temp:
            original, replay_host.REPO_ROOT = replay_host.REPO_ROOT, Path(temp)
            try:
                with self.assertRaises(replay_host.HostError) as raised:
                    replay_host.find_host([Path(temp) / "nemo-replay"])
            finally:
                replay_host.REPO_ROOT = original
            self.assertIn(replay_host.BUILD, str(raised.exception))
            self.assertIn("--launch shell", str(raised.exception))


@unittest.skipUnless(sys.platform == "darwin" and built() and desktop_session(),
                     f"needs a desktop session and {replay_host.BUILD}")
class AppStartTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "models/rev").mkdir(parents=True)
        self.pids = self.root / "pids.json"
        self.report = self.root / "report.json"

    def start(self, mode, *options, supervisor=()):
        replay = self.root / "nemo-replay"
        replay.write_text(REPLAY.format(python=sys.executable, pids=str(self.pids), mode=mode))
        replay.chmod(0o755)
        env = {key: value for key, value in os.environ.items() if key != BUDGET_ENV}
        process = subprocess.Popen(
            [sys.executable, "-B", *supervisor, str(BENCHMARK), "--candidate-bin", str(replay),
             "--models-dir", str(self.root / "models"), "--model-rev", "rev", "--suite", "stop-workload",
             "--band", "short", "--limit", "4", "--output", str(self.report), *options],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        self.addCleanup(lambda: [stream.close() for stream in (process.stdout, process.stderr)])
        return process

    def running(self):
        self.assertTrue(wait_for(self.pids.is_file, 40), "the replay did not start")
        return json.loads(self.pids.read_text())

    def assert_nothing_left(self, started):
        for name in started.keys() - {"parent"}:
            self.assertTrue(wait_for(lambda: not alive(started[name])), f"the {name} was left running")

    def test_success_runs_under_the_app_and_reports_what_the_mac_did(self):
        out, err = self.start("succeed").communicate(timeout=90)
        started = self.running()
        self.assertIn("NemoReplayHost.app", started["parent"], err)
        self.assert_nothing_left(started)
        report = json.loads(self.report.read_text())
        self.assertEqual((report["launch"], report["complete"]), ("app", True))
        arm = report["candidate"]
        self.assertEqual(arm["conditions"]["stalls"]["count"], 1)
        self.assertEqual(arm["instant_finishes"], 1)
        # Index 0 is the warmup, so the busy clip is the first scored one.
        self.assertIn("cores", arm["rows"][0]["busy_with"])
        self.assertIn("NOT A QUIET RUN", out)
        self.assertIn("STALLED", out)

    def test_shell_start_is_still_there(self):
        self.start("succeed", "--launch", "shell").communicate(timeout=90)
        started = self.running()
        self.assertNotIn("NemoReplayHost.app", started["parent"])
        self.assertEqual(json.loads(self.report.read_text())["launch"], "shell")

    def test_a_failed_replay_reports_why_and_leaves_nothing(self):
        process = self.start("fail")
        _out, err = process.communicate(timeout=90)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("the engine broke", err)
        self.assert_nothing_left(self.running())

    def test_a_deadline_leaves_nothing(self):
        supervisor = (str(SCRIPTS / "frontier_budget.py"), "checkpoint", "--reason", "regression",
                      "--seconds", "12", "--", sys.executable, "-B")
        process = self.start("hang", supervisor=supervisor)
        process.communicate(timeout=60)
        self.assertEqual(process.returncode, 124)
        self.assert_nothing_left(self.running())

    def test_ctrl_c_and_kill_9_leave_nothing(self):
        # A person interrupts the supervisor the benchmark re-executes itself under. kill -9 of
        # either process runs no cleanup in it, so something else must notice.
        for name, victim in (("SIGINT", "supervisor"), ("SIGTERM", "supervisor"),
                             ("SIGKILL", "supervisor"), ("SIGKILL", "benchmark")):
            with self.subTest(signal=name, victim=victim):
                self.pids.unlink(missing_ok=True)
                process = self.start("hang")
                started = self.running()
                benchmark = int(subprocess.run(["/usr/bin/pgrep", "-P", str(process.pid)],
                                               capture_output=True, text=True).stdout.split()[0])
                os.kill(process.pid if victim == "supervisor" else benchmark, getattr(signal, name))
                process.communicate(timeout=30)
                self.assertNotEqual(process.returncode, 0)
                self.assert_nothing_left({**started, "benchmark": benchmark})


if __name__ == "__main__":
    unittest.main()
