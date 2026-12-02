"""Exercise each benchmark CLI as a subprocess without loading a model or GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
PATTERNS = ("benchmark*", "measure-*", "profile-*", "rust_frontier_workload.py")

# Python loads sitecustomize in both the original process and its supervised
# re-exec. Substitute a fake workload at main() entry in the target CLI only.
PROBE = """
import os, sys, time
def probe(frame, event, arg):
    if (event == "call" and frame.f_code.co_name == "main"
            and frame.f_code.co_filename == os.environ["TEST_BENCHMARK_PATH"]):
        sys.setprofile(None)
        deadline = float(os.environ["NEMO_FRONTIER_DEADLINE"])
        print(deadline - time.monotonic(), flush=True)
        time.sleep(float(os.environ["TEST_BENCHMARK_SLEEP"]))
        raise SystemExit(0)
sys.setprofile(probe)
"""


class BenchmarkEntryTests(unittest.TestCase):
    def test_each_entry_uses_the_default_and_inherits_a_shorter_deadline(self):
        paths = sorted({path for pattern in PATTERNS for path in SCRIPTS.glob(pattern)
                        if path.is_file() and path.suffix != ".lock"})
        self.assertTrue(paths)
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, "sitecustomize.py").write_text(textwrap.dedent(PROBE))
            for path in paths:
                self.assertEqual(path.suffix, ".py", f"Expose {path.name} through a supervised Python CLI")
                for timeout in (False, True):
                    with self.subTest(entry=path.name, timeout=timeout):
                        command = [sys.executable, str(path)]
                        if timeout:
                            command = [sys.executable, str(SCRIPTS / "frontier_budget.py"),
                                       "screen", "--seconds", "0.75", "--", *command]
                        env = dict(os.environ, PYTHONPATH=temp, TEST_BENCHMARK_PATH=str(path),
                                   TEST_BENCHMARK_SLEEP="30" if timeout else "0")
                        env.pop("NEMO_FRONTIER_DEADLINE", None)
                        result = subprocess.run(command, env=env, capture_output=True,
                                                text=True, timeout=5)
                        self.assertEqual(result.returncode, 124 if timeout else 0, result.stderr)
                        receipts = [json.loads(line) for line in result.stderr.splitlines()
                                    if line.startswith("{")]
                        self.assertEqual(len(receipts), 1, result.stderr)
                        budget = 0.75 if timeout else 60
                        self.assertEqual(receipts[0]["seconds"], budget)
                        self.assertEqual(receipts[0]["outcome"],
                                         "inconclusive_timeout" if timeout else "completed")
                        self.assertGreater(float(result.stdout), 0)
                        self.assertLessEqual(float(result.stdout), budget)
