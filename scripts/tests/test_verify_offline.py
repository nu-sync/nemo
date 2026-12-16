import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("verify_offline", SCRIPTS / "verify-offline.py")
verify_offline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify_offline)


@unittest.skipUnless(sys.platform == "darwin", "uses the macOS sandbox")
class VerifyOfflineTests(unittest.TestCase):
    def spawn(self, *command):
        # The shell prints after any sandbox is in place, then waits for its input to close.
        child = subprocess.Popen([*command, "/bin/sh", "-c", "echo ready; read _"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(child.communicate)
        self.assertEqual(child.stdout.readline(), "ready\n")
        return child.pid

    def test_reads_what_the_kernel_denies_another_process(self):
        denied = {
            None: (False, False),
            "local-only.sb": (True, False),
            "engine-local-only.sb": (True, True),
        }
        for profile, expected in denied.items():
            with self.subTest(profile=profile):
                pid = self.spawn(*(verify_offline.sandboxed(profile) if profile else ()))
                self.assertEqual((verify_offline.kernel_denies(pid, "network-outbound"),
                                  verify_offline.kernel_denies(pid, "device-microphone")), expected)

    def test_finds_children_and_their_command(self):
        pid = self.spawn()
        self.assertIn(pid, verify_offline.children(os.getpid()))
        self.assertIn("echo ready", verify_offline.command_line(pid))


if __name__ == "__main__":
    unittest.main()
