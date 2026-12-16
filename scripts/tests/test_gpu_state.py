from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpu_state


def in_virtual_machine():
    """Hosted checks run on a virtual Mac, whose GPU may list states without entering any."""
    return subprocess.run(["/usr/sbin/sysctl", "-n", "kern.hv_vmm_present"],
                          capture_output=True, text=True).stdout.strip() == "1"


LISTING = '''
+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x1>
    {
      "AppUsage" = ()
      "IOUserClientCreator" = "pid 425, runningboardd"
    }
+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x2>
    {
      "AppUsage" = ({"API"="Metal","lastSubmittedTime"=5,"accumulatedGPUTime"=4000000},{"API"="Metal","accumulatedGPUTime"=1000000})
      "IOUserClientCreator" = "pid 418, WindowServer"
    }
+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x3>
    {
      "AppUsage" = ({"API"="Metal","accumulatedGPUTime"=2000000})
      "IOUserClientCreator" = "pid 418, WindowServer"
    }
+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x4>
    {
      "AppUsage" = ({"API"="Metal","accumulatedGPUTime"=900000000})
      "IOUserClientCreator" = "pid 77, python3.12"
    }
'''


class GpuStateTests(unittest.TestCase):
    def test_the_fastest_state_is_judged_against_the_time_the_gpu_worked(self):
        # The driver lists two states this GPU never enters.
        reading = gpu_state.summarize([("OFF", 20), ("P1", 10), ("P12", 0), ("P13", 70), ("P14", 0), ("P15", 0)], joules=3.5)
        self.assertAlmostEqual(reading["top_share"], 70 / 80)
        self.assertEqual(reading["fastest"], 3)
        self.assertEqual(reading["states"], {"OFF": .2, "P1": .1, "P13": .7})
        self.assertEqual(reading["joules"], 3.5)

    def test_a_gpu_that_did_no_work_has_no_top_share(self):
        self.assertIsNone(gpu_state.summarize([("OFF", 50), ("P1", 0), ("P13", 0)])["top_share"])
        self.assertEqual(gpu_state.summarize([]), {"top_share": None, "fastest": None, "states": {}, "joules": None})

    def test_a_capped_gpu_shows_as_time_below_the_fastest_state_seen(self):
        states = ["OFF", "P11", "P12", "P13", "P14"]
        cool = gpu_state.summarize(list(zip(states, [2, 0, 1, 97, 0])))
        capped = gpu_state.summarize(list(zip(states, [2, 45, 45, 8, 0])), top=cool["fastest"])
        self.assertAlmostEqual(capped["top_share"], 8 / 98)
        self.assertEqual(capped["fastest"], 3, "a capped reading does not lower the fastest state")

    def test_a_brief_visit_to_a_faster_state_does_not_become_the_fastest(self):
        reading = gpu_state.summarize([("OFF", 0), ("P12", 95), ("P13", 5)], top=None)
        self.assertEqual(reading["fastest"], 1)
        self.assertAlmostEqual(reading["top_share"], .95)

    def test_gpu_time_is_added_up_for_each_process(self):
        self.assertEqual(gpu_state.parse_clients(LISTING),
                         {"runningboardd[425]": 0, "WindowServer[418]": 7_000_000, "python3.12[77]": 900_000_000})

    def test_others_leaves_out_the_busiest_process_and_the_idle_ones(self):
        before = {"python3.12[77]": 100_000_000, "WindowServer[418]": 1_000_000, "Chrome[9]": 0}
        after = {"python3.12[77]": 900_000_000, "WindowServer[418]": 41_000_000, "Chrome[9]": 500_000, "New[5]": 190_000_000}
        self.assertEqual(gpu_state.others(before, after), [("New[5]", 190.0), ("WindowServer[418]", 40.0)])
        self.assertEqual(gpu_state.others({}, {}), [])

    def test_the_thermal_level_is_read_or_unknown(self):
        answered = subprocess.CompletedProcess([], 0, "com.apple.system.thermalpressurelevel 2\n", "")
        with patch.object(gpu_state.subprocess, "run", return_value=answered):
            self.assertEqual(gpu_state.thermal_level(), 2)
        with patch.object(gpu_state.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "")):
            self.assertIsNone(gpu_state.thermal_level())
        with patch.object(gpu_state.subprocess, "run", side_effect=OSError("no notifyutil")):
            self.assertIsNone(gpu_state.thermal_level())

    def test_a_machine_without_the_readings_gets_no_meter_and_no_clients(self):
        with patch.object(gpu_state, "_libraries", side_effect=OSError("no libIOReport")):
            self.assertIsNone(gpu_state.meter())
        with patch.object(gpu_state.subprocess, "run", side_effect=OSError("no ioreg")):
            self.assertEqual(gpu_state.clients(), {})

    @unittest.skipUnless(sys.platform == "darwin", "reads this Mac's GPU")
    def test_this_mac_reports_its_gpu_states(self):
        reader = gpu_state.meter()
        if reader is None:
            self.skipTest("this Mac does not report GPU states")
        reading = reader.read()
        if not reading["states"] and in_virtual_machine():
            self.skipTest("a virtual machine's GPU has no frequency states")
        self.assertEqual(set(reading), {"top_share", "fastest", "states", "joules"})
        self.assertAlmostEqual(sum(reading["states"].values()), 1, places=6)


if __name__ == "__main__":
    unittest.main()
