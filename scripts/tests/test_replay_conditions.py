"""Labels, stalls and instant finishes from recorded conditions."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import replay_conditions as conditions  # noqa: E402


def row(stop_ms=20.0, busy=1.0, *, gpu=0.01, thermal=0, power="ac", decision="score", **extra):
    seen = {
        "recording": {"cpu_ms": 100.0, "kernel_ms": 40.0, "ghz": 2.0, "fastest_core_share": 0.05},
        "stop": {"cpu_ms": 20.0, "kernel_ms": 9.0, "ghz": 2.1, "fastest_core_share": 0.0},
        "other_load": {"fastest_cores": 6, "fastest_busy": 0.2, "other_cores": 12, "other_busy": busy},
        "other_gpu_share": gpu, "thermal_level": thermal, "power_source": power,
    }
    mac, busy_with = conditions.label(seen)
    model = 0.0 if decision == "speaker" else 8.0
    return {"clip": "clip.wav", "audio_seconds": 8.0, "stop_to_text_ms": stop_ms, "encode_ms": model,
            "score_ms": model, "decision": decision, "conditions": seen, "mac": mac, "busy_with": busy_with, **extra}


class LabelTests(unittest.TestCase):
    def test_each_kind_of_other_work_makes_a_clip_busy(self):
        for made, expected in ((row(busy=5.9), ("quiet", [])), (row(busy=6.0), ("busy", ["cores"])),
                               (row(gpu=0.15), ("busy", ["gpu"])), (row(thermal=1), ("busy", ["thermal"])),
                               (row(busy=9, gpu=0.5, thermal=2), ("busy", ["cores", "gpu", "thermal"]))):
            self.assertEqual((made["mac"], made["busy_with"]), expected)

    def test_an_old_replay_binary_is_unknown_and_never_quiet(self):
        self.assertEqual(conditions.label({"thermal_level": 0, "other_gpu_share": 0.0}), ("unknown", []))
        described = conditions.describe([{"stop_to_text_ms": 20.0, "mac": "unknown"}])
        self.assertFalse(described["quiet_run"])
        self.assertIn("NOT RECORDED", conditions.report_lines("candidate", described)[0])

    def test_unrecorded_stops_are_not_called_busy(self):
        unknown = {**row(20), "mac": "unknown", "busy_with": []}
        text = "\n".join(conditions.report_lines("x", conditions.describe([row(20), unknown])))
        self.assertIn("NOT RECORDED for 1 of 2", text)
        self.assertNotIn("NOT A QUIET RUN", text)
        text = "\n".join(conditions.report_lines("x", conditions.describe([row(20), unknown, row(20, busy=9)])))
        self.assertIn("NOT A QUIET RUN. 1 of 3 Stops", text)

    def test_a_chip_with_one_kind_of_core_uses_that_kind(self):
        load = {"fastest_cores": 8, "fastest_busy": 4.0, "other_cores": 0, "other_busy": 0.0}
        self.assertEqual(conditions.label({"other_load": load}), ("busy", ["cores"]))


class SummaryTests(unittest.TestCase):
    def test_quiet_and_busy_stops_are_kept_apart_and_said_aloud(self):
        rows = [row(20), row(22), row(24), row(60, busy=11)]
        described = conditions.describe(rows)
        self.assertFalse(described["quiet_run"])
        self.assertEqual(described["by_mac"]["quiet"]["stop_to_text_ms"]["n"], 3)
        self.assertEqual(described["by_mac"]["quiet"]["stop_to_text_ms"]["max"], 24)
        self.assertEqual(described["by_mac"]["busy"]["median_other_busy_cores"], 11)
        first = conditions.report_lines("candidate", described)[0]
        self.assertTrue(first.startswith("!!!"))
        self.assertIn("1 of 4 Stops", first)

    def test_a_quiet_run_has_no_warning(self):
        described = conditions.describe([row(20), row(21)])
        self.assertTrue(described["quiet_run"])
        text = "\n".join(conditions.report_lines("candidate", described))
        self.assertNotIn("!!!", text)
        self.assertIn("other programs on 0.2 fastest and 1.0 other cores", text)

    def test_battery_power_is_said_aloud(self):
        lines = conditions.report_lines("candidate", conditions.describe([row(20), row(21, power="battery")]))
        self.assertIn("ON BATTERY for 1 of 2", lines[0])

    def test_stalls_are_listed_with_their_surroundings_and_left_out_of_the_usual_tail(self):
        rows = [row(20 + index) for index in range(18)] + [row(140, busy=8), row(95)]
        stalls = conditions.describe(rows)["stalls"]
        self.assertEqual((stalls["count"], stalls["stops"]), (2, 20))
        self.assertEqual([item["stop_to_text_ms"] for item in stalls["rows"]], [140, 95])
        self.assertEqual(stalls["rows"][0]["busy_with"], ["cores"])
        self.assertEqual(stalls["rows"][0]["conditions"]["stop"]["kernel_ms"], 9.0)
        self.assertEqual(stalls["without_stalls_ms"]["max"], 37)

    def test_a_run_of_only_stalls_can_still_be_reported(self):
        self.assertIn("2 of 2", "\n".join(conditions.report_lines("x", conditions.describe([row(100), row(120)]))))

    def test_instant_means_no_model_step_at_stop(self):
        self.assertTrue(conditions.instant(row(decision="speaker")))
        self.assertFalse(conditions.instant(row()))
        # A recording whose last sentence was locked in late still encoded it at Stop.
        self.assertFalse(conditions.instant({**row(decision="speaker"), "encode_ms": 12.0}))

    def test_quiet_pairs_need_both_arms_quiet(self):
        before, after = [row(30), row(30), row(30, busy=9)], [row(25), row(10, busy=9), row(10)]
        self.assertEqual(conditions.quiet_pairs(before, after), {"pairs": 1, "median_stop_ms_delta": -5})


class SamplerTests(unittest.TestCase):
    def test_gpu_share_covers_one_clip_and_leaves_out_the_replay(self):
        class Gpu:
            readings = iter([{"engine[7]": 0, "browser[9]": 0}, {"engine[7]": 900, "browser[9]": 500}])

            def clients(self):
                return next(self.readings)

            def thermal_level(self):
                return 0

            def others(self, before, after, owned_pids):
                return [(name, after[name] - before[name]) for name in after
                        if not any(name.endswith(f"[{pid}]") for pid in owned_pids)]

        sampler = conditions.ClipSampler(Gpu(), iter([10.0, 12.0]).__next__, power=lambda: "ac")
        self.assertIsNone(sampler.sample((7,)))
        self.assertEqual(sampler.sample((7,)), {"thermal_level": 0, "power_source": "ac", "other_gpu_share": 0.25})


if __name__ == "__main__":
    unittest.main()
