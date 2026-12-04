"""Keep the duration comparison tied to the same recordings and reference endings."""

from pathlib import Path
import runpy
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
benchmark = runpy.run_path(str(SCRIPTS / "benchmark-nemo-fast-lengths.py"))


class DurationWorkloadTests(unittest.TestCase):
    def test_both_orders_cover_each_length_and_keep_the_anchor_separate(self):
        for group, lengths in [("a", [15.40, 20.40, 29.85, 45.10]),
                               ("b", [14.55, 21.01, 29.02, 45.52])]:
            with self.subTest(group=group):
                workload, _ = benchmark["workload"](group)
                anchor, *clips = workload["clips"]
                self.assertEqual(anchor["suite"], "anchor")
                self.assertEqual(anchor["id"], "short-01-field-report")
                self.assertEqual([clip["suite"] for clip in clips], ["duration"] * 4)
                self.assertEqual([(c["end_frame"] - c["start_frame"]) / 16000 for c in clips], lengths)

    def test_long_excerpts_use_only_the_spoken_part_of_the_reference(self):
        recipe = benchmark["workload"]("a")[0]["clips"][-1]
        review = benchmark["workload"]("b")[0]["clips"][-1]
        self.assertTrue(recipe["text"].startswith("For tonight"))
        self.assertTrue(recipe["text"].strip().endswith("over direct heat."))
        self.assertTrue(review["text"].startswith("and understand which files"))
        self.assertTrue(review["text"].strip().endswith("questions that remain open."))
