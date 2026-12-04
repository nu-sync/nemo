"""Run with the Pillow environment provisioned by scripts/record-preview.py."""

import importlib.util
from pathlib import Path
import runpy
import unittest


@unittest.skipUnless(importlib.util.find_spec("PIL"), "requires the video recorder's Pillow environment")
class ContactSheetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = Path(__file__).resolve().parents[1] / "record-preview.py"
        cls.steps = staticmethod(runpy.run_path(str(script))["sheet_steps"])

    def test_each_draft_keeps_its_own_meter_and_video_time(self):
        steps = self.steps([
            (0, "a", "-", "false"),
            (1, "b", "early", "true"),
            (2, "c", "late", "true"),
        ], matched=True)
        self.assertEqual([(s[0], s[3]) for s in steps], [
            (0, ["a"]), (1, ["early", "b"]), (2, ["late", "c"]), (None, ["final.png"]),
        ])
        self.assertIn("Exact match", steps[-1][2])

    def test_no_invented_draft_or_match_when_only_the_final_text_arrived(self):
        steps = self.steps([(0, "meter", "-", "false")], matched=False)
        self.assertEqual([s[3] for s in steps], [["meter"], ["final.png"]])
        self.assertIn("No reference", steps[-1][2])

    def test_unchanged_draft_appears_only_once(self):
        steps = self.steps([(1, "a", "draft", "true"), (2, "b", "draft", "false")], matched=False)
        self.assertEqual([s[3] for s in steps], [["draft", "a"], ["final.png"]])
