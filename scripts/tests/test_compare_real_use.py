"""The reality check on made-up logs: same boundary, matched length, and only aggregates out."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("compare_real_use", SCRIPTS / "compare-real-use.py")
compare_real_use = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_real_use)

SECRET = "Secret Microphone"


def dictation(number, seconds, text_ms, *, formatted=True, day="2026-12-15", cold=False, kind=None, build="b1"):
    """The events one delivered dictation leaves in the log."""
    base = {"ts": f"{day}T10:{number // 60:02}:{number % 60:02}.000Z", "build": build, "process_pid": 1,
            "dictation": number, **({"session_kind": kind} if kind else {})}
    delivery = {**base, "event": "delivery", "success": True, "outcome": "pasted", "audio_seconds": seconds,
                "decision": "score", "encode_ms": text_ms - 10, "score_ms": 9.0, "pending_ms": 0.5,
                "delivery_ms": 1.5, "stop_to_dispatch_ms": text_ms + 1.5, "delivery_target": SECRET}
    if formatted:
        delivery["stop_to_formatted_text_ms"] = text_ms
    load = [{**base, "event": "model_load", "load_ms": 900, "success": True}] if cold else []
    return [*load, delivery, {**base, "event": "dictation", "outcome": "delivered", "duration_ms": seconds * 1000}]


def replayed(seconds, stop_ms, mac="quiet"):
    return {"clip": f"{seconds}.wav", "audio_seconds": seconds, "stop_to_text_ms": stop_ms, "encode_ms": stop_ms - 10,
            "score_ms": 9.0, "pending_ms": 0.1, "decision": "score", "mac": mac}


class CompareTests(unittest.TestCase):
    def run_cli(self, events, rows, *options, **report):
        with tempfile.TemporaryDirectory() as temp:
            log, result, out = (Path(temp) / name for name in ("log", "result.json", "out.json"))
            log.write_text("\n".join(map(json.dumps, events)))
            result.write_text(json.dumps({"suite": "real-use", "launch": "app", "candidate": {"rows": rows}, **report}))
            printed, errors = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(errors):
                code = compare_real_use.main([str(result), "--log", str(log), "--since", "2026-12-15",
                                              "--output", str(out), *options])
            return code, printed.getvalue(), errors.getvalue(), json.loads(out.read_text()) if out.is_file() else None

    def test_the_gap_compares_equal_lengths_not_whole_samples(self):
        # Stop takes 2 ms per second of speech plus 10 ms more in real use. Real use is longer.
        seconds = [12 + index * 0.1 for index in range(20)]
        events = [event for index, length in enumerate(seconds) for event in dictation(index, length, 2 * length + 30)]
        rows = [replayed(5 + index * 0.25, 2 * (5 + index * 0.25) + 20) for index in range(41)]
        code, printed, _errors, result = self.run_cli(events, rows)
        self.assertEqual(code, 0)
        self.assertEqual(result["matched_dictations"], 20)
        self.assertAlmostEqual(result["measures"]["Stop to text"]["gap"], 10, delta=0.4)
        low, high = result["measures"]["Stop to text"]["gap_ci95"]
        self.assertTrue(low <= 10 <= high)
        self.assertIn("20 of 20 real dictations", printed)

    def test_nothing_about_a_single_dictation_comes_out(self):
        events = [event for index in range(12) for event in dictation(index, 8.123, 44.321 + index)]
        code, printed, errors, result = self.run_cli(events, [replayed(8, 30), replayed(8.2, 31), replayed(8.4, 32)])
        self.assertEqual(code, 0)
        for text in (printed, errors, json.dumps(result)):
            self.assertNotIn(SECRET, text)
            self.assertNotIn("8.123", text)
            self.assertNotIn("10:00:0", text)

    def test_instant_finishes_are_counted_but_do_not_move_the_gap(self):
        events = [event for index in range(12) for event in dictation(index, 8, 40)]
        instant = {**replayed(8, 0.5), "encode_ms": 0.0, "score_ms": 0.0, "decision": "speaker"}
        _code, _printed, _errors, result = self.run_cli(events, [replayed(8, 30), *[instant] * 3])
        self.assertEqual(result["measures"]["Stop to text"]["gap"], 10)
        self.assertEqual(result["shares"]["finished instantly"], {"real": 0.0, "replay": 0.75})

    def test_too_few_matches_give_no_medians(self):
        events = [event for index in range(9) for event in dictation(index, 8, 40)]
        code, printed, errors, result = self.run_cli(events, [replayed(8, 30)])
        self.assertEqual((code, printed, result), (1, "", None))
        self.assertIn("only 9 dictations", errors)
        # Enough dictations, but no clip within a second of their length.
        events = [event for index in range(12) for event in dictation(index, 14, 40)]
        self.assertEqual(self.run_cli(events, [replayed(8, 30)])[0], 1)

    def test_which_dictations_count(self):
        events = [*dictation(1, 8, 40), *dictation(2, 8, 41, formatted=False), *dictation(3, 8, 42, cold=True),
                  *dictation(4, 4.9, 43), *dictation(5, 15.1, 44), *dictation(6, 8, 45, day="2026-12-14"),
                  *dictation(7, 8, 46, kind="dry_run")]
        rows = compare_real_use.real_rows(map(json.dumps, events), "2026-12-15")
        self.assertEqual([row["stop_to_formatted_text_ms"] for row in rows], [40, 41])

    def test_conditions_that_weaken_the_comparison_are_named(self):
        events = [event for index in range(12) for event in dictation(index, 8, 40)]
        rows = [replayed(8, 30), replayed(8.1, 99, mac="busy")]
        _code, printed, _errors, _result = self.run_cli(events, rows, launch="shell")
        self.assertIn("higher clock", printed)
        self.assertIn("not quiet", printed)
        self.assertIn("only 2 replayed Stops", printed)
        _code, printed, _errors, result = self.run_cli(events, rows, "--mac", "quiet")
        self.assertNotIn("not quiet", printed)
        self.assertEqual(result["measures"]["Stop to text"]["replay_median"], 30)

    def test_only_the_newest_build_counts_unless_asked(self):
        older = [event for index in range(12) for event in dictation(index, 8, 80, build="old")]
        newest = [event for index in range(12, 24) for event in dictation(index, 8, 40, build="new")]
        rows = [replayed(8, 30)]
        _code, printed, _errors, result = self.run_cli([*older, *newest], rows)
        self.assertEqual((result["dictations"], result["builds"]), (12, 1))
        self.assertEqual(result["measures"]["Stop to text"]["gap"], 10)
        self.assertIn("(newest build)", printed)
        self.assertNotIn("older engines", printed)
        _code, printed, _errors, result = self.run_cli([*older, *newest], rows, "--all-builds")
        self.assertEqual((result["dictations"], result["builds"]), (24, 2))
        self.assertIn("older engines", printed)
        _code, _printed, _errors, result = self.run_cli([*older, *newest], rows, "--build", "ol")
        self.assertEqual(result["measures"]["Stop to text"]["gap"], 50)

    def test_a_new_build_without_dictations_is_not_replaced_by_the_one_before(self):
        older = [event for index in range(12) for event in dictation(index, 8, 80, build="old")]
        started = {"ts": "2026-12-15T11:00:00.000Z", "event": "start", "build": "new"}
        code, printed, errors, result = self.run_cli([*older, started], [replayed(8, 30)])
        self.assertEqual((code, printed, result), (1, "", None))
        self.assertIn("--all-builds", errors)


if __name__ == "__main__":
    unittest.main()
