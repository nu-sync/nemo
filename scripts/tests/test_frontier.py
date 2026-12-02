import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("frontier", SCRIPTS / "frontier.py")
frontier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frontier)


def run(pace="warm", reference=None, speed="faster", total=.95, changed=0, state="complete", compared=True):
    return {"state": state, "pace": pace, "reference": reference, "started": "2026-11-30T10:00:00+00:00",
            "revision": {"commit": "abc1234"}, "noise": {"total": .006},
            "comparison": {"total": {"ratio": total, "interval": [total - .02, total + .02]},
                           "p95": {"ratio": total, "interval": [total - .05, total + .05]}} if compared else None,
            "verdict": {"speed": speed}, "quality": {"changed": {f"c{index}": {} for index in range(changed)}}}


SCREEN, CONFIRM, REAL = (run(reference={"saved": "x"}), run(), run(pace="real-time"))


def idea(ideas=None):
    return frontier.propose([] if ideas is None else ideas, "Preview at the pause", 25, "the hint covers all speech",
                            "2026-11-30")


class IdeaTests(unittest.TestCase):
    def test_an_idea_needs_a_prediction_and_its_reasoning(self):
        ideas = []
        first = idea(ideas)
        self.assertEqual((first["id"], first["status"], first["predict_ms"], first["runs"]), ("I-001", "proposed", 25, []))
        self.assertEqual(idea(ideas)["id"], "I-002")
        for predict, why in ((None, "because"), (10, ""), (10, None)):
            with self.assertRaisesRegex(ValueError, "needs --predict-ms and --why"):
                frontier.propose(ideas, "Guess", predict, why, "2026-11-30")
        self.assertEqual(frontier.find(ideas, "i-002")["id"], "I-002")
        with self.assertRaisesRegex(ValueError, "no idea I-009"):
            frontier.find(ideas, "I-009")

    def test_a_run_is_a_screen_a_confirmation_or_a_real_time_run(self):
        self.assertEqual([frontier.stage_of(results) for results in (SCREEN, CONFIRM, REAL)],
                         ["screened", "confirmed", "real-time"])
        with self.assertRaisesRegex(ValueError, "did not finish"):
            frontier.stage_of(run(state="incomplete"))
        with self.assertRaisesRegex(ValueError, "compared nothing"):
            frontier.stage_of(run(compared=False))

    def test_runs_move_an_idea_forward_and_say_what_comes_next(self):
        mine = idea()
        self.assertIn("--baseline installed`", frontier.attach(mine, SCREEN, "runs/a"))
        self.assertEqual(mine["status"], "screened")
        self.assertIn("--real-time", frontier.attach(mine, CONFIRM, "runs/b"))
        self.assertIn("can be kept", frontier.attach(mine, REAL, "runs/c"))
        self.assertEqual(mine["status"], "real-time")
        frontier.attach(mine, SCREEN, "runs/d")
        self.assertEqual(mine["status"], "real-time", "a later screen does not move it back")
        self.assertEqual(mine["runs"][0], {
            "stage": "screened", "started": "2026-11-30T10:00:00+00:00", "output": "runs/a", "commit": "abc1234",
            "speed": "faster", "total_percent": -5.0, "total_interval": [-7.0, -3.0], "p95_percent": -5.0,
            "noise_percent": .6, "transcripts_changed": 0})

    def test_attaching_a_new_report_preserves_each_percentile_change(self):
        result = run()
        result["comparison"].update(p50={"ratio": .93}, p99={"ratio": 1.08})
        summary = frontier.summary_of(result, "out")
        self.assertEqual([summary[key] for key in ("p50_percent", "p95_percent", "p99_percent")],
                         [-7.0, -5.0, 8.0])

    def test_a_faster_run_with_unverified_transcripts_needs_a_clean_confirmation(self):
        for quality in ({"unstable": {"clip": {}}}, {"unaccepted": ["clip"]}):
            with self.subTest(quality=quality):
                trial = idea()
                result = {**REAL, "quality": quality}
                self.assertIn("Verify exact transcripts", frontier.attach(trial, result, "first"))
                self.assertIn("exact transcripts", frontier.unmet(trial, None, False))
                frontier.attach(trial, REAL, "repeat")
                self.assertIsNone(frontier.unmet(trial, None, False))

    def test_the_advice_follows_the_verdict(self):
        advice = lambda **settings: frontier.attach(idea(), run(reference={"saved": "x"}, **settings), "runs/a")
        self.assertIn("Slower. Drop it", advice(speed="slower", total=1.05))
        self.assertIn("could not be trusted", advice(speed="not judged"))
        self.assertIn("--rounds 4", advice(speed="no measurable difference", total=1.0))
        self.assertIn("2 transcripts changed. Stop", advice(changed=2))

    def test_three_runs_without_a_gain_end_an_idea_s_chances(self):
        mine = idea()
        flat = run(reference={"saved": "x"}, speed="no measurable difference", total=1.0)
        self.assertNotIn("in a row", frontier.attach(mine, flat, "runs/a"))
        self.assertNotIn("in a row", frontier.attach(mine, flat, "runs/b"))
        self.assertIn("3 runs in a row without a gain", frontier.attach(mine, flat, "runs/c"))
        frontier.attach(mine, SCREEN, "runs/d")
        self.assertNotIn("in a row", frontier.attach(mine, flat, "runs/e"), "a gain among the last three resets it")

    def test_real_time_reference_and_failed_speed_gate_cannot_release_an_idea(self):
        mine = idea()
        screen = run(pace="real-time", reference={"saved": "earlier"})
        self.assertIn("provisional", frontier.attach(mine, screen, "screen"))
        self.assertIsNotNone(frontier.unmet(mine, None, False))
        trial = {**REAL, "verdict": {"speed": "faster", "meets_speed_gate": False,
                                      "meets_gate": False, "reason": "paced p99 increased"}}
        self.assertIn("paced p99 increased", frontier.attach(mine, trial, "paced"))
        self.assertIn("paced p99 increased", frontier.unmet(mine, None, False))
        trial["verdict"] = {"speed": "faster", "meets_speed_gate": True, "meets_gate": True}
        self.assertIn("can be kept", frontier.attach(mine, trial, "confirmed"))
        self.assertIsNone(frontier.unmet(mine, None, False))

    def test_an_idea_is_kept_only_with_a_faster_real_time_run_or_stated_evidence(self):
        mine = idea()
        with self.assertRaisesRegex(ValueError, "no real-time run is attached"):
            frontier.close(mine, "kept", "2026-11-30", result="-5%")
        frontier.attach(mine, SCREEN, "runs/a")
        frontier.attach(mine, CONFIRM, "runs/b")
        with self.assertRaisesRegex(ValueError, "only real-time runs count"):
            frontier.close(mine, "kept", "2026-11-30", result="-5%")
        frontier.attach(mine, run(pace="real-time", speed="no measurable difference", total=1.0), "runs/c")
        with self.assertRaisesRegex(ValueError, "its real-time run was no measurable difference"):
            frontier.close(mine, "kept", "2026-11-30", result="-5%")
        frontier.attach(mine, REAL, "runs/d")
        with self.assertRaisesRegex(ValueError, "needs --result"):
            frontier.close(mine, "kept", "2026-11-30")
        kept = frontier.close(mine, "kept", "2026-11-30", result="request -5% in real time", pr="31", cost="4 W")
        self.assertEqual((kept["status"], kept["closed"], kept["pr"], kept["cost"]), ("kept", "2026-11-30", "31", "4 W"))
        with self.assertRaisesRegex(ValueError, "already closed as kept"):
            frontier.close(mine, "dropped", "2026-11-30", why="changed my mind")
        with self.assertRaisesRegex(ValueError, "closed as kept. Propose a new idea"):
            frontier.attach(mine, SCREEN, "runs/e")
        daemon = idea()
        frontier.close(daemon, "kept", "2026-11-30", result="finalization 20 ms to under 1 ms",
                       evidence="release-build timing of the parts; the benchmark does not run the daemon")
        self.assertEqual(daemon["status"], "kept")

    def test_changed_transcripts_need_the_maintainer(self):
        mine = idea()
        frontier.attach(mine, run(pace="real-time", changed=1), "runs/a")
        with self.assertRaisesRegex(ValueError, "changed transcripts. Keeping it needs the maintainer's decision"):
            frontier.close(mine, "kept", "2026-11-30", result="-24%")
        self.assertEqual(frontier.next_step(mine), "the maintainer's decision on changed transcripts")
        kept = frontier.close(mine, "kept", "2026-11-30", result="-24%", accepted=True)
        self.assertTrue(kept["maintainer_accepted_transcripts"])

    def test_a_dropped_idea_says_why(self):
        mine = idea()
        with self.assertRaisesRegex(ValueError, "needs --why, with its numbers"):
            frontier.close(mine, "dropped", "2026-11-30")
        dropped = frontier.close(mine, "dropped", "2026-11-30", why="+0.7% (-4.5% to +6.1%)")
        self.assertEqual((dropped["status"], dropped["why_dropped"]), ("dropped", "+0.7% (-4.5% to +6.1%)"))


class LedgerTests(unittest.TestCase):
    def ideas(self):
        ideas = []
        kept, dropped, waiting = idea(ideas), idea(ideas), idea(ideas)
        frontier.attach(kept, REAL, "runs/a")
        frontier.close(kept, "kept", "2026-11-30", result="request -5% | p95 -5%", cost="4 W")
        frontier.close(dropped, "dropped", "2026-11-30", why="no gain")
        frontier.attach(waiting, SCREEN, "runs/b")
        return ideas

    def test_the_tables_list_kept_dropped_and_open_ideas(self):
        text = frontier.tables(self.ideas())
        self.assertIn("| I-001 | Preview at the pause | 25 ms | request -5% \\| p95 -5% (cost: 4 W) |", text)
        self.assertIn("| I-002 | Preview at the pause | no gain |", text)
        self.assertIn("| I-003 | Preview at the pause | screened | the hint covers all speech | "
                      "confirm: `--baseline installed` |", text)
        self.assertLess(text.index("## Shipped"), text.index("## Tried and dropped"))
        self.assertLess(text.index("## Tried and dropped"), text.index("## Open"))

    def test_rendering_replaces_the_tables_and_keeps_the_prose(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "ledger.md"
            ledger.write_text(f"# Ledger\n\nProse above.\n\n{frontier.START}\nold tables\n{frontier.END}\n\nProse below.\n")
            frontier.render(self.ideas(), ledger)
            text = ledger.read_text()
            self.assertTrue(text.startswith("# Ledger\n\nProse above.\n\n"))
            self.assertTrue(text.endswith("\n\nProse below.\n"))
            self.assertNotIn("old tables", text)
            self.assertIn("| I-002 |", text)
            ledger.write_text("no markers")
            with self.assertRaisesRegex(ValueError, "has no <!-- ideas:start -->"):
                frontier.render([], ledger)

    def test_records_round_trip_one_idea_a_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested/ideas.jsonl"
            self.assertEqual(frontier.load(path), [])
            frontier.save(self.ideas(), path)
            self.assertEqual(len(path.read_text().splitlines()), 3)
            self.assertEqual(frontier.load(path), self.ideas())

    def test_the_commands_write_the_records_and_the_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ideas, ledger, results = root / "ideas.jsonl", root / "ledger.md", root / "run"
            ledger.write_text(f"{frontier.START}\n{frontier.END}\n")
            results.mkdir()
            (results / "results.json").write_text(json.dumps(REAL))
            with patch.object(frontier, "IDEAS", ideas), patch.object(frontier, "LEDGER", ledger), \
                 patch("builtins.print"):
                self.assertEqual(frontier.main(["propose", "Hold the GPU", "--predict-ms", "12", "--why", "no ramp"]), 0)
                self.assertEqual(frontier.main(["propose", "No prediction"]), 1)
                self.assertEqual(frontier.main(["close", "I-001", "kept", "--result=-9%"]), 1)
                self.assertEqual(frontier.main(["attach", "I-001", str(root / "missing")]), 1)
                self.assertEqual(frontier.main(["attach", "I-001", str(results)]), 0)
                self.assertEqual(frontier.main(["status"]), 0)
                self.assertEqual(frontier.main(["close", "I-001", "kept", "--result=-9%", "--pr", "22"]), 0)
            self.assertEqual([(entry["id"], entry["status"]) for entry in frontier.load(ideas)], [("I-001", "kept")])
            self.assertIn("| I-001 | Hold the GPU | 12 ms | -9% |", ledger.read_text())

    def test_status_keeps_its_ledger_output_when_showing_the_rust_guide(self):
        for interactive in (True, False):
            with self.subTest(interactive=interactive), \
                 patch.object(sys, "stdout", new_callable=StringIO) as out, \
                 patch.object(sys, "stderr", new_callable=StringIO) as err, \
                 patch.object(out, "isatty", return_value=interactive), \
                 patch.object(err, "isatty", return_value=interactive), \
                 patch.object(frontier, "load", return_value=[idea()]):
                self.assertEqual(frontier.main(["status"]), 0)
                self.assertEqual(out.getvalue(), "I-001  proposed   Preview at the pause\n"
                                 "        next: screen it: `benchmark-stop.py --reference`\n")
                self.assertEqual(err.getvalue(), frontier.RUST_FRONTIER_GUIDE + "\n" if interactive else "")

    def test_the_committed_ledger_matches_the_committed_records(self):
        ideas = frontier.load()
        self.assertTrue(ideas, "the repository's ideas are recorded")
        self.assertEqual(len({entry["id"] for entry in ideas}), len(ideas))
        self.assertIn(frontier.tables(ideas), frontier.LEDGER.read_text(),
                      "run `uv run scripts/frontier.py render` after editing ideas.jsonl")


if __name__ == "__main__":
    unittest.main()
