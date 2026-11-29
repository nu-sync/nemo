import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("profile_mlx_stages", SCRIPTS / "profile-mlx-stages.py")
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


def logged(request, total, **ms):
    return {"request": request, "audio_seconds": 5.0, "total_ms": total, "ms": ms,
            "counts": {"passes": 2, "proposed": 16, "accepted": 12, "hint_offered": 15, "hint_accepted": 15}}


def record(mode, request_ms, text="lunch", stages=None):
    return {"mode": mode, "fixture": "005s-lunch", "text": text, "request_ms": request_ms, "stages": stages}


class StageProfileTests(unittest.TestCase):
    def test_stage_lines_attach_previews_to_the_final_request_that_follows(self):
        entries = [logged("preview", 150), logged("final", 120), logged("preview interrupted", 40),
                   logged("preview", 160), logged("final", 130)]
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "inference.log"
            log.write_text("[mlx-serve] preview started\n" + "".join(
                profile.LOG_PREFIX + json.dumps(entry) + "\n" for entry in entries))
            recordings = profile.stage_lines(log)
        self.assertEqual([r["final"]["total_ms"] for r in recordings], [120, 130])
        self.assertEqual([[p["total_ms"] for p in r["previews"]] for r in recordings], [[150], [40, 160]])

    def test_summary_reports_medians_the_clock_cost_and_time_outside_the_stages(self):
        staged = [{"final": logged("final", total, verify_hint=80.0, verify=total - 80.0),
                   "previews": [logged("preview", 150), logged("preview", 50)]} for total in (100, 120, 110)]
        records = [record("stages", stage["final"]["total_ms"] + 5, stages=stage) for stage in staged]
        records += [record("plain", ms) for ms in (100, 104, 96)]
        (row,) = profile.summarize(records, ["005s-lunch", "010s-garden"])
        self.assertEqual((row["rounds"], row["plain_request_ms"], row["staged_request_ms"]), (3, 100, 115))
        self.assertAlmostEqual(row["clock_overhead_percent"], 15)
        self.assertEqual((row["outside_helper_stages_ms"], row["stages_ms"]["verify"]), (5, 30.0))
        self.assertEqual((row["stages_ms"]["prefill"], row["previews"], row["preview_ms"]), (0.0, 2, 200))
        self.assertEqual(row["transcripts"], 1)
        self.assertIn("| 005s-lunch | 100 ms |", profile.table([row]))
        self.assertIn("| 2 | 12/16 | 15/15 |", profile.table([row]))

    def test_summary_counts_distinct_transcripts_across_both_modes(self):
        stage = {"final": logged("final", 100, verify=100.0), "previews": []}
        records = [record("stages", 105, stages=stage), record("plain", 100, text="launch")]
        self.assertEqual(profile.summarize(records, ["005s-lunch"])[0]["transcripts"], 2)

    def test_an_interrupted_replay_asks_nemo_to_stop_so_it_can_stop_its_helper(self):
        import subprocess
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            nemo = Path(directory) / "nemo"
            nemo.write_text("#!/bin/sh\n"
                            'trap \'echo asked > "$NEMO_DATA_DIR/stopped"; exit 0\' TERM\n'
                            'echo ready > "$NEMO_DATA_DIR/started"\n'
                            "while :; do sleep 0.05; done\n")
            nemo.chmod(0o755)

            def interrupted(process, timeout=None):
                while not (Path(directory) / "started").exists():
                    pass
                raise KeyboardInterrupt

            with patch.object(subprocess.Popen, "communicate", interrupted), self.assertRaises(KeyboardInterrupt):
                profile.replay(nemo, Path(directory), [Path("one.wav")], True)
            self.assertEqual((Path(directory) / "stopped").read_text(), "asked\n",
                             "nemo was terminated, not killed, so its own shutdown ran")

    def test_a_competitor_that_runs_only_inside_a_replay_is_noticed(self):
        import subprocess
        import time

        with profile.CompetitorWatch("nemo-test-competi[t]or-absent") as quiet:
            time.sleep(.6)
        self.assertFalse(quiet.seen)
        with profile.CompetitorWatch("sleep 3[.]25") as watch:
            job = subprocess.Popen(["/bin/sleep", "3.25"])
            deadline = time.monotonic() + 3
            while not watch.seen and time.monotonic() < deadline:
                time.sleep(.05)
            job.kill()
            job.wait()
        self.assertTrue(watch.seen)


if __name__ == "__main__":
    unittest.main()
