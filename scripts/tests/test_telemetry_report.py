import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("telemetry_report", SCRIPTS / "telemetry-report.py")
telemetry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(telemetry)


def event(kind, ts, dictation=None, build="aaa", **fields):
    line = dict(event=kind, ts=ts, version="0.2.0", build=build, **fields)
    if dictation is not None:
        line["dictation"] = dictation
    return json.dumps(line)


def delivered(identifier, ts, dispatch_ms, build="aaa"):
    return [
        event("capture_start", ts, identifier, build, success=True, microphone_start_ms=100),
        event("transcription", ts, identifier, build, success=True, audio_seconds=5, request_ms=200,
              reused_model=True, engine="mlx-audio"),
        event("delivery", ts, identifier, build, success=True, stop_to_dispatch_ms=dispatch_ms),
        event("dictation", ts, identifier, build, outcome="delivered", phase="delivery", duration_ms=6000),
    ]


LOG = [
    "Ready", "{bad json", json.dumps(dict(event="delivery", success=True, stop_to_dispatch_ms=1)),
    event("model_load", "2026-11-22T01:00:00.000Z", success=True, load_ms=2600),
    *delivered(1, "2026-11-22T01:01:00.000Z", 250),
    event("capture_start", "2026-11-22T01:02:00.000Z", 2, success=False, error="Could not open AirPods"),
    event("dictation", "2026-11-22T01:02:00.100Z", 2, outcome="failed", phase="microphone",
          error="Could not open AirPods", duration_ms=100),
    event("capture_start", "2026-11-23T01:03:00.000Z", 3, "bbb", success=True, microphone_start_ms=90),
    event("dictation", "2026-11-23T01:03:02.000Z", 3, "bbb", outcome="canceled", phase="recording", duration_ms=2000),
    *delivered(4, "2026-11-23T01:04:00.000Z", 400, "bbb"),
    event("capture_start", "2026-11-23T01:05:00.000Z", 5, "bbb", success=True, microphone_start_ms=95),
]

DAY = 1_795_651_200_000  # 2026-11-26T00:00:00Z in Unix milliseconds. A dictation's ID is its start time.


def at(ms):
    """The timestamp `ms` milliseconds into the fixture day."""
    return f"2026-11-26T00:{ms // 60_000:02}:{ms // 1000 % 60:02}.{ms % 1000:03}Z"


def spoken(start, seconds, request_ms, wait_ms=0.5, **transcription):
    """A delivered dictation that began `start` ms into the fixture day and recorded for `seconds`."""
    identifier, stop = DAY + start, start + 100 + round(seconds * 1000)
    done = stop + 20 + round(wait_ms + request_ms)
    return [
        event("capture_start", at(start + 100), identifier, success=True, microphone_start_ms=100),
        event("audio_finalized", at(stop + 20), identifier, success=True, finalization_ms=20),
        event("inference_started", at(stop + 20 + round(wait_ms)), identifier, stop_to_inference_ms=20 + wait_ms),
        event("transcription", at(done), identifier, success=True, audio_seconds=seconds, request_ms=request_ms,
              reused_model=True, engine="mlx-audio", **transcription),
        event("delivery", at(done + 1), identifier, success=True, delivery_ms=1,
              stop_to_dispatch_ms=21 + wait_ms + request_ms),
        event("dictation", at(done + 1), identifier, outcome="delivered", phase="delivery",
              duration_ms=done + 1 - start),
    ]


def load(began, ended, dictation=None, **fields):
    """A model load that ran from `began` to `ended` ms into the fixture day."""
    return event("model_load", at(ended), dictation, load_ms=ended - began, **fields)


def with_load(dictation, position, line):
    return dictation[:position] + [line] + dictation[position:]


COLD_LOG = [
    load(0, 2_500, success=True),  # The launch preload, finished before anyone dictated.
    *spoken(60_000, 6, 180),
    load(70_000, 72_000, success=True),  # Loaded from the menu between dictations.
    # The preload was still running when recording began, and finished during it.
    *with_load(spoken(120_000, 6, 210), 1, load(118_400, 122_600, DAY + 120_000, success=True)),
    # Stop came first: the worker took the job 900 ms after the audio was final.
    *with_load(spoken(180_000, 1.5, 250, wait_ms=900), 2, load(180_000, 182_520, DAY + 180_000, success=True)),
    # Discarded while loading: the dictation closes before the load notices, so its event has no ID.
    event("capture_start", at(240_100), DAY + 240_000, success=True, microphone_start_ms=100),
    event("dictation", at(243_000), DAY + 240_000, outcome="canceled", phase="recording", duration_ms=3000),
    load(239_999.6, 243_060, success=False, error="Canceled"),
    # Canceled after Stop, still waiting for the load.
    event("capture_start", at(300_100), DAY + 300_000, success=True, microphone_start_ms=100),
    event("audio_finalized", at(301_120), DAY + 300_000, success=True, finalization_ms=20),
    load(300_000, 303_000, DAY + 300_000, success=False, error="Canceled"),
    event("inference_started", at(303_000), DAY + 300_000, stop_to_inference_ms=1900),
    event("transcription", at(303_001), DAY + 300_000, success=False, error="Canceled", audio_seconds=1.0,
          request_ms=None, reused_model=False, engine="mlx-audio", preview_tokens=0),
    event("dictation", at(303_002), DAY + 300_000, outcome="canceled", phase="transcription", duration_ms=3002),
    # The engine did not come up.
    event("capture_start", at(360_100), DAY + 360_000, success=True, microphone_start_ms=100),
    load(360_000, 361_000, DAY + 360_000, success=False, error="Engine did not start"),
    event("dictation", at(361_001), DAY + 360_000, outcome="failed", phase="transcription",
          error="Engine did not start", duration_ms=1001),
]

PREVIEW_LOG = [
    *spoken(60_000, 1.5, 300, preview_tokens=0),
    *spoken(120_000, 2.5, 150, preview_tokens=9),
    *spoken(180_000, 5.5, 160, preview_tokens=20),
    *spoken(240_000, 6.5, 320, preview_tokens=0),
    *spoken(300_000, 7.5, 340, preview_tokens=22),
    *spoken(360_000, 17.0, 400, preview_tokens=40),
    *spoken(420_000, 30.0, 700, preview_tokens=64),
    *spoken(480_000, 9.0, 200),  # A build that did not log preview_tokens yet.
]


class TelemetryReportTests(unittest.TestCase):
    def test_joins_each_dictation_and_counts_outcomes_and_failure_reasons(self):
        summary = telemetry.report(LOG)
        group = summary["groups"]["all"]
        self.assertEqual(summary["unstamped_events_skipped"], 1)
        self.assertEqual((group["dictations"], group["unfinished"]), (5, 1))
        self.assertEqual(group["delivered_rate"], 0.5)
        self.assertEqual(group["outcomes"], {"delivered at delivery": 2, "failed at microphone": 1,
                                             "canceled at recording": 1})
        self.assertEqual(group["failures"], {"Could not open AirPods": 1})
        self.assertEqual(group["failed_steps"], {"capture_start: Could not open AirPods": 1})
        self.assertEqual(group["delivered_timings"]["stop_to_dispatch_ms"]["max"], 400)
        self.assertEqual(group["delivered_timings"]["microphone_start_ms"]["n"], 2)
        self.assertEqual(group["model_loads"]["n"], 1)

    def test_groups_by_build_and_day_so_a_change_can_be_compared(self):
        builds = telemetry.report(LOG, by="build")["groups"]
        self.assertEqual({key: group["dictations"] for key, group in builds.items()}, {"aaa": 2, "bbb": 3})
        self.assertEqual(builds["bbb"]["delivered_timings"]["stop_to_dispatch_ms"]["p50"], 400)
        self.assertEqual(sorted(telemetry.report(LOG, by="day")["groups"]), ["2026-11-22", "2026-11-23"])

    def test_a_time_window_keeps_only_its_events(self):
        late = telemetry.report(LOG, since="2026-11-23")["groups"]["all"]
        self.assertEqual((late["dictations"], late["model_loads"]["n"]), (3, 0))
        early = telemetry.report(LOG, until="2026-11-23")["groups"]["all"]
        self.assertEqual(early["dictations"], 2)

    def test_traces_one_dictation_by_id_last_or_slowest(self):
        self.assertEqual([line["event"] for line in telemetry.trace(LOG, "2")], ["capture_start", "dictation"])
        self.assertEqual({line["dictation"] for line in telemetry.trace(LOG, "last")}, {5})
        self.assertEqual({line["dictation"] for line in telemetry.trace(LOG, "slowest")}, {4})
        with self.assertRaisesRegex(ValueError, "no events for dictation 99"):
            telemetry.trace(LOG, "99")
        with self.assertRaisesRegex(ValueError, "no stamped dictations"):
            telemetry.trace(["Ready"], "last")

    def test_a_dictation_is_cold_when_a_model_load_ran_in_it(self):
        group = telemetry.report(COLD_LOG)["groups"]["all"]
        self.assertEqual((group["dictations"], group["cold_dictations"], group["waited_for_load"]), (6, 5, 2))
        cold, warm = group["cold"], group["warm"]
        self.assertEqual(cold["outcomes"], {"delivered at delivery": 2, "canceled at recording": 1,
                                            "canceled at transcription": 1, "failed at transcription": 1})
        self.assertEqual((cold["dictations"], cold["cancel_rate"]), (5, 0.4))
        self.assertEqual((warm["dictations"], warm["outcomes"], warm["cancel_rate"]),
                         (1, {"delivered at delivery": 1}, 0.0))
        self.assertEqual(cold["delivered_timings"]["load_wait_ms"]["max"], 900)
        self.assertEqual(cold["delivered_timings"]["stop_to_dispatch_ms"]["max"], 1171)
        self.assertEqual(warm["delivered_timings"]["load_wait_ms"]["max"], 0.5)
        self.assertEqual(warm["delivered_timings"]["stop_to_dispatch_ms"]["n"], 1)
        self.assertEqual(telemetry.report(LOG)["groups"]["all"]["cold_dictations"], 0)

    def test_a_load_canceled_with_its_recording_joins_the_dictation_it_began_in(self):
        rows = {row["dictation"] - DAY: row for row in telemetry.dictation_rows(telemetry.stamped_events(COLD_LOG)[0])}
        self.assertEqual([start for start, row in rows.items() if not row["cold"]], [60_000])
        discarded = rows[240_000]
        self.assertEqual((discarded["load_outcome"], round(discarded["load_ms"], 1), discarded["waited_for_load"]),
                         ("canceled", 3060.4, False))
        self.assertEqual((rows[120_000]["load_outcome"], rows[120_000]["waited_for_load"]), ("succeeded", False))
        self.assertEqual((rows[180_000]["waited_for_load"], rows[180_000]["load_wait_ms"]), (True, 900))
        self.assertEqual(rows[360_000]["load_outcome"], "failed")

    def test_model_loads_split_into_succeeded_canceled_and_failed(self):
        loads = telemetry.report(COLD_LOG)["groups"]["all"]["model_loads"]
        self.assertEqual((loads["n"], loads["succeeded"], loads["canceled"], loads["failed"]), (7, 4, 2, 1))
        self.assertEqual((loads["load_ms"]["n"], loads["load_ms"]["max"]), (4, 4200))

    def test_rows_keep_what_an_unsuccessful_step_measured(self):
        rows = {row["dictation"] - DAY: row for row in telemetry.dictation_rows(telemetry.stamped_events(COLD_LOG)[0])}
        abandoned = rows[300_000]
        self.assertEqual((abandoned["audio_seconds"], abandoned["reused_model"], abandoned["preview_tokens"]),
                         (1.0, False, 0))
        self.assertNotIn("request_ms", abandoned)
        self.assertEqual((abandoned["load_wait_ms"], abandoned["waited_for_load"]), (1880, True))
        self.assertEqual(abandoned["failed_steps"], ["model_load: Canceled", "transcription: Canceled"])

    def test_rows_carry_preview_tokens_and_the_seconds_past_the_last_preview_point(self):
        rows = telemetry.dictation_rows(telemetry.stamped_events(PREVIEW_LOG)[0])
        self.assertEqual([(row["audio_seconds"], row.get("preview_tokens"), row["seconds_past_preview"]) for row in rows],
                         [(1.5, 0, None), (2.5, 9, 0.5), (5.5, 20, 1.5), (6.5, 0, 2.5), (7.5, 22, 3.5),
                          (17.0, 40, 5.0), (30.0, 64, 6.0), (9.0, None, 1.0)])
        self.assertEqual([telemetry.seconds_past_preview(seconds) for seconds in (1.999, 2, 23.5, 24)],
                         [None, 0, 5.5, 0])

    def test_previews_view_splits_warm_request_ms_by_preview_gap_inside_length_bands(self):
        cold = with_load(spoken(540_000, 6.5, 900, preview_tokens=0), 1,
                         load(540_000, 543_000, DAY + 540_000, success=True))
        summary = telemetry.report(PREVIEW_LOG + cold, view=telemetry.previews)
        group = summary["groups"]["all"]
        self.assertRegex(summary["scope"], "seconds_past_preview is derived.*valid only for builds on that schedule")
        self.assertRegex(summary["scope"], "tokens offered")
        self.assertNotIn("seconds_past_preview", telemetry.report(PREVIEW_LOG)["scope"])
        self.assertEqual(group["warm_delivered"], 8)
        self.assertEqual(group["hint_offered"], {"recordings_of_2_s_or_more": 6, "offered": 5, "rate": 0.8333})
        pooled = group["request_ms_2_to_24_s"]
        self.assertEqual({gap: (cell["n"], cell["p50"]) for gap, cell in pooled.items()},
                         {"0-1 s": (1, 150), "1-2 s": (2, 160), "2-3 s": (1, 320), "3-4 s": (1, 340), "4+ s": (1, 400)})
        self.assertEqual(list(pooled), ["0-1 s", "1-2 s", "2-3 s", "3-4 s", "4+ s"])
        lengths = group["request_ms_by_length"]
        self.assertEqual(list(lengths), ["under 2 s", "2-4 s", "4-8 s", "8-12 s", "12-18 s", "24+ s"])
        self.assertEqual({gap: cell["p50"] for gap, cell in lengths["4-8 s"].items()},
                         {"1-2 s": 160, "2-3 s": 320, "3-4 s": 340})
        self.assertEqual(lengths["under 2 s"]["no preview point"]["p50"], 300)
        self.assertEqual(lengths["24+ s"]["4+ s"]["p50"], 700)

    def test_tail_lists_each_delivered_dictation_above_p95_with_one_likely_cause(self):
        fast = [line for index in range(100)
                for line in spoken(index * 20_000, 5, 150 + index / 10, preview_tokens=12)]
        slow = [
            *with_load(spoken(2_100_000, 1.5, 250, wait_ms=900, preview_tokens=0), 2,
                       load(2_100_000, 2_102_520, DAY + 2_100_000, success=True)),
            *spoken(2_160_000, 40, 800, preview_tokens=64),
            *spoken(2_220_000, 3, 600, preview_tokens=0),
            *spoken(2_280_000, 7.5, 500, preview_tokens=20),
            *spoken(2_340_000, 5, 2000, preview_tokens=12),
        ]
        group = telemetry.report(fast + slow, view=telemetry.tail)["groups"]["all"]
        self.assertEqual((group["stop_to_dispatch_ms"]["n"], group["stop_to_dispatch_ms"]["p95"]), (105, 181.4))
        self.assertEqual([(item["dictation"] - DAY, item["label"]) for item in group["dictations"]],
                         [(2_340_000, "unexplained"), (2_100_000, "cold start"), (2_160_000, "long recording"),
                          (2_220_000, "no hint"), (2_280_000, "late-ending")])
        self.assertEqual(group["labels"], {"unexplained": 1, "cold start": 1, "long recording": 1, "no hint": 1,
                                           "late-ending": 1})
        waited = group["dictations"][1]
        self.assertEqual([waited[step] for step in ("finalization_ms", "load_wait_ms", "request_ms", "delivery_ms")],
                         [20, 900, 250, 1])
        self.assertEqual((waited["cold"], waited["stop_to_dispatch_ms"]), (True, 1171))
        self.assertEqual(telemetry.report(LOG, view=telemetry.tail)["groups"]["all"]["dictations"], [])

    def test_command_line_prints_each_view_and_says_the_preview_gap_is_derived(self):
        def run(*flags):
            output, errors = io.StringIO(), io.StringIO()
            with patch.object(sys, "argv", ["telemetry-report.py", "--log", str(log), *flags]), \
                    contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                self.assertEqual(telemetry.main(), 0)
            return output.getvalue(), errors.getvalue()

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "daemon.log"
            log.write_text("\n".join(PREVIEW_LOG))
            self.assertIn("cold_dictations", json.loads(run()[0])["groups"]["all"])
            self.assertIn("request_ms_by_length", json.loads(run("--previews", "--by", "build")[0])["groups"]["aaa"])
            self.assertIn("labels", json.loads(run("--tail")[0])["groups"]["all"])
            rows, note = run("--rows")
            self.assertEqual(json.loads(rows.splitlines()[1])["seconds_past_preview"], 0.5)
            self.assertRegex(note, "derived.*valid only for builds on that schedule")


if __name__ == "__main__":
    unittest.main()
