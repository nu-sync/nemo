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


def spoken(start, seconds, request_ms, wait_ms=0.5, finalized=None, engine="mlx-audio", **transcription):
    """A delivered dictation that began `start` ms into the fixture day and recorded for `seconds`.

    `finalized` is what a newer build adds to `audio_finalized`; the other fields go on `transcription`.
    """
    identifier, stop = DAY + start, start + 100 + round(seconds * 1000)
    done = stop + 20 + round(wait_ms + request_ms)
    return [
        event("capture_start", at(start + 100), identifier, success=True, microphone_start_ms=100),
        event("audio_finalized", at(stop + 20), identifier, success=True, finalization_ms=20, **(finalized or {})),
        event("inference_started", at(stop + 20 + round(wait_ms)), identifier, stop_to_inference_ms=20 + wait_ms),
        event("transcription", at(done), identifier, success=True, audio_seconds=seconds, request_ms=request_ms,
              reused_model=True, engine=engine, **transcription),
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


def not_delivered(dictation, outcome, phase, error):
    """The same dictation with its `phase` step unsuccessful. The step still logged what it measured."""
    lines = [json.loads(line) for line in dictation]
    step = next(index for index, line in enumerate(lines) if line["event"] == phase)
    closing = dict(lines[-1], outcome=outcome, phase=phase, **({"error": error} if outcome == "failed" else {}))
    return [*dictation[:step], json.dumps(dict(lines[step], success=False, error=error)), json.dumps(closing)]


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
    *spoken(480_000, 9.0, 200),  # A build that did not log preview_tokens yet. It previewed at 3, 6, 12 and 24 s.
]

# A build that previews every second and records which preview hinted each recording.
RECORDED_LOG = [
    *spoken(660_000, 7.4, 150, preview_tokens=21, finalized=dict(preview_seconds=7, trailing_quiet_ms=430)),
    # The 6- and 7-second previews had not finished at Stop.
    *spoken(720_000, 7.6, 190, preview_tokens=18, finalized=dict(preview_seconds=5, trailing_quiet_ms=0)),
    *spoken(780_000, 7.5, 330, preview_tokens=0, finalized=dict(preview_seconds=None, trailing_quiet_ms=2600)),
    *spoken(840_000, 20.0, 260, preview_tokens=50, finalized=dict(preview_seconds=18, trailing_quiet_ms=1210.5)),
]


class TelemetryReportTests(unittest.TestCase):
    def test_native_route_and_buffer_are_distinct_from_first_drain_size(self):
        events = [
            event("capture_start", at(0), session_id=1, capture_backend="native_hal"),
            event("native_input_ready", at(40), session_id=1, requested_frames=32, prepared=True,
                  first_drain_frames=512, first_drain_nonzero=True),
            event("dictation", at(2000), 1, outcome="delivered", phase="delivery"),
        ]
        row, = telemetry.dictation_rows(telemetry.stamped_events(events)[0])
        self.assertEqual((row["capture_backend"], row["requested_frames"], row["first_drain_frames"]),
                         ("native_hal", 32, 512))

    def test_finalization_recovery_and_input_probes(self):
        events = [
            event("capture_start", at(0), 1, input_capability_ms=0.1, input_format_ms=0.2, input_fast_path=False),
            event("finalization_failure", at(2000), 1, initial_failure="disconnect", retry_count=1,
                  finalization_stage="replay", recovery_outcome="recovered", finalization_elapsed_ms=900),
            event("dictation", at(2001), 1, outcome="delivered", phase="delivery"),
        ]
        row, = telemetry.dictation_rows(telemetry.stamped_events(events)[0])
        self.assertEqual((row["input_capability_ms"], row["input_format_ms"], row["input_fast_path"]),
                         (0.1, 0.2, False))
        self.assertEqual((row["initial_failure"], row["retry_count"], row["finalization_stage"],
                          row["recovery_outcome"], row["finalization_elapsed_ms"], row["outcome"]),
                         ("disconnect", 1, "replay", "recovered", 900, "delivered"))

    def test_modern_streaming_clocks_and_non_live_exclusion(self):
        def record(kind, sid, **fields):
            return event(kind, at(5000), session_id=sid, process_pid=7, **fields)
        log = []
        for sid, kind in enumerate(["live", "setup", "dry_run"], 1):
            log += [
                record("dictation_requested", sid, session_kind=kind, start_enqueue_ms=1.2),
                record("capture_first_input", sid, start_to_first_input_ms=100),
                record("capture_ready", sid, start_to_cue_request_ms=101),
                record("model_load", sid, monotonic_ms=6007, load_ms=300),
                record("delivery", sid, speech_profile="cohere", audio_seconds=6,
                       decision="score", pending_ms=2, total_engine_ms=33, ipc_and_engine_ms=35,
                       audio_finalize_ms=1, stop_monotonic_ms=6000, stop_to_dispatch_ms=45,
                       success=True, delivery_target="frontmost_app", pulse_updates=8),
                record("dictation", sid, outcome="delivered", phase="delivery", stop_to_idle_ms=56),
            ]
        events, _ = telemetry.stamped_events(log)
        row = telemetry.dictation_rows(events)[0]
        self.assertEqual((row["request_ms"], row["finalization_ms"], row["pulse_updates"]), (35, 1, 8))
        self.assertEqual((row["gap_source"], row["seconds_past_preview"]), ("unknown", None))
        self.assertTrue(row["waited_for_load"])
        self.assertEqual(row["load_wait_ms"], 6)
        comparison = telemetry.report(log, view=telemetry.comparison)
        self.assertEqual(comparison["non_live_sessions_excluded"], 2)
        panel = comparison["groups"]["all"]["cohere"]["all"]
        self.assertEqual(panel["automatic_paste"]["stop_to_dispatch_ms"]["n"], 1)
        self.assertEqual(panel["timings"]["start_to_first_input_ms"]["p50"], 100)
        self.assertEqual(panel["timings"]["stop_to_idle_ms"]["p95"], 56)
        self.assertEqual(telemetry.report(log)["groups"]["all"]["model_loads"]["n"], 1)

    def test_instant_finishes_are_counted_with_the_reasons_for_the_rest(self):
        stops = [
            dict(decision="speaker", draft_reuse="reused", pending_ms=0.1, quiet_before_stop_ms=800, voice_dbfs=-22,
                 room_dbfs=-51),
            # It had to wait until the running draft was finished.
            dict(decision="speaker", draft_reuse="reused", pending_ms=31, quiet_before_stop_ms=420, voice_dbfs=-22,
                 room_dbfs=-51),
            dict(decision="score", draft_reuse="not_settled", quiet_before_stop_ms=20, voice_dbfs=-20, room_dbfs=-45),
            dict(decision="score", draft_reuse="sound_at_stop", sound_over_limit_db=4.5, quiet_before_stop_ms=400,
                 preview_trial="parallel_v1", preview_at_stop="preempt", verification_path="tree_alternative",
                 rewound_tokens_band="16+",
                 voice_dbfs=-25, room_dbfs=-60),
            dict(decision="score"),  # an older build
        ]
        log = [line for sid, stop in enumerate(stops, 1) for line in (
            event("delivery", at(5000), session_id=sid, process_pid=7, audio_seconds=6, success=True,
                  speech_profile="cohere", **stop),
            event("dictation", at(5001), session_id=sid, process_pid=7, outcome="delivered", phase="delivery"))]
        expected = {
            "n": 5, "instant": 1, "share": 0.2, "waited_for_draft": 1,
            "not_instant_because": {"not_settled": 1, "sound_at_stop": 1, "unknown": 1},
            "after_a_pause_of_400_ms": {
                "n": 3, "instant": 1, "share": 0.3333, "waited_for_draft": 1, "not_instant_because": {"sound_at_stop": 1}},
        }
        summary = telemetry.report(log)["groups"]["all"]
        self.assertEqual(summary["instant_finishes"], expected)
        self.assertEqual(summary["sound_levels"]["room_dbfs"]["p50"], -51)
        self.assertEqual(summary["delivered_timings"]["quiet_before_stop_ms"]["n"], 4)
        cohort = telemetry.report(log, view=telemetry.comparison)["groups"]["all"]["cohere"]["all"]
        self.assertEqual(cohort["instant_finishes"], expected)
        rows = telemetry.dictation_rows(telemetry.stamped_events(log)[0])
        self.assertEqual(rows[3]["sound_over_limit_db"], 4.5)
        self.assertNotIn("preview_trial", rows[0])
        self.assertEqual(rows[3]["preview_trial"], "parallel_v1")
        self.assertEqual(rows[3]["preview_at_stop"], "preempt")
        self.assertEqual(rows[3]["verification_path"], "tree_alternative")
        self.assertEqual(rows[3]["rewound_tokens_band"], "16+")
        self.assertIsNone(telemetry.instant_finishes([])["share"])

    def test_dispatch_budget_requires_successful_frontmost_pastes(self):
        row = dict(delivery_target="frontmost_app", delivery_success=True, stop_to_dispatch_ms=50)
        self.assertIsNone(telemetry.automatic_paste([{**row, "delivery_outcome": "empty"}])["within_50_ms"])
        self.assertTrue(telemetry.automatic_paste([row])["within_50_ms"])
        failed = telemetry.automatic_paste([row, {**row, "stop_to_dispatch_ms": 51}])
        self.assertFalse(failed["within_50_ms"])
        self.assertEqual(failed["over_50_ms"], 1)

    def test_only_terminal_events_close_new_sessions(self):
        events = [
            event("dictation_requested", at(0), session_id=1, process_pid=7, session_kind="live"),
            event("ready_cue", at(10), session_id=1, process_pid=7, start_to_cue_play_ms=9),
            event("audio_silence", at(20), session_id=1, process_pid=7),
            event("delivery", at(30), session_id=2, process_pid=7, session_kind="live", outcome="empty"),
        ]
        rows = telemetry.dictation_rows(telemetry.stamped_events(events)[0])
        self.assertEqual([r["outcome"] for r in rows], [None, None])
        self.assertEqual(rows[0]["start_to_cue_play_ms"], 9)

    def test_silence_and_missing_modern_clocks(self):
        log = [event("audio_silence", at(20), session_id=1, process_pid=7, audio_seconds=0.02),
               event("model_load", at(30), session_id=2, process_pid=7, load_ms=3),
               event("delivery", at(50), session_id=2, process_pid=7, outcome="empty", decision="whole"),
               event("dictation", at(51), session_id=2, process_pid=7, outcome="delivered")]
        rows = telemetry.dictation_rows(telemetry.stamped_events(log)[0])
        self.assertEqual([row["outcome"] for row in rows], ["empty", "empty"])
        self.assertIsNone(rows[-1]["waited_for_load"])
        self.assertNotIn("load_wait_ms", rows[-1])
        self.assertIsNone(telemetry.report(log)["groups"]["all"]["ready_at_stop_rate"])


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
        refused = not_delivered(delivered(6, "2026-11-23T01:06:00.000Z", 1600, "bbb"), "failed", "delivery",
                                "Paste was refused")
        self.assertEqual({line["dictation"] for line in telemetry.trace(LOG + refused, "slowest")}, {4})
        with self.assertRaisesRegex(ValueError, "no delivered dictations"):
            telemetry.trace(refused, "slowest")
        with self.assertRaisesRegex(ValueError, "no events for dictation 99"):
            telemetry.trace(LOG, "99")
        with self.assertRaisesRegex(ValueError, "no stamped dictations"):
            telemetry.trace(["Ready"], "last")

    def test_a_dictation_is_cold_when_a_model_load_ran_in_it(self):
        group = telemetry.report(COLD_LOG)["groups"]["all"]
        self.assertEqual((group["dictations"], group["cold_dictations"], group["waited_for_load"]), (6, 5, 2))
        self.assertEqual((group["warm_start_rate"], group["ready_at_stop_rate"]), (0.1667, 0.6667))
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
        always_warm = telemetry.report(LOG)["groups"]["all"]
        self.assertEqual((always_warm["cold_dictations"], always_warm["warm_start_rate"],
                          always_warm["ready_at_stop_rate"]), (0, 1.0, 1.0))
        self.assertEqual(always_warm["model_unloads"], {})
        unloads = [event("model_unload", "2026-11-22T02:00:00.000Z", reason="away"),
                   event("model_unload", "2026-11-22T09:00:00.000Z", reason="away"),
                   event("model_unload", "2026-11-22T12:00:00.000Z", reason="idle")]
        self.assertEqual(telemetry.report(unloads)["groups"]["all"]["model_unloads"], {"away": 2, "idle": 1})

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
                          (17.0, 40, 5.0), (30.0, 64, 6.0), (9.0, None, 3.0)])
        for logged, expected in (({"preview_tokens": 1}, [None, 0, 1, 5.5, 0]), ({}, [None, None, 0, 11.5, 0])):
            self.assertEqual([telemetry.seconds_past_preview({"audio_seconds": seconds, **logged})
                              for seconds in (1.999, 2, 3, 23.5, 24)], expected)

    def test_the_preview_gap_is_recorded_where_the_build_logs_it_and_derived_from_its_schedule_elsewhere(self):
        older = [*spoken(900_000, 7.5, 340, preview_tokens=22), *spoken(960_000, 7.5, 210)]
        rows = telemetry.dictation_rows(telemetry.stamped_events(RECORDED_LOG + older)[0])
        self.assertEqual([(row["audio_seconds"], row.get("preview_seconds", "not logged"), row["seconds_past_preview"],
                           row["gap_source"]) for row in rows],
                         [(7.4, 7, 0.4, "recorded"), (7.6, 5, 2.6, "recorded"), (7.5, None, None, "recorded"),
                          (20.0, 18, 2.0, "recorded"), (7.5, "not logged", 3.5, "derived from 2/4/8/12/18/24 s"),
                          (7.5, "not logged", 1.5, "derived from 3/6/12/24 s")])
        summary = telemetry.report(RECORDED_LOG + older, view=telemetry.previews)
        self.assertRegex(summary["scope"], "On `recorded` rows the build logged preview_seconds.*none when "
                                           "preview_seconds is null, which means no hint")
        self.assertRegex(summary["scope"], "derived, not logged.*2/4/8/12/18/24 s for rows that log preview_tokens "
                                           "and 3/6/12/24 s for rows that do not")
        group = summary["groups"]["all"]
        self.assertEqual(group["gap_source"], {"recorded": 4, "derived from 2/4/8/12/18/24 s": 1,
                                               "derived from 3/6/12/24 s": 1})
        self.assertEqual(group["hint_offered"], {"recordings_of_2_s_or_more": 6, "logged_preview_tokens": 5,
                                                 "offered": 4, "rate": 0.8})
        pooled = group["request_ms_2_to_24_s"]
        self.assertEqual({gap: (cell["n"], cell["max"]) for gap, cell in pooled.items()},
                         {"no preview": (1, 330), "0-1 s": (1, 150), "1-2 s": (1, 210), "2-3 s": (2, 260),
                          "3-4 s": (1, 340)})
        self.assertEqual(list(pooled), ["no preview", "0-1 s", "1-2 s", "2-3 s", "3-4 s"])
        on_a_preview = [{"seconds_past_preview": gap, "request_ms": 200} for gap in (0, None)]
        self.assertEqual(list(telemetry.by_gap(on_a_preview)), ["no preview", "0-1 s"])

    def test_rows_and_the_summary_carry_the_quiet_before_stop_where_the_build_records_it(self):
        rows = telemetry.dictation_rows(telemetry.stamped_events(RECORDED_LOG + PREVIEW_LOG)[0])
        self.assertEqual([row.get("trailing_quiet_ms") for row in rows], [430, 0, 2600, 1210.5] + [None] * 8)
        summary = telemetry.report(RECORDED_LOG + PREVIEW_LOG)
        quiet = summary["groups"]["all"]["delivered_timings"]["trailing_quiet_ms"]
        self.assertEqual((quiet["n"], quiet["min"], quiet["p50"], quiet["max"]), (4, 0, 430, 2600))
        self.assertIn("trailing_quiet_ms is how long the recording was quiet before Stop", summary["scope"])
        self.assertIsNone(telemetry.report(PREVIEW_LOG)["groups"]["all"]["delivered_timings"]["trailing_quiet_ms"])

    def test_previews_view_splits_warm_request_ms_by_preview_gap_inside_length_bands(self):
        cold = with_load(spoken(540_000, 6.5, 900, preview_tokens=0), 1,
                         load(540_000, 543_000, DAY + 540_000, success=True))
        # Cut off 47 ms into its request: the row has a length and a request time, and is not a delivered one.
        cut_off = not_delivered(spoken(600_000, 6.5, 47, preview_tokens=0), "canceled", "transcription", "Canceled")
        summary = telemetry.report(PREVIEW_LOG + cold + cut_off, view=telemetry.previews)
        group = summary["groups"]["all"]
        self.assertRegex(summary["scope"], "gap_source says where each row's value comes from")
        self.assertRegex(summary["scope"], "tokens offered")
        self.assertNotIn("seconds_past_preview", telemetry.report(PREVIEW_LOG)["scope"])
        self.assertEqual(group["warm_delivered"], 8)
        self.assertEqual(group["gap_source"], {"derived from 2/4/8/12/18/24 s": 7, "derived from 3/6/12/24 s": 1})
        self.assertEqual(group["hint_offered"], {"recordings_of_2_s_or_more": 7, "logged_preview_tokens": 6,
                                                 "offered": 5, "rate": 0.8333})
        pooled = group["request_ms_2_to_24_s"]
        self.assertEqual({gap: (cell["n"], cell["p50"]) for gap, cell in pooled.items()},
                         {"0-1 s": (1, 150), "1-2 s": (1, 160), "2-3 s": (1, 320), "3-4 s": (2, 200), "4+ s": (1, 400)})
        self.assertEqual(list(pooled), ["0-1 s", "1-2 s", "2-3 s", "3-4 s", "4+ s"])
        lengths = group["request_ms_by_length"]
        self.assertEqual(list(lengths), ["under 2 s", "2-4 s", "4-8 s", "8-12 s", "12-18 s", "24+ s"])
        self.assertEqual({gap: cell["p50"] for gap, cell in lengths["4-8 s"].items()},
                         {"1-2 s": 160, "2-3 s": 320, "3-4 s": 340})
        self.assertEqual({gap: cell["p50"] for gap, cell in lengths["8-12 s"].items()}, {"3-4 s": 200})
        self.assertEqual(lengths["under 2 s"]["no preview"]["p50"], 300)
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
        # The slowest Stop to dispatch in the log, on a paste that did not happen.
        refused = not_delivered(spoken(2_400_000, 5, 5000, preview_tokens=12), "failed", "delivery",
                                "Paste was refused")
        group = telemetry.report(fast + slow + refused, view=telemetry.tail)["groups"]["all"]
        self.assertEqual((group["stop_to_dispatch_ms"]["n"], group["stop_to_dispatch_ms"]["p95"]), (105, 181.4))
        self.assertEqual([(item["dictation"] - DAY, item["label"]) for item in group["dictations"]],
                         [(2_340_000, "unexplained"), (2_100_000, "cold start"), (2_160_000, "long recording"),
                          (2_220_000, "no hint"), (2_280_000, "late-ending")])
        self.assertEqual(group["labels"], {"unexplained": 1, "cold start": 1, "long recording": 1, "no hint": 1,
                                           "late-ending": 1})
        waited = group["dictations"][1]
        self.assertEqual([waited[step] for step in ("finalization_ms", "load_wait_ms", "request_ms", "delivery_ms")],
                         [20, 900, 250, 1])
        self.assertEqual((waited["cold"], waited["stop_to_dispatch_ms"], waited["gap_source"]),
                         (True, 1171, "derived from 2/4/8/12/18/24 s"))
        self.assertEqual(telemetry.report(LOG, view=telemetry.tail)["groups"]["all"]["dictations"], [])

    def test_a_tail_label_follows_the_slowest_step_and_holds_at_its_thresholds(self):
        fast = [line for index in range(100)
                for line in spoken(index * 20_000, 5, 150 + index / 10, preview_tokens=12)]
        start = 2_100_000

        def label(dictation):
            listed = telemetry.report(fast + dictation, view=telemetry.tail)["groups"]["all"]["dictations"]
            return {item["dictation"]: item["label"] for item in listed}[DAY + start]

        def loaded_while_speaking(dictation):
            return with_load(dictation, 1, load(start - 1_000, start + 2_000, DAY + start, success=True))

        for expected, dictation in [
            # A cold dictation is a cold start only when the wait for the load was its slowest step.
            ("long recording", loaded_while_speaking(spoken(start, 40, 900, preview_tokens=64))),
            ("late-ending", loaded_while_speaking(spoken(start, 7.5, 500, preview_tokens=20))),
            # A warm dictation that waited for the worker has no load to blame.
            ("unexplained", spoken(start, 5, 150, wait_ms=900, preview_tokens=12)),
            # A build that did not log preview_tokens says nothing about the hint. It previewed at 3, 6, 12 and 24 s.
            ("unexplained", spoken(start, 7.0, 600)),
            ("late-ending", spoken(start, 8.5, 600)),
            ("no hint", spoken(start, 2.5, 600)),
            # Late-ending starts 2 seconds past the preview.
            ("unexplained", spoken(start, 5.99, 600, preview_tokens=12)),
            ("late-ending", spoken(start, 6.0, 600, preview_tokens=12)),
            # A long recording starts at 24 seconds.
            ("late-ending", spoken(start, 23.99, 600, preview_tokens=40)),
            ("long recording", spoken(start, 24.0, 600, preview_tokens=70)),
            # A recorded preview decides the gap, whatever schedule the length suggests.
            ("unexplained", spoken(start, 7.4, 600, preview_tokens=21, finalized=dict(preview_seconds=7))),
            ("late-ending", spoken(start, 7.6, 600, preview_tokens=18, finalized=dict(preview_seconds=5))),
            ("no hint", spoken(start, 7.5, 600, preview_tokens=0, finalized=dict(preview_seconds=None))),
        ]:
            row = json.loads(dictation[-3])
            self.assertEqual(label(dictation), expected, (row["audio_seconds"], row.get("preview_tokens")))

    def test_profile_groups_separate_preferences_and_keep_legacy_unknown(self):
        rust = spoken(10_000, 8, 81, speech_profile="rust-metal", runtime_profile="mlx-audio")
        log = [
            *rust[:3],
            event("backend_demoted", at(18_121), DAY + 10_000, speech_profile="rust-metal",
                  failed_profile="rust-metal", fallback_profile="mlx-audio"),
            load(18_121, 18_145, DAY + 10_000, speech_profile="rust-metal", runtime_profile="mlx-audio"),
            *rust[3:],
            *spoken(30_000, 8, 100, speech_profile="mlx-audio", runtime_profile="mlx-audio"),
            *spoken(50_000, 8, 120),
        ]
        events, _ = telemetry.stamped_events(log)
        rust_row, mlx_row, legacy_row = telemetry.dictation_rows(events)
        self.assertEqual(rust_row["speech_profile"], "rust-metal")
        self.assertEqual(rust_row["runtime_profile"], "mlx-audio")
        self.assertEqual(rust_row["model_load_profile"], "mlx-audio")
        self.assertEqual(rust_row["failed_profile"], "rust-metal")
        self.assertEqual(rust_row["fallback_profile"], "mlx-audio")
        self.assertEqual(mlx_row["speech_profile"], "mlx-audio")
        self.assertNotIn("speech_profile", legacy_row)

        groups = telemetry.report(log, by="profile", view=telemetry.comparison)["groups"]
        self.assertEqual(set(groups), {"rust-metal", "mlx-audio", "unknown"})
        self.assertEqual(groups["rust-metal"]["mlx-audio"]["all"]["timings"]["request_ms"]["p50"], 81)
        self.assertEqual(groups["mlx-audio"]["mlx-audio"]["all"]["timings"]["request_ms"]["p50"], 100)
        self.assertEqual(groups["unknown"]["mlx-audio"]["all"]["timings"]["request_ms"]["p50"], 120)
        self.assertEqual(telemetry.comparison([rust_row, mlx_row, legacy_row], [])["mlx-audio"]["delivered"], 3)

    def test_comparison_keeps_aggregate_timings_for_delivered_typical_recordings(self):
        log = [
            *spoken(10_000, 4.99, 40),
            *spoken(30_000, 5, 100),
            *with_load(spoken(50_000, 15, 180), 3,
                       load(49_999, 65_123, DAY + 50_000, success=True)),
            *spoken(80_000, 15.01, 300),
            *spoken(100_000, 8, 250, engine="nemo-speech"),
            *not_delivered(spoken(120_000, 7, 500), "failed", "delivery", "private path"),
        ]
        report = telemetry.report(log, "build", view=telemetry.comparison)
        mlx = report["groups"]["aaa"]["mlx-audio"]
        self.assertEqual(mlx["delivered"], 2)
        self.assertEqual(mlx["waited_for_load"], 1)
        self.assertEqual(mlx["all"]["timings"]["request_ms"]["p95"], 180)
        self.assertEqual(mlx["warm"]["timings"]["delivery_ms"]["p50"], 1)
        self.assertEqual(mlx["cold"]["timings"]["load_wait_ms"]["n"], 1)
        self.assertEqual(report["groups"]["aaa"]["nemo-speech"]["delivered"], 1)
        self.assertEqual(report["first_day_utc"], "2026-11-26")
        self.assertNotIn("private path", json.dumps(report))
        self.assertNotIn(at(30_000), json.dumps(report))
        self.assertNotIn(str(DAY + 30_000), json.dumps(report))

    def test_delivery_boundaries_split_the_handoff_and_count_only_automatic_paste(self):
        timings = dict(stop_to_worker_return_ms=18, stop_to_worker_publish_ms=19,
                       stop_to_callback_entry_ms=80,
                       stop_to_transcript_accept_ms=86, stop_to_delivery_start_ms=90,
                       stop_to_formatted_text_ms=90.1, stop_to_cue_start_ms=5,
                       stop_to_cue_return_ms=75, stop_to_cue_callback_exit_ms=78)
        log = []
        for start, target, success in (
            (0, "frontmost_app", True),
            (10_000, "clipboard", True),
            (20_000, "field", True),
            (30_000, "frontmost_app", False),
            (40_000, None, True),
        ):
            dictation = spoken(start, 5, 18, nemo_fast_decision="words")
            if target is not None:
                dictation[-2] = event("delivery", at(start + 5192), DAY + start,
                                      delivery_target=target, success=success, delivery_ms=2,
                                      stop_to_dispatch_ms=92, **timings)
            if not success:
                dictation[-1] = event("dictation", at(start + 5192), DAY + start,
                                      outcome="failed", phase="delivery")
            log.extend(dictation)

        events, _ = telemetry.stamped_events(log)
        automatic, _, _, _, historical = telemetry.dictation_rows(events)
        self.assertEqual(automatic["nemo_fast_decision"], "words")
        for field, value in {
            "handoff_ms": 72, "worker_to_publish_ms": 1, "publish_to_callback_ms": 61,
            "callback_to_accept_ms": 6,
            "delivery_start_ms": 4, "stop_cue_ms": 70, "handoff_cue_overlap_ms": 57,
        }.items():
            self.assertEqual(automatic[field], value)
        self.assertNotIn("handoff_ms", historical)
        self.assertNotIn("delivery_target", historical)
        group = telemetry.report(log, "build", view=telemetry.comparison)["groups"]["aaa"]["mlx-audio"]["warm"]
        self.assertEqual(group["delivery_targets"], dict(frontmost_app=1, clipboard=1, field=1, unknown=1))
        paste = group["automatic_paste"]
        self.assertEqual(paste["stop_to_dispatch_ms"]["n"], 1)
        self.assertEqual(paste["stop_to_formatted_text_ms"]["p50"], 90.1)
        self.assertEqual(paste["over_50_ms"], 1)
        self.assertEqual(paste["share_over_50_ms"], 1)

    def test_async_cue_submission_is_separate_from_synchronous_play(self):
        row = {}
        telemetry.add_delivery_timings(row, {
            "stop_to_worker_return_ms": 3, "stop_to_callback_entry_ms": 8,
            "stop_to_cue_request_ms": 4, "stop_to_cue_request_return_ms": 4.1,
            "stop_to_cue_callback_exit_ms": 6,
        })
        self.assertEqual(row["stop_cue_enqueue_ms"], 0.1)
        self.assertNotIn("stop_cue_ms", row)
        self.assertNotIn("handoff_cue_overlap_ms", row)

    def test_missing_or_malformed_delivery_boundaries_are_ignored(self):
        row = {}
        telemetry.add_delivery_timings(row, {
            "stop_to_worker_return_ms": 18, "stop_to_worker_publish_ms": None,
            "stop_to_callback_entry_ms": "80", "stop_to_delivery_start_ms": float("nan"),
            "stop_to_formatted_text_ms": -1, "stop_to_cue_start_ms": False,
            "delivery_ms": float("inf"), "stop_to_dispatch_ms": "92",
        })
        self.assertEqual(row, {"stop_to_worker_return_ms": 18})

    def test_command_line_prints_each_view_and_says_where_the_preview_gap_comes_from(self):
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
            self.assertIn("mlx-audio", json.loads(run("--comparison", "--by", "build")[0])["groups"]["aaa"])
            self.assertIn("mlx-audio", json.loads(run("--comparison", "--by", "profile")[0])["groups"]["unknown"])
            rows, note = run("--rows")
            self.assertEqual(json.loads(rows.splitlines()[1])["seconds_past_preview"], 0.5)
            self.assertRegex(note, "gap_source says where each row's value comes from.*derived, not logged")

    def test_sequential_per_pid_session_ids_never_collide_across_builds_or_restarts(self):
        # Simulate Cohere daemon logs where each process_pid starts sequential session_id 1, 2, ...
        # `capture_start` and canceled `dictation` only carry `session_id`; `delivery` carries both.
        cohere_log = [
            # Build A, PID 1001: session 1 delivered, session 2 canceled.
            event("capture_start", "2026-12-07T20:00:00.000Z", build="aaa", process_pid=1001,
                  session_id=1, success=True, microphone_start_ms=110),
            event("delivery", "2026-12-07T20:00:08.000Z", dictation=1, build="aaa", process_pid=1001,
                  session_id=1, success=True, delivery_target="frontmost_app", audio_seconds=7.5,
                  stop_to_dispatch_ms=42.0, encode_ms=35.0, score_ms=4.0, pending_ms=0.2,
                  reused_model=True, decision="score", speech_profile="cohere-transcribe-2"),
            event("dictation", "2026-12-07T20:00:08.001Z", dictation=1, build="aaa", process_pid=1001,
                  session_id=1, outcome="delivered", phase="delivery", speech_profile="cohere-transcribe-2"),
            event("capture_start", "2026-12-07T20:01:00.000Z", build="aaa", process_pid=1001,
                  session_id=2, success=True, microphone_start_ms=105),
            event("dictation", "2026-12-07T20:01:01.000Z", build="aaa", process_pid=1001,
                  session_id=2, outcome="canceled", phase="recording"),
            # Build B, PID 2002: restarts at session 1 (delivered) and session 2 (delivered)!
            event("capture_start", "2026-12-07T21:00:00.000Z", build="bbb", process_pid=2002,
                  session_id=1, success=True, microphone_start_ms=120),
            event("delivery", "2026-12-07T21:00:09.000Z", dictation=1, build="bbb", process_pid=2002,
                  session_id=1, success=True, delivery_target="frontmost_app", audio_seconds=8.5,
                  stop_to_dispatch_ms=36.0, encode_ms=30.0, score_ms=3.5, pending_ms=0.1,
                  reused_model=True, decision="score", speech_profile="cohere-transcribe-2"),
            event("dictation", "2026-12-07T21:00:09.001Z", dictation=1, build="bbb", process_pid=2002,
                  session_id=1, outcome="delivered", phase="delivery", speech_profile="cohere-transcribe-2"),
            # Same Build B, restarted PID 3003: restarts at session 1 again (slowest = 55 ms)!
            event("capture_start", "2026-12-07T22:00:00.000Z", build="bbb", process_pid=3003,
                  session_id=1, success=True, microphone_start_ms=130),
            event("delivery", "2026-12-07T22:00:10.000Z", dictation=1, build="bbb", process_pid=3003,
                  session_id=1, success=True, delivery_target="frontmost_app", audio_seconds=9.0,
                  stop_to_dispatch_ms=55.0, encode_ms=48.0, score_ms=5.0, pending_ms=0.3,
                  reused_model=True, decision="score", speech_profile="cohere-transcribe-2"),
            event("dictation", "2026-12-07T22:00:10.001Z", dictation=1, build="bbb", process_pid=3003,
                  session_id=1, outcome="delivered", phase="delivery", speech_profile="cohere-transcribe-2"),
        ]
        events, _ = telemetry.stamped_events(cohere_log)
        rows = telemetry.dictation_rows(events)
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["process_pid"] for r in rows], [1001, 1001, 2002, 3003])
        self.assertEqual([r["microphone_start_ms"] for r in rows], [110, 105, 120, 130])

        by_build = telemetry.report(cohere_log, by="build")["groups"]
        self.assertEqual(by_build["aaa"]["dictations"], 2)
        self.assertEqual(by_build["bbb"]["dictations"], 2)
        self.assertEqual(by_build["aaa"]["outcomes"], {"delivered at delivery": 1, "canceled at recording": 1})
        self.assertEqual(by_build["bbb"]["outcomes"], {"delivered at delivery": 2})
        self.assertEqual(by_build["bbb"]["delivered_timings"]["stop_to_dispatch_ms"]["max"], 55.0)

        # `trace(..., "last")` and `trace(..., "slowest")` must return ONLY PID 3003's session 1!
        last_trace = telemetry.trace(cohere_log, "last")
        slowest_trace = telemetry.trace(cohere_log, "slowest")
        self.assertEqual({ev["process_pid"] for ev in last_trace}, {3003})
        self.assertEqual({ev["process_pid"] for ev in slowest_trace}, {3003})
        self.assertEqual([ev["event"] for ev in slowest_trace], ["capture_start", "delivery", "dictation"])


if __name__ == "__main__":
    unittest.main()
