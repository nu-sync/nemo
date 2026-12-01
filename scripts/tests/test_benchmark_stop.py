import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import textwrap
import time
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load("benchmark-stop")
serve = load("mlx-serve")


class FakeHelper:
    """Answers previews after a delay and records the final request it was sent."""

    def __init__(self, preview_tokens, preview_seconds=0.0, error=None):
        self.preview_tokens, self.preview_seconds, self.error, self.finals = preview_tokens, preview_seconds, error, []

    def preview(self, wav):
        time.sleep(self.preview_seconds)
        if self.error:
            raise self.error
        return self.preview_tokens

    def post(self, path, body, headers, timeout):
        self.finals.append((path, headers))
        return {"text": " lunch at noon "}

    def hold(self):
        self.held = getattr(self, "held", 0) + 1


def clip(seconds, previews, name="walk"):
    return {"id": name, "seconds": seconds, "previews": {second: b"wav" for second in previews},
            "form": b"body", "content_type": "multipart/form-data; boundary=x", "capture_sha256": f"sha-{name}"}


class CountingHelper:
    """Answers each preview with one token per second of audio asked for, and counts the requests."""

    def __init__(self, clips, answers=None):
        self.asked, self.answers = [], answers or {}
        for item in clips:
            item["previews"] = {seconds: seconds for seconds in item["previews"]}

    def preview(self, seconds):
        self.asked.append(seconds)
        return self.answers.get(seconds, list(range(seconds)))


def sample(side, name, request_ms, round_index=1, pass_index=1, text="lunch", busy=.05):
    return {"side": side, "clip": name, "round": round_index, "pass": pass_index, "request_ms": request_ms,
            "text": text, "hint_tokens": 12, "last_preview_seconds": 4, "preview_ready": True,
            "processor_busy": busy}


def limits(**overrides):
    return argparse.Namespace(**{"competitor": None, "max_processor_busy": .30, "max_gpu_busy": 50,
                                 "max_other_gpu": .03, **overrides})


class PreviewRuleTests(unittest.TestCase):
    def test_the_daemon_constants_this_replay_mirrors_have_not_moved(self):
        audio = (ROOT / "src/audio.rs").read_text()
        seconds = re.search(r"const PREVIEW_SECONDS: \[usize; \d+\] =\s*\[([\d,\s]+)\];", audio).group(1)
        self.assertEqual(tuple(int(value) for value in seconds.split(",") if value.strip()), bench.PREVIEW_SECONDS)
        self.assertIn("self.tokens[Self::slot(12)]", audio, "the 18-second preview is judged against the 12-second one")
        self.assertIn("if PREVIEW_SECONDS[index] == 24 { 80 } else { 64 }", audio)
        self.assertEqual((bench.token_limit(24), bench.token_limit(12)), (80, 64))
        backend = (ROOT / "src/backend.rs").read_text()
        preview = backend[backend.index('"{base}/v1/audio/preview"'):]
        self.assertIn(f".timeout(Duration::from_secs({bench.PREVIEW_TIMEOUT}))", preview[:300])
        self.assertIn(f'const GPU_HOLD_MS: &str = "{bench.HOLD_MS}";', backend)
        self.assertIn(".header(GPU_HOLD_HEADER, GPU_HOLD_MS)", preview[:300], "a preview asks for the hold")
        wake = backend[backend.index('"{base}/v1/gpu/wake"'):]
        self.assertIn(".header(GPU_HOLD_HEADER, GPU_HOLD_MS)", wake[:200], "so does the wake")
        self.assertIn('const GPU_HOLD_HEADER: &str = "x-nemo-hold-ms";', backend)
        network = (ROOT / "src/network.rs").read_text()
        self.assertIn(f'const HELPER_PATH: &str = "{bench.HELPER_PATH}";', network)
        self.assertIn('include_str!("../scripts/local-only.sb")', network)
        self.assertEqual(bench.SANDBOX, ROOT / "scripts/local-only.sb")

    def test_an_empty_or_oversized_preview_is_not_kept(self):
        published = {}
        bench.publish(published, 4, [])
        bench.publish(published, 4, list(range(65)))
        bench.publish(published, 24, list(range(81)))
        self.assertEqual(published, {})
        bench.publish(published, 4, list(range(64)))
        bench.publish(published, 24, list(range(80)))
        self.assertEqual(sorted(published), [4, 24])

    def test_the_18_second_preview_must_extend_the_12_second_one(self):
        published = {}
        bench.publish(published, 18, [1, 2, 3])
        self.assertEqual(published, {}, "no 12-second preview to extend")
        bench.publish(published, 12, [1, 2])
        bench.publish(published, 18, [1, 9, 3])
        self.assertEqual(sorted(published), [12])
        bench.publish(published, 18, [1, 2, 3])
        self.assertEqual(published[18], [1, 2, 3])

    def test_stop_uses_the_latest_kept_preview(self):
        self.assertEqual(bench.hint_at_stop({}, 7), [])
        self.assertEqual(bench.hint_at_stop({2: [1], 4: [1, 2]}, 7), [1, 2])

    def test_the_18_second_preview_only_serves_recordings_under_24_seconds(self):
        published = {12: [1, 2], 18: [1, 2, 3]}
        self.assertEqual(bench.hint_at_stop(published, 20), [1, 2, 3])
        self.assertEqual(bench.hint_at_stop(published, 26), [1, 2])
        self.assertEqual(bench.hint_at_stop({**published, 24: [1, 2, 3, 4]}, 26), [1, 2, 3, 4])
        self.assertEqual(bench.hint_at_stop({**published, 24: [1, 2, 3, 4]}, 24.0), [1, 2, 3, 4])


class MachineGuardTests(unittest.TestCase):
    def test_processor_load_is_the_share_of_ticks_that_were_not_idle(self):
        self.assertEqual(bench.processor_busy((1000, 400), (1100, 475)), .25)
        self.assertEqual(bench.processor_busy((1000, 400), (1000, 400)), 0.0)
        wrapped = bench.processor_busy((2 ** 32 - 50, 2 ** 32 - 10), (50, 40))
        self.assertEqual(wrapped, .5, "the kernel's 32-bit counters wrap")
        total, idle = bench.processor_ticks()
        self.assertGreater(total, idle)

    def test_gpu_load_is_read_from_the_driver_and_missing_readings_are_none(self):
        listing = '"PerformanceStatistics" = {"Renderer Utilization %"=11,"Device Utilization %"=74,"x"=1}'
        with patch.object(bench.subprocess, "run", return_value=argparse.Namespace(stdout=listing)):
            self.assertEqual(bench.gpu_busy(), 74)
        with patch.object(bench.subprocess, "run", return_value=argparse.Namespace(stdout="no accelerator")):
            self.assertIsNone(bench.gpu_busy())

    def calm(self, busy=.05, gpu=(0, 0), quiet=("AC Power", 1), wait=0, thermal=0):
        readings = iter(gpu)
        with patch.object(bench.guards, "quiet", side_effect=quiet if isinstance(quiet, Exception) else None,
                          return_value=quiet), \
             patch.object(bench, "processor_ticks", return_value=(0, 0)), \
             patch.object(bench, "processor_busy", return_value=busy), \
             patch.object(bench, "gpu_busy", side_effect=lambda: next(readings)), \
             patch.object(bench.gpu_state, "thermal_level", return_value=thermal), \
             patch.object(bench.time, "sleep"):
            return bench.calm(Path("/live"), limits(), wait=wait)

    def test_gpu_traffic_from_the_helper_and_its_native_worker_is_owned(self):
        after = {"rust[44]": 47_000_000, "helper[43]": 19_000_000,
                 "unrelated[12]": 75_000_000, "window[4]": 2_000_000}
        self.assertEqual(bench.gpu_state.others({}, after, {43, 44}),
                         [("unrelated[12]", 75.0), ("window[4]", 2.0)])

    def test_a_warm_pass_is_ruled_out_by_a_capped_gpu_or_by_other_gpu_work(self):
        self.assertIsNone(bench.gpu_trouble(.98, [("WindowServer[418]", 19.0), ("Claude Helper[7]", 18.0)], 3.1, .03))
        self.assertIsNone(bench.gpu_trouble(None, [], 3.1, .03), "no reading rules nothing out")
        self.assertEqual(bench.gpu_trouble(.57, [("Chrome[9]", 500.0)], 3.1, .03),
                         ("capped", "the GPU spent 43% of it below its fastest state"))
        self.assertEqual(bench.gpu_trouble(.98, [("Chrome[9]", 176.0), ("WindowServer[418]", 47.0)], 3.1, .03),
                         ("shared", "Chrome[9] and others used the GPU for 223 ms"))
        self.assertEqual(bench.gpu_trouble(.98, [("Chrome[9]", 176.0)], 3.1, .03),
                         ("shared", "Chrome[9] used the GPU for 176 ms"))

    def test_warm_loads_are_spaced_by_the_time_the_last_one_s_passes_took(self):
        with patch.object(bench.time, "sleep") as sleep, patch("builtins.print"):
            self.assertEqual(bench.rest_between_loads([]), 0.0, "nothing ran before the first load")
            self.assertEqual(bench.rest_between_loads([{"pass_seconds": 9.4}]), 9.4)
            self.assertEqual(bench.rest_between_loads([{"pass_seconds": 9.4}, {"pass_seconds": 61.0}]), bench.REST_LIMIT)
            self.assertEqual(bench.rest_between_loads([{"side": "candidate"}]), 0.0, "a real-time load needs none")
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [9.4, bench.REST_LIMIT])

    def test_each_rest_after_a_capped_pass_is_twice_as_long_as_the_last(self):
        with patch.object(bench.time, "sleep") as sleep:
            self.assertEqual([bench.cool(earlier) for earlier in range(3)], [15, 30, 60])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [15, 30, 60])

    def test_the_machine_speed_probe_reads_one_number_and_fails_quietly(self):
        with patch.object(bench.subprocess, "run", return_value=argparse.Namespace(stdout="0.931\n")) as run:
            self.assertEqual(bench.machine_speed("/python"), .931)
            self.assertEqual(run.call_args.args[0][:2], ["/python", "-c"])
        with patch.object(bench.subprocess, "run", return_value=argparse.Namespace(stdout="Traceback")):
            self.assertIsNone(bench.machine_speed("/python"))
        self.assertIsNone(bench.machine_speed(None), "no helper environment, no probe")
        self.assertAlmostEqual(bench.machine_shift([.93, None, .95, 1.86]), 1.0)
        self.assertEqual(bench.machine_shift([.93]), 0.0)
        self.assertEqual(bench.machine_shift([None, None]), 0.0)

    def test_a_free_machine_returns_what_must_stay_unchanged(self):
        self.assertEqual(self.calm(), ("AC Power", 1))
        self.assertEqual(self.calm(gpu=(90, 0)), ("AC Power", 1), "one high GPU reading is a redraw")
        self.assertEqual(self.calm(gpu=(None, None)), ("AC Power", 1), "no GPU reading does not block a run")
        self.assertEqual(self.calm(thermal=None), ("AC Power", 1), "nor does an unknown thermal level")

    def test_a_busy_machine_is_refused_with_the_reason(self):
        with self.assertRaisesRegex(RuntimeError, "processors are 62% busy with other work. Run the benchmark again"):
            self.calm(busy=.62)
        with self.assertRaisesRegex(RuntimeError, "Another process is using the GPU"):
            self.calm(gpu=(90, 80))
        with self.assertRaisesRegex(RuntimeError, "The machine is hot and macOS is slowing it down. Run the benchmark"):
            self.calm(thermal=1)
        with self.assertRaisesRegex(RuntimeError, r"^Reconnect AC power before timing the laptop\.$"):
            self.calm(quiet=RuntimeError("Reconnect AC power before timing the laptop"), wait=600)
        with self.assertRaisesRegex(RuntimeError, "Nemo is dictating. Run the benchmark again"):
            self.calm(quiet=RuntimeError("Dictation is busy. Leave it running and retry later."))


class RequestTests(unittest.TestCase):
    def test_the_helper_reads_the_recording_back_out_of_the_form(self):
        wav = b"RIFF\r\n--not a boundary\r\n" + bytes(range(256))
        body, content_type = bench.form(wav)
        self.assertEqual(serve.extract_file(body, content_type), wav)
        self.assertIn(b'name="response_format"\r\n\r\njson', body)

    def test_a_clip_gets_a_preview_for_each_threshold_it_passed(self):
        pcm = bytes(9 * 48000 * 2)
        ready = bench.with_requests({"id": "walk", "seconds": 9.0, "pcm": pcm}, bench.PREVIEW_SECONDS)
        self.assertEqual(sorted(ready["previews"]), [2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(len(ready["previews"][4]), 44 + 4 * 48000 * 2)
        exact = bench.with_requests({"id": "walk", "seconds": 8.0, "pcm": pcm[:8 * 96000]}, (2, 4, 8))
        self.assertEqual(sorted(exact["previews"]), [2, 4], "a recording that ends on a threshold sends no preview for it")

    def test_a_preview_that_finished_before_stop_becomes_the_hint(self):
        helper = FakeHelper([7, 8, 9])
        result = bench.stop_instant(helper, clip(4.1, (2, 4)), {2: [7]}, finalization_ms=0)
        (path, headers), = helper.finals
        self.assertEqual(path, "/v1/audio/transcriptions")
        self.assertEqual(json.loads(headers["X-Nemo-Preview"]), [7, 8, 9])
        self.assertEqual((result["text"], result["hint_tokens"], result["preview_ready"]), ("lunch at noon", 3, True))
        self.assertEqual((result["last_preview_seconds"], result["preview_error"]), (4, None))
        self.assertGreater(result["idle_ms"], 50)

    def test_a_preview_still_running_at_stop_leaves_the_earlier_hint(self):
        helper = FakeHelper([7, 8, 9], preview_seconds=.4)
        result = bench.stop_instant(helper, clip(4.05, (2, 4)), {2: [7]}, finalization_ms=0)
        self.assertEqual(json.loads(helper.finals[0][1]["X-Nemo-Preview"]), [7])
        self.assertEqual((result["hint_tokens"], result["preview_ready"], result["idle_ms"]), (1, False, None))

    def test_the_hint_is_chosen_at_stop_not_when_the_request_is_sent(self):
        helper = FakeHelper([7, 8, 9], preview_seconds=.12)
        result = bench.stop_instant(helper, clip(4.05, (2, 4)), {2: [7]}, finalization_ms=200)
        self.assertEqual(json.loads(helper.finals[0][1]["X-Nemo-Preview"]), [7],
                         "a preview that finishes while the microphone closes comes too late")
        self.assertFalse(result["preview_ready"])

    def test_a_failed_preview_is_reported_and_the_earlier_hint_is_sent(self):
        helper = FakeHelper([7, 8, 9], error=RuntimeError("/v1/audio/preview answered 500"))
        result = bench.stop_instant(helper, clip(4.1, (2, 4)), {2: [7]}, finalization_ms=0)
        self.assertEqual(json.loads(helper.finals[0][1]["X-Nemo-Preview"]), [7])
        self.assertTrue(result["preview_ready"], "it answered before Stop")
        self.assertIn("answered 500", result["preview_error"])

    def test_a_recording_shorter_than_the_first_preview_sends_no_hint(self):
        helper = FakeHelper([7])
        result = bench.stop_instant(helper, clip(.05, ()), {}, finalization_ms=0)
        self.assertNotIn("X-Nemo-Preview", helper.finals[0][1])
        self.assertEqual((result["hint_tokens"], result["last_preview_seconds"], result["preview_ready"]), (0, None, None))
        self.assertEqual(helper.held, 1, "the daemon asks for the GPU hold when the recording starts")

    def test_a_recording_with_a_preview_leaves_the_hold_to_the_preview(self):
        helper = FakeHelper([7, 8])
        bench.stop_instant(helper, clip(2.05, (2,)), {}, finalization_ms=0)
        self.assertFalse(hasattr(helper, "held"))

    def test_previews_and_the_start_of_a_recording_ask_the_helper_to_hold_the_gpu(self):
        sent = []
        helper = bench.Helper(Path("runner"), Path("model"), {}, Path("log"))
        helper.post = lambda path, body, headers, timeout: sent.append((path, headers)) or {"tokens": [1]}
        self.assertEqual(helper.preview(b"wav"), [1])
        helper.hold()
        self.assertEqual([(path, headers["X-Nemo-Hold-Ms"]) for path, headers in sent],
                         [("/v1/audio/preview", str(bench.HOLD_MS)), ("/v1/gpu/wake", str(bench.HOLD_MS))])

    def test_building_the_recording_delays_the_request_and_is_not_timed(self):
        helper = FakeHelper([7])
        started = time.perf_counter()
        result = bench.stop_instant(helper, clip(.01, ()), {}, finalization_ms=80)
        self.assertGreaterEqual(time.perf_counter() - started, .08)
        self.assertLess(result["request_ms"], 40)

    def test_earlier_previews_are_requested_once_and_kept_by_the_daemon_rules(self):
        helper = FakeHelper([7, 8])
        earlier, durations = bench.prime(helper, [clip(9, (2, 4, 8)), clip(3, (2,), "short")])
        self.assertEqual(earlier, {"walk": {4: [7, 8]}, "short": {}}, "the newest earlier preview that is kept")
        self.assertEqual([row["preview_seconds"] for row in durations], [4])
        items = [clip(9, (2, 4, 8))]
        empty = CountingHelper(items, {4: []})
        self.assertEqual(bench.prime(empty, items)[0], {"walk": {2: [0, 1]}}, "an older one when the newer is not kept")

    def test_a_hint_takes_one_preview_when_the_last_one_is_kept(self):
        item = clip(9, (2, 4, 8))
        helper = CountingHelper([item])
        hint, durations = bench.lazy_hint(helper, item)
        self.assertEqual((helper.asked, hint), ([8], {"tokens": list(range(8)), "last": 8, "ready": True}))
        self.assertEqual([(row["clip"], row["preview_seconds"]) for row in durations], [("walk", 8)])

    def test_a_hint_falls_back_to_earlier_previews_only_while_none_is_kept(self):
        empty_last = clip(9, (2, 4, 8))
        helper = CountingHelper([empty_last], {8: [], 4: list(range(70))})
        self.assertEqual(bench.lazy_hint(helper, empty_last)[0]["tokens"], [0, 1])
        self.assertEqual(helper.asked, [8, 4, 2], "an empty preview and one over the token limit are not kept")
        late = {**clip(4.0001, (2, 4)), "previews": {2: 2, 4: 4}}
        slow = FakeHelper([7, 8], preview_seconds=.05)
        self.assertEqual(bench.lazy_hint(slow, late)[0], {"tokens": [7, 8], "last": 4, "ready": False},
                         "a recording that ends before its last preview answers uses the one before")
        short = clip(1.5, ())
        self.assertEqual(bench.lazy_hint(CountingHelper([short]), short),
                         ({"tokens": [], "last": None, "ready": None}, []))

    def test_the_18_second_hint_is_judged_against_the_12_second_preview(self):
        item = clip(21, (2, 4, 8, 12, 18))
        helper = CountingHelper([item])
        self.assertEqual(bench.lazy_hint(helper, item)[0]["tokens"], list(range(18)))
        self.assertEqual(helper.asked, [18, 12])
        item = clip(21, (2, 4, 8, 12, 18))
        helper = CountingHelper([item], {18: [9] * 18})
        self.assertEqual(bench.lazy_hint(helper, item)[0]["tokens"], list(range(12)), "not an extension of the 12 s one")

    def test_saved_hints_are_reused_after_three_are_checked(self):
        clips = [clip(9, (2, 4, 8), f"c{index}") for index in range(5)]
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / "cache/hints.json"
            first = CountingHelper(clips)
            hints, _durations, source = bench.warm_hints(first, clips, saved, False, seed=1)
            self.assertEqual((source, len(first.asked), hints["c0"]["tokens"]), ("computed", 5, list(range(8))))
            again = CountingHelper(clips)
            reused, durations, source = bench.warm_hints(again, clips, saved, False, seed=1)
            self.assertEqual((source, len(again.asked), reused, len(durations)), ("saved", 3, hints, 3))
            fresh = CountingHelper(clips)
            self.assertEqual(bench.warm_hints(fresh, clips, saved, True, seed=1)[2], "computed")
            self.assertEqual(len(fresh.asked), 5)
            other = CountingHelper(clips)
            self.assertEqual(bench.warm_hints(other, clips, saved, False, seed=1, schedule=(2, 4, 6, 8))[2], "computed",
                             "hints saved for one preview schedule are not used for another")

    def test_a_helper_whose_previews_differ_computes_its_own_hints_and_leaves_the_saved_ones(self):
        clips = [clip(9, (2, 4, 8), f"c{index}") for index in range(5)]
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            saved = Path(directory) / "hints.json"
            bench.warm_hints(CountingHelper(clips), clips, saved, False, seed=1)
            before = saved.read_text()
            changed = CountingHelper(clips, {8: [5, 5, 5]})
            hints, _durations, source = bench.warm_hints(changed, clips, saved, False, seed=1)
            self.assertEqual((source, hints["c4"]["tokens"]), ("computed", [5, 5, 5]))
            self.assertEqual(saved.read_text(), before)

    def test_a_warm_request_is_the_final_request_alone(self):
        helper = FakeHelper([7])
        row = bench.warm_request(helper, clip(6, (2, 4)), {"tokens": [7, 8], "last": 4, "ready": True})
        (path, headers), = helper.finals
        self.assertEqual((path, json.loads(headers["X-Nemo-Preview"])), ("/v1/audio/transcriptions", [7, 8]))
        self.assertEqual((row["text"], row["hint_tokens"], row["last_preview_seconds"], row["preview_ready"]),
                         ("lunch at noon", 2, 4, True))
        self.assertEqual((row["idle_ms"], row["preview_error"]), (None, None))
        bench.warm_request(helper, clip(1, ()), {"tokens": [], "last": None, "ready": None})
        self.assertNotIn("X-Nemo-Preview", helper.finals[1][1])

    def test_either_side_may_name_the_installed_app_s_helper(self):
        app = Path("/Applications/Nemo.app")
        self.assertEqual(bench.launcher("installed", app), app / "Contents/Resources/runtime/mlx-runner.sh")
        self.assertEqual(bench.launcher("scripts/mlx-runner.sh", app), (Path.cwd() / "scripts/mlx-runner.sh").resolve())

    def test_environment_names_are_checked(self):
        self.assertEqual(bench.assignment("NEMO_MLX_CACHE=5=6"), ("NEMO_MLX_CACHE", "5=6"))
        for text in ("NEMO_MLX_CACHE", "=5", "A B=1", "A;rm=1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                bench.assignment(text)


class VisitTests(unittest.TestCase):
    class Loaded:
        load_ms = 2500.0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def gpu_processes(self):
            return {43, 44}

        def health(self):
            return {"memory": {"active": 1}}

    def visit(self, disturbed, clips=("one", "two"), real_time=True, passes=1, slow=(), capped=(), shared=()):
        """Run one visit in which the guarded samples or passes at the given positions meet other work.

        `slow` lists the warm passes, counted from 1 after the warm-up, that take 10% longer.
        `capped` and `shared` list the warm passes in which the GPU left its fastest state or
        another process used it.
        """
        calls, report = [], {"visits": [], "previews": [], "samples": [], "discarded": []}
        self.rests = rests = []
        position = iter(range(1, 100))

        class Meter:
            def read(self):
                # Read before and after each pass: the second reading is the pass's.
                self.reads = getattr(self, "reads", 0) + 1
                return {"top_share": .4 if self.reads // 2 in capped and self.reads % 2 == 0 else .98}

        def others(_before, _after, _owned):
            return [("Chrome[9]", 400.0)] if next(position) in shared else []

        def instant(helper, clip, *_):
            calls.append(clip["id"])
            warm_pass = (len(calls) - 2) // len(clips) + 1  # one warm-up request comes first
            return {"request_ms": 110.0 if warm_pass in slow else 100.0, "text": "lunch", "preview_error": None}

        # The warm-up is never guarded, so position 1 is the first recorded sample or pass.
        busy = iter(.9 if position in disturbed else .05 for position in range(1, 100))
        args = limits(seed=1, passes=passes, finalization_ms=0, output=Path("/tmp"), model=Path("/models/main"),
                      real_time=real_time, cache=Path("/tmp"), fresh_hints=False, budget=0, warm_up=1)
        with patch.object(bench, "Helper", return_value=self.Loaded()), \
             patch.object(bench, "prime", return_value=({name: {} for name in clips}, [])), \
             patch.object(bench, "warm_hints", return_value=({name: {} for name in clips}, [], "saved")), \
             patch.object(bench, "warm_request", side_effect=instant), \
             patch.object(bench, "stop_instant", side_effect=instant), \
             patch.object(bench, "calm", return_value="state"), \
             patch.object(bench, "processor_ticks", return_value=(0, 0)), \
             patch.object(bench, "processor_busy", side_effect=lambda *_: next(busy)), \
             patch.object(bench, "machine_speed", return_value=.93), \
             patch.object(bench, "cool", side_effect=lambda earlier: rests.append(earlier) or 15), \
             patch.object(bench.gpu_state, "meter", return_value=Meter()), \
             patch.object(bench.gpu_state, "clients", return_value={}), \
             patch.object(bench.gpu_state, "others", side_effect=others), \
             patch.object(bench.guards, "undisturbed", return_value=True), \
             patch("builtins.print"):
            args.probe = "/python"
            side = {"name": "candidate", "runner": Path("/runner"), "environment": {},
                    "schedule": bench.PREVIEW_SECONDS}
            bench.visit(args, side, 0, [{"id": name} for name in clips], Path("/live"), report, lambda: None)
        return calls, report

    def test_every_clip_is_sampled_once_after_an_unrecorded_warm_up(self):
        calls, report = self.visit(disturbed=())
        self.assertEqual(len(calls), 3)
        self.assertEqual(sorted(row["clip"] for row in report["samples"]), ["one", "two"])
        self.assertEqual(report["visits"][0]["memory"], {"active": 1})
        self.assertEqual(report["samples"][0]["processor_busy"], .05)

    def test_a_disturbed_sample_is_set_aside_and_the_clip_replayed(self):
        calls, report = self.visit(disturbed=(1,))
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(report["discarded"]), 1)
        self.assertEqual(report["discarded"][0]["clip"], calls[1])
        self.assertEqual(sorted(row["clip"] for row in report["samples"]), ["one", "two"])
        self.assertEqual(report["samples"][-1]["clip"], calls[1], "the replay comes later in the pass")

    def test_a_clip_that_is_always_disturbed_ends_the_run(self):
        with self.assertRaisesRegex(RuntimeError, "was disturbed 4 times. Run the benchmark again"):
            self.visit(disturbed=range(1, 99), clips=("one",))

    def test_a_warm_visit_records_passes_that_agree_after_a_short_warm_up(self):
        calls, report = self.visit(disturbed=(), real_time=False, passes=3)
        self.assertEqual(len(calls), 1 + 3 * 2, "one unrecorded request, then three passes")
        self.assertEqual(sorted((row["pass"], row["clip"]) for row in report["samples"]),
                         [(index, name) for index in (1, 2, 3) for name in ("one", "two")])
        self.assertEqual((report["visits"][0]["passes"], report["visits"][0]["hints"]), (3, "saved"))
        self.assertEqual(report["visits"][0]["machine_ms"], [.93, .93], "probed before the first pass and after the last")

    def test_a_warm_visit_without_a_pass_count_stops_at_two_agreeing_passes_once_the_budget_is_spent(self):
        calls, report = self.visit(disturbed=(), real_time=False, passes=None)
        self.assertEqual(len(calls), 1 + 2 * 2)
        self.assertEqual(len(report["samples"]), 4)

    def test_a_warm_pass_slower_than_the_fastest_is_set_aside_and_another_is_run(self):
        calls, report = self.visit(disturbed=(), real_time=False, passes=None, slow=(1,))
        self.assertEqual(len(calls), 1 + 3 * 2, "the slow first pass did not count toward the two that agree")
        self.assertEqual(sorted({row["request_ms"] for row in report["samples"]}), [100.0])
        self.assertEqual(sorted((row["pass"], row["clip"]) for row in report["samples"]),
                         [(1, "one"), (1, "two"), (2, "one"), (2, "two")])
        self.assertEqual([row["request_ms"] for row in report["discarded"]], [110.0, 110.0])
        self.assertEqual(report["visits"][0]["slower_passes"], 1)

    def test_warm_passes_that_never_agree_end_the_run(self):
        with self.assertRaisesRegex(RuntimeError, "No two of this load's 8 passes agree within 3%"):
            self.visit(disturbed=(), real_time=False, passes=None, slow=range(2, 99))

    def test_a_warm_pass_taken_while_other_work_ran_is_repeated(self):
        calls, report = self.visit(disturbed=(2,), real_time=False, passes=2)
        self.assertEqual(len(calls), 1 + 3 * 2)
        self.assertEqual(len(report["discarded"]), 2)
        self.assertEqual(len(report["samples"]), 4)
        with self.assertRaisesRegex(RuntimeError, "Four passes in a row were disturbed, the last because other work "
                                                  "used the machine"):
            self.visit(disturbed=range(1, 99), real_time=False)

    def test_a_warm_pass_on_a_capped_gpu_is_set_aside_and_the_load_rests(self):
        calls, report = self.visit(disturbed=(), real_time=False, passes=2, capped=(2,))
        self.assertEqual(len(calls), 1 + 3 * 2, "the capped pass is run again")
        self.assertEqual(self.rests, [0])
        self.assertEqual({row["gpu_top_share"] for row in report["discarded"]}, {.4})
        self.assertEqual({row["gpu_top_share"] for row in report["samples"]}, {.98})
        visit = report["visits"][0]
        self.assertEqual((visit["capped_passes"], visit["shared_passes"], visit["passes"]), (1, 0, 2))
        with self.assertRaisesRegex(RuntimeError, "the last because the GPU spent 60% of it below its fastest state. "
                                                  "macOS is capping the GPU after sustained load"):
            self.visit(disturbed=(), real_time=False, capped=range(1, 99))
        self.assertEqual(self.rests, [0, 1, 2], "three rests, each longer, before it gives up")

    def test_a_warm_pass_that_shared_the_gpu_is_set_aside_without_a_rest(self):
        calls, report = self.visit(disturbed=(), real_time=False, passes=2, shared=(1,))
        self.assertEqual(len(calls), 1 + 3 * 2)
        self.assertEqual(self.rests, [])
        self.assertEqual({row["other_gpu_ms"] for row in report["discarded"]}, {400.0})
        self.assertEqual((report["visits"][0]["capped_passes"], report["visits"][0]["shared_passes"]), (0, 1))


class HelperProcessTests(unittest.TestCase):
    def runner(self, directory, body):
        script = Path(directory) / "fake.py"
        script.write_text(textwrap.dedent(body))
        runner = Path(directory) / "mlx-runner.sh"
        runner.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
        runner.chmod(0o755)
        return runner

    def test_a_helper_gets_the_daemon_s_sandbox_arguments_and_environment_and_is_stopped(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(directory, """
                import json, os, socket, sys
                from http.server import BaseHTTPRequestHandler, HTTPServer
                arguments = sys.argv[1:]
                try:
                    socket.create_connection(("192.0.2.1", 9), timeout=.2).close()
                    outside = "reached"
                except PermissionError:
                    outside = "denied"
                except OSError as error:
                    outside = type(error).__name__
                class Handler(BaseHTTPRequestHandler):
                    def log_message(self, *_): pass
                    def reply(self, payload):
                        body = json.dumps(payload).encode()
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    def do_GET(self):
                        self.reply({"status": "ok", "memory": {"active": 1}})
                    def do_POST(self):
                        self.rfile.read(int(self.headers["Content-Length"]))
                        self.reply({"tokens": [1], "arguments": arguments, "environment": dict(os.environ),
                                    "authorization": self.headers["Authorization"], "outside": outside})
                HTTPServer(("127.0.0.1", int(arguments[arguments.index("--port") + 1])), Handler).serve_forever()
                """)
            with patch.dict(os.environ, {"NEMO_TEST_SECRET": "token"}), \
                 bench.Helper(runner, Path("/models/main"), {"NEMO_MLX_CACHE": "5"}, Path(directory) / "log") as helper:
                process = helper.process
                answer = helper.post("/v1/audio/preview", b"wav", {"Content-Type": "audio/wav"}, 3)
                self.assertEqual(helper.health()["memory"], {"active": 1})
                self.assertEqual(helper.preview(b"wav"), [1])
            self.assertIsNotNone(process.poll(), "the helper was stopped")
        arguments = answer["arguments"]
        self.assertEqual(arguments[:3], ["serve", "--asr-model", "/models/main"])
        self.assertEqual(arguments[arguments.index("--mtp-draft") + 1], "8")
        self.assertEqual(answer["authorization"], f"Bearer {helper.key}")
        self.assertEqual(answer["environment"]["PATH"], bench.HELPER_PATH)
        self.assertEqual(answer["environment"]["NEMO_MLX_CACHE"], "5")
        self.assertNotIn("NEMO_TEST_SECRET", answer["environment"],
                         "the helper does not inherit this process's environment")
        self.assertEqual(answer["outside"], "denied", "the sandbox allows loopback only")

    def test_a_helper_that_exits_reports_what_it_printed(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = self.runner(directory, """
                import sys
                print("mlx-runner: refusing to start - 2 engine process(es) already running", file=sys.stderr)
                sys.exit(75)
                """)
            with self.assertRaisesRegex(RuntimeError, "exited with 75.*refusing to start"):
                bench.Helper(runner, Path("/models/main"), {}, Path(directory) / "log").__enter__()

    def test_the_identity_follows_the_helper_files_and_its_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Path(directory) / "mlx-runner.sh"
            runner.write_text("#!/bin/sh\n")
            first = bench.identity(runner, {})
            self.assertEqual(first, bench.identity(runner, {}))
            self.assertNotEqual(first, bench.identity(runner, {"NEMO_MLX_CACHE": "1"}))
            self.assertEqual(first, bench.identity(runner, {}, bench.PREVIEW_SECONDS))
            self.assertNotEqual(first, bench.identity(runner, {}, (2, 4, 6)), "another preview schedule is another subject")
            for name in ("nemo_mtp.py", "nemo_registers.py", "nemo_native_verifier.py", "nemo_prefix.py", "nemo_prefix_storage.py",
                         "nemo_prepare_prompt_banks.py"):
                with self.subTest(module=name):
                    previous = bench.identity(runner, {})
                    (runner.parent / name).write_text("changed = True\n")
                    self.assertNotEqual(previous, bench.identity(runner, {}))

    def test_rebuilding_native_worker_changes_reference_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = Path(directory)
            worker = bank / "worker"
            env = {"NEMO_RUST_VERIFIER": str(worker), "NEMO_RUST_VERIFIER_WEIGHTS": str(bank)}
            for name in ("worker", "source.json", "1856.metal", "2688.metal", "blocks"):
                (bank / name).write_bytes(b"first")
            before = bench.identity(bank / "mlx-runner.sh", env)
            worker.write_bytes(b"rebuilt")
            self.assertNotEqual(before, bench.identity(bank / "mlx-runner.sh", env))


def run_of(ratios, rounds=2, base=100.0, wobble=1.0):
    """Paired samples over clips "c0".."cN": each clip's candidate/baseline ratio, per round.

    `wobble` scales the whole second round on both sides, which is noise between rounds.
    """
    samples = []
    for round_index in range(1, rounds + 1):
        scale = wobble if round_index == 2 else 1.0
        for index, ratio in enumerate(ratios):
            before = (base + 10 * index) * scale
            samples += [sample("baseline", f"c{index}", before, round_index),
                        sample("candidate", f"c{index}", before * ratio, round_index)]
    return samples


class ResultTests(unittest.TestCase):
    clips = [{"id": "one", "seconds": 6.0, "text": "lunch", "capture_sha256": "a"},
             {"id": "two", "seconds": 9.0, "text": "lunch", "capture_sha256": "b"}]

    def judged(self, samples, minimum_gain=.05, clean=True):
        noise = bench.repeat_spread(samples)
        comparison = bench.compare(samples, "baseline", "candidate", seed=1, noise=noise)
        quality = {"changed": {} if clean else {"c0": {}}, "unstable": {}, "unaccepted": []}
        return comparison, noise, bench.verdict(comparison, quality, noise, minimum_gain)

    def test_the_summary_counts_requests_within_the_budget_and_describes_each_load(self):
        samples = [sample("candidate", "one", ms) for ms in (60, 70, 90)] + [
            sample("candidate", "two", 130, round_index=2, busy=.2)]
        summary = bench.summarize(samples, self.clips, budget_ms=79)["candidate"]
        self.assertEqual((summary["request_ms"]["n"], summary["request_ms"]["p50"]), (4, 70))
        self.assertEqual(summary["within_budget"], 2)
        self.assertEqual((summary["clips"]["one"]["request_ms"], summary["clips"]["one"]["slowest_ms"]), (70, 90))
        self.assertEqual(summary["rounds"], {1: {"samples": 3, "request_ms": 70, "processor_busy": .05},
                                             2: {"samples": 1, "request_ms": 130, "processor_busy": .2}})

    def test_noise_is_how_far_one_helper_s_own_repeats_lie_apart(self):
        samples = [sample("baseline", "one", 100, 1), sample("baseline", "two", 200, 1),
                   sample("baseline", "one", 103, 2), sample("baseline", "two", 206, 2),
                   sample("candidate", "one", 100, 1), sample("candidate", "two", 200, 1),
                   sample("candidate", "one", 110, 2), sample("candidate", "two", 220, 2),
                   sample("candidate", "three", 999, 2)]  # no partner in round 1, so left out
        noise = bench.repeat_spread(samples)
        self.assertAlmostEqual(noise["total"], .10)
        self.assertAlmostEqual(noise["p95"], .10)
        self.assertIsNone(bench.repeat_spread([row for row in samples if row["round"] == 1]))
        passes = [sample("candidate", "one", 100, pass_index=1), sample("candidate", "one", 104, pass_index=2)]
        self.assertAlmostEqual(bench.repeat_spread(passes)["total"], .04, msg="two passes of one load are repeats too")

    def test_sides_are_compared_on_the_same_clip_round_and_pass(self):
        samples = []
        for round_index in (1, 2):
            samples += [sample("baseline", "one", 100, round_index), sample("candidate", "one", 90, round_index),
                        sample("baseline", "two", 200, round_index), sample("candidate", "two", 230, round_index)]
        samples += [sample("baseline", "three", 100, 1), sample("candidate", "three", 150, 1),
                    sample("baseline", "three", 100, 2), sample("candidate", "three", 100, 2)]
        samples.append(sample("candidate", "one", 1, round_index=3))  # no partner, so not compared
        comparison = bench.compare(samples, "baseline", "candidate", seed=1, clip_slowdown=.10)
        self.assertEqual((comparison["pairs"], comparison["clips"]), (6, 3))
        self.assertAlmostEqual(comparison["per_clip"]["one"], .9)
        self.assertAlmostEqual(comparison["typical"]["ratio"], 1.15)
        self.assertAlmostEqual(comparison["total"]["ratio"], 890 / 800)
        self.assertAlmostEqual(comparison["p95"]["ratio"], 230 / 200)
        self.assertEqual(comparison["slower_clips"], ["two"], "three was slower in one pair only")
        self.assertEqual(comparison["faster_clips"], [], "one is faster by 10%, which is not more than 10%")
        for name in ("typical", "total", "p50", "p95", "p99"):
            low, high = comparison[name]["interval"]
            self.assertLessEqual(low, high)
        self.assertEqual(bench.compare(samples, "baseline", "candidate", seed=1)["slower_clips"], [],
                         "by default a clip must be more than 20% slower")
        noisy = bench.compare(samples, "baseline", "candidate", seed=1, noise={"total": .10}, clip_slowdown=.10)
        self.assertEqual(noisy["slower_clips"], [], "a slowdown inside twice the noise is not counted")
        self.assertIsNone(bench.compare(samples[:1], "baseline", "candidate", seed=1))

    def test_the_interval_is_repeatable_and_brackets_the_statistic(self):
        values = [.90, .92, .95, .97, 1.01, .94, .93]
        first = bench.bootstrap(values, bench.median, seed=7)
        self.assertEqual(first, bench.bootstrap(values, bench.median, seed=7))
        self.assertTrue(.90 <= first[0] <= bench.median(values) <= first[1] <= 1.01)

    def test_a_uniform_gain_beyond_the_noise_is_faster_and_meets_the_gate(self):
        comparison, noise, verdict = self.judged(run_of([.90] * 12, wobble=1.02))
        self.assertAlmostEqual(noise["total"], .02)
        self.assertEqual((verdict["speed"], verdict["meets_gate"]), ("faster", True))
        self.assertEqual(verdict["faster_on"], ["p50", "p95", "p99", "total"])
        self.assertEqual(comparison["faster_clips"], [], "a clip must be more than 20% faster to count alone")
        self.assertAlmostEqual(verdict["change_percent"]["total"], -10)
        self.assertFalse(self.judged(run_of([.90] * 12), minimum_gain=.15)[2]["meets_gate"])
        self.assertFalse(self.judged(run_of([.90] * 12), clean=False)[2]["meets_gate"],
                         "a change that alters a transcript never meets the gate")

    def test_nothing_is_judged_when_the_machine_changed_speed_between_the_measurements(self):
        samples = run_of([.80] * 12)
        noise = bench.repeat_spread(samples)
        comparison = bench.compare(samples, "baseline", "candidate", seed=1, noise=noise)
        clean = {"changed": {}, "unstable": {}, "unaccepted": []}
        self.assertEqual(bench.verdict(comparison, clean, noise, .05, shift=.05)["speed"], "faster")
        moved = bench.verdict(comparison, clean, noise, .05, shift=.48)
        self.assertEqual((moved["speed"], moved["meets_gate"]), ("not judged", False))
        self.assertEqual(moved["reason"], "the machine's own speed differed by 48% between the measurements; run it again")

    def test_the_reference_helper_is_never_judged_against_itself_and_its_faster_run_is_kept(self):
        samples = run_of([.90] * 12)
        noise = bench.repeat_spread(samples)
        comparison = bench.compare(samples, "baseline", "candidate", seed=1, noise=noise)
        clean = {"changed": {}, "unstable": {}, "unaccepted": []}
        same = bench.verdict(comparison, clean, noise, .05, same_helper=True)
        self.assertEqual((same["speed"], same["meets_gate"]), ("not judged", False))
        self.assertIn("the reference helper itself", same["reason"])
        described = {"identity": "abc", "pace": "warm", "suites": "typical", "clip_ids": ["one"], "chip": "M5"}
        fast = {**described, "samples": [sample("candidate", "one", 100), sample("candidate", "one", 102)]}
        slow = {**described, "samples": [sample("candidate", "one", 110)]}
        self.assertEqual(bench.clip_total(fast["samples"]), 101)
        self.assertIs(bench.truer_reference(fast, slow), fast, "a slower run of the same helper was disturbed")
        self.assertIs(bench.truer_reference(slow, fast), fast)
        self.assertIs(bench.truer_reference(None, slow), slow)
        other = {**slow, "identity": "changed"}
        self.assertIs(bench.truer_reference(fast, other), other, "another helper replaces the reference")
        close = {**described, "samples": [sample("candidate", "one", 102)]}
        self.assertIs(bench.truer_reference(fast, close), close, "within 3% the newer run is kept")

    def test_no_run_resolves_less_than_one_percent(self):
        for ratio in (.995, 1.005):
            _comparison, noise, verdict = self.judged(run_of([ratio] * 12))
            self.assertEqual((noise["total"], verdict["speed"]), (0.0, "no measurable difference"))
        small = self.judged(run_of([.985] * 12), minimum_gain=.01)[2]
        self.assertEqual((small["speed"], small["meets_gate"]), ("faster", True), "a 1.5% gain counts")

    def test_repeated_live_paced_gains_use_paired_evidence_and_hold_each_goal_percentile(self):
        samples = run_of([.98] * 12, wobble=1.05)
        comparison, noise, _ = self.judged(samples)
        report = {"state": "complete", "pace": "real-time", "samples": samples, "rounds": 2, "passes": 1,
                  "clip_ids": sorted({s["clip"] for s in samples}), "comparison": comparison,
                  "noise": noise, "quality": {"changed": {}, "unstable": {}, "unaccepted": []},
                  "minimum_gain": .01, "machine_ms": [1, 1],
                  "sides": [{"identity": "stock"}, {"identity": "candidate"}],
                  "visits": [{"round": r, "side": side} for r, sides in
                             [(1, ("baseline", "candidate")), (2, ("candidate", "baseline"))] for side in sides]}
        # A positive interval may include savings below the 1% point-estimate threshold.
        comparison["total"] = {"ratio": .98, "interval": [.97, .996]}
        self.assertTrue(bench.run_verdict(report)["meets_gate"])
        for ratio, high, minimum in ((.99, .996, .01), (.98, 1., .01), (.98, .996, .025)):
            with self.subTest(ratio=ratio, high=high, minimum=minimum):
                uncertain = {**comparison, "total": {"ratio": ratio, "interval": [.97, high]}}
                self.assertFalse(bench.run_verdict({**report, "comparison": uncertain,
                                                   "minimum_gain": minimum})["meets_gate"])
        for key, value in (("pace", "warm"), ("reference", {"saved": "earlier"}),
                           ("sides", [{"identity": "same"}] * 2), ("visits", report["visits"][:2]),
                           ("visits", [*report["visits"][:3], report["visits"][0]]),
                           ("samples", [*samples[:-1], samples[0]]), ("machine_ms", [1., 1.5])):
            with self.subTest(key=key):
                self.assertFalse(bench.run_verdict({**report, key: value})["meets_gate"])
        four_rounds = {**report, "rounds": 4, "samples": run_of([.98] * 12, rounds=4),
                       "visits": report["visits"] + [{**v, "round": v["round"] + 2} for v in report["visits"]],
                       "comparison": {**comparison, "pairs": comparison["pairs"] * 2}}
        self.assertTrue(bench.run_verdict(four_rounds)["meets_gate"])
        self.assertFalse(bench.run_verdict({**four_rounds, "visits": report["visits"]})["meets_gate"])
        # Warm confirmations retain their inclusive configurable minimum once a gain clears the noise.
        boundary = {**comparison, "total": {"ratio": .75, "interval": [.74, .76]}}
        self.assertTrue(bench.run_verdict({**report, "pace": "warm", "minimum_gain": .25,
                                          "comparison": boundary})["meets_gate"])
        self.assertFalse(bench.run_verdict({**report, "minimum_gain": .25, "comparison": boundary})["meets_gate"])
        for key in ("changed", "unstable", "unaccepted"):
            quality = {**report["quality"], key: ["c0"]}
            self.assertFalse(bench.run_verdict({**report, "quality": quality})["meets_gate"])
        for rank in bench.PERCENTILES:
            regressed = {**comparison, rank: {**comparison[rank], "ratio": 1.001}}
            v = bench.run_verdict({**report, "comparison": regressed})
            self.assertFalse(v["meets_gate"])
            self.assertFalse(v["meets_speed_gate"])
            self.assertIn(rank, v["reason"])
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "results.json"
            saved = json.dumps({**report, "verdict": {"speed": "no measurable difference"}})
            source.write_text(saved)
            evaluation = bench.reevaluate(source.parent, None)
            self.assertTrue(evaluation["current"]["meets_gate"])
            self.assertEqual(evaluation["previous"]["speed"], "no measurable difference")
            self.assertEqual(source.read_text(), saved)

    def test_a_change_inside_the_noise_is_not_called_faster_or_slower(self):
        for ratio in (.97, 1.03, .92, 1.08):  # twice the 5% noise is 10%
            _comparison, noise, verdict = self.judged(run_of([ratio] * 12, wobble=1.05))
            self.assertAlmostEqual(noise["total"], .05)
            self.assertEqual((verdict["speed"], verdict["meets_gate"]), ("no measurable difference", False))

    def test_a_slowdown_on_a_minority_of_clips_is_slower_though_the_typical_clip_is_unchanged(self):
        comparison, _noise, verdict = self.judged(run_of([1.0] * 7 + [2.0] * 5))
        self.assertAlmostEqual(comparison["typical"]["ratio"], 1.0)
        self.assertGreater(comparison["p95"]["ratio"], 1.5)
        self.assertEqual((verdict["speed"], verdict["meets_gate"]), ("slower", False))
        self.assertEqual(verdict["slower_on"], ["total", "p95", "p99", "5 clips"])
        _mirrored, _noise, improved = self.judged(run_of([1.0] * 7 + [.5] * 5))
        self.assertEqual((improved["speed"], improved["meets_gate"]), ("faster", True),
                         "removing a tail slowdown is a gain even when the typical clip is unchanged")

    def test_a_change_confined_to_two_clips_is_judged_clip_by_clip(self):
        comparison, _noise, verdict = self.judged(run_of([1.0] * 10 + [2.0] * 2))
        self.assertLessEqual(comparison["total"]["interval"][0], 1, "resampling clips cannot see it")
        self.assertEqual(comparison["slower_clips"], ["c10", "c11"])
        self.assertEqual((verdict["speed"], verdict["slower_on"], verdict["meets_gate"]),
                         ("slower", ["p95", "p99", "2 clips"], False))
        comparison, _noise, verdict = self.judged(run_of([1.0] * 10 + [.5] * 2))
        self.assertEqual(comparison["faster_clips"], ["c10", "c11"])
        self.assertEqual((verdict["speed"], verdict["faster_on"], verdict["meets_gate"]),
                         ("faster", ["2 clips"], True))
        self.assertFalse(self.judged(run_of([1.0] * 10 + [.5] * 2), minimum_gain=.30)[2]["meets_gate"],
                         "two faster clips save too little total time for a 30% gate")

    def test_a_gain_that_slows_one_clip_in_every_pair_is_slower(self):
        comparison, _noise, verdict = self.judged(run_of([.85] * 11 + [1.25]))
        self.assertEqual(comparison["slower_clips"], ["c11"])
        self.assertEqual((verdict["speed"], verdict["slower_on"], verdict["meets_gate"]),
                         ("slower", ["p95", "p99", "1 clips"], False))

    def test_a_reproducibly_slower_p99_blocks_a_faster_median_and_p95(self):
        comparison, _noise, verdict = self.judged(run_of([.90] * 23 + [1.08]))
        self.assertAlmostEqual(comparison["p50"]["ratio"], .90)
        self.assertAlmostEqual(comparison["p95"]["ratio"], .90)
        self.assertAlmostEqual(comparison["p99"]["ratio"], 1.08)
        self.assertLess(comparison["p99"]["interval"][0], 1)
        self.assertEqual(comparison["slower_clips"], [])
        self.assertEqual((verdict["speed"], verdict["slower_on"], verdict["meets_gate"]),
                         ("slower", ["p99"], False))

    def test_a_partial_second_pass_cannot_establish_a_repeated_tail_slowdown(self):
        samples = [row for row in run_of([.90] * 23 + [1.08])
                   if not (row["round"] == 2 and row["clip"] == "c0" and row["side"] == "candidate")]
        comparison = bench.compare(samples, "baseline", "candidate", seed=1)
        self.assertNotIn("smallest_pass_ratio", comparison["p99"])

    def test_too_few_clips_or_a_single_round_are_not_judged(self):
        _comparison, _noise, few = self.judged(run_of([.5] * 5))
        self.assertEqual((few["speed"], few["reason"], few["meets_gate"]), ("not judged", "fewer than 6 clips", False))
        _comparison, noise, once = self.judged(run_of([.5] * 12, rounds=1))
        self.assertIsNone(noise)
        self.assertEqual((once["speed"], once["reason"]), ("not judged", "one pass shows no noise"))
        clean = {"changed": {}, "unstable": {}, "unaccepted": []}
        self.assertEqual(bench.verdict(None, clean, None, .05), {"quality": "pass"})
        self.assertEqual(bench.verdict(None, {**clean, "changed": {"one": {}}}, None, .05)["quality"], "fail")
        self.assertEqual(bench.verdict(None, {**clean, "unaccepted": ["one"]}, None, .05)["quality"], "unaccepted")

    def test_changed_unstable_and_unaccepted_transcripts_are_told_apart_by_side(self):
        clips = [*self.clips, {"id": "three", "seconds": 7.0, "text": None}]
        samples = [sample("candidate", "one", 90, text="launch"), sample("baseline", "one", 90),
                   sample("candidate", "two", 90), sample("baseline", "two", 90, text="lunch."),
                   sample("candidate", "three", 90)]
        quality = bench.transcripts(samples, clips)
        self.assertEqual(quality["changed"]["one"], {"accepted": "lunch", "got": {"candidate": ["launch"]}})
        self.assertEqual(quality["unstable"]["two"], {"baseline": ["lunch."], "candidate": ["lunch"]})
        self.assertEqual(quality["changed"]["two"]["got"], {"baseline": ["lunch."]})
        self.assertEqual(quality["unaccepted"], ["three"])

    def test_accepting_changes_only_replayed_clips_whose_audio_is_unchanged(self):
        manifest = {"schema_version": 1, "clips": [
            {"id": "one", "capture_sha256": "a", "text": "lunch"},
            {"id": "two", "capture_sha256": "rebuilt", "text": "old"},
            {"id": "three", "capture_sha256": "c", "text": "kept"}]}
        samples = [sample("candidate", "one", 90, text="launch"), sample("baseline", "one", 90, text="launch"),
                   sample("candidate", "two", 90, text="new")]
        updated, changed = bench.accept(manifest, self.clips, samples)
        self.assertEqual([clip["text"] for clip in updated["clips"]], ["launch", "old", "kept"])
        self.assertEqual((changed, updated["schema_version"]), (1, 1))
        self.assertEqual(manifest["clips"][0]["text"], "lunch", "the manifest read from disk is not modified")
        with self.assertRaisesRegex(ValueError, "transcripts varied between samples for one"):
            bench.accept(manifest, self.clips, [*samples, sample("candidate", "one", 90, text="lunch")])

    def test_a_saved_reference_becomes_the_baseline_of_a_later_run(self):
        from datetime import datetime, timedelta, timezone

        report = {"started": "2026-11-29T20:00:00+00:00", "pace": "warm", "suites": "typical",
                  "clip_ids": ["one", "two"], "chip": "Apple M5 Max",
                  "visits": [{"side": "candidate", "machine_ms": [.93, .95]}, {"side": "baseline", "machine_ms": [2.0]}],
                  "samples": [sample("candidate", "one", 100), sample("baseline", "one", 90)]}
        side = {"name": "candidate", "identity": "abc123", "runner": Path("/checkout/mlx-runner.sh"), "environment": {}}
        reference = json.loads(json.dumps(bench.reference_of(report, side)))
        self.assertEqual([row["request_ms"] for row in reference["samples"]], [100], "only that side's samples")
        now = datetime.fromisoformat(report["started"]) + timedelta(minutes=12)
        baseline, samples, note = bench.baseline_from(reference, report, now)
        self.assertEqual((baseline["name"], baseline["identity"], baseline["reference"]), ("baseline", "abc123", True))
        self.assertEqual([(row["side"], row["request_ms"]) for row in samples], [("baseline", 100)])
        self.assertEqual((note["minutes"], note["identity"], note["machine_ms"]), (12, "abc123", [.93, .95]))
        with self.assertRaisesRegex(RuntimeError, "different clip ids. Save a new one"):
            bench.baseline_from(reference, {**report, "clip_ids": ["one"]}, now)
        with self.assertRaisesRegex(RuntimeError, "different pace"):
            bench.baseline_from(reference, {**report, "pace": "real-time"}, now)

    def test_a_small_sample_says_which_sample_its_percentiles_are(self):
        self.assertEqual(bench.rank_note(48), "Of 48 samples, p95 is number 3 from the slowest and p99 is the slowest.")
        self.assertEqual(bench.rank_note(152),
                         "Of 152 samples, p95 is number 8 from the slowest and p99 is number 2 from the slowest.")

    def test_the_scorecard_states_the_budget_the_comparison_each_load_and_each_clip(self):
        samples = run_of([.9] * 6, wobble=1.02)
        samples[1]["hint_tokens"] = 30
        samples[13]["hint_tokens"] = 30
        clips = [{"id": f"c{index}", "seconds": 6.0, "text": "lunch"} for index in range(6)]
        comparison, noise, verdict = self.judged(samples)
        report = {"pace": "real-time", "suites": "typical", "budget_ms": 79.0, "goal_ms": 100.0,
                  "outside_request_ms": 21.0,
                  "preview_seconds": bench.PREVIEW_SECONDS, "summary": bench.summarize(samples, clips, 100),
                  "comparison": comparison, "noise": noise, "verdict": verdict,
                  "quality": bench.transcripts(samples, clips)}
        text = bench.scorecard(report)
        self.assertIn("budget 79 ms (100 ms goal less 21 ms outside the request)", text)
        self.assertIn("| candidate | 12 | 110 ms | 138 ms | 138 ms | 138 ms | 3 of 12 |", text)
        self.assertIn("Of 12 samples, p95 is the slowest and p99 is the slowest.", text)
        self.assertIn("| Total time | -10.0% | -10.0% to -10.0% | 2.0% |", text)
        self.assertIn("Verdict: faster on p50 and p95 and p99 and total. Slower in every pair: no clip. "
                      "Faster in every pair: no clip.", text)
        self.assertIn("| 2 | candidate | 6 | 115 ms | 5% |", text)
        self.assertIn("| c0 | 6.00 s | 1.00 s | 12 / 30 | 101 ms | 91 ms |", text)
        self.assertIn("| c1 | 6.00 s | 1.00 s | 12 | 111 ms | 100 ms |", text)
        self.assertIn("Transcripts: 0 changed, 0 unstable, 0 without an accepted transcript.", text)
        warm = bench.scorecard({**report, "pace": "warm",
                                "reference": {"saved": "x", "minutes": 44.0, "identity": "abc123"}})
        self.assertIn("The baseline is the reference saved 44 minutes ago (helper abc123). A machine that changed "
                      "speed since then looks like a changed helper, so confirm a difference with `--baseline`. "
                      "That is old enough for the machine to have changed: save a fresh one.", warm)
        self.assertIn("Final request, warm: typical clips, each request sent as the last one returned.", warm)
        self.assertIn("`--real-time` against the 100 ms goal", warm)
        self.assertIn("| candidate | 12 | 110 ms | 138 ms | 138 ms | 138 ms |\n", warm)
        self.assertNotIn("Within budget", warm)
        self.assertNotIn("budget 79 ms", warm)

    def test_the_scorecard_says_how_fast_the_gpu_ran_and_what_was_set_aside(self):
        report = {"summary": {"candidate": {"gpu_top_share": [.97, .99]}, "baseline": {"gpu_top_share": [.98]}},
                  "visits": [{"capped_passes": 2, "shared_passes": 0}, {"capped_passes": 0, "shared_passes": 1}, {}]}
        self.assertEqual(bench.gpu_note(report),
                         "GPU: in its fastest state for 97% to 99% of its working time in each recorded pass. "
                         "Set aside: 2 passes in which macOS had capped its speed, 1 with other GPU work.")
        self.assertIsNone(bench.gpu_note({"summary": {"candidate": {}}, "visits": [{}]}),
                          "a real-time run, or a machine without the readings, says nothing")
        samples = [{"side": "candidate", "round": 1, "pass": index, "clip": "c0", "request_ms": 100.0, "text": "lunch",
                    "hint_tokens": 0, "last_preview_seconds": None, "preview_ready": None, "gpu_top_share": share}
                   for index, share in ((1, .99), (2, .97))]
        summary = bench.summarize(samples, [{"id": "c0", "seconds": 6.0, "text": "lunch"}], 100)
        self.assertEqual(summary["candidate"]["gpu_top_share"], [.97, .99])

    def test_calibration_compares_medians_hints_and_text_with_nemo_s_replay(self):
        samples = [sample("candidate", "one", 100), sample("candidate", "two", 150)]
        summary = bench.summarize(samples, self.clips, 79)["candidate"]["clips"]
        replayed = [{"clip": "one", "round": index, "text": "lunch", "request_ms": ms, "hint_tokens": 12}
                    for index, ms in enumerate((80, 100, 125))]
        replayed.append({"clip": "two", "round": 1, "text": "launch", "request_ms": 100, "hint_tokens": 9})
        result = bench.calibration_summary(replayed, summary, samples)
        self.assertEqual((result["per_clip"]["one"]["replay_ms"], result["per_clip"]["two"]["benchmark_ms"]), (100, 150))
        self.assertEqual((result["median_ratio"], result["range"]), (1.25, [1.0, 1.5]))
        self.assertEqual((result["different_hint"], result["different_text"]), (["two"], ["two"]))


if __name__ == "__main__":
    unittest.main()
