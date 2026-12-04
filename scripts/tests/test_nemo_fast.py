from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
from io import BytesIO
import json
from threading import Event, Thread, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import importlib.util
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nemo_fast import Engine, Transcript
from nemo_fast.audio import CaptureAudio
from nemo_fast.ending import first_row, same_ending
from nemo_fast.helper import CANCEL, CHUNK, FINAL, Handler, Server, Sessions, Stale, waveform
from nemo_fast.live import LiveEngine, SpeechActivity, slot
from nemo_fast.rolling import Interrupted, Prepared, Publication, Runtime, extend
from nemo_fast.scoring import agreement


def wav(pcm, rate=48000):
    buf = BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(pcm)
    return buf.getvalue()


def form(data):
    return (b'--test\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'
            b'--test\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
            b'Content-Type: audio/wav\r\n\r\n' + data + b'\r\n--test--\r\n')


class ReplayReportTest(unittest.TestCase):
    def test_quiet_report_requires_matched_audio_and_counts_changed_text(self):
        import runpy

        bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmark-quiet.py"))
        self.assertEqual(bench["errors"]("We'll go now.", "we'll go"), (1, 3))
        self.assertEqual(bench["errors"]("", "unexpected"), (1, 0))
        self.assertEqual(bench["errors"]("", "Двадцать девять."), (2, 0))
        a = dict(case="pause", pcm_sha="a", arm="control", text_sha="x", stop_ms=10,
                 pause=5, pause_ms=300, pause_j=1, errors=0, words=2)
        b = dict(a, arm="quiet", text_sha="y", pause_ms=100)
        report = bench["summarize"]([b, a])
        self.assertEqual(report["changed_transcripts"], ["pause"])
        self.assertEqual(report["quiet"]["pause_work_ms"], 100)
        # Even punctuation without a countable word is a false positive.
        silence = bench["summarize"]([dict(a, words=0, exact=False), dict(b, words=0, errors=2, exact=False)])
        self.assertTrue(silence["control_no_speech"][0]["unexpected_text"])
        self.assertEqual(silence["quiet_no_speech"][0]["errors"], 2)
        self.assertNotIn("quiet", silence)
        with self.assertRaises(ValueError):
            bench["summarize"]([a])
        with self.assertRaises(ValueError):
            bench["summarize"]([a, dict(b, pcm_sha="b")])

    def test_tail_includes_whole_recordings_and_excludes_warmup(self):
        import contextlib
        import runpy
        from io import StringIO

        import copy
        bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmark-nemo-fast.py"))
        score = bench["score"]
        cases = [(Path(f"{i}.wav"), "yes") for i in range(6)]
        replies = "\n".join(json.dumps(dict(file=f"{i}.wav", text="Yes.", formatted="Yes", stop_to_text_ms=ms))
                            for i, ms in enumerate((500, 163, 16, 15, 25, 51)))
        events = "\n".join(json.dumps(dict(event="transcription", runtime_profile="nemo-fast",
                                           success=True, reused_model=True, nemo_fast_mode=mode))
                           for mode in ["whole", "whole", *(["streamed"] * 4)])
        events += '\n{"mode":"checkpoint","outcome":"completed","exit_code":0}'
        with contextlib.redirect_stdout(StringIO()) as output:
            report = score("nemo-fast", cases, replies, events)
        self.assertIn("both equal the maximum", output.getvalue())
        self.assertEqual(report["stop_to_text_ms"]["p95"], 163)
        self.assertEqual(report["by_mode_ms"]["whole"]["n"], 1)
        self.assertEqual(report["by_mode_ms"]["streamed"]["max"], 51)
        paired = {"nemo-fast": report, "mlx-audio": copy.deepcopy(report)}
        bench["compare"](paired)
        bench["omit_text"](paired)
        self.assertEqual(paired["matches"], {"text": 5, "formatted": 5})
        self.assertNotIn("text", report["warmup"])
        self.assertTrue(all("formatted" not in row for row in report["rows"]))
        with self.assertRaisesRegex(ValueError, "fallback"):
            score("nemo-fast", cases, replies, events + '\n{"event":"backend_demoted"}')


class Fake:
    def __init__(self):
        self.began, self.release = Event(), Event()
        self.release.set()
        self.calls, self.results, self.owners = [], [], set()
        self.interrupt = self.fail = False
        self.in_final, self.return_final = Event(), Event()
        self.return_final.set()

    def prepare(self, pcm, rate, previous):
        return previous

    def update(self, pcm, rate, elapsed, previous, stopped):
        self.owners.add(get_ident())
        self.calls.append((len(pcm), rate, elapsed, previous))
        self.began.set()
        if not self.release.wait(3):
            raise TimeoutError
        if self.fail:
            raise RuntimeError("failed preview")
        if self.interrupt and stopped():
            raise Interrupted
        return elapsed

    def draft(self, saved):
        return f"tentative {saved}"

    def finish(self, pcm, rate, saved):
        self.owners.add(get_ident())
        self.results.append((pcm, rate, saved))
        self.in_final.set()
        if not self.return_final.wait(3):
            raise TimeoutError
        return Transcript("hello", (1,), {}, "streamed" if saved else "whole")


class QuietPreviewTests(unittest.TestCase):
    def setUp(self):
        self.fake = Fake()
        self.engine = LiveEngine(lambda: self.fake)
        self.engine.quiet_previews = True
        self.addCleanup(self.engine.close)
        self.addCleanup(self.fake.release.set)
        self.engine.start(16000, show_draft=True)
        self.speech = struct.pack("<hh", 1200, -1200) * 400
        self.quiet = bytes(1600)

    def push(self, block, count):
        for _ in range(count):
            self.engine.push_audio(block)
            pending = self.engine._active.pending
            if pending is not None:
                pending.result(2)

    def test_detector_handles_irregular_chunks_and_a_fresh_noise_floor(self):
        audio = self.quiet * 20 + self.speech + self.quiet * 20
        whole = SpeechActivity(16000)
        whole.observe(audio)
        split = SpeechActivity(16000)
        for end in range(2, len(audio), 894):
            split.observe(audio[:end])
        split.observe(audio)
        self.assertIsNotNone(whole.last_voice)
        self.assertEqual(split.last_voice, whole.last_voice)
        self.assertEqual(split.levels, whole.levels)
        self.assertFalse(split.settled(split.last_voice + 5599))
        self.assertTrue(split.settled(split.last_voice + 5600))

    def test_silent_input_only_prepares_conversion_and_stop_sees_every_sample(self):
        self.push(self.quiet, 100)
        self.assertEqual([c[2] for c in self.fake.calls], [500])
        self.assertEqual(self.engine.draft(), ("", False))
        self.engine.finish()
        self.assertEqual(self.fake.results[0][0], self.quiet * 100)

    def test_quiet_speech_settles_then_resumes_in_the_ten_second_gap(self):
        soft = struct.pack("<hh", 60, -60) * 400
        self.push(soft, 18)
        self.push(self.quiet, 18)
        draft = self.engine.draft()
        self.assertTrue(draft[0])
        self.assertFalse(draft[1])
        self.push(self.quiet, 174)
        self.assertEqual(self.engine.draft(), draft)
        self.push(soft, 1)
        self.assertGreater(self.fake.calls[-1][2], 10500)
        self.push(soft, 9)
        self.assertEqual(self.fake.calls[-1][2], 11000)
        self.engine.finish()
        self.assertEqual(self.fake.results[-1][0], soft * 18 + self.quiet * 192 + soft * 10)

    def test_pause_at_ten_seconds_finishes_without_relighting_at_twelve(self):
        self.push(self.speech, 200)
        self.assertEqual(self.fake.calls[-1][2], 10000)
        self.push(self.quiet, 7)
        self.assertEqual(self.fake.calls[-1][2], 10350)
        draft = self.engine.draft()
        self.push(self.quiet, 43)
        self.assertEqual(self.engine.draft(), draft)
        self.assertEqual(self.fake.calls[-1][2], 12350)  # hidden refresh

    def test_stationary_noise_settles_and_new_speech_rearms(self):
        noise = struct.pack("<hh", 100, -100) * 400
        self.push(noise, 60)
        before = len(self.fake.calls)
        draft = self.engine.draft()
        self.push(noise, 40)
        # One hidden refresh in two seconds, with the same visible draft.
        self.assertEqual(len(self.fake.calls), before + 1)
        self.assertEqual(self.engine.draft(), draft)
        self.push(self.speech, 1)
        self.assertGreater(len(self.fake.calls), before + 1)
        self.assertNotEqual(self.engine.draft(), draft)

    def test_last_unstreamed_word_and_changed_audio_remain_authoritative(self):
        self.push(self.speech, 22)
        self.push(self.quiet, 60)
        complete = self.speech * 22 + self.quiet * 60 + self.speech
        self.engine.submit_finish(complete, 16000).result(2)
        self.assertEqual(self.fake.results[-1][0], complete)
        self.engine.start(16000)
        self.push(self.speech, 22)
        self.engine.submit_finish(self.quiet * 22, 16000).result(2)
        self.assertEqual(self.fake.results[-1][2], None)

    def test_conversion_never_moves_the_boundary_for_checking_missed_words(self):
        runtime = Runtime.__new__(Runtime)
        runtime.tr = SimpleNamespace(model=SimpleNamespace(perception=SimpleNamespace(encoder="enc")))
        runtime.weights = None
        saved = Publication(SimpleNamespace(frames=16000, sample_rate=16000), None, (1,), stable=True)
        with patch("nemo_fast.rolling.extend") as convert:
            for frames in (24000, 32000):
                convert.return_value = SimpleNamespace(frames=frames, sample_rate=16000)
                saved = runtime.prepare(b"", 16000, saved)
        with patch("nemo_fast.rolling.ending.inactive", return_value=False) as inactive:
            self.assertIsNone(runtime.decision(saved, SimpleNamespace(shape=(1, 25)), ("speech", "pool")))
        inactive.assert_called_once_with("enc", "pool", 25, 16000, 16000)

    def test_conversion_work_is_invisible_even_when_the_worker_is_busy(self):
        self.push(self.quiet, 15)
        self.fake.began.clear()
        self.fake.release.clear()

        def blocked(pcm, rate, previous):
            self.fake.began.set()
            self.fake.release.wait(3)
            return previous

        with patch.object(self.fake, "prepare", side_effect=blocked):
            self.engine.push_audio(self.quiet * 5)
            self.assertTrue(self.fake.began.wait(2))
            self.assertEqual(self.engine.draft(), ("", False))
            self.fake.release.set()
            self.engine._active.pending.result(2)

    def test_stop_interrupts_hidden_refresh_and_isolates_the_next_recording(self):
        self.push(self.speech, 20)
        self.push(self.quiet, 49)
        draft = self.engine.draft()
        self.fake.began.clear()
        self.fake.release.clear()
        self.fake.interrupt = True
        self.engine.push_audio(self.quiet)
        self.assertTrue(self.fake.began.wait(2))
        self.assertEqual(self.engine.draft(), draft)
        final = self.engine.submit_finish()
        self.engine.start(16000, show_draft=True)
        self.fake.release.set()
        self.assertEqual(final.result(2).text, "hello")
        self.assertEqual(self.engine.draft(), ("", False))
        self.assertEqual(self.fake.results[-1][0], self.speech * 20 + self.quiet * 50)

    def test_no_activity_carries_over_after_cancel(self):
        self.push(self.speech, 22)
        self.engine.cancel()
        self.engine.start(16000, show_draft=True)
        self.push(self.quiet, 30)
        self.assertEqual(self.engine.draft(), ("", False))


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.fake = Fake()
        self.engine = LiveEngine(lambda: self.fake)
        self.addCleanup(self.engine.close)
        self.addCleanup(self.fake.return_final.set)
        self.addCleanup(self.fake.release.set)
        self.sessions = Sessions(self.engine)
        self.pcm = bytes(48000 * 3 * 2)

    def publish(self, sid=1):
        self.sessions.chunk(sid, 0, 48000, self.pcm)
        self.assertTrue(self.fake.began.wait(2))
        self.engine._active.pending.result(timeout=2)

    def test_drafts_replace_instead_of_append_and_never_cross_sessions(self):
        def chunk(sid, start, data):
            return self.sessions.chunk(sid, start, 48000, data, show_draft=True)

        chunk(1, 0, self.pcm)
        self.engine._active.pending.result(2)
        self.assertEqual(chunk(1, 144000, bytes(24000))[0], "tentative 3000")
        self.engine._active.pending.result(2)
        self.assertEqual(chunk(1, 156000, bytes(2)), ("tentative 3250", False))
        self.assertIsNone(chunk(1, 1, bytes(2)))  # Lost frames force whole mode.
        self.assertEqual(chunk(2, 0, bytes(2)), ("", False))
        self.sessions.cancel(2)
        with self.assertRaises(Stale):
            chunk(2, 1, bytes(2))

    def test_busy_changes_even_when_the_words_stay_the_same(self):
        with patch.object(self.fake, "draft", return_value="same"):
            self.sessions.chunk(1, 0, 48000, self.pcm, show_draft=True)
            self.engine._active.pending.result(2)
            self.assertEqual(self.engine.draft(), ("same", False))
            self.fake.release.clear()
            self.sessions.chunk(1, 144000, 48000, bytes(24000), show_draft=True)
            self.assertEqual(self.engine.draft(), ("same", True))
            self.fake.release.set()
            self.engine._active.pending.result(2)
            self.assertEqual(self.engine.draft(), ("same", False))

    def test_display_failure_keeps_the_final_proposal(self):
        with patch.object(self.fake, "draft", side_effect=ValueError):
            self.sessions.chunk(1, 0, 48000, self.pcm, show_draft=True)
            self.engine._active.pending.result(2)
        self.assertEqual(self.engine.draft(), ("", False))
        self.assertEqual(self.sessions.finish(1, 48000, self.pcm).text, "hello")
        self.assertEqual(self.fake.results[-1][2], 3000)

    def test_draft_only_decodes_text_publications(self):
        calls = []
        def decode(ids, *, skip_special_tokens):
            calls.append((ids, skip_special_tokens))
            return "  Café\n is  open\ufffd"
        runtime = SimpleNamespace(tr=SimpleNamespace(tok=SimpleNamespace(decode=decode)))
        self.assertEqual(Runtime.draft(runtime, Prepared(None)), "")
        self.assertEqual(Runtime.draft(runtime, Publication(None, None, (2, 3))), "Café is open")
        self.assertEqual(calls, [((2, 3), True)])

    def test_full_draft_preserves_opening_after_512_characters(self):
        paragraph = "Starting here. " + "More words. " * 100 + "The end."
        runtime = SimpleNamespace(tr=SimpleNamespace(tok=SimpleNamespace(decode=lambda *a, **kw: paragraph)))
        self.assertEqual(Runtime.draft(runtime, Publication(None, None, (1,))), paragraph)

    def test_full_timer_range_preserves_every_sample_without_waiting(self):
        rate = 8000
        frames = 7_999_920
        pcm = (bytes(range(256)) * (frames // 128 + 1))[:frames * 2]
        self.engine.start(rate, show_draft=True)
        self.engine.push_audio(pcm)
        self.engine._active.pending.result(5)
        self.assertTrue(self.engine.draft()[0].startswith("hello "))
        result = self.engine.finish()
        self.assertEqual(result.decision, "segmented")
        self.assertEqual(b"".join(chunk for chunk, _, _ in self.fake.results), pcm)
        self.assertTrue(all(len(chunk) <= rate * 200 for chunk, _, _ in self.fake.results))
        self.assertEqual(len(result.text.split()), len(self.fake.results))

    def test_stop_during_rollover_reuses_only_matching_completed_audio(self):
        rate = 8000
        pcm = bytes(rate * 200)
        self.engine.start(rate)
        self.fake.return_final.clear()
        self.engine.push_audio(pcm)
        self.assertTrue(self.fake.in_final.wait(2))
        future = self.engine.submit_finish(pcm + b"xx", rate)
        self.fake.return_final.set()
        self.assertEqual(future.result(2).text, "hello hello")
        self.assertEqual(b"".join(chunk for chunk, _, _ in self.fake.results), pcm + b"xx")

    def test_changed_authoritative_audio_discards_completed_segments(self):
        self.engine.start(8000)
        self.engine.push_audio(bytes(1_600_000))
        self.engine._active.pending.result(2)
        self.assertEqual(self.engine.submit_finish(b"xx", 8000).result(2).text, "hello")
        self.assertEqual(self.fake.results[-1], (b"xx", 8000, None))

    def test_exhausted_token_budget_retries_with_smaller_windows(self):
        def limited(pcm, rate, saved):
            if len(pcm) > 3 * rate * 2:
                return Transcript("truncated", (1,) * 512, {})
            return Transcript("part", (2,), {})
        with patch.object(self.fake, "finish", side_effect=limited):
            result = self.engine.submit_whole(bytes(4 * 8000 * 2), 8000).result(2)
        self.assertEqual(result.text, "part part")
        self.assertEqual(result.tokens, (2, 2))

    def test_elapsed_boundaries_and_busy_skip(self):
        self.assertEqual([slot(t) for t in (499, 500, 999, 1000, 1249, 1250, 2999, 3000,
                                           3249, 3250, 11999, 12000, 12700)],
                         [0, 500, 500, 1000, 1000, 1250, 2750, 3000,
                          3000, 3250, 10000, 12000, 12500])
        self.fake.release.clear()
        self.sessions.chunk(1, 0, 48000, self.pcm)
        self.assertTrue(self.fake.began.wait(2))
        self.sessions.chunk(1, len(self.pcm) // 2, 48000, bytes(96000))
        result = self.engine.submit_finish()
        self.assertFalse(result.done())
        self.fake.release.set()
        self.assertEqual(result.result(2).mode, "streamed")
        self.assertEqual(self.fake.calls, [(len(self.pcm), 48000, 3000, None)])
        self.assertEqual(len(self.fake.owners), 1)

    def test_early_conversion_and_first_preview_feed_the_next_update(self):
        self.engine.start(16000)
        for end in (500, 1000, 1250):
            self.engine.push_audio(bytes(end * 32 - len(self.engine._active.pcm)))
            self.engine._active.pending.result(timeout=2)
        result = self.engine.submit_finish(bytes(41000), 16000).result(timeout=2)
        self.assertEqual(self.fake.calls, [(16000, 16000, 500, None),
                                           (32000, 16000, 1000, 500),
                                           (40000, 16000, 1250, 1000)])
        self.assertEqual(result.stages_ms["updates"], 2)
        self.assertEqual(self.fake.results, [(bytes(41000), 16000, 1250)])

    def test_conversion_only_keeps_the_unseen_tail(self):
        # Before the first transcript the only reusable state is the resampler.
        import importlib.util
        if not all(importlib.util.find_spec(m) for m in ("numpy", "scipy", "mlx_audio")):
            self.skipTest("requires the locked audio dependencies")
        import numpy as np
        pcm = np.arange(48013, dtype="<i2").tobytes()
        saved = Prepared(extend(48000, pcm[:48000], None))
        calls = []

        def transcribe(waveform):
            calls.append(waveform)
            return dict(text="complete", tokens=[1], encode_s=0, prefill_s=0, decode_s=0)

        runtime = Runtime.__new__(Runtime)
        runtime.tr = SimpleNamespace(transcribe=transcribe, spec=SimpleNamespace(mcache=None))
        runtime.sync = lambda: None
        result = runtime.finish(pcm, 48000, saved)
        self.assertEqual(result.mode, "whole")
        self.assertEqual(saved.audio.frames, 24000)
        np.testing.assert_array_equal(calls[0], extend(48000, pcm, None).finish())

    def test_interrupted_first_decode_cannot_take_an_ending_shortcut(self):
        runtime = Runtime.__new__(Runtime)
        partial = Publication(None, None, (1,), stable=True, partial=True)
        self.assertIsNone(runtime.decision(partial, None, (object(), object())))

    def test_uncertain_short_phrase_rechecks_all_speech_and_only_matching_text(self):
        runtime = Runtime.__new__(Runtime)
        runtime.bank, runtime.instructions = object(), object()
        runtime.sync = lambda: None
        runtime.decision = lambda *args: None
        audio = SimpleNamespace(frames=32000, finish=lambda: "waveform")
        rows = SimpleNamespace(shape=(1, 25))
        saved = Publication(None, object(), (1, 2))
        for fresh in (20, 25):
            with self.subTest(fresh=fresh), patch("nemo_fast.rolling.extend", return_value=audio), \
                    patch("nemo_fast.rolling.acoustic.encode") as encode, \
                    patch("nemo_fast.rolling.scoring.score") as score:
                runtime.tr = SimpleNamespace(
                    encode=lambda wave: "rebuilt", tok=SimpleNamespace(decode=lambda *a, **k: "fixed"))
                encode.return_value = rows, (SimpleNamespace(shape=(1, fresh)), None)
                score.return_value = (3, 4), None, None
                result = runtime.finish(b"", 16000, saved)
                self.assertEqual((result.text, result.mode), ("fixed", "streamed"))
                score.assert_called_once_with(runtime.tr, runtime.bank, "rebuilt" if fresh < 25 else rows,
                                              runtime.instructions, saved.offer, final=True, strict=True)

    def test_diagnostics_identify_a_blocked_preview_before_final_returns(self):
        self.fake.release.clear()
        self.fake.interrupt = True
        with self.assertLogs("nemo_fast.live.stages", level="INFO") as captured:
            self.sessions.chunk(42, 0, 48000, self.pcm)
            self.assertTrue(self.fake.began.wait(2))
            result = self.engine.submit_finish()
            self.assertFalse(result.done())
            self.assertEqual([json.loads(r.getMessage())["event"] for r in captured.records],
                             ["preview_started", "preview_stop_requested", "final_queued"])
            self.fake.release.set()
            self.assertEqual(result.result(2).text, "hello")
        rows = [json.loads(r.getMessage()) for r in captured.records]
        self.assertEqual([r["event"] for r in rows[3:]],
                         ["preview_stop_observed", "preview_exited", "final_started", "final_finished"])
        self.assertEqual({r["session"] for r in rows}, {42})
        self.assertEqual(len({r["helper_pid"] for r in rows}), 1)
        elapsed = [r["monotonic_ms"] for r in rows]
        self.assertEqual(elapsed, sorted(elapsed))
        for row in rows:
            self.assertEqual(set(row), {"event", "session", "helper_pid", "unix_ms", "monotonic_ms"})

    def test_whole_failure_records_the_boundary_without_the_exception_body(self):
        with patch.object(self.fake, "finish", side_effect=RuntimeError("private detail")):
            with self.assertLogs("nemo_fast.live.stages", level="INFO") as captured:
                with self.assertRaises(RuntimeError):
                    self.sessions.finish(9, 48000, self.pcm)
        rows = [json.loads(r.getMessage()) for r in captured.records]
        self.assertEqual([r["event"] for r in rows], ["final_queued", "final_started", "final_failed"])
        self.assertEqual({r["session"] for r in rows}, {9})
        self.assertNotIn("private detail", str(rows))

    def test_interruption_keeps_older_publication_and_all_tail_bytes(self):
        self.publish()
        self.fake.began.clear()
        self.fake.release.clear()
        self.fake.interrupt = True
        self.sessions.chunk(1, len(self.pcm) // 2, 48000, bytes(24000))
        self.assertTrue(self.fake.began.wait(2))
        complete = self.pcm + bytes(24000) + b"\x03\x00"
        result = self.engine.submit_finish(complete, 48000)
        self.fake.release.set()
        self.assertEqual(result.result(2).mode, "streamed")
        self.assertEqual(self.fake.results, [(complete, 48000, 3000)])

    def test_final_pcm_and_rate_are_authoritative(self):
        for sid, (rate, pcm) in enumerate([(44100, self.pcm), (48000, self.pcm[:-2]),
                                            (48000, b"xx" + self.pcm[2:])], 1):
            self.publish(sid)
            self.assertEqual(self.sessions.finish(sid, rate, pcm).mode, "whole")
            self.assertEqual(self.fake.results[-1], (pcm, rate, None))

    def test_gap_poisoning_and_late_chunks(self):
        self.publish()
        self.sessions.chunk(1, len(self.pcm) // 2 + 1, 48000, b"xx")
        self.sessions.chunk(1, len(self.pcm) // 2, 48000, b"xx")
        self.assertEqual(self.sessions.finish(1, 48000, self.pcm).mode, "whole")
        self.sessions.cancel(1)
        self.sessions.cancel(1)
        with self.assertRaises(Stale):
            self.sessions.chunk(1, 0, 48000, self.pcm)
        with self.assertRaises(Stale):
            self.sessions.finish(1, 48000, self.pcm)

    def test_supersession_cancel_and_standalone_are_isolated(self):
        self.publish()
        self.assertEqual(self.sessions.finish(None, 48000, self.pcm).mode, "whole")
        self.sessions.chunk(3, 0, 48000, b"xx")
        self.sessions.cancel(1)
        with self.assertRaises(Stale):
            self.sessions.finish(1, 48000, self.pcm)
        self.assertEqual(self.sessions.finish(3, 48000, self.pcm).mode, "whole")
        self.assertEqual(self.sessions.finish(5, 48000, self.pcm).mode, "whole")
        self.sessions.cancel(6)
        with self.assertRaises(Stale):
            self.sessions.chunk(6, 0, 48000, self.pcm)

    def test_cancel_during_final_suppresses_response(self):
        self.publish()
        self.fake.return_final.clear()
        with ThreadPoolExecutor(1) as pool:
            result = pool.submit(self.sessions.finish, 1, 48000, self.pcm)
            self.assertTrue(self.fake.in_final.wait(2))
            self.sessions.cancel(1)
            self.fake.return_final.set()
            with self.assertRaises(Stale):
                result.result(2)

    def test_preview_failure_uses_whole(self):
        self.fake.fail = True
        with self.assertLogs("nemo_fast.live", level="WARNING"):
            self.publish()
        self.assertEqual(self.sessions.finish(1, 48000, self.pcm).mode, "whole")

    def test_ending_and_agreement_limits(self):
        self.assertTrue(same_ending("Say these words!", "these words", 2))
        self.assertFalse(same_ending("these words these words", "these words", 2))
        self.assertFalse(same_ending("I can go", "I cannot go", 2))
        self.assertEqual(first_row(40, 40, 44100, 44100), first_row(40, 40, 48000))
        self.assertEqual(agreement(list(range(7)), [17, *range(1, 7), 99], {99}), (7, 1))
        self.assertEqual(agreement(list(range(7)), [99, *range(1, 7), 99], {99}), (0, 0))

    def test_loopback_protocol_and_binary_exactness(self):
        with self.assertRaises(ValueError):
            Server(("0.0.0.0", 0), "test", self.engine)
        with Server(("127.0.0.1", 0), "test", self.engine) as server:
            thread = Thread(target=server.serve_forever, args=(.01,))
            thread.start()
            self.addCleanup(thread.join)
            self.addCleanup(server.shutdown)

            def request(path, data=b"", **headers):
                c = HTTPConnection(*server.server_address, timeout=3)
                try:
                    c.request("GET" if path == "/health" else "POST", path, data, headers)
                    r = c.getresponse()
                    return r.status, r.getheader("X-Nemo-Mode"), json.loads(r.read())
                finally:
                    c.close()

            self.assertEqual(request("/health")[0], 200)
            self.assertEqual(request(CHUNK)[0], 401)
            auth = {"Authorization": "Bearer test"}
            sid = {**auth, "X-Nemo-Session": "42"}
            chunk = {**sid, "X-Nemo-Offset": "0"}
            body = bytes(range(256)) + self.pcm
            self.assertEqual(request(CHUNK, wav(body), **chunk)[2], {})
            self.assertTrue(self.fake.began.wait(2))
            header = {"Content-Type": "multipart/form-data; boundary=test"}
            self.assertEqual(request(FINAL, form(wav(body)), **sid, **header),
                             (200, "streamed", {"text": "hello"}))
            self.assertEqual(self.fake.results[-1], (body, 48000, 3000))
            self.assertEqual(request(CANCEL, **sid)[0], 200)
            self.assertEqual(request(CHUNK, wav(body), **chunk)[0], 409)
            self.assertEqual(request(FINAL, form(wav(body)), **auth, **header)[1], "whole")
            self.assertEqual(request(CHUNK, wav(body)[:-2], **chunk)[0], 400)
            self.assertEqual(request(CANCEL, **auth)[0], 400)
            raw = {**auth, "X-Nemo-Session": "43", "Content-Type": "audio/wav"}
            self.assertEqual(request(CHUNK, wav(body), **raw, **{"X-Nemo-Offset": "0"})[0], 200)
            self.assertEqual(request(CHUNK, b"invalid", **raw, **{"X-Nemo-Offset": "1"})[0], 400)
            self.assertEqual(request(FINAL, wav(body), **raw)[1], "whole")
            raw["X-Nemo-Session"] = "44"
            raw["X-Nemo-Draft"] = "1"
            self.assertEqual(request(CHUNK, wav(body), **raw, **{"X-Nemo-Offset": "0"})[0], 200)
            self.engine._active.pending.result(2)
            self.assertEqual(request(CHUNK, wav(bytes(2)), **raw,
                                     **{"X-Nemo-Offset": str(len(body) // 2)})[2],
                             {"draft": "tentative 3000", "busy": False})
            body += bytes(2)
            self.assertEqual(request(FINAL, wav(body), **raw)[1], "streamed")
            self.assertEqual(request(FINAL, wav(body), **raw)[0], 409)

    def test_truncated_wav_rejected(self):
        with self.assertRaises(ValueError):
            waveform(wav(b"xx")[:-1])

    def test_normal_keepalive_disconnects_only(self):
        handler = Handler.__new__(Handler)
        for exc in (ConnectionResetError, BrokenPipeError):
            handler.close_connection = False
            with patch.object(BaseHTTPRequestHandler, "handle", side_effect=exc):
                handler.handle()
            self.assertTrue(handler.close_connection)
        with patch.object(BaseHTTPRequestHandler, "handle", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                handler.handle()

    def test_default_streams_and_explicit_conversion_preserves_legacy_control(self):
        with patch.object(Engine, "_load", return_value=object()), patch("nemo_fast.rolling.Runtime",
                                                                       return_value=self.fake) as runtime:
            default = Engine.from_model_path("/model")
            self.assertEqual(runtime.call_args.args[1], Path("/model/ending/model-ctc-bf16.safetensors"))
            self.addCleanup(default.close)
            self.assertIsInstance(default, LiveEngine)
            self.assertIsInstance(Engine.from_model_path("/model", mode="whole"), Engine)
            self.assertIsInstance(Engine.from_model_path("/model", conversion="oneshot"), Engine)
            with self.assertRaises(ValueError):
                Engine.from_model_path("/model", mode="rolling", conversion="oneshot")


@unittest.skipUnless(importlib.util.find_spec("mlx_audio"), "requires the locked uv environment")
class EngineTest(unittest.TestCase):
    def test_streaming_conversion_matches_whole_buffer_for_arbitrary_boundaries(self):
        import numpy as np

        samples = np.random.default_rng(53).integers(-32768, 32768, 10027, dtype="<i2")
        for frames in (1, 137, 960, len(samples)):
            with self.subTest(frames=frames):
                stream = CaptureAudio(48000, streaming=True)
                control = CaptureAudio(48000, streaming=False)
                for start in range(0, len(samples), frames):
                    chunk = samples[start:start + frames].tobytes()
                    stream.push(chunk)
                    control.push(chunk)
                np.testing.assert_array_equal(stream.finish(), control.finish())

    def test_cancel_and_finish_reset_recording_state(self):
        captured = []

        def transcribe(audio):
            captured.extend(audio)
            return dict(text="fixture", tokens=[15], encode_s=0, prefill_s=0, decode_s=0)

        engine = Engine(SimpleNamespace(transcribe=transcribe))
        engine.start(16000)
        with self.assertRaisesRegex(RuntimeError, "already active"):
            engine.start(16000)
        engine.push_audio(struct.pack("<h", 1024))
        engine.cancel()

        engine.start(16000)
        with self.assertRaisesRegex(ValueError, "whole samples"):
            engine.push_audio(b"\0")
        engine.push_audio(struct.pack("<hh", -32768, 16384))
        self.assertEqual(engine.finish().tokens, (15,))
        self.assertEqual(captured, [-1.0, 0.5])
        with self.assertRaisesRegex(RuntimeError, "No active recording"):
            engine.finish()

        engine.start(16000)
        with self.assertRaisesRegex(ValueError, "No audio"):
            engine.finish()
        engine.start(16000)
        engine.cancel()

    def test_backend_mtp_cache_is_released_after_success_and_error(self):
        spec = SimpleNamespace(mcache=None)

        def transcribe(audio):
            spec.mcache = object()
            if audio[0] == 0:
                raise RuntimeError("inference failed")
            return dict(text="fixture", tokens=[15], encode_s=0, prefill_s=0, decode_s=0)

        engine = Engine(SimpleNamespace(transcribe=transcribe, spec=spec))
        engine.start(16000)
        engine.push_audio(struct.pack("<h", 0))
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            engine.finish()
        self.assertIsNone(spec.mcache)
        engine.start(16000)
        engine.push_audio(struct.pack("<h", 15))
        self.assertEqual(engine.finish().tokens, (15,))
        self.assertIsNone(spec.mcache)
