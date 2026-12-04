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
from nemo_fast.live import LiveEngine, slot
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
