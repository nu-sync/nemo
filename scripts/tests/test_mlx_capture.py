from contextlib import closing
import http.client
import importlib.util
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch
import unittest
import wave


SCRIPT = Path(__file__).resolve().parents[1] / "mlx-serve.py"
SPEC = importlib.util.spec_from_file_location("mlx_serve", SCRIPT)
serve = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serve)


def write_pcm(path, pcm, rate=48000, channels=1):
    with wave.open(path, "wb") as audio:
        audio.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)


class MlxCaptureTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("uv"), "requires uv")
    def test_runner_execs_the_locked_script_environment_with_a_stale_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stale = root / ".cache/uv/environments-v2/mlx-serve-old/bin/python"
            stale.parent.mkdir(parents=True)
            stale.write_text("#!/bin/sh\nexit 42\n")
            stale.chmod(0o755)
            script = root / "mlx-serve.py"
            script.write_text(
                "# /// script\n# dependencies = []\n# ///\n"
                "import os, sys\nprint(os.getpid(), sys.executable)\n"
            )
            env = dict(os.environ, HOME=directory, UV_CACHE_DIR=str(root / "uv"),
                       UV_PYTHON=sys.executable, NEMO_MLX_SCRIPT=str(script), NEMO_ENGINE_CAP="99")
            subprocess.run(["uv", "lock", "--offline", "--script", script],
                           env=env, check=True, capture_output=True)
            with subprocess.Popen([SCRIPT.with_name("mlx-runner.sh")], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
                stdout, stderr = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 0, stderr)
                pid, interpreter = stdout.strip().split(" ", 1)
                self.assertEqual(int(pid), process.pid)
                self.assertTrue(Path(interpreter).is_relative_to(root / "uv"))

    @unittest.skipUnless(importlib.util.find_spec("mlx_audio"), "requires the MLX helper environment")
    def test_capture_matches_mlx_audio_filter_across_chunk_boundaries(self):
        import numpy as np
        from mlx_audio.audio_io import read

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "capture.wav")
            # Short captures and the three possible decimation phases at a block edge.
            for frames in (1, 2, 7805, 7806, 7807, 48000 + 23):
                with self.subTest(frames=frames):
                    pcm = struct.pack(
                        f"<{frames}h", *((index * 1777) % 65536 - 32768 for index in range(frames))
                    )
                    write_pcm(path, pcm)

                    samples = serve.resample_capture(path, 16000)
                    reference, _ = read(path, dtype="float32", sample_rate=16000, nchannels=1)
                    self.assertEqual(samples.dtype, np.dtype("float32"))
                    self.assertEqual(samples.shape, ((frames + 2) // 3,))
                    np.testing.assert_allclose(samples, reference, atol=1e-7, rtol=0)

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the MLX helper environment")
    def test_gpu_wake_requires_the_key_and_works_without_a_speech_model(self):
        class Handler(serve.Handler):
            key = "fixture-key"
            model = None

        with serve.HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for token, expected in [("wrong", 401), (Handler.key, 200)]:
                    with self.subTest(token=token):
                        client = http.client.HTTPConnection(*server.server_address, timeout=3)
                        try:
                            client.request("POST", "/v1/gpu/wake", body=b"",
                                           headers={"Authorization": f"Bearer {token}"})
                            response = client.getresponse()
                            self.assertEqual(response.status, expected)
                            response.read()
                        finally:
                            client.close()
            finally:
                server.shutdown()
                thread.join()

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the MLX helper environment")
    def test_gpu_hold_works_after_the_reply_and_ends_when_a_request_waits(self):
        import mlx.core as mx

        class Handler(serve.Handler):
            model = None

        def wake(server, hold):
            client = http.client.HTTPConnection(*server.server_address, timeout=3)
            try:
                started = time.monotonic()
                client.request("POST", "/v1/gpu/wake", body=b"", headers={"X-Nemo-Hold-Ms": hold})
                response = client.getresponse()
                response.read()
                return response.status, time.monotonic() - started
            finally:
                client.close()

        evaluations = []
        with patch.object(mx, "eval", side_effect=lambda *arrays: evaluations.append(time.monotonic())):
            for hold, held in [("300", True), ("0", False), ("-5", False), ("nan", False), ("soon", False)]:
                with self.subTest(hold=hold), serve.HTTPServer(("127.0.0.1", 0), Handler) as server:
                    evaluations.clear()
                    thread = threading.Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    started = time.monotonic()
                    status, answered = wake(server, hold)
                    server.shutdown()
                    thread.join()
                    self.assertEqual(status, 200)
                    self.assertLess(answered, .2, "the reply does not wait for the hold")
                    self.assertEqual(bool(evaluations), held)
                    if held:
                        self.assertGreaterEqual(evaluations[-1] - started, .25, "it held for the time asked")
            with serve.HTTPServer(("127.0.0.1", 0), Handler) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                started = time.monotonic()
                wake(server, "60000")
                wake(server, "0")
                server.shutdown()
                thread.join()
                self.assertLess(time.monotonic() - started, 2, "a waiting request ends the hold, and no hold outlasts its limit")

    def test_stop_consumes_only_a_matching_pause_hint_with_enough_agreement(self):
        from types import SimpleNamespace

        handler = object.__new__(serve.Handler)
        handler.headers = {"X-Nemo-Pause-Preview": "recording-1"}
        old = [1] * 15
        new = [2] * 10
        handler.pause_prefix_is_stable = lambda before, after: after[0] == 2
        for label, tokens, pending, expected in (
            ("recording-1", new, [], new),
            ("recording-1", new, [5, 6], new + [5, 6]),
            ("recording-2", new, [5], old),
            ("recording-1", new[:-1], [5, 6], old),
            ("recording-1", [3] * 10, [5], old),
        ):
            with self.subTest(label=label, tokens=tokens):
                handler.server = SimpleNamespace(partial_hint=(label, tokens, pending, False))
                self.assertEqual(handler.hint_at_stop(old), expected)
                self.assertEqual(handler.hint_at_stop(old), old)

    def test_only_a_completed_pause_can_correct_an_inflection(self):
        from types import SimpleNamespace

        handler = object.__new__(serve.Handler)
        handler.headers = {"X-Nemo-Pause-Preview": "capture"}
        tokenizer = SimpleNamespace(decode=lambda words, **kwargs: " ".join(words))
        handler.model = SimpleNamespace(_tokenizer=tokenizer)
        old = "Failure we checked the database connection pool before changing".split()
        new = "Failure we check the database connection pool before changing anything".split()
        for finished, preview, expected in ((True, new, new), (False, new, old),
                (True, [*new[:3], "our", *new[4:]], old)):
            with self.subTest(finished=finished, preview=preview):
                handler.server = SimpleNamespace(partial_hint=("capture", preview, [], finished))
                self.assertEqual(handler.hint_at_stop(old), expected)

    def test_preview_fft_respects_cancellation_checkpoints(self):
        from types import SimpleNamespace

        for interrupt_after_memo in (False, True):
            with self.subTest(interrupt_after_memo=interrupt_after_memo):
                events = []

                def checkpoint():
                    events.append("checkpoint")
                    if not interrupt_after_memo or "memo" in events:
                        raise serve.PreviewInterrupted

                rust = SimpleNamespace(remember_preview=lambda _: events.append("memo"))
                handler = SimpleNamespace(preview_checkpoint=checkpoint, rust_audio=rust)
                mtp = SimpleNamespace(PREVIEW_TOKENS=64, audio_tokens=lambda *a, **kw: self.fail("ran preview"))
                with patch.object(serve, "PREVIEW_FFT", True), patch.dict(sys.modules, {"nemo_mtp": mtp}):
                    with self.assertRaises(serve.PreviewInterrupted):
                        serve.Handler.preview(handler, b"wav")
                self.assertEqual(events, ["checkpoint", "memo", "checkpoint"]
                                 if interrupt_after_memo else ["checkpoint"])

    def test_final_request_interrupts_an_active_preview(self):
        started = threading.Event()

        class Handler(serve.Handler):
            draft_head = True

            def preview(self, path, hint=()):
                started.set()
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    self.preview_checkpoint()
                    time.sleep(.005)
                return {"tokens": [42]}

        def post(path, body, headers):
            with closing(http.client.HTTPConnection(*server.server_address, timeout=3)) as client:
                client.request("POST", path, body, headers)
                response = client.getresponse()
                return response.status, response.read()

        with serve.HTTPServer(("127.0.0.1", 0), Handler) as server, patch.object(
            serve, "transcribe", return_value="finished"
        ):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            result = []
            try:
                preview = threading.Thread(target=lambda: result.append(post("/v1/audio/preview", b"wav", {})))
                preview.start()
                self.assertTrue(started.wait(2))
                body = b'--x\r\nContent-Disposition: form-data; name="file"\r\n\r\nwav\r\n--x--\r\n'
                self.assertEqual(post("/v1/audio/transcriptions", body,
                                      {"Content-Type": "multipart/form-data; boundary=x"}),
                                 (200, b'{"text": "finished"}'))
                preview.join(2)
                self.assertEqual(result, [(200, b'{"tokens": []}')])
            finally:
                server.shutdown()
                thread.join()

    @unittest.skipUnless(importlib.util.find_spec("mlx_audio"), "requires the MLX helper environment")
    def test_stage_times_are_logged_only_when_profiling_is_enabled(self):
        import contextlib
        import io
        import json

        def decode(model, audio, draft, depth, max_tokens, hint, stages, alternates=(), scheduled=()):
            stages.mark("verify")
            stages.count(passes=1)
            return "text"

        model = type("Model", (), {"sample_rate": 16000})
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]), \
             patch.object(serve.Handler, "model", model), patch.object(serve.Handler, "draft_head", True), \
             patch("nemo_mtp.transcribe", decode):
            path = str(Path(directory) / "recording.wav")
            write_pcm(path, b"\x00\x00" * 48000)
            for enabled in (False, True):
                with self.subTest(enabled=enabled), patch.object(serve, "STAGES", enabled), \
                     contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(serve.transcribe(path), "text")
                    lines = output.getvalue().splitlines()
                    self.assertEqual(len(lines), int(enabled))
                    if enabled:
                        logged = json.loads(lines[0].removeprefix("[mlx-serve] stages "))
                        self.assertEqual((logged["request"], logged["audio_seconds"], logged["counts"]),
                                         ("final", 1.0, {"passes": 1}))
                        self.assertEqual(set(logged["ms"]), {"resample", "verify"})
                        self.assertAlmostEqual(logged["total_ms"], sum(logged["ms"].values()))

    @unittest.skipUnless(importlib.util.find_spec("mlx_audio"), "requires the MLX helper environment")
    def test_rust_audio_only_replaces_preparation_for_an_admitted_final(self):
        from types import SimpleNamespace

        model = SimpleNamespace(sample_rate=16000, llm=object())
        original_audio = object()
        prepared = SimpleNamespace(size=100000, embeddings=(object(),))
        wav = b"wav"

        with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]), \
             patch.object(serve.Handler, "model", model), patch.object(serve.Handler, "draft_head", True), \
             patch.object(serve, "resample_capture", return_value=original_audio) as resample, \
             patch("nemo_mtp.transcribe", return_value="text") as decode:
            for admitted in (prepared, None):
                bridge = SimpleNamespace(prepare=lambda _: admitted)
                with self.subTest(admitted=bool(admitted)), patch.object(serve.Handler, "rust_audio", bridge):
                    resample.reset_mock()
                    self.assertEqual(serve.transcribe(wav), "text")
                    decoder_model, audio, *_ = decode.call_args.args
                    if admitted:
                        resample.assert_not_called()
                        self.assertIs(audio, prepared)
                        self.assertIs(decoder_model.llm, model.llm)
                        self.assertEqual(decoder_model._prepare_inputs(audio, "", None, False),
                                         (None, prepared.embeddings))
                    else:
                        resample.assert_called_once_with(wav, model.sample_rate)
                        self.assertIs(audio, original_audio)
                        self.assertIs(decoder_model, model)

    @unittest.skipUnless(importlib.util.find_spec("mlx_audio"), "requires the MLX helper environment")
    def test_preview_logs_how_it_ended_only_when_profiling_is_enabled(self):
        import contextlib
        import io
        import json
        from types import SimpleNamespace

        ending = {"value": None}

        def tokens(model, audio, draft, depth, max_tokens, hint=(), checkpoint=None, stages=None, pending=None):
            stages.mark("verify")
            yield 1
            if ending["value"] is not None:
                raise ending["value"]
            yield 2
            yield 9

        handler = object.__new__(serve.Handler)
        handler.preview_checkpoint = lambda: None
        handler.headers = {}
        model = SimpleNamespace(sample_rate=16000, config=SimpleNamespace(eos_token_id=[9]))
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]), \
             patch.object(serve.Handler, "model", model), patch.object(serve.Handler, "draft_head", True), \
             patch("nemo_mtp.audio_tokens", tokens):
            path = str(Path(directory) / "recording.wav")
            write_pcm(path, b"\x00\x00" * 48000)
            cases = ((False, None, None, 0), (True, None, "preview", 2),
                     (True, serve.PreviewInterrupted(), "preview interrupted", 1),
                     (True, RuntimeError("Metal"), "preview failed", 1))
            for enabled, error, label, count in cases:
                ending["value"] = error
                with self.subTest(enabled=enabled, label=label), patch.object(serve, "STAGES", enabled), \
                     contextlib.redirect_stdout(io.StringIO()) as output:
                    if error is None:
                        self.assertEqual(handler.preview(path), {"tokens": [1, 2]})
                    else:
                        with self.assertRaises(type(error)):
                            handler.preview(path)
                    lines = [line for line in output.getvalue().splitlines()
                             if line.startswith("[mlx-serve] stages ")]
                    self.assertEqual(len(lines), int(label is not None))
                    if label:
                        logged = json.loads(lines[0].removeprefix("[mlx-serve] stages "))
                        self.assertEqual((logged["request"], logged["counts"]["tokens"]), (label, count))

    @unittest.skipUnless(importlib.util.find_spec("mlx_audio"), "requires the MLX helper environment")
    def test_interrupted_pause_draft_fits_the_remaining_preview_budget(self):
        from types import SimpleNamespace

        def interrupted(*args, pending, **kwargs):
            yield from [1] * 62
            pending.extend([3, 4, 5])
            raise serve.PreviewInterrupted

        handler = object.__new__(serve.Handler)
        handler.headers = {"X-Nemo-Pause-Preview": "capture"}
        handler.server = SimpleNamespace()
        handler.model = SimpleNamespace(sample_rate=16000, config=SimpleNamespace(eos_token_id=[9]))
        handler.preview_checkpoint = lambda: None
        with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]), \
             patch.object(serve, "resample_capture", return_value=SimpleNamespace(size=16000)), \
             patch("nemo_mtp.audio_tokens", interrupted), self.assertRaises(serve.PreviewInterrupted):
            handler.preview(b"")
        self.assertEqual(handler.server.partial_hint, ("capture", [1] * 62, [3, 4], False))

    def test_wired_cap_follows_the_request_but_never_exceeds_the_gpu_recommendation(self):
        recommended = 115_000_000_000
        self.assertEqual(serve.wired_bytes(0, recommended), recommended)
        self.assertEqual(serve.wired_bytes(25_000_000_000, recommended), 25_000_000_000)
        self.assertEqual(serve.wired_bytes(200_000_000_000, recommended), recommended)

    def test_the_recording_is_found_in_the_form_whatever_surrounds_it(self):
        wav = b"RIFF\r\n--almost a boundary\r\n" + bytes(range(256)) + b"\r\n"
        file_part = b'--x\r\nContent-Disposition: form-data; name="file"; filename="r.wav"\r\n\r\n' + wav + b"\r\n"
        note = b'--x\r\nContent-Disposition: form-data; name="note"\r\n\r\nname="file" is not this part\r\n'
        kind = "multipart/form-data; boundary=x"
        for body in (file_part + b"--x--\r\n", note + file_part + b"--x--\r\n", file_part + note + b"--x--\r\n"):
            self.assertEqual(serve.extract_file(body, kind), wav)
        with self.assertRaisesRegex(ValueError, "no file part"):
            serve.extract_file(note + b"--x--\r\n", kind)

    def test_only_a_whole_capture_recording_skips_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "recording.wav")
            write_pcm(path, b"\x01\x00" * 480)
            capture = Path(path).read_bytes()
            self.assertTrue(serve.is_capture(capture, 16000))
            self.assertFalse(serve.is_capture(capture, 8000), "another model rate is left to the model's reader")
            self.assertFalse(serve.is_capture(capture[:-2], 16000), "a truncated recording")
            self.assertFalse(serve.is_capture(b"not a wav", 16000))
            self.assertFalse(serve.is_capture(capture, None))
            for rate, channels in ((16000, 1), (48000, 2)):
                write_pcm(path, b"\x00\x00" * channels * 480, rate, channels)
                self.assertFalse(serve.is_capture(Path(path).read_bytes(), 16000))
            with serve.as_file(capture) as copy:
                self.assertEqual(Path(copy).read_bytes(), capture)
            self.assertFalse(Path(copy).exists(), "the file is removed afterwards")

    def test_a_capture_recording_reaches_the_decoder_from_memory_and_other_audio_from_a_file(self):
        received = []

        def decode(source, max_tokens=2048, hint=(), alternates=(), scheduled=()):
            received.append((type(source), os.path.exists(source) if isinstance(source, str) else None, hint))
            return "text"

        def post(body):
            with closing(http.client.HTTPConnection(*server.server_address, timeout=3)) as client:
                form = b'--x\r\nContent-Disposition: form-data; name="file"\r\n\r\n' + body + b"\r\n--x--\r\n"
                client.request("POST", "/v1/audio/transcriptions", form,
                               {"Content-Type": "multipart/form-data; boundary=x"})
                response = client.getresponse()
                return response.status, response.read()

        class Handler(serve.Handler):
            model = type("Model", (), {"sample_rate": 16000})

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "recording.wav")
            write_pcm(path, b"\x01\x00" * 480)
            capture = Path(path).read_bytes()
            write_pcm(path, b"\x01\x00" * 480, 16000)
            other = Path(path).read_bytes()
        with serve.HTTPServer(("127.0.0.1", 0), Handler) as server, patch.object(serve, "transcribe", decode):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                self.assertEqual(post(capture), (200, b'{"text": "text"}'))
                self.assertEqual(post(other), (200, b'{"text": "text"}'))
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(received, [(bytes, None, []), (str, True, [])])

    def test_alternates_are_bounded_and_belong_to_one_final_request(self):
        import io
        import json
        from types import SimpleNamespace
        from unittest.mock import Mock

        handler = object.__new__(serve.Handler)
        handler.draft_head = True
        handler.server = SimpleNamespace()
        handler.model = Mock(sample_rate=16000)
        handler.model.llm.lm_head.weight.shape = (100,)
        handler.model.config.eos_token_id = [99]
        handler.reply = Mock()
        handler.preview = Mock(return_value={"tokens": [3]})
        handler.hold_gpu = Mock()

        def post(alternates=None, preview=False, tag=None):
            body = b"wav" if preview else b'--x\r\nContent-Disposition: form-data; name="file"\r\n\r\nwav\r\n--x--\r\n'
            handler.path = "/v1/audio/preview" if preview else "/v1/audio/transcriptions"
            handler.headers = {"Content-Length": str(len(body)), "Content-Type": "multipart/form-data; boundary=x",
                               "X-Nemo-Preview": "[1,2]"}
            if tag is not None:
                handler.headers["X-Nemo-Pause-Preview"] = tag
            if alternates is not None:
                handler.headers["X-Nemo-Alternate-Previews"] = json.dumps(alternates)
            handler.rfile = io.BytesIO(body)
            handler.do_POST()
            return handler.reply.call_args.args[0]

        with patch.object(serve, "transcribe", return_value="text") as final:
            self.assertEqual(post([[1, 3]]), 200)
            self.assertEqual(final.call_args.kwargs, {"hint": [1, 2], "alternates": [[1, 3]], "scheduled": ()})
            self.assertEqual(post([[99]], preview=True), 200)
            self.assertEqual(handler.preview.call_args.args[1], [1, 2])
            self.assertEqual(post(), 200)
            self.assertEqual(final.call_args.kwargs, {"hint": [1, 2], "alternates": (), "scheduled": ()})
            for malformed in (42, [[]] * 5, [[1] * 81], [2], [[-1]], [[True]], [[99]], [[100]]):
                with self.subTest(alternates=malformed):
                    self.assertEqual(post(malformed), 400)
            self.assertEqual(final.call_count, 2)

            # Only a completed, selected pause from this recording supplies a second witness.
            partial = list(range(1, 10))
            for tag, pending, complete, select, expected in (
                ("capture", [], True, True, [1, 2]), ("other", [], True, True, ()),
                ("capture", [10], True, True, ()), ("capture", [], False, True, ()),
                ("capture", [], True, False, ()),
            ):
                with self.subTest(tag=tag, pending=pending, complete=complete, select=select):
                    handler.server.partial_hint = "capture", partial, pending, complete
                    handler.pause_prefix_is_stable = lambda *_: select
                    handler.pause_inflection_matches = lambda *_: select
                    self.assertEqual(post(tag=tag), 200)
                    self.assertEqual(final.call_args.kwargs["scheduled"], expected)
                    self.assertEqual(post(tag=tag), 200)
                    self.assertEqual(final.call_args.kwargs["scheduled"], ())


    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_a_recording_resamples_the_same_from_memory_as_from_a_file(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "recording.wav")
            write_pcm(path, struct.pack("<9000h", *((index * 37) % 20001 - 10000 for index in range(9000))))
            from_file = serve.resample_capture(path, 16000)
            from_memory = serve.resample_capture(Path(path).read_bytes(), 16000)
        self.assertEqual(from_file.shape, (3000,))
        self.assertTrue(np.array_equal(from_file, from_memory))

    def test_other_audio_and_truncated_capture_use_the_model_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "recording.wav")
            for rate, channels, model_rate in [(16000, 1, 16000), (48000, 2, 16000), (48000, 1, 8000)]:
                with self.subTest(rate=rate, channels=channels, model_rate=model_rate):
                    write_pcm(path, b"\x00\x00" * channels * 480, rate, channels)
                    self.assertEqual(serve.resample_capture(path, model_rate), path)

            write_pcm(path, b"\x00\x00" * 480)
            file = Path(path)
            file.write_bytes(file.read_bytes()[:-2])
            self.assertEqual(serve.resample_capture(path, 16000), path)
