#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#     "mlx==0.32.4",
#     "mlx-audio @ git+https://github.com/Neywa-Labs/mlx-audio.git@93cfb9ff82c10e610ce65570b1c2efc1f0f9411d",
#     "numpy",
#     "huggingface-hub",
# ]
# ///
"""MLX-Audio with MTP speculative decoding behind Nemo's engine contract.

Speaks the loopback contract Nemo's `Backend` and `scripts/benchmark-corpus.py` drive:
`GET /health`, `POST /v1/audio/transcriptions` (multipart `file`, `response_format=json`)
returning {"text": ...}, authorized by the bearer key the launcher passes. During a
recording Nemo also posts `/v1/audio/preview` and `/v1/gpu/wake`; with `X-Nemo-Hold-Ms`
on either, the helper answers and then keeps the GPU at speed until the next request.

    uv run --locked scripts/mlx-serve.py serve --port 8080 --api-key k --mtp-draft 8

`--mtp-draft` (0-8, 0 disables speculation) is the one engine option, and an
unsupported value fails at startup instead of being ignored. The benchmark harness
also passes `nemo-speech` tuning flags to every candidate; those are skipped.

Needs the pinned NVFP4 profile (`nemo backend setup mlx-audio`). Bundled with the app
and selected with `backend = "mlx-audio"`; launch it through `mlx-runner.sh`.
"""
import argparse
import contextlib
import hmac
import io
import json
import os
import re
import select
import sys
import tempfile
import time
import wave
from functools import cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

MANAGED = Path.home() / "Library/Application Support/Nemo/models/main"
MAX_DRAFT = 8  # the model's MTP head drafts at most 8 tokens per verification step
WIRED = int(os.environ.get("NEMO_MLX_WIRED", "0") or 0)
CACHE_LIMIT = int(os.environ.get("NEMO_MLX_CACHE", "0") or 0)
WARMUP = os.environ.get("NEMO_MLX_WARMUP") == "1"
COMPILE = os.environ.get("NEMO_MLX_COMPILE") == "1"
# Profiling only: logs where each request spent its time. The app clears the helper's
# environment, so only a profiling launcher can turn this on.
STAGES = os.environ.get("NEMO_MLX_STAGES") == "1"
PREVIEW_FFT = os.environ.get("NEMO_MLX_AUDIO_PREVIEW_FFT") == "1"


def wired_bytes(requested, recommended):
    """The helper's wired-memory cap: what was asked for, never above the GPU's recommendation."""
    return min(requested, recommended) if requested else recommended


def weights(argument):
    """The profile directory to load, preferring what the caller pinned.

    The installed app passes the managed profile directory. A benchmark passes the
    decoder GGUF because that is the shared runtime contract, so fall back to the
    pinned managed profile. An unprovisioned profile fails rather than silently
    loading some other copy of the weights.
    """
    for candidate in (argument, os.environ.get("NEMO_MLX_MODEL"), MANAGED):
        if candidate and (Path(candidate) / "model.safetensors.index.json").is_file():
            return Path(candidate)
    raise SystemExit(f"mlx-serve: no NVFP4 weights at {MANAGED}; run: nemo backend setup mlx-audio")


def finish_nemotron_load(model, path, evaluate):
    from concurrent.futures import ThreadPoolExecutor

    # The hook sets the two Python tokenizers and validates the audio token. The
    # main thread only touches this snapshot of already assigned weight arrays.
    parameters = model.parameters()
    # The optional alignment head keeps its strictly assigned lazy weights.
    # Ordinary dictation uses only the acoustic encoder and language model.
    if getattr(model, "ctc_timestamp", None) is not None:
        parameters.pop("ctc_timestamp", None)
    model.eval()
    hook = type(model).post_load_hook
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            tokenized = pool.submit(hook, model, path)
        except RuntimeError:  # A worker could not start. Finish the ordinary serial load.
            evaluate(parameters)
            return hook(model, path)
        evaluate(parameters)
        return tokenized.result()


def load_local_model(path, default_load):
    from mlx_audio.utils import load_config

    path = Path(path)
    config = load_config(path)
    if (config.get("model_type") != "nemo_speechlm"
            or config.get("architectures") != ["Nemotron3_5TranscribeForConditionalGeneration"]
            or config.get("config_schema") or (path / "packed_manifest.json").is_file()):
        return default_load(path, strict=True)

    import mlx.core as mx
    from mlx_audio.quantization.modelopt import prepare_modelopt_weights
    from mlx_audio.stt.models.nemotron_transcribe import Model, ModelConfig
    from mlx_audio.utils import apply_quantization, load_weights

    # Same strict local checkpoint pipeline as mlx-audio at 93cfb9ff. Sanitizing
    # first also establishes whether the checkpoint contains the alignment head.
    config["model_path"] = str(path)
    model = Model(ModelConfig.from_dict(config))
    tensors = prepare_modelopt_weights(load_weights(path), config, path)
    tensors = model.sanitize(tensors)
    apply_quantization(model, config, tensors, model.model_quant_predicate)
    model.load_weights(list(tensors.items()), strict=True)
    del tensors
    return finish_nemotron_load(model, path, mx.eval)


def parse(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--asr-model", default="")
    parser.add_argument("--prepare-prefix-bank", type=Path)
    parser.add_argument("--mtp-draft", type=int, default=int(os.environ.get("NEMO_MLX_DRAFT", MAX_DRAFT)))
    args, _unknown = parser.parse_known_args(argv)
    if not 0 <= args.mtp_draft <= MAX_DRAFT:
        raise SystemExit(f"mlx-serve: --mtp-draft must be 0-{MAX_DRAFT}, got {args.mtp_draft}")
    return args


def extract_file(body: bytes, content_type: str):
    """The bytes of the form's `file` part, found without copying the body part by part."""
    boundary = content_type.split("boundary=", 1)[1].strip().strip('"').encode()
    marker = b"--" + boundary
    start = body.find(marker)
    while start >= 0:
        head = body.find(b"\r\n\r\n", start)
        if head < 0:
            break
        end = body.find(marker, head + 4)
        if b'name="file"' in body[start:head]:
            rest = body[head + 4:end if end >= 0 else len(body)]
            return rest[:-2] if rest.endswith(b"\r\n") else rest
        start = end
    raise ValueError("no file part")


def is_capture(wav, target_rate):
    """Whether these WAV bytes are a whole 48 kHz mono PCM16 recording, which needs no file."""
    try:
        with wave.open(io.BytesIO(wav), "rb") as audio:
            shape = (audio.getframerate(), audio.getnchannels(), audio.getsampwidth())
            return target_rate == 16000 and shape == (48000, 1, 2) and 0 < audio.getnframes() * 2 <= len(wav) - 44
    except (EOFError, wave.Error):
        return False


@contextlib.contextmanager
def as_file(wav):
    """A file for audio the model has to read itself."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
        handle.write(wav)
    try:
        yield handle.name
    finally:
        os.unlink(handle.name)


# Pinned MLX-Audio Kaiser FIR parameters for 48 kHz to 16 kHz.
FILTER_RADIUS = 64 * 3
FFT_SIZE = 8192


@cache
def capture_filter_spectrum():
    import numpy as np

    offsets = np.arange(-FILTER_RADIUS, FILTER_RADIUS + 1)
    taps = np.sinc(offsets * (0.9475937167399596 / 3))
    taps *= np.kaiser(taps.size, 14.769656459379492)
    return np.fft.rfft(taps / taps.sum(), n=FFT_SIZE)


def resample_capture(path, target_rate):
    """A 48 kHz mono PCM16 recording, as a path or as WAV bytes, resampled for the model.

    Anything else is returned as it came, for the model to read from its file.
    """
    if target_rate != 16000:
        return path

    in_memory = isinstance(path, (bytes, bytearray))
    try:
        with wave.open(io.BytesIO(path) if in_memory else path, "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (48000, 1, 2):
                return path
            frames = audio.getnframes()
            if not 0 < frames <= (len(path) if in_memory else os.path.getsize(path)) // 2:
                return path
            pcm = audio.readframes(frames)
    except (EOFError, wave.Error):
        return path
    if len(pcm) != frames * 2:
        return path

    import numpy as np

    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
    padded = np.pad(samples, FILTER_RADIUS, mode="edge")
    spectrum = capture_filter_spectrum()
    overlap = 2 * FILTER_RADIUS
    # Each overlap-save block advances a multiple of three input frames so
    # the decimation phase stays continuous across block boundaries.
    step = (FFT_SIZE - overlap) // 3 * 3
    result = np.empty((frames + 2) // 3, dtype=np.float32)

    def filter_blocks(starts):
        for start in starts:
            block = np.fft.rfft(padded[start:start + FFT_SIZE], n=FFT_SIZE)
            filtered = np.fft.irfft(block * spectrum)
            output = result[start // 3:(start + step) // 3]
            output[:] = filtered[overlap:overlap + 3 * output.size:3]

    # The blocks are independent and numpy's FFT releases the GIL, so threads give
    # identical samples sooner: a 30 s capture took 5.7 ms instead of 14.3 ms.
    starts = range(0, frames, step)
    list(resample_pool().map(filter_blocks, [starts[i::RESAMPLE_THREADS] for i in range(RESAMPLE_THREADS)]))
    return result


RESAMPLE_THREADS = 4


@cache
def resample_pool():
    from concurrent.futures import ThreadPoolExecutor

    return ThreadPoolExecutor(RESAMPLE_THREADS, thread_name_prefix="resample")


def stage_clock():
    from nemo_mtp import NO_STAGES, Stages

    return Stages() if STAGES else NO_STAGES


def log_stages(request, stages, audio):
    if stages.ms:
        seconds = getattr(audio, "size", 0) / Handler.model.sample_rate
        print("[mlx-serve] stages " + json.dumps({
            "request": request, "audio_seconds": round(seconds, 3) or None,
            "total_ms": sum(stages.ms.values()), "ms": stages.ms, "counts": stages.counts}), flush=True)


def transcribe(path, max_tokens=2048, hint=(), alternates=(), scheduled=(), native_hint=()):
    """Return the greedy ASR transcript for one request."""
    if Handler.prefix_bank is not None:
        with Handler.prefix_bank.final(path, hint, max_tokens):
            return transcribe_final(path, max_tokens, hint, alternates, scheduled, native_hint)
    return transcribe_final(path, max_tokens, hint, alternates, scheduled, native_hint)


def transcribe_final(path, max_tokens, hint, alternates, scheduled, native_hint):
    stages = stage_clock() if Handler.draft_head is not None else None
    model = Handler.model
    prepared = None
    if Handler.rust_audio is not None:
        from nemo_mlx_audio import PreparedModel

        started = time.perf_counter()
        prepared = Handler.rust_audio.prepare(path)
        if prepared is not None:
            elapsed = (time.perf_counter() - started) * 1000
            print(f"[rust-audio] applied rows={len(prepared.embeddings)} boundary_ms={elapsed:.6f}", flush=True)
            model = PreparedModel(model)
        else:
            print("[rust-audio] fallback input", flush=True)
    audio = prepared if prepared is not None else resample_capture(path, model.sample_rate)
    if Handler.draft_head is not None:
        from nemo_mtp import _native_verifier, transcribe as transcribe_with_shortlist

        stages.mark("audio_embed" if prepared is not None else "resample")
        args = model, audio, Handler.draft_head, Handler.draft, max_tokens, hint, stages, alternates, scheduled
        if Handler.rust_tokens is not None:
            text = Handler.rust_tokens.transcribe(*args)
        elif hasattr(_native_verifier, "route_final"):
            with _native_verifier.route_final(path, audio, prepared is not None, hint):
                text = transcribe_with_shortlist(*args, native_hint=native_hint)
        else:
            text = transcribe_with_shortlist(*args, native_hint=native_hint)
        log_stages("final", stages, audio)
        return text
    result = Handler.model.generate(
        audio,
        speculative=Handler.draft > 0,
        num_draft_tokens=Handler.draft or 1,
        temperature=0,
        max_tokens=max_tokens,
    )
    return (result.text or "").strip()


class PreviewInterrupted(Exception):
    pass


# The longest the helper keeps the GPU at work for one request, whatever it asks for.
HOLD_LIMIT_MS = 5000


class Handler(BaseHTTPRequestHandler):
    model = None
    key = ""
    draft = MAX_DRAFT
    draft_head = None
    prefix_bank = None
    rust_audio = None
    rust_tokens = None

    def log_message(self, *a):
        pass

    def reply(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/health"):
            import mlx.core as mx
            self.reply(200, {"status": "ok", "engine": "mlx-audio", "draft": self.draft,
                             "memory": {"active": mx.get_active_memory(), "cache": mx.get_cache_memory(),
                                        "peak": mx.get_peak_memory()}})
        else:
            self.reply(404, {"error": "not found"})

    def preview_checkpoint(self):
        # A queued final request or a disconnected preview client takes priority.
        if select.select([self.server.socket, self.connection], [], [], 0)[0]:
            raise PreviewInterrupted

    def hold_gpu(self):
        """Keep the GPU at speed until another request is waiting, for as long as the daemon asked.

        The GPU powers down within 50 ms of going idle and climbs back through its frequency
        states inside the next request, which made a request after 0.2 to 1 second of idle
        6-12% slower on the M5 Max. Small evaluations sent back to back hold the top state for
        about 5 W. The reply has been sent, so nobody waits for this.
        """
        try:
            seconds = min(float(self.headers.get("X-Nemo-Hold-Ms", "0")), HOLD_LIMIT_MS) / 1000
        except ValueError:
            return
        if not seconds > 0:
            return
        import mlx.core as mx

        deadline = time.perf_counter() + seconds
        if self.draft_head is not None:
            from nemo_mtp import start_register_preparation
            start_register_preparation()
        work = mx.ones((64, 64))
        while time.perf_counter() < deadline and not select.select([self.server.socket], [], [], 0)[0]:
            mx.eval(work @ work)

    def preview(self, path, hint=()):
        from nemo_mtp import PREVIEW_TOKENS, audio_tokens

        scheduled_label = self.headers.get("X-Nemo-Scheduled-Preview")
        self.server.scheduled_partial_hint = None
        print("[mlx-serve] preview started", flush=True)
        self.preview_checkpoint()
        if PREVIEW_FFT and self.rust_audio is not None:
            self.rust_audio.remember_preview(path)
            self.preview_checkpoint()
        stages = stage_clock()
        audio = resample_capture(path, self.model.sample_rate)
        stages.mark("resample")
        token_limit = 80 if getattr(audio, "size", 0) == 24 * self.model.sample_rate else PREVIEW_TOKENS
        tokens = []
        label = self.headers.get("X-Nemo-Pause-Preview")
        pending = [] if label else None
        request = "preview failed"
        try:
            self.preview_checkpoint()
            for token in audio_tokens(self.model, audio, self.draft_head, self.draft, 2048,
                                      hint=hint, checkpoint=self.preview_checkpoint, stages=stages, pending=pending):
                if token in self.model.config.eos_token_id:
                    break
                tokens.append(token)
                if len(tokens) == token_limit:
                    break
            request = "preview"
        except PreviewInterrupted:
            request = "preview interrupted"
            if scheduled_label and tokens:
                self.server.scheduled_partial_hint = scheduled_label, tuple(tokens)
            raise
        finally:
            if request in ("preview", "preview interrupted") and label:
                finished = request == "preview" and len(tokens) < token_limit
                self.server.partial_hint = label, tokens, pending[:token_limit - len(tokens)], finished
            stages.count(tokens=len(tokens))
            log_stages(request, stages, audio)
        return {"tokens": tokens}

    def pause_prefix_is_stable(self, older, newer):
        def letters(tokens):
            text = self.model._tokenizer.decode(tokens, skip_special_tokens=True)
            return "".join(char for char in text.casefold() if char.isalnum())

        before, after = letters(older), letters(newer)
        common = min(len(before), len(after), 48)
        return before[:common] == after[:common]

    def pause_inflection_matches(self, older, newer):
        # A completed pause can correct a word ending before several identical words.
        def words(ids):
            text = self.model._tokenizer.decode(ids, skip_special_tokens=True)
            return re.findall(r"[^\W_]+", text.casefold())

        a, b = words(older), words(newer)
        common = min(len(a), len(b))
        i = next((i for i, (before, after) in enumerate(zip(a, b)) if before != after), common)
        if i < 2 or common < i + 4:
            return False
        short, long = sorted((a[i], b[i]), key=len)
        return (len(short) >= 3 and long.startswith(short) and 0 < len(long) - len(short) <= 2
                and a[i + 1:i + 4] == b[i + 1:i + 4])

    def hint_at_stop(self, hint):
        label, partial, pending, complete = getattr(self.server, "partial_hint", (None, [], [], False))
        self.server.partial_hint = None, [], [], False
        if (label and label == self.headers.get("X-Nemo-Pause-Preview")
                and len(partial) >= max(8, (2 * len(hint) + 2) // 3)
                and (self.pause_prefix_is_stable(hint, partial)
                     or (complete and self.pause_inflection_matches(hint, partial)))):
            # Only the verified prefix qualifies this preview. The final model verifies
            # both the prefix and any proposals from the interrupted round.
            return partial + pending
        return hint

    def scheduled_partial_at_stop(self, hint):
        partial = getattr(self.server, "scheduled_partial_hint", None)
        self.server.scheduled_partial_hint = None
        label = self.headers.get("X-Nemo-Scheduled-Preview")
        if not label or self.headers.get("X-Nemo-Pause-Preview"):
            return ()
        tokens = partial[1] if partial and label == partial[0] else ()
        aligned = len(tokens) > len(hint) >= 8 and tokens[:len(hint)] == tuple(hint)
        print(f"[mlx-serve] scheduled partial verified={len(tokens)} seed={len(hint)} usable={int(aligned)}",
              flush=True)
        return tokens[:len(hint) + 1] if aligned else ()

    def validate_preview(self, tokens):
        vocab = self.model.llm.lm_head.weight.shape[0]
        eos = self.model.config.eos_token_id
        if (not isinstance(tokens, list) or len(tokens) > 80 or
                any(type(t) is not int or not 0 <= t < vocab or t in eos for t in tokens)):
            raise ValueError("invalid preview tokens")

    def do_POST(self):
        wake_gpu = self.path.rstrip("/") == "/v1/gpu/wake"
        preview = self.path.rstrip("/") == "/v1/audio/preview"
        if not (wake_gpu or preview) and not self.path.rstrip("/").endswith("/v1/audio/transcriptions"):
            self.reply(404, {"error": "not found"})
            return
        offered = self.headers.get("Authorization", "")
        if self.key and not hmac.compare_digest(offered, f"Bearer {self.key}"):
            self.reply(401, {"error": "unauthorized"})
            return
        if wake_gpu:
            import mlx.core as mx

            mx.async_eval(mx.sum(mx.square(mx.arange(32, dtype=mx.float32))))
            self.reply(200, {})
            self.hold_gpu()
            return
        hint = []
        alternates = ()
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65 * 1024 * 1024:
                raise ValueError("invalid audio size")
            if preview and self.draft_head is None:
                self.reply(200, {"tokens": []})
                return
            if self.draft_head is not None and self.headers.get("X-Nemo-Preview"):
                hint = json.loads(self.headers["X-Nemo-Preview"])
                self.validate_preview(hint)
            if not preview:
                if self.draft_head is not None and self.headers.get("X-Nemo-Alternate-Previews"):
                    alternates = json.loads(self.headers["X-Nemo-Alternate-Previews"])
                    if not isinstance(alternates, list) or len(alternates) > 4:
                        raise ValueError("invalid alternate previews")
                    for older in alternates:
                        self.validate_preview(older)
                scheduled = hint
                tag, _, pending, complete = getattr(self.server, "partial_hint", (None, [], [], False))
                hint = self.hint_at_stop(hint)
                native_hint = self.scheduled_partial_at_stop(hint)
                witness = (scheduled if tag and tag == self.headers.get("X-Nemo-Pause-Preview")
                           and complete and not pending and hint is not scheduled else ())
            body = self.rfile.read(size)
            wav = body if preview else extract_file(body, self.headers.get("Content-Type", ""))
        except (IndexError, ValueError) as error:
            self.reply(400, {"error": str(error)})
            return
        try:
            # A recording from Nemo is resampled from memory. A temporary file cost about
            # half a millisecond, and up to two on a slow write.
            rate = getattr(self.model, "sample_rate", None)
            with contextlib.nullcontext(wav) if is_capture(wav, rate) else as_file(wav) as source:
                if preview:
                    result = self.preview(source, hint)
                else:
                    result = {"text": transcribe(source, hint=hint, alternates=alternates,
                                                 scheduled=witness, native_hint=native_hint)}
            self.reply(200, result)
            if preview:
                # The next request is the next preview or the recording itself.
                self.hold_gpu()
        except PreviewInterrupted:
            print("[mlx-serve] preview interrupted", flush=True)
            self.reply(200, {"tokens": []})
        except Exception as error:
            self.reply(500, {"error": f"{type(error).__name__}: {error}"})


def main():
    # The runtime directory is part of a signed app bundle.
    sys.dont_write_bytecode = True
    args = parse(sys.argv[1:])
    import mlx.core as mx

    acoustic_bank = os.environ.get("NEMO_MLX_AUDIO_BANK")
    acoustic_library = os.environ.get("NEMO_MLX_AUDIO_LIB")
    if acoustic_bank and acoustic_library and args.mtp_draft and not COMPILE:
        # The graph importer uses the first stream registered for the saved device.
        # Register the main stream before routed-kernel preparation starts a thread.
        mx.eval(mx.ones((1,)) + 1)
    from mlx_audio.stt import load
    # One wired limit for the helper's lifetime. Raising and restoring it per request (as
    # mlx-audio's wired_limit does) resizes MLX's residency sets under the lock its refresh
    # thread holds, which slowed requests.
    mx.set_wired_limit(wired_bytes(WIRED, mx.device_info()["max_recommended_working_set_size"]))
    if CACHE_LIMIT:
        mx.set_cache_limit(CACHE_LIMIT)
    if COMPILE:
        mx.enable_compile()
    path = weights(args.asr_model)
    print(f"[mlx-serve] loading model={path} draft={args.mtp_draft} wired={WIRED} cache={CACHE_LIMIT} warmup={WARMUP} compile={COMPILE}", flush=True)
    if args.prepare_prefix_bank is not None:
        from nemo_prefix_storage import qualified_runtime
        from nemo_prepare_prompt_banks import prepare
        import nemo_mtp as mtp

        if COMPILE or not qualified_runtime(mx):
            raise SystemExit("mlx-serve: this runtime is outside the certified prompt-bank configuration")
        if not args.prepare_prefix_bank.is_absolute():
            raise SystemExit("mlx-serve: --prepare-prefix-bank needs an absolute output directory")
        model = load_local_model(path, load)
        mtp.prepare_routed_kernels()
        mtp._prepare_registers()
        if not (mtp._routes_ready and mtp._registers_ready):
            raise SystemExit("mlx-serve: the certified verifier kernels are unavailable")
        prepare(model, path, args.prepare_prefix_bank)
        print(f"[mlx-serve] verified prompt banks in {args.prepare_prefix_bank}", flush=True)
        return
    Handler.draft = args.mtp_draft
    Handler.key = args.api_key
    if Handler.draft and mx.metal.is_available():
        from threading import Thread
        from nemo_mtp import prepare_routed_kernels

        Thread(target=prepare_routed_kernels, daemon=True).start()
    Handler.model = load_local_model(path, load)
    if Handler.draft:
        from nemo_mtp import SingleWindowEncoder, prepare_draft_head

        Handler.draft_head = prepare_draft_head(Handler.model)
        if Handler.draft_head is not None:
            Handler.model.perception.encoder = SingleWindowEncoder(Handler.model.perception.encoder)
    if acoustic_bank and acoustic_library and Handler.draft_head is not None and not COMPILE:
        try:
            from nemo_mlx_audio import AcousticBank

            Handler.rust_audio = AcousticBank(
                acoustic_bank, acoustic_library, path, preview_fft=PREVIEW_FFT
            )
            if os.environ.get("NEMO_MLX_AUDIO_WARMUP") == "1":
                started = time.perf_counter()
                samples = Handler.rust_audio.warm()
                elapsed = (time.perf_counter() - started) * 1000
                print(f"[rust-audio] warmed samples={samples} startup_ms={elapsed:.6f}", flush=True)
            print("[rust-audio] enabled", flush=True)
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
            if Handler.rust_audio is not None:
                Handler.rust_audio.close()
                Handler.rust_audio = None
            print(f"[rust-audio] unavailable: {error}", flush=True)
    if capture_dir := os.environ.get("NEMO_RUST_VERIFIER_CAPTURE_DIR"):
        if os.environ.get("NEMO_RUST_VERIFIER") or os.environ.get("NEMO_MLX_PREFIX_BANK_DIR"):
            raise ValueError("Verifier capture needs the uncached-prompt MLX reference")
        import nemo_mtp

        nemo_mtp._verifier_capture_dir = Path(capture_dir).resolve(strict=True)
    if os.environ.get("NEMO_RUST_VERIFIER"):
        import nemo_mtp
        from nemo_native_verifier import configured
        if Handler.draft_head is not None and (token_library := os.environ.get("NEMO_MLX_TOKEN_LIB")):
            try:
                from nemo_mlx_audio import TokenRuntime

                started = time.perf_counter()
                Handler.rust_tokens = TokenRuntime(path, token_library)
                elapsed = (time.perf_counter() - started) * 1000
                print(f"[rust-tokens] enabled startup_ms={elapsed:.6f}", flush=True)
            except (AttributeError, ImportError, OSError, RuntimeError, ValueError) as error:
                print(f"[rust-tokens] unavailable: {error}", flush=True)
        nemo_mtp._native_verifier = configured(path, tokens=Handler.rust_tokens, acoustic=Handler.rust_audio)
        if (getattr(nemo_mtp._native_verifier, "continuation", False)
                and (trace := os.environ.get("NEMO_NVR3_TRACE_DIR"))):
            nemo_mtp._continuation_capture_dir = Path(trace).resolve(strict=True)
    directory = os.environ.get("NEMO_MLX_PREFIX_BANK_DIR")
    if directory and not COMPILE and Handler.draft == 8 and Handler.draft_head is not None:
        try:
            from nemo_prefix_storage import configure
            Handler.prefix_bank = configure(Handler.model, path, directory, mx)
            if Handler.prefix_bank is not None:
                print("[mlx-serve] prefix bank enabled (44 certified geometries)", flush=True)
            else:
                print("[mlx-serve] prefix bank unavailable for this configuration", flush=True)
        except (ImportError, KeyError, MemoryError, OSError, RuntimeError, TypeError, ValueError) as error:
            print(f"[mlx-serve] prefix bank unavailable: {error}", flush=True)
    if WARMUP:
        # pay Metal kernel compilation on a throwaway request, not the user's first
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            probe = handle.name
        try:
            with wave.open(probe, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
                w.writeframes(b"\x00\x00" * 16000)
            transcribe(probe, max_tokens=32)
        finally:
            os.unlink(probe)
    with HTTPServer((args.host, args.port), Handler) as server:
        print(f"HTTP API listening on http://{args.host}:{args.port}", flush=True)
        # Nemo stops this process directly. Block on the socket between requests.
        while True:
            server.handle_request()


if __name__ == "__main__":
    main()
