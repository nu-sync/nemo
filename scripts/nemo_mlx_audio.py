"""Opt-in Rust WAV-to-prompt embeddings for the pinned Nemotron checkpoint."""

import atexit
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import wave

import mlx.core as mx
import numpy as np

from nemo_prepare_prompt_banks import _model_identity, _profile_files

WIDTH = 2688
AUDIO_REVISION = "93cfb9ff82c10e610ce65570b1c2efc1f0f9411d"
BANK_FILES = {"logmel.mlxfn", "asr.mlxfn", "finish.mlxfn", "shapes.tsv", "filter.f64"}


def verify_bank(directory, model):
    receipt = json.loads((directory / "manifest.json").read_text())
    profile = Path(receipt["model"]).resolve(strict=True)
    index = profile / "model.safetensors.index.json"
    if (receipt["format_version"], receipt["width"], receipt["mlx"], receipt["mlx_audio_revision"]) != (
        1, WIDTH, mx.__version__, AUDIO_REVISION
    ) or (model is not None and Path(model).resolve(strict=True) != profile):
        raise ValueError("Rust acoustic bank and active runtime do not match")
    if receipt["model_index_sha256"] != hashlib.sha256(index.read_bytes()).hexdigest():
        raise ValueError("Rust acoustic bank checkpoint index changed")
    if receipt["model_identity"] != _model_identity(profile, _profile_files()):
        raise ValueError("Rust acoustic bank checkpoint changed")
    files = receipt["files"]
    if set(files) != BANK_FILES:
        raise ValueError("Rust acoustic bank files are incomplete")
    for name, identity in files.items():
        with (directory / name).open("rb") as stream:
            if (os.fstat(stream.fileno()).st_size != identity["bytes"]
                    or hashlib.file_digest(stream, "sha256").hexdigest() != identity["sha256"]):
                raise ValueError(f"Rust acoustic bank file changed: {name}")


class _Prepared(ctypes.Structure):
    _fields_ = [
        ("words", ctypes.POINTER(ctypes.c_uint16)),
        ("rows", ctypes.c_size_t),
        ("samples", ctypes.c_size_t),
    ]


class _TokenText(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_void_p), ("length", ctypes.c_size_t)]


class TokenRuntime:
    """Read the pinned input embedding table and render final token IDs in Rust."""

    def __init__(self, model, library):
        self.library = ctypes.CDLL(os.fsdecode(library))
        ids = ctypes.POINTER(ctypes.c_uint32)
        self.library.nemo_mlx_tokens_open.argtypes = (ctypes.c_char_p,)
        self.library.nemo_mlx_tokens_open.restype = ctypes.c_void_p
        self.library.nemo_mlx_tokens_close.argtypes = (ctypes.c_void_p,)
        self.library.nemo_mlx_tokens_close.restype = None
        self.library.nemo_mlx_tokens_embed.argtypes = (
            ctypes.c_void_p, ids, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t
        )
        self.library.nemo_mlx_tokens_embed.restype = ctypes.c_int
        self.library.nemo_mlx_tokens_decode.argtypes = (
            ctypes.c_void_p, ids, ctypes.c_size_t, ctypes.POINTER(_TokenText)
        )
        self.library.nemo_mlx_tokens_decode.restype = ctypes.c_int
        self.handle = self.library.nemo_mlx_tokens_open(os.fsencode(model))
        if not self.handle:
            raise RuntimeError("could not authenticate the pinned Rust token tables")
        atexit.register(self.close)

    def close(self):
        if self.handle:
            self.library.nemo_mlx_tokens_close(self.handle)
            self.handle = None

    def embed(self, ids):
        if not self.handle or len(ids) > 512 or any(not 0 <= token < 131072 for token in ids):
            return None
        tokens = (ctypes.c_uint32 * len(ids))(*ids)
        size = len(ids) * WIDTH * 2
        words = (ctypes.c_uint8 * size)()
        if self.library.nemo_mlx_tokens_embed(self.handle, tokens, len(ids), words, size):
            return None
        return memoryview(words).cast("B")

    def decode(self, ids):
        if not self.handle or any(not 0 <= token <= 0xFFFF_FFFF for token in ids):
            return None
        tokens = (ctypes.c_uint32 * len(ids))(*ids)
        result = _TokenText()
        if self.library.nemo_mlx_tokens_decode(self.handle, tokens, len(ids), ctypes.byref(result)):
            return None
        return ctypes.string_at(result.bytes, result.length).decode("utf-8")

    def transcribe(self, model, audio, draft, depth, max_tokens, hint, stages, alternates, scheduled):
        from nemo_mtp import StreamingDetokenizer, audio_tokens

        ids = []
        for token in audio_tokens(model, audio, draft, depth, max_tokens, hint, stages=stages,
                                  alternates=alternates, scheduled=scheduled):
            if token in model.config.eos_token_id:
                break
            ids.append(token)
            stages.count(tokens=1)
        text = self.decode(ids)
        if text is None:
            decoder = StreamingDetokenizer(model._tokenizer, skip_special_tokens=False)
            for token in ids:
                decoder.add_token(token)
            decoder.finalize()
            text = decoder.text.strip()
            print("[rust-tokens] text fallback", flush=True)
        else:
            print(f"[rust-tokens] rendered ids={len(ids)}", flush=True)
        stages.mark("emit")
        return text


class PreparedAudio:
    def __init__(self, samples, embeddings):
        self.size = samples
        self.embeddings = embeddings


class PreparedModel:
    """Give one final request precomputed embeddings and reuse its regular decoder."""

    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)

    def _prepare_inputs(self, audio, *_):
        return None, audio.embeddings


class AcousticBank:
    def __init__(self, directory, library, model=None, *, preview_fft=False):
        directory = Path(directory)
        verify_bank(directory, model)
        self.directory = directory
        self.library = ctypes.CDLL(os.fsdecode(library))
        self.library.nemo_mlx_audio_open.argtypes = (ctypes.c_char_p,)
        self.library.nemo_mlx_audio_open.restype = ctypes.c_void_p
        self.library.nemo_mlx_audio_close.argtypes = (ctypes.c_void_p,)
        self.library.nemo_mlx_audio_close.restype = None
        self.library.nemo_mlx_audio_prepare.argtypes = (
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(_Prepared)
        )
        self.library.nemo_mlx_audio_prepare.restype = ctypes.c_int
        self.preview_fft = preview_fft
        if preview_fft:
            self.library.nemo_mlx_audio_remember_preview.argtypes = (
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
            )
            self.library.nemo_mlx_audio_remember_preview.restype = ctypes.c_int
            self.library.nemo_mlx_audio_reused_preview_blocks.argtypes = (ctypes.c_void_p,)
            self.library.nemo_mlx_audio_reused_preview_blocks.restype = ctypes.c_size_t
        self.handle = self.library.nemo_mlx_audio_open(os.fsencode(directory))
        if not self.handle:
            raise RuntimeError("could not import the Rust acoustic bank")
        atexit.register(self.close)

    def close(self):
        if self.handle:
            self.library.nemo_mlx_audio_close(self.handle)
            self.handle = None

    def warm(self):
        shapes = (self.directory / "shapes.tsv").read_text().splitlines()
        samples = int(shapes[len(shapes) // 2].split("\t", 1)[0])
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, 48000, 0, "NONE", ""))
            wav.writeframes(bytes(samples * 6))
        if self.prepare(data.getvalue()) is None:
            raise RuntimeError("could not warm the Rust acoustic bank")
        return samples

    def remember_preview(self, wav):
        if self.preview_fft and self.handle and isinstance(wav, bytes):
            return self.library.nemo_mlx_audio_remember_preview(self.handle, wav, len(wav)) == 0
        return False

    def prepare(self, wav):
        if not self.handle or not isinstance(wav, bytes):
            return None
        result = _Prepared()
        if self.library.nemo_mlx_audio_prepare(self.handle, wav, len(wav), ctypes.byref(result)):
            return None
        words = np.ctypeslib.as_array(result.words, (result.rows, WIDTH))
        # The view borrows Rust's buffer until the next call. Give MLX an owned copy
        # and complete it before returning to the regular decoder.
        embeddings = mx.asarray(words, copy=True).view(mx.bfloat16)
        mx.eval(embeddings)
        if self.preview_fft:
            blocks = self.library.nemo_mlx_audio_reused_preview_blocks(self.handle)
            print(f"[rust-audio-preview] reused_blocks={blocks}", flush=True)
        return PreparedAudio(result.samples, embeddings)
