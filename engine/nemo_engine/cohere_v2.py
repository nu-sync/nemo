# Copyright (c) 2026 Nemo contributors.
# Licensed under the Apache License, Version 2.0.
#
# Adapted for MLX from Hugging Face Transformers' and mlx-audio's Apache-2.0
# Cohere ASR v2 implementation (FastConformer 48L encoder + 8L GQA Transformer decoder).
"""Self-contained Apache-2.0 MLX implementation of Cohere Transcribe 2 (`cohere_asr_v2`).

Supports:
- Strict checkpoint weight loading (`model*.safetensors`, ignoring `fp8_scales.safetensors`)
- Bounded MLX buffer cache (`512 MB` default)
- Single-graph 48-layer BF16 FastConformer encoder (no per-layer syncs on finalization;
  cooperative preemption checkpoints during background rolling previews)
- Optional in-memory 8-bit decoder quantization (`NEMO_COHERE_DECODER_Q8=1` by default)
- Async-pipelined greedy decoding (`mx.async_eval`)
- 1-pass parallel teacher-forced draft verification + KV-cache-trimmed continuation
  (`verify_and_continue`), mathematically identical to full greedy decode from scratch
"""

from __future__ import annotations

from .protocol import Verification

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer

from . import cohere_kernels, vocabulary

SAMPLE_RATE = 16_000
DEFAULT_CACHE_LIMIT_MB = 512
DEFAULT_PREVIEW_SYNC_STRIDE = 4
# Early + spaced async flush points on Stop (`check is None`, 48L encoder):
# flushes mel+subsampler+L0..L2 to the GPU in ~0.25 ms, then keeps the Metal queue fed
# at L15 and L31 while CPU builds the remaining encoder + decoder verify graph.
DEFAULT_STOP_ASYNC_FLUSH_LAYERS: tuple[int, ...] = (2, 15, 31)
W8A8_CACHE_FORMAT_VERSION = 1
MAX_W8A8_CACHE_ENTRIES = 2
CHUNK_SECONDS = 35
CHUNK_SEARCH_SECONDS = 5
CHUNK_SEARCH_WINDOW_SAMPLES = 1600

SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "auto",
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)

SUPPORTED_MODES: tuple[str, ...] = ("verbatim", "clean")


def resolve_language(value: str | None = None) -> str:
    """Resolve and validate the configured Cohere language (env `NEMO_COHERE_LANGUAGE`)."""
    raw = os.environ.get("NEMO_COHERE_LANGUAGE", "en") if value is None else value
    lang = raw.strip().lower() or "en"
    if lang not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported NEMO_COHERE_LANGUAGE={raw!r}; expected one of {SUPPORTED_LANGUAGES}"
        )
    return lang


def resolve_decoder_q8(value: bool | None = None) -> bool:
    """Resolve whether to quantize the 8L decoder to 8-bit in memory at load."""
    if value is not None:
        return bool(value)
    return os.environ.get("NEMO_COHERE_DECODER_Q8", "1").strip() != "0"


def resolve_encoder_quant(value: str | None = None) -> str:
    """Resolve effective encoder quantization mode (`auto` -> `w8a8` on M5 NAX, `bf16` fallback)."""
    return cohere_kernels.resolve_encoder_quant(value)


def resolve_load_alignment_heads(value: bool | None = None) -> bool:
    """Resolve whether to load unused FP32 alignment heads (~85 MB)."""
    if value is not None:
        return bool(value)
    return os.environ.get("NEMO_COHERE_LOAD_ALIGNMENT_HEADS", "0").strip() == "1"


def resolve_stop_pipeline(value: bool | None = None) -> bool:
    """Resolve whether Stop-path async encoder flushes and `sync=False` pipelining are enabled."""
    if value is not None:
        return bool(value)
    return os.environ.get("NEMO_COHERE_STOP_PIPELINE", "1").strip() != "0"


def resolve_w8a8_disk_cache(value: bool | None = None) -> bool:
    """Resolve whether pre-quantized disk weight caching is enabled (`NEMO_COHERE_W8A8_DISK_CACHE`)."""
    if value is not None:
        return bool(value)
    return os.environ.get("NEMO_COHERE_W8A8_DISK_CACHE", "1").strip() != "0"


def resolve_w8a8_cache_dir(cache_dir: Path | str | None = None) -> Path:
    """Resolve the local writable directory for pre-quantized weight cache files."""
    if cache_dir is not None:
        return Path(cache_dir)
    raw = os.environ.get("NEMO_COHERE_W8A8_CACHE_DIR", "").strip()
    if raw:
        return Path(raw)
    return Path.home() / "Library" / "Caches" / "Nemo" / "cohere-v2-quant-cache"


@dataclass
class PreprocessorConfig:
    """Exact log-mel frontend configuration matching `mlx_audio` Cohere ASR."""

    sample_rate: int = 16000
    normalize: str = "per_feature"
    window_size: float = 0.025
    window_stride: float = 0.01
    window: str = "hann"
    features: int = 128
    n_fft: int = 512
    dither: float = 1e-5
    pad_to: int = 0
    pad_value: float = 0.0
    preemph: float = 0.97
    log: bool = True
    log_zero_guard_value: float = 2**-24

    @property
    def win_length(self) -> int:
        return int(self.window_size * self.sample_rate)

    @property
    def hop_length(self) -> int:
        return int(self.window_stride * self.sample_rate)


def _build_hann_window(size: int, *, periodic: bool = False) -> mx.array:
    denom = size if periodic else size - 1
    return mx.array(
        [0.5 * (1.0 - math.cos(2.0 * math.pi * n / denom)) for n in range(size)],
        dtype=mx.float32,
    )


def _build_slaney_mel_filters(sample_rate: int, n_fft: int, n_mels: int) -> mx.array:
    """Bit-exact replica of `mlx_audio.dsp.mel_filters(..., norm='slaney', mel_scale='slaney')`."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def _hz_to_mel(freq: float) -> float:
        if freq >= min_log_hz:
            return min_log_mel + math.log(freq / min_log_hz) / logstep
        return freq / f_sp

    n_freqs = n_fft // 2 + 1
    all_freqs = mx.linspace(0, sample_rate // 2, n_freqs, dtype=mx.float32)
    m_min = _hz_to_mel(0.0)
    m_max = _hz_to_mel(sample_rate / 2.0)
    m_pts = mx.linspace(m_min, m_max, n_mels + 2, dtype=mx.float32)
    f_pts = mx.where(
        m_pts >= min_log_mel,
        min_log_hz * mx.exp(logstep * (m_pts - min_log_mel)),
        f_sp * m_pts,
    )
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = mx.expand_dims(f_pts, 0) - mx.expand_dims(all_freqs, 1)
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    filterbank = mx.maximum(
        mx.zeros_like(down_slopes), mx.minimum(down_slopes, up_slopes)
    )
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    filterbank = filterbank * mx.expand_dims(enorm, 0)
    return filterbank.moveaxis(0, 1).astype(mx.float32)


class CohereAudioFrontend:
    """Zero-import-overhead bit-exact Cohere ASR log-mel frontend buffers.

    Avoids importing `mlx_audio.stt` (~400–900 ms) during cold engine startup while
    producing bit-exact identical Hann window and Slaney mel filterbank buffers.
    Falls back lazily to stock `mlx_audio` only if `__call__` is invoked directly.
    """

    def __init__(self, config: PreprocessorConfig):
        self.config = config
        self.window = _build_hann_window(config.win_length, periodic=False)
        self.fb = _build_slaney_mel_filters(
            config.sample_rate, config.n_fft, config.features
        )
        mx.eval(self.window, self.fb)

    def _stft_window(self) -> mx.array:
        if self.window.shape[0] == self.config.n_fft:
            return self.window.astype(mx.float32)
        total_pad = self.config.n_fft - self.window.shape[0]
        left_pad = total_pad // 2
        right_pad = total_pad - left_pad
        return mx.concatenate(
            [
                mx.zeros((left_pad,), dtype=mx.float32),
                self.window.astype(mx.float32),
                mx.zeros((right_pad,), dtype=mx.float32),
            ]
        )

    def __call__(self, waveforms):
        from mlx_audio.stt.models.cohere_asr.audio import (
            CohereAudioFrontend as _StockFrontend,
        )
        from mlx_audio.stt.models.cohere_asr.config import (
            PreprocessorConfig as _StockConfig,
        )

        stock_cfg = _StockConfig(
            sample_rate=self.config.sample_rate,
            normalize=self.config.normalize,
            window_size=self.config.window_size,
            window_stride=self.config.window_stride,
            window=self.config.window,
            features=self.config.features,
            n_fft=self.config.n_fft,
            dither=self.config.dither,
            pad_to=self.config.pad_to,
            pad_value=self.config.pad_value,
            preemph=self.config.preemph,
            log=self.config.log,
            log_zero_guard_value=self.config.log_zero_guard_value,
        )
        return _StockFrontend(stock_cfg)(waveforms)


def _configure_metal_memory(
    *,
    cache_limit_mb: int = DEFAULT_CACHE_LIMIT_MB,
    wired_limit_mb: int | None = None,
    encoder_quant: str = "bf16",
) -> int:
    """Configure MLX Metal cache limit and bounded wired residency limit.

    `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS` only keeps model weights wired when
    `mx.set_wired_limit()` is non-zero. To avoid over-pinning on 16–24 GB Macs or
    unbounded wiring on 128 GB Macs, `"auto"` bounds wiring to actual model +
    cache working set plus safe headroom, strictly below `max_recommended_working_set_size`.
    """
    if cache_limit_mb > 0:
        mx.set_cache_limit(cache_limit_mb * 1024 * 1024)

    if not mx.metal.is_available() or not hasattr(mx, "set_wired_limit"):
        return 0

    try:
        info = mx.device_info()
        max_rec = int(info.get("max_recommended_working_set_size", 0))
        mem_total = int(info.get("memory_size", 0))
    except Exception:
        return 0
    if max_rec <= 0:
        return 0

    raw_env = os.environ.get("NEMO_COHERE_WIRED_LIMIT_MB", "auto").strip().lower()
    if wired_limit_mb is not None:
        req_bytes = int(wired_limit_mb) * 1024 * 1024
    elif raw_env in ("0", "off", "false", "none"):
        req_bytes = 0
    elif raw_env == "max":
        req_bytes = max_rec
    elif raw_env and raw_env != "auto":
        try:
            req_bytes = int(raw_env) * 1024 * 1024
        except ValueError:
            req_bytes = -1
    else:
        req_bytes = -1

    if req_bytes < 0:
        # Estimated resident model + runtime footprint by encoder precision, plus cache + headroom.
        model_est_mb = {
            "bf16": 4600,
            "w8": 2600,
            "w8a8": 2600,
            "mixed": 1950,
            "mixed_a8": 1950,
            "w4_g64": 1800,
            "w4": 1750,
        }.get(encoder_quant, 4600)
        headroom_mb = max(cache_limit_mb, 512) + 768
        target_bytes = (model_est_mb + headroom_mb) * 1024 * 1024
        # Never request more than 75% of system recommended working set or 50% of total RAM.
        safe_cap = int(max_rec * 0.75)
        if mem_total > 0:
            safe_cap = min(safe_cap, int(mem_total * 0.50))
        req_bytes = min(target_bytes, max(safe_cap, 2 * 1024 * 1024 * 1024))

    if req_bytes <= 0:
        try:
            mx.set_wired_limit(0)
        except Exception:
            pass
        return 0

    clamped = min(req_bytes, max_rec)
    try:
        mx.set_wired_limit(clamped)
        return clamped
    except Exception:
        return 0


def _is_cjk_text(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if (
            0x3040 <= code <= 0x30FF  # Hiragana / Katakana
            or 0x3400 <= code <= 0x4DBF  # CJK Extension A
            or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
            or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
        ):
            return True
    return False


def join_segment_texts(texts: Sequence[str], language: str = "en") -> str:
    """Join multi-chunk transcript segments using language-appropriate spacing."""
    non_empty = [t.strip() for t in texts if t and t.strip()]
    if not non_empty:
        return ""
    no_space = language in ("ja", "zh") or (
        language in ("", "auto") and _is_cjk_text("".join(non_empty))
    )
    sep = "" if no_space else " "
    return sep.join(non_empty).strip()


def split_audio_chunks(
    audio_16k: np.ndarray,
    *,
    chunk_seconds: int = CHUNK_SECONDS,
    search_seconds: int = CHUNK_SEARCH_SECONDS,
    window_samples: int = CHUNK_SEARCH_WINDOW_SAMPLES,
) -> list[tuple[int, int]]:
    """Split audio into <=35 s spans at the lowest-energy 100 ms boundary in the final 5 s."""
    total = int(len(audio_16k))
    if total == 0:
        return []
    chunk_size = chunk_seconds * SAMPLE_RATE
    search_size = search_seconds * SAMPLE_RATE
    spans: list[tuple[int, int]] = []
    pos = 0
    while pos < total:
        end = min(pos + chunk_size, total)
        if end < total:
            start = max(pos + window_samples, end - search_size)
            best_end = end
            best_energy = float("inf")
            for idx in range(start, end - window_samples, window_samples):
                seg = audio_16k[idx : idx + window_samples]
                energy = float(np.mean(seg * seg))
                if energy < best_energy:
                    best_energy = energy
                    best_end = idx
            end = best_end
        spans.append((pos, end))
        pos = end
    return spans


@dataclass
class ModelConfig:
    encoder_config: dict
    decoder_config: dict
    model_type: str = "cohere_asr_v2"
    vocab_size: int = 16384
    tie_word_embeddings: bool = True
    eos_token_id: int = 3
    decoder_start_token_id: int = 13764
    word_timestamp_layer: int | None = None
    word_timestamp_vocab_size: int | None = None
    word_boundary_layer: int | None = None
    word_boundary_hidden_size: int = 256
    word_boundary_kernel_size: int = 5
    word_boundary_dilations: tuple[int, ...] = (1, 2, 4, 8)

    @classmethod
    def from_dict(cls, value: dict) -> ModelConfig:
        data = dict(value)
        alignment = data.get("alignment_head_config") or {}
        for source, target in (
            ("word_timestamp_layer", "word_timestamp_layer"),
            ("vocab_size", "word_timestamp_vocab_size"),
            ("word_boundary_layer", "word_boundary_layer"),
            ("hidden_size", "word_boundary_hidden_size"),
            ("kernel_size", "word_boundary_kernel_size"),
            ("word_boundary_dilations", "word_boundary_dilations"),
        ):
            if source in alignment:
                data[target] = alignment[source]
        if "word_boundary_dilations" in data and isinstance(
            data["word_boundary_dilations"], list
        ):
            data["word_boundary_dilations"] = tuple(data["word_boundary_dilations"])
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


_SWIGLU_FN = mx.compile(lambda g, u: nn.silu(g) * u, shapeless=True)
_GLU_FN = mx.compile(lambda a, b: a * mx.sigmoid(b), shapeless=True)
_GLU_MASK_FN = mx.compile(lambda a, b, m: (a * mx.sigmoid(b)) * m, shapeless=True)
_RES_HALF_FN = mx.compile(lambda x, y: x + 0.5 * y, shapeless=True)
_BN_SILU_FN = mx.compile(
    lambda x, s, b: nn.silu((x.astype(mx.float32) * s + b).astype(x.dtype)),
    shapeless=True,
)


def _quantize_encoder_weight(
    weight: mx.array, mode: str
) -> tuple[mx.array, mx.array, int, int, bool]:
    """Quantize an encoder linear weight for hardware-native M5 NAX execution."""
    if mode == "w8":
        q, s = cohere_kernels.quantize_sym_int8_per_channel(weight)
        return q, s, 8, 0, False
    if mode == "w8a8":
        q, s = cohere_kernels.quantize_sym_int8_per_channel(weight)
        return q, s, 8, 0, True
    if mode == "w4":
        q, s = cohere_kernels.quantize_sym_int4_per_channel(weight)
        return q, s, 4, 0, False
    if mode == "w4a8":
        q, s = cohere_kernels.quantize_sym_int4_per_channel(weight)
        return q, s, 4, 0, True
    if mode == "w4_g64":
        q, s = cohere_kernels.quantize_sym_int4_g64(weight)
        return q, s, 4, 64, False
    raise ValueError(f"Unsupported weight quantization mode: {mode!r}")


def _can_nax_quantize_shape(weight: mx.array) -> bool:
    return (
        weight.ndim == 2
        and weight.dtype == mx.bfloat16
        and weight.shape[0] % 32 == 0
        and weight.shape[1] % 64 == 0
    )


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.intermediate_size = c.intermediate_size
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=c.mlp_bias)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=c.mlp_bias)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=c.mlp_bias)
        self._fused = False
        self._gate_up_w: mx.array | None = None
        self._gate_up_b: mx.array | None = None
        self._nax_quant = False
        self._q_gu_w: mx.array | None = None
        self._q_gu_s: mx.array | None = None
        self._q_dn_w: mx.array | None = None
        self._q_dn_s: mx.array | None = None
        self._q_dn_b: mx.array | None = None
        self._q_bits: int = 16
        self._q_group_size: int = 0
        self._q_act_i8: bool = False

    def fuse(self, *, quant_mode: str = "bf16") -> None:
        if self._fused or not isinstance(self.gate_proj, nn.Linear):
            return
        gate_up_w = mx.concatenate(
            [self.gate_proj.weight, self.up_proj.weight], axis=0
        )
        if "bias" in self.gate_proj and "bias" in self.up_proj:
            self._gate_up_b = mx.concatenate(
                [self.gate_proj.bias, self.up_proj.bias], axis=0
            )
        del self.gate_proj
        del self.up_proj

        ffn_mode = (
            "w4"
            if quant_mode == "mixed"
            else ("w4a8" if quant_mode == "mixed_a8" else quant_mode)
        )
        if (
            ffn_mode != "bf16"
            and cohere_kernels.has_nax_support()
            and isinstance(self.down_proj, nn.Linear)
            and _can_nax_quantize_shape(gate_up_w)
            and _can_nax_quantize_shape(self.down_proj.weight)
            and (gate_up_w.shape[0] // 2) % 32 == 0
        ):
            self._q_gu_w, self._q_gu_s, bits, gs, act_i8 = _quantize_encoder_weight(
                gate_up_w, ffn_mode
            )
            # `down_proj` is small-N bandwidth-bound and takes BF16 SwiGLU output directly.
            dn_mode = "w4" if ffn_mode == "w4a8" else ("w8" if ffn_mode == "w8a8" else ffn_mode)
            self._q_dn_w, self._q_dn_s, _, _, _ = _quantize_encoder_weight(
                self.down_proj.weight, dn_mode
            )
            self._q_dn_b = self.down_proj.bias if "bias" in self.down_proj else None
            self._q_bits = bits
            self._q_group_size = gs
            self._q_act_i8 = act_i8
            self._nax_quant = True
            del self.down_proj
        else:
            self._gate_up_w = gate_up_w
        self._fused = True

    def export_fused_state(self, prefix: str, tensors: dict[str, mx.array]) -> dict:
        if not self._fused:
            return {"fused": False}
        for attr in (
            "_gate_up_w",
            "_gate_up_b",
            "_q_gu_w",
            "_q_gu_s",
            "_q_dn_w",
            "_q_dn_s",
            "_q_dn_b",
        ):
            arr = getattr(self, attr, None)
            if arr is not None:
                tensors[f"{prefix}.{attr}"] = arr
        return {
            "fused": True,
            "nax_quant": bool(self._nax_quant),
            "q_bits": int(self._q_bits),
            "q_group_size": int(self._q_group_size),
            "q_act_i8": bool(self._q_act_i8),
        }

    def load_fused_state(
        self, prefix: str, tensors: dict[str, mx.array], meta: dict
    ) -> None:
        if not meta.get("fused"):
            return
        if hasattr(self, "gate_proj"):
            del self.gate_proj
        if hasattr(self, "up_proj"):
            del self.up_proj
        self._gate_up_b = tensors.get(f"{prefix}._gate_up_b")
        if meta.get("nax_quant"):
            self._q_gu_w = tensors[f"{prefix}._q_gu_w"]
            self._q_gu_s = tensors[f"{prefix}._q_gu_s"]
            self._q_dn_w = tensors[f"{prefix}._q_dn_w"]
            self._q_dn_s = tensors[f"{prefix}._q_dn_s"]
            self._q_dn_b = tensors.get(f"{prefix}._q_dn_b")
            self._gate_up_w = None
            self._q_bits = int(meta["q_bits"])
            self._q_group_size = int(meta["q_group_size"])
            self._q_act_i8 = bool(meta["q_act_i8"])
            self._nax_quant = True
            if hasattr(self, "down_proj"):
                del self.down_proj
        else:
            self._gate_up_w = tensors[f"{prefix}._gate_up_w"]
            self._nax_quant = False
        self._fused = True

    def forward_residual(
        self,
        x_norm: mx.array,
        residual: mx.array,
        *,
        residual_scale: float = 0.5,
        x_scale: mx.array | None = None,
        out_shape_prefix: tuple[int, ...] | None = None,
    ) -> mx.array:
        if self._nax_quant:
            if (
                self._q_act_i8
                and self._q_bits == 8
                and self._q_group_size == 0
                and x_scale is not None
                and out_shape_prefix is not None
                and x_norm.shape[0] >= 97
                and (self._q_gu_w.shape[0] & 63) == 0
                and cohere_kernels.kernel_opt_enabled()
            ):
                hq, hs = cohere_kernels.nax_quant_swiglu_to_i8(
                    x_norm,
                    self._q_gu_w,
                    self._q_gu_s,
                    self._gate_up_b,
                    x_scale=x_scale,
                )
                return cohere_kernels.nax_quant_linear(
                    hq,
                    self._q_dn_w,
                    self._q_dn_s,
                    bits=8,
                    group_size=0,
                    act_i8=True,
                    x_scale=hs,
                    out_shape_prefix=out_shape_prefix,
                    bias=self._q_dn_b,
                    residual=residual,
                    residual_scale=residual_scale,
                )
            h = cohere_kernels.nax_quant_swiglu(
                x_norm,
                self._q_gu_w,
                self._q_gu_s,
                self._gate_up_b,
                bits=self._q_bits,
                group_size=self._q_group_size,
                act_i8=self._q_act_i8,
                x_scale=x_scale,
                out_shape_prefix=out_shape_prefix,
            )
            return cohere_kernels.nax_quant_linear(
                h,
                self._q_dn_w,
                self._q_dn_s,
                bits=self._q_bits,
                group_size=self._q_group_size,
                act_i8=self._q_act_i8 and (h.shape[1] >= 64),
                bias=self._q_dn_b,
                residual=residual,
                residual_scale=residual_scale,
            )
        y = self(x_norm)
        if abs(residual_scale - 0.5) < 1e-6:
            return _RES_HALF_FN(residual, y)
        return residual + residual_scale * y

    def __call__(self, x: mx.array) -> mx.array:
        if self._nax_quant:
            h = cohere_kernels.nax_quant_swiglu(
                x,
                self._q_gu_w,
                self._q_gu_s,
                self._gate_up_b,
                bits=self._q_bits,
                group_size=self._q_group_size,
                act_i8=self._q_act_i8,
            )
            return cohere_kernels.nax_quant_linear(
                h,
                self._q_dn_w,
                self._q_dn_s,
                bits=self._q_bits,
                group_size=self._q_group_size,
                act_i8=self._q_act_i8 and (h.shape[-2] >= 64 if h.ndim >= 2 else False),
                bias=self._q_dn_b,
            )
        if self._fused:
            if self._gate_up_b is not None:
                gu = mx.addmm(self._gate_up_b, x, self._gate_up_w.T)
            else:
                gu = x @ self._gate_up_w.T
            n = self.intermediate_size
            return self.down_proj(_SWIGLU_FN(gu[..., :n], gu[..., n:]))
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    def __init__(self, c, *, encoder: bool = False, cross: bool = False):
        super().__init__()
        self.heads = c.num_attention_heads
        self.head_dim = getattr(c, "head_dim", c.hidden_size // self.heads)
        self.kv_heads = self.heads if encoder or cross else c.num_key_value_heads
        self.scale = self.head_dim**-0.5
        self.encoder = encoder
        self.cross = cross
        self.q_proj = nn.Linear(
            c.hidden_size, self.heads * self.head_dim, bias=c.attention_bias
        )
        self.k_proj = nn.Linear(
            c.hidden_size, self.kv_heads * self.head_dim, bias=c.attention_bias
        )
        self.v_proj = nn.Linear(
            c.hidden_size, self.kv_heads * self.head_dim, bias=c.attention_bias
        )
        self.o_proj = nn.Linear(
            self.heads * self.head_dim, c.hidden_size, bias=encoder or c.attention_bias
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=c.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=c.rms_norm_eps)
        self._rms_norm_eps = float(c.rms_norm_eps)
        self._rope_base = float(c.rope_parameters["rope_theta"]) if not cross else 10000.0
        if not cross:
            self.rope = nn.RoPE(
                self.head_dim,
                traditional=False,
                base=self._rope_base,
            )
        self._fused = False
        self._qkv_w: mx.array | None = None
        self._q_dim = self.heads * self.head_dim
        self._kv_dim = self.kv_heads * self.head_dim
        self._rope_inv_freq: mx.array | None = None
        self._nax_quant = False
        self._q_qkv_w: mx.array | None = None
        self._q_qkv_s: mx.array | None = None
        self._q_o_w: mx.array | None = None
        self._q_o_s: mx.array | None = None
        self._q_o_b: mx.array | None = None
        self._q_bits: int = 16
        self._q_group_size: int = 0
        self._q_act_i8: bool = False

    def fuse(self, *, quant_mode: str = "bf16") -> None:
        if (
            self._fused
            or not self.encoder
            or self.cross
            or not isinstance(self.q_proj, nn.Linear)
            or "bias" in self.q_proj
        ):
            return
        qkv_w = mx.concatenate(
            [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], axis=0
        )
        del self.q_proj
        del self.k_proj
        del self.v_proj
        self._rope_inv_freq = (
            self._rope_base
            ** (-2.0 * mx.arange(0, self.head_dim // 2, dtype=mx.float32) / self.head_dim)
        ).astype(mx.float32)

        attn_mode = (
            "w8"
            if quant_mode == "mixed"
            else ("w8a8" if quant_mode == "mixed_a8" else quant_mode)
        )
        if (
            attn_mode != "bf16"
            and cohere_kernels.has_nax_support()
            and isinstance(self.o_proj, nn.Linear)
            and _can_nax_quantize_shape(qkv_w)
            and _can_nax_quantize_shape(self.o_proj.weight)
        ):
            self._q_qkv_w, self._q_qkv_s, bits, gs, act_i8 = _quantize_encoder_weight(
                qkv_w, attn_mode
            )
            o_mode = "w8" if attn_mode == "w8a8" else attn_mode
            self._q_o_w, self._q_o_s, _, _, _ = _quantize_encoder_weight(
                self.o_proj.weight, o_mode
            )
            self._q_o_b = self.o_proj.bias if "bias" in self.o_proj else None
            self._q_bits = bits
            self._q_group_size = gs
            self._q_act_i8 = act_i8
            self._nax_quant = True
            del self.o_proj
        else:
            self._qkv_w = qkv_w
        self._fused = True

    def export_fused_state(self, prefix: str, tensors: dict[str, mx.array]) -> dict:
        if not self._fused:
            return {"fused": False}
        for attr in (
            "_qkv_w",
            "_rope_inv_freq",
            "_q_qkv_w",
            "_q_qkv_s",
            "_q_o_w",
            "_q_o_s",
            "_q_o_b",
        ):
            arr = getattr(self, attr, None)
            if arr is not None:
                tensors[f"{prefix}.{attr}"] = arr
        return {
            "fused": True,
            "nax_quant": bool(self._nax_quant),
            "q_bits": int(self._q_bits),
            "q_group_size": int(self._q_group_size),
            "q_act_i8": bool(self._q_act_i8),
        }

    def load_fused_state(
        self, prefix: str, tensors: dict[str, mx.array], meta: dict
    ) -> None:
        if not meta.get("fused"):
            return
        for name in ("q_proj", "k_proj", "v_proj"):
            if hasattr(self, name):
                delattr(self, name)
        self._rope_inv_freq = tensors[f"{prefix}._rope_inv_freq"]
        if meta.get("nax_quant"):
            self._q_qkv_w = tensors[f"{prefix}._q_qkv_w"]
            self._q_qkv_s = tensors[f"{prefix}._q_qkv_s"]
            self._q_o_w = tensors[f"{prefix}._q_o_w"]
            self._q_o_s = tensors[f"{prefix}._q_o_s"]
            self._q_o_b = tensors.get(f"{prefix}._q_o_b")
            self._qkv_w = None
            self._q_bits = int(meta["q_bits"])
            self._q_group_size = int(meta["q_group_size"])
            self._q_act_i8 = bool(meta["q_act_i8"])
            self._nax_quant = True
            if hasattr(self, "o_proj"):
                del self.o_proj
        else:
            self._qkv_w = tensors[f"{prefix}._qkv_w"]
            self._nax_quant = False
        self._fused = True

    def __call__(
        self,
        x: mx.array,
        mask=None,
        cache=None,
        memory=None,
        *,
        residual: mx.array | None = None,
        rope_offset: int = 0,
        x_scale: mx.array | None = None,
        out_shape_prefix: tuple[int, ...] | None = None,
        use_metal: bool | None = None,
    ) -> mx.array:
        if x_scale is not None and out_shape_prefix is not None:
            b, t = out_shape_prefix
        else:
            b, t, _ = x.shape
        if self._fused:
            if self._nax_quant:
                qkv = cohere_kernels.nax_quant_linear(
                    x,
                    self._q_qkv_w,
                    self._q_qkv_s,
                    bits=self._q_bits,
                    group_size=self._q_group_size,
                    act_i8=self._q_act_i8,
                    x_scale=x_scale,
                    out_shape_prefix=out_shape_prefix,
                )
            else:
                qkv = x @ self._qkv_w.T
            fused_qkv = (
                cohere_kernels.fused_qkv_norm_rope(
                    qkv,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    self._rope_inv_freq,
                    heads=self.heads,
                    head_dim=self.head_dim,
                    eps=self._rms_norm_eps,
                    rope_offset=rope_offset,
                    use_metal=use_metal,
                )
                if self._rope_inv_freq is not None and self.heads == self.kv_heads
                else None
            )
            if fused_qkv is not None:
                q, k, v = fused_qkv
            else:
                qd = self._q_dim
                kvd = self._kv_dim
                q = self.q_norm(
                    qkv[..., :qd].reshape(b, t, self.heads, self.head_dim)
                ).transpose(0, 2, 1, 3)
                k = self.k_norm(
                    qkv[..., qd : qd + kvd].reshape(b, t, self.kv_heads, self.head_dim)
                ).transpose(0, 2, 1, 3)
                v = (
                    qkv[..., qd + kvd :]
                    .reshape(b, t, self.kv_heads, self.head_dim)
                    .transpose(0, 2, 1, 3)
                )
                q = self.rope(q, offset=rope_offset)
                k = self.rope(k, offset=rope_offset)
            y = (
                cohere_kernels.nax_flash_attention_dh160(
                    q, k, v, scale=self.scale, use_metal=use_metal
                )
                if mask is None and self.head_dim == 160
                else None
            )
            if y is None:
                y = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=self.scale, mask=mask
                )
            if self._nax_quant:
                direct = cohere_kernels.nax_quant_o_proj_from_heads(
                    y,
                    self._q_o_w,
                    self._q_o_s,
                    bits=self._q_bits,
                    group_size=self._q_group_size,
                    bias=self._q_o_b,
                    residual=residual,
                )
                if direct is not None:
                    return direct
                y_flat = y.transpose(0, 2, 1, 3).reshape(b, t, -1)
                return cohere_kernels.nax_quant_linear(
                    y_flat,
                    self._q_o_w,
                    self._q_o_s,
                    bits=self._q_bits,
                    group_size=self._q_group_size,
                    act_i8=False,
                    bias=self._q_o_b,
                    residual=residual,
                    residual_scale=1.0,
                )
            y_flat = y.transpose(0, 2, 1, 3).reshape(b, t, -1)
            out = self.o_proj(y_flat)
            return residual + out if residual is not None else out
        q = self.q_norm(
            self.q_proj(x).reshape(b, t, self.heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        if self.cross and cache is not None and cache.get("cross") is not None:
            k, v = cache["cross"]
        else:
            source = memory if self.cross else x
            k = self.k_norm(
                self.k_proj(source).reshape(b, -1, self.kv_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            v = (
                self.v_proj(source)
                .reshape(b, -1, self.kv_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            if self.cross and cache is not None:
                cache["cross"] = (k, v)
        if not self.cross:
            kv = cache["self"] if cache is not None else None
            offset = kv.offset if kv is not None else 0
            q = self.rope(q, offset=offset)
            k = self.rope(k, offset=offset)
            if kv is not None:
                k, v = kv.update_and_fetch(k, v)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = self.o_proj(y.transpose(0, 2, 1, 3).reshape(b, t, -1))
        return residual + out if residual is not None else out


class Convolution(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, k = c.hidden_size, c.conv_kernel_size
        self.hidden_size = d
        self.padding = k // 2
        self.pointwise_conv1 = nn.Conv1d(d, 2 * d, 1, bias=c.convolution_bias)
        self.depthwise_conv = nn.Conv1d(
            d, d, k, padding=k // 2, groups=d, bias=c.convolution_bias
        )
        self.norm = nn.BatchNorm(d, eps=1e-5)
        self.pointwise_conv2 = nn.Conv1d(d, d, 1, bias=c.convolution_bias)
        self._fused = False
        self._pw1_w: mx.array | None = None
        self._pw1_b: mx.array | None = None
        self._pw2_w: mx.array | None = None
        self._pw2_b: mx.array | None = None
        self._dw_w: mx.array | None = None
        self._dw_w_kd: mx.array | None = None
        self._bn_scale: mx.array | None = None
        self._bn_bias: mx.array | None = None
        self._nax_quant = False
        self._q_pw1_w: mx.array | None = None
        self._q_pw1_s: mx.array | None = None
        self._q_pw2_w: mx.array | None = None
        self._q_pw2_s: mx.array | None = None
        self._q_bits: int = 16
        self._q_group_size: int = 0
        self._q_act_i8: bool = False

    def fuse(self, *, quant_mode: str = "bf16") -> None:
        if self._fused:
            return
        pw1_w = self.pointwise_conv1.weight[:, 0, :]
        self._pw1_b = self.pointwise_conv1.bias if "bias" in self.pointwise_conv1 else None
        pw2_w = self.pointwise_conv2.weight[:, 0, :]
        self._pw2_b = self.pointwise_conv2.bias if "bias" in self.pointwise_conv2 else None
        self._dw_w = self.depthwise_conv.weight
        self._dw_w_kd = mx.contiguous(self._dw_w[:, :, 0].T)
        bn = self.norm
        inv_std = mx.rsqrt(bn.running_var.astype(mx.float32) + bn.eps)
        scale = bn.weight.astype(mx.float32) * inv_std
        bias = bn.bias.astype(mx.float32) - bn.running_mean.astype(mx.float32) * scale
        if "bias" in self.depthwise_conv:
            bias = self.depthwise_conv.bias.astype(mx.float32) * scale + bias
        self._bn_scale = scale
        self._bn_bias = bias
        del self.pointwise_conv1
        del self.pointwise_conv2
        del self.depthwise_conv
        del self.norm

        conv_mode = (
            "w8"
            if quant_mode == "mixed"
            else ("w8a8" if quant_mode == "mixed_a8" else quant_mode)
        )
        if (
            conv_mode != "bf16"
            and cohere_kernels.has_nax_support()
            and _can_nax_quantize_shape(pw1_w)
            and _can_nax_quantize_shape(pw2_w)
        ):
            self._q_pw1_w, self._q_pw1_s, bits, gs, act_i8 = _quantize_encoder_weight(
                pw1_w, conv_mode
            )
            pw2_mode = "w8" if conv_mode == "w8a8" else conv_mode
            self._q_pw2_w, self._q_pw2_s, _, _, _ = _quantize_encoder_weight(
                pw2_w, pw2_mode
            )
            self._q_bits = bits
            self._q_group_size = gs
            self._q_act_i8 = act_i8
            self._nax_quant = True
        else:
            self._pw1_w = pw1_w
            self._pw2_w = pw2_w
        self._fused = True

    def export_fused_state(self, prefix: str, tensors: dict[str, mx.array]) -> dict:
        if not self._fused:
            return {"fused": False}
        for attr in (
            "_pw1_w",
            "_pw1_b",
            "_pw2_w",
            "_pw2_b",
            "_dw_w",
            "_dw_w_kd",
            "_bn_scale",
            "_bn_bias",
            "_q_pw1_w",
            "_q_pw1_s",
            "_q_pw2_w",
            "_q_pw2_s",
        ):
            arr = getattr(self, attr, None)
            if arr is not None:
                tensors[f"{prefix}.{attr}"] = arr
        return {
            "fused": True,
            "nax_quant": bool(self._nax_quant),
            "q_bits": int(self._q_bits),
            "q_group_size": int(self._q_group_size),
            "q_act_i8": bool(self._q_act_i8),
        }

    def load_fused_state(
        self, prefix: str, tensors: dict[str, mx.array], meta: dict
    ) -> None:
        if not meta.get("fused"):
            return
        for name in ("pointwise_conv1", "pointwise_conv2", "depthwise_conv", "norm"):
            if hasattr(self, name):
                delattr(self, name)
        self._dw_w = tensors[f"{prefix}._dw_w"]
        self._dw_w_kd = tensors[f"{prefix}._dw_w_kd"]
        self._bn_scale = tensors[f"{prefix}._bn_scale"]
        self._bn_bias = tensors[f"{prefix}._bn_bias"]
        self._pw1_b = tensors.get(f"{prefix}._pw1_b")
        self._pw2_b = tensors.get(f"{prefix}._pw2_b")
        if meta.get("nax_quant"):
            self._q_pw1_w = tensors[f"{prefix}._q_pw1_w"]
            self._q_pw1_s = tensors[f"{prefix}._q_pw1_s"]
            self._q_pw2_w = tensors[f"{prefix}._q_pw2_w"]
            self._q_pw2_s = tensors[f"{prefix}._q_pw2_s"]
            self._pw1_w = None
            self._pw2_w = None
            self._q_bits = int(meta["q_bits"])
            self._q_group_size = int(meta["q_group_size"])
            self._q_act_i8 = bool(meta["q_act_i8"])
            self._nax_quant = True
        else:
            self._pw1_w = tensors[f"{prefix}._pw1_w"]
            self._pw2_w = tensors[f"{prefix}._pw2_w"]
            self._nax_quant = False
        self._fused = True

    def __call__(
        self,
        x: mx.array,
        valid: mx.array | None,
        valid_f: mx.array | None = None,
        *,
        lengths: mx.array | None = None,
        residual: mx.array | None = None,
        x_scale: mx.array | None = None,
        out_shape_prefix: tuple[int, ...] | None = None,
        use_metal: bool | None = None,
    ) -> mx.array:
        if self._fused:
            d = self.hidden_size
            if self._nax_quant:
                ab = cohere_kernels.nax_quant_linear(
                    x,
                    self._q_pw1_w,
                    self._q_pw1_s,
                    bits=self._q_bits,
                    group_size=self._q_group_size,
                    act_i8=self._q_act_i8,
                    x_scale=x_scale,
                    out_shape_prefix=out_shape_prefix,
                    bias=self._pw1_b,
                )
            else:
                ab = (
                    mx.addmm(self._pw1_b, x, self._pw1_w.T)
                    if self._pw1_b is not None
                    else x @ self._pw1_w.T
                )
            fused_conv = (
                cohere_kernels.fused_glu_dwconv1d_bn_silu(
                    ab,
                    self._dw_w_kd,
                    self._bn_scale,
                    self._bn_bias,
                    lengths,
                    use_metal=use_metal,
                )
                if lengths is not None and self._dw_w_kd is not None
                else None
            )
            if fused_conv is not None:
                x = fused_conv
            else:
                if valid_f is None and valid is None:
                    x = _GLU_FN(ab[..., :d], ab[..., d:])
                else:
                    mask = valid_f if valid_f is not None else valid[:, :, None].astype(ab.dtype)
                    x = _GLU_MASK_FN(ab[..., :d], ab[..., d:], mask)
                x = mx.conv1d(x, self._dw_w, stride=1, padding=self.padding, groups=d)
                x = _BN_SILU_FN(x, self._bn_scale, self._bn_bias)
            if self._nax_quant:
                return cohere_kernels.nax_quant_linear(
                    x,
                    self._q_pw2_w,
                    self._q_pw2_s,
                    bits=self._q_bits,
                    group_size=self._q_group_size,
                    act_i8=False,
                    bias=self._pw2_b,
                    residual=residual,
                    residual_scale=1.0,
                )
            out = (
                mx.addmm(self._pw2_b, x, self._pw2_w.T)
                if self._pw2_b is not None
                else x @ self._pw2_w.T
            )
            return residual + out if residual is not None else out
        a, b = mx.split(self.pointwise_conv1(x), 2, axis=-1)
        x = a * mx.sigmoid(b)
        if valid is not None:
            x = x * valid[:, :, None].astype(x.dtype)
        out = self.pointwise_conv2(nn.silu(self.norm(self.depthwise_conv(x))))
        return residual + out if residual is not None else out


class Subsampler(nn.Module):
    def __init__(self, c):
        super().__init__()
        k, s, d = (
            c.subsampling_conv_kernel_size,
            c.subsampling_conv_stride,
            c.subsampling_conv_channels,
        )
        self.layers = [nn.Conv2d(1, d, k, stride=s, padding=k // 2), nn.SiLU()]
        count = int(math.log2(c.subsampling_factor))
        for _ in range(count - 1):
            self.layers.extend(
                [
                    nn.Conv2d(d, d, k, stride=s, padding=k // 2, groups=d),
                    nn.Conv2d(d, d, 1),
                    nn.SiLU(),
                ]
            )
        self.linear = nn.Linear(d * (c.num_mel_bins // s**count), c.hidden_size)

    def __call__(
        self,
        x: mx.array,
        lengths: mx.array,
        *,
        valid_len_int: int | None = None,
    ) -> tuple[mx.array, mx.array, int | None]:
        single = x.shape[0] == 1 and valid_len_int is not None
        cur_len = valid_len_int if single else None
        if not single or cur_len < x.shape[1]:
            x = x * (mx.arange(x.shape[1])[None, :] < lengths[:, None])[:, :, None].astype(
                x.dtype
            )
        x = x[:, :, :, None]
        for layer in self.layers:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                stride = layer.stride[0]
                if stride != 1:
                    lengths = (lengths - 1) // stride + 1
                    if single and cur_len is not None:
                        cur_len = (cur_len - 1) // stride + 1
                if not single or (cur_len is not None and cur_len < x.shape[1]):
                    valid = mx.arange(x.shape[1])[None, :] < lengths[:, None]
                    x = x * valid[:, :, None, None].astype(x.dtype)
        # Match PyTorch's channel-major flattening within each time step.
        x = x.transpose(0, 1, 3, 2).reshape(x.shape[0], x.shape[1], -1)
        return self.linear(x), lengths, cur_len


class EncoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.feed_forward1 = FeedForward(c)
        self.feed_forward2 = FeedForward(c)
        self.self_attn = Attention(c, encoder=True)
        self.conv = Convolution(c)
        self._norm_eps = float(c.rms_norm_eps)
        self._fused_rmsnorm_i8 = False
        for name in (
            "norm_feed_forward1",
            "norm_feed_forward2",
            "norm_self_att",
            "norm_conv",
        ):
            setattr(self, name, nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps))

    def fuse(self, *, quant_mode: str = "bf16") -> None:
        self.feed_forward1.fuse(quant_mode=quant_mode)
        self.feed_forward2.fuse(quant_mode=quant_mode)
        self.self_attn.fuse(quant_mode=quant_mode)
        self.conv.fuse(quant_mode=quant_mode)
        self._fused_rmsnorm_i8 = (
            self.feed_forward1._q_act_i8
            and self.self_attn._q_act_i8
            and self.conv._q_act_i8
            and self.feed_forward2._q_act_i8
        )

    def export_fused_state(self, idx: int, tensors: dict[str, mx.array]) -> dict:
        return {
            "ff1": self.feed_forward1.export_fused_state(f"e.{idx}.ff1", tensors),
            "ff2": self.feed_forward2.export_fused_state(f"e.{idx}.ff2", tensors),
            "attn": self.self_attn.export_fused_state(f"e.{idx}.attn", tensors),
            "conv": self.conv.export_fused_state(f"e.{idx}.conv", tensors),
        }

    def load_fused_state(
        self, idx: int, tensors: dict[str, mx.array], meta: dict
    ) -> None:
        self.feed_forward1.load_fused_state(f"e.{idx}.ff1", tensors, meta["ff1"])
        self.feed_forward2.load_fused_state(f"e.{idx}.ff2", tensors, meta["ff2"])
        self.self_attn.load_fused_state(f"e.{idx}.attn", tensors, meta["attn"])
        self.conv.load_fused_state(f"e.{idx}.conv", tensors, meta["conv"])
        self._fused_rmsnorm_i8 = (
            self.feed_forward1._q_act_i8
            and self.self_attn._q_act_i8
            and self.conv._q_act_i8
            and self.feed_forward2._q_act_i8
        )

    def __call__(
        self,
        x: mx.array,
        valid: mx.array | None,
        attn_mask: mx.array | None,
        valid_f: mx.array | None,
        lengths: mx.array | None = None,
        *,
        use_metal: bool | None = None,
    ) -> mx.array:
        if self._fused_rmsnorm_i8 and x.dtype == mx.bfloat16:
            prefix = x.shape[:-1]
            eps = self._norm_eps
            h_q, h_s = cohere_kernels.fused_rms_norm_i8(
                x, self.norm_feed_forward1.weight, eps=eps
            )
            x = self.feed_forward1.forward_residual(
                h_q, x, residual_scale=0.5, x_scale=h_s, out_shape_prefix=prefix
            )
            h_q, h_s = cohere_kernels.fused_rms_norm_i8(
                x, self.norm_self_att.weight, eps=eps
            )
            x = self.self_attn(
                h_q,
                attn_mask,
                residual=x,
                x_scale=h_s,
                out_shape_prefix=prefix,
                use_metal=use_metal,
            )
            h_q, h_s = cohere_kernels.fused_rms_norm_i8(
                x, self.norm_conv.weight, eps=eps
            )
            x = self.conv(
                h_q,
                valid,
                valid_f,
                lengths=lengths,
                residual=x,
                x_scale=h_s,
                out_shape_prefix=prefix,
                use_metal=use_metal,
            )
            h_q, h_s = cohere_kernels.fused_rms_norm_i8(
                x, self.norm_feed_forward2.weight, eps=eps
            )
            return self.feed_forward2.forward_residual(
                h_q, x, residual_scale=0.5, x_scale=h_s, out_shape_prefix=prefix
            )
        x = self.feed_forward1.forward_residual(
            self.norm_feed_forward1(x), x, residual_scale=0.5
        )
        x = self.self_attn(
            self.norm_self_att(x), attn_mask, residual=x, use_metal=use_metal
        )
        x = self.conv(
            self.norm_conv(x),
            valid,
            valid_f,
            lengths=lengths,
            residual=x,
            use_metal=use_metal,
        )
        return self.feed_forward2.forward_residual(
            self.norm_feed_forward2(x), x, residual_scale=0.5
        )


class Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.subsampler = Subsampler(c)
        self.layers = [EncoderLayer(c) for _ in range(c.num_hidden_layers)]
        self.out_norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.quant_mode: str = "bf16"

    def fuse(self, *, quant_mode: str = "bf16", eval_batch_layers: int = 4) -> None:
        eff_mode = resolve_encoder_quant(quant_mode)
        batch_size = max(1, int(eval_batch_layers))
        batch_arrays: list[mx.array] = []
        n_layers = len(self.layers)
        # Fuse and materialize in small layer batches so BF16 source weights and FP32
        # quantization intermediates are released incrementally (cuts load peak RAM by GiBs).
        for idx, layer in enumerate(self.layers):
            layer.fuse(quant_mode=eff_mode)
            for arr in (
                layer.feed_forward1._gate_up_w,
                layer.feed_forward1._gate_up_b,
                layer.feed_forward1._q_gu_w,
                layer.feed_forward1._q_gu_s,
                layer.feed_forward1._q_dn_w,
                layer.feed_forward1._q_dn_s,
                layer.feed_forward1._q_dn_b,
                layer.feed_forward2._gate_up_w,
                layer.feed_forward2._gate_up_b,
                layer.feed_forward2._q_gu_w,
                layer.feed_forward2._q_gu_s,
                layer.feed_forward2._q_dn_w,
                layer.feed_forward2._q_dn_s,
                layer.feed_forward2._q_dn_b,
                layer.self_attn._qkv_w,
                layer.self_attn._rope_inv_freq,
                layer.self_attn._q_qkv_w,
                layer.self_attn._q_qkv_s,
                layer.self_attn._q_o_w,
                layer.self_attn._q_o_s,
                layer.self_attn._q_o_b,
                layer.conv._pw1_w,
                layer.conv._pw1_b,
                layer.conv._pw2_w,
                layer.conv._pw2_b,
                layer.conv._dw_w,
                layer.conv._dw_w_kd,
                layer.conv._bn_scale,
                layer.conv._bn_bias,
                layer.conv._q_pw1_w,
                layer.conv._q_pw1_s,
                layer.conv._q_pw2_w,
                layer.conv._q_pw2_s,
            ):
                if arr is not None:
                    batch_arrays.append(arr)
            if batch_arrays and ((idx + 1) % batch_size == 0 or idx + 1 == n_layers):
                mx.eval(*batch_arrays)
                batch_arrays.clear()
        self.quant_mode = (
            eff_mode
            if self.layers and self.layers[0].feed_forward1._nax_quant
            else "bf16"
        )
        mx.clear_cache()

    def export_fused_state(self, tensors: dict[str, mx.array]) -> dict:
        return {
            "quant_mode": self.quant_mode,
            "layers": [
                layer.export_fused_state(i, tensors)
                for i, layer in enumerate(self.layers)
            ],
        }

    def load_fused_state(self, tensors: dict[str, mx.array], meta: dict) -> None:
        layers_meta = meta["layers"]
        if len(layers_meta) != len(self.layers):
            raise ValueError(
                f"Cached encoder layer count {len(layers_meta)} != {len(self.layers)}"
            )
        for i, (layer, layer_meta) in enumerate(zip(self.layers, layers_meta)):
            layer.load_fused_state(i, tensors, layer_meta)
        self.quant_mode = str(meta["quant_mode"])

    def __call__(
        self,
        features: mx.array,
        lengths: mx.array,
        capture: Sequence[int] = (),
        check: Callable[..., None] | None = None,
        *,
        sync_stride: int | None = None,
        valid_len_int: int | None = None,
        async_flush_layers: Sequence[int] | None = None,
    ) -> tuple[mx.array, mx.array | None, dict[int, mx.array]]:
        if check is not None:
            check()
        x, lengths, out_valid_len = self.subsampler(
            features, lengths, valid_len_int=valid_len_int
        )
        t_len = x.shape[1]
        all_valid = (
            x.shape[0] == 1
            and out_valid_len is not None
            and out_valid_len >= t_len
        )
        valid = (
            None
            if all_valid
            else (mx.arange(t_len)[None, :] < lengths[:, None])
        )
        attn_mask = None if all_valid else valid[:, None, None, :]
        use_metal = cohere_kernels.has_metal_support()
        # Only materialize `valid_f` when falling back to stock MLX conv1d with masked frames.
        use_metal_dwconv = (
            use_metal
            and x.dtype == mx.bfloat16
            and bool(self.layers)
            and self.layers[0].conv._fused
        )
        valid_f = (
            None
            if (use_metal_dwconv or valid is None)
            else valid[:, :, None].astype(x.dtype)
        )
        states: dict[int, mx.array] = {}
        n_layers = len(self.layers)
        # On Stop (`check is None`), flush asynchronously at early + spaced layer indices
        # (`DEFAULT_STOP_ASYNC_FLUSH_LAYERS`) so the GPU wakes within ~0.25 ms and executes
        # in parallel with Python/MLX graph construction (100% bit-exact, zero sync stalls).
        # During background previews (`check is not None`), use double-buffered async
        # checkpoints every `sync_stride` layers for <=1-stride preemption responsiveness.
        if sync_stride is not None and sync_stride > 0:
            eff_stride = int(sync_stride)
        else:
            eff_stride = DEFAULT_PREVIEW_SYNC_STRIDE if n_layers >= 24 else n_layers
        if check is None:
            flush_set = (
                frozenset(async_flush_layers)
                if async_flush_layers is not None
                else (
                    frozenset(DEFAULT_STOP_ASYNC_FLUSH_LAYERS)
                    if n_layers >= 24 and resolve_stop_pipeline()
                    else frozenset()
                )
            )
        else:
            flush_set = frozenset()
        prev_pending: mx.array | None = None
        for i, layer in enumerate(self.layers):
            x = layer(x, valid, attn_mask, valid_f, lengths=lengths, use_metal=use_metal)
            if i in capture:
                states[i] = x
            if check is not None:
                step = i + 1
                if step < n_layers and step % eff_stride == 0:
                    if prev_pending is not None:
                        check(prev_pending, sync=True)
                    else:
                        check()
                    mx.async_eval(x)
                    prev_pending = x
                elif step % 4 == 0:
                    check()
            elif i in flush_set and i + 1 < n_layers:
                mx.async_eval(x)
        if check is not None and prev_pending is not None:
            check(prev_pending, sync=True)
        return self.out_norm(x), valid, states


from . import cohere_decoder


class DecoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn = Attention(c)
        self.encoder_attn = Attention(c, cross=True)
        self.mlp = FeedForward(c)
        for name in ("input_layernorm", "post_attention_layernorm", "final_layernorm"):
            setattr(self, name, nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps))

    def __call__(self, x: mx.array, memory: mx.array, mask, cross_mask, cache) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), mask, cache)
        x = x + self.encoder_attn(
            self.post_attention_layernorm(x), cross_mask, cache, memory
        )
        return x + self.mlp(self.final_layernorm(x))


class Decoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self._config = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = [DecoderLayer(c) for _ in range(c.num_hidden_layers)]
        self.norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.proj = nn.Linear(c.encoder_hidden_size, c.hidden_size, bias=False)
        self._optimized: cohere_decoder.OptimizedDecoderBackend | None = None
        self.decoder_mode: str = "bf16_unfused"

    def optimize(
        self,
        *,
        quantize: bool = True,
        mode: str | None = None,
        tokenizer=None,
    ) -> bool:
        """Fuse decoder projections and apply optional M5 NAX-INT8 / Q8 quantization.

        Keeps `self.proj` in BF16 so encoder bridge projection stays NAX-accelerated.
        Returns True if weights were quantized (INT8/Q8), False for pure BF16.
        """
        if self._optimized is not None:
            return self.decoder_mode in ("nax_i8", "q8")
        resolved = cohere_decoder.resolve_decoder_mode(quantize, mode=mode)
        backend = cohere_decoder.OptimizedDecoderBackend(
            self, self._config, resolved, tokenizer=tokenizer
        )
        # Drop superseded unfused weights so RAM footprint shrinks immediately.
        del self.embed_tokens
        del self.layers
        del self.norm
        self._optimized = backend
        self.decoder_mode = resolved
        mx.eval(backend.parameters())
        return resolved in ("nax_i8", "q8")

    def load_optimized_from_cache(
        self,
        dec_items: list[tuple[str, mx.array]],
        *,
        mode: str,
        tokenizer=None,
    ) -> bool:
        """Instantiate optimized decoder structure and bind pre-quantized cached tensors."""
        backend = cohere_decoder.OptimizedDecoderBackend(
            self, self._config, mode, tokenizer=tokenizer
        )
        backend.load_weights(dec_items, strict=True)
        del self.embed_tokens
        del self.layers
        del self.norm
        self._optimized = backend
        self.decoder_mode = mode
        return mode in ("nax_i8", "q8")

    def __call__(
        self, ids: mx.array, memory: mx.array, valid: mx.array | None, cache
    ) -> mx.array:
        if self._optimized is not None:
            h = self._optimized.forward_hidden(ids, memory, valid, cache)
            return mx.fast.rms_norm(h, self._optimized.norm_w, self._optimized.eps)
        x = self.embed_tokens(ids)
        mask = "causal" if ids.shape[1] > 1 else None
        cross_mask = (
            None
            if cohere_decoder._all_valid_fast(valid)
            else valid[:, None, None, :]
        )
        for layer, state in zip(self.layers, cache):
            x = layer(x, memory, mask, cross_mask, state)
        return self.norm(x)


class BoundaryBlock(nn.Module):
    def __init__(self, d: int, k: int, dilation: int):
        super().__init__()
        self.norm = nn.GroupNorm(1, d, eps=1e-5, pytorch_compatible=True)
        self.conv = nn.Conv1d(d, d, k, padding=dilation * (k // 2), dilation=dilation)
        self.pointwise_conv = nn.Conv1d(d, d, 1)

    def __call__(self, x: mx.array) -> mx.array:
        return x + self.pointwise_conv(nn.gelu(self.conv(self.norm(x))))


class WordBoundaryHead(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        d = c.word_boundary_hidden_size
        self.encoder_projection = nn.Linear(c.encoder_config["hidden_size"], d)
        self.subframe_embeddings = mx.zeros((c.encoder_config["subsampling_factor"], d))
        self.mel_projection = nn.Conv1d(
            c.encoder_config["num_mel_bins"], d, 5, padding=2
        )
        self.blocks = [
            BoundaryBlock(d, c.word_boundary_kernel_size, rate)
            for rate in c.word_boundary_dilations
        ]
        self.classifier = nn.Conv1d(d, 2, 1)

    def __call__(self, states: mx.array, features: mx.array) -> mx.array:
        x = self.encoder_projection(states)[:, :, None, :] + self.subframe_embeddings
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        if x.shape[1] < features.shape[1]:
            x = mx.pad(x, ((0, 0), (0, features.shape[1] - x.shape[1]), (0, 0)))
        x = x[:, : features.shape[1]] + self.mel_projection(features)
        for block in self.blocks:
            x = block(x)
        return self.classifier(x)


class CohereAsrV2Model(nn.Module):
    """MLX implementation of Cohere Transcribe 2 (`cohere_asr_v2`)."""

    def __init__(
        self,
        config: ModelConfig | dict,
        *,
        load_alignment_heads: bool | None = None,
    ):
        super().__init__()
        self.config = (
            ModelConfig.from_dict(config) if isinstance(config, dict) else config
        )
        c = self.config
        self._load_alignment_heads = resolve_load_alignment_heads(load_alignment_heads)
        self.model = {
            "encoder": Encoder(SimpleNamespace(**c.encoder_config)),
            "decoder": Decoder(SimpleNamespace(**c.decoder_config)),
        }
        if not c.tie_word_embeddings:
            self.proj_out = nn.Linear(
                c.decoder_config["hidden_size"], c.vocab_size, bias=False
            )
        if self._load_alignment_heads and c.word_timestamp_layer is not None:
            self.word_timestamp_head = [None] * c.word_timestamp_layer + [
                nn.Conv1d(
                    c.encoder_config["hidden_size"], c.word_timestamp_vocab_size, 1
                )
            ]
        if self._load_alignment_heads and c.word_boundary_layer is not None:
            self.word_boundary_head = WordBoundaryHead(c)
        self._frontend = CohereAudioFrontend(PreprocessorConfig())
        self._stft_window_cached: mx.array = self._frontend._stft_window()
        self._mel_fb_t: mx.array = mx.contiguous(self._frontend.fb.T)
        mx.eval(self._stft_window_cached, self._mel_fb_t)
        self._tokenizer: Tokenizer | None = None
        self._prompt_cache: dict[tuple[str, str], tuple[int, ...]] = {}
        self.decoder_quantized: bool = False
        self.encoder_fused: bool = False
        self.encoder_quant_mode: str = "bf16"
        self.wired_limit_bytes: int = 0
        self.w8a8_cache_hit: bool = False

    def fuse_encoder(self, *, quant_mode: str = "bf16") -> None:
        """Apply in-place encoder fusions and optional M5 NAX weight quantization."""
        if self.encoder_fused:
            return
        self.model["encoder"].fuse(quant_mode=quant_mode)
        self.encoder_fused = True
        self.encoder_quant_mode = self.model["encoder"].quant_mode

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @staticmethod
    def cast_predicate(key: str) -> bool:
        # Keep alignment heads in float32, matching the upstream reference.
        return not key.startswith(("word_boundary_head.", "word_timestamp_head."))

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        expected = dict(tree_flatten(self.parameters()))
        result: dict[str, mx.array] = {}
        for key, value in weights.items():
            if (
                key.startswith("preprocessor.")
                or key.endswith("num_batches_tracked")
                or (key == "proj_out.weight" and self.config.tie_word_embeddings)
            ):
                continue
            if key.startswith("encoder."):
                key = (
                    key.replace(
                        "encoder.pre_encode.conv.", "encoder.subsampler.layers."
                    )
                    .replace("encoder.pre_encode.out.", "encoder.subsampler.linear.")
                    .replace("encoder.final_norm.", "encoder.out_norm.")
                )
                for src, dst in (
                    ("linear_q", "q_proj"),
                    ("linear_k", "k_proj"),
                    ("linear_v", "v_proj"),
                    ("linear_out", "o_proj"),
                ):
                    key = key.replace(f".self_attn.{src}.", f".self_attn.{dst}.")
                key = "model." + key.replace(".conv.batch_norm.", ".conv.norm.")
            elif key.startswith("transf_decoder._decoder."):
                key = key.replace("transf_decoder._decoder.", "model.decoder.")
                for src, dst in (
                    ("embedding.token_embedding", "embed_tokens"),
                    ("encoder_bridge", "proj"),
                    ("final_norm", "norm"),
                    ("self_norm", "input_layernorm"),
                    ("self_attention", "self_attn"),
                    ("cross_norm", "post_attention_layernorm"),
                    ("cross_attention", "encoder_attn"),
                    ("ffn_norm", "final_layernorm"),
                    ("ffn", "mlp"),
                ):
                    key = key.replace(f".{src}.", f".{dst}.")
            elif key.startswith("aux_ctc.heads."):
                if not self._load_alignment_heads:
                    continue
                key = re.sub(
                    r"aux_ctc\.heads\.(\d+)\.net\.1\.", r"word_timestamp_head.\1.", key
                )
            elif key.startswith("aux_ctc.boundary_head."):
                if not self._load_alignment_heads:
                    continue
                key = key.replace("aux_ctc.boundary_head.", "word_boundary_head.")
                for src, dst in (
                    ("enc_proj", "encoder_projection"),
                    ("mel_proj", "mel_projection"),
                    ("pw", "pointwise_conv"),
                    ("out", "classifier"),
                ):
                    key = key.replace(f".{src}.", f".{dst}.")
                if key == "word_boundary_head.sub":
                    key = "word_boundary_head.subframe_embeddings"
            if key in expected and value.shape != expected[key].shape:
                if value.ndim == 3:
                    value = value.transpose(0, 2, 1)
                elif value.ndim == 4:
                    value = value.transpose(0, 2, 3, 1)
            result[key] = (
                value.astype(mx.float32) if not self.cast_predicate(key) else value
            )
        return result

    @classmethod
    def post_load_hook(cls, model: CohereAsrV2Model, model_path: Path) -> CohereAsrV2Model:
        model._tokenizer = Tokenizer.from_file(str(Path(model_path) / "tokenizer.json"))
        proc_path = Path(model_path) / "processor_config.json"
        if proc_path.is_file():
            settings = json.loads(proc_path.read_text(encoding="utf-8")).get(
                "feature_extractor", {}
            )
            model._frontend.config.dither = settings.get("dither", 1e-5)
        model._prompt_cache.clear()
        return model

    def make_cache(self) -> list[dict]:
        decoder = self.model["decoder"]
        n_layers = (
            decoder._optimized.n_layers
            if decoder._optimized is not None
            else len(decoder.layers)
        )
        return cohere_decoder.make_cache(n_layers)

    def prompt_tokens(
        self, language: str = "en", transcript_mode: str = "verbatim"
    ) -> list[int]:
        lang = resolve_language(language)
        if transcript_mode not in SUPPORTED_MODES:
            raise ValueError(
                f"transcript_mode must be one of {SUPPORTED_MODES}, got {transcript_mode!r}"
            )
        key = (lang, transcript_mode)
        cached = self._prompt_cache.get(key)
        if cached is not None:
            return list(cached)
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer is not loaded")
        lang_tag = "unklang" if lang == "auto" else lang
        prompt = f"<|startofcontext|><|startoftranscript|><|pnc|><|{transcript_mode}|><|{lang_tag}|>"
        ids = tuple(
            [self.config.decoder_start_token_id]
            + self._tokenizer.encode(prompt, add_special_tokens=False).ids
        )
        self._prompt_cache[key] = ids
        return list(ids)

    def decode_text(self, token_ids: Sequence[int]) -> str:
        if not token_ids:
            return ""
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer is not loaded")
        return self._tokenizer.decode(list(token_ids), skip_special_tokens=True).strip()

    def _token_budget(self, prompt_ids: Sequence[int], max_tokens: int) -> int:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        max_pos = self.config.decoder_config.get("max_position_embeddings", 4096)
        return max(0, min(max_tokens, max_pos - len(prompt_ids)))

    def _encoder_dtype(self) -> mx.Dtype:
        return self.model["encoder"].subsampler.layers[0].weight.dtype

    def _extract_features_fast(self, waveform: mx.array) -> tuple[mx.array, mx.array, int]:
        """Exact single-utterance log-mel frontend reusing cached STFT window and transposed filterbank."""
        fe = self._frontend
        cfg = fe.config
        if waveform.ndim != 1:
            features, lengths = fe([waveform])
            return features, lengths, int(lengths[0].item())

        x = waveform
        if cfg.dither > 0:
            key = mx.random.key(x.shape[0])
            noise = mx.random.normal(shape=x.shape, key=key, dtype=mx.float32)
            x = x + cfg.dither * noise
        if cfg.preemph > 0 and x.shape[0] > 1:
            x = mx.concatenate([x[:1], x[1:] - cfg.preemph * x[:-1]], axis=0)

        n_fft = cfg.n_fft
        hop = cfg.hop_length
        half_fft = n_fft // 2
        x_pad = mx.pad(x, [(half_fft, half_fft)])
        num_frames = 1 + (x_pad.shape[0] - n_fft) // hop
        frames = mx.as_strided(x_pad, shape=(num_frames, n_fft), strides=(hop, 1))
        spec = mx.fft.rfft(frames * self._stft_window_cached)
        power = mx.square(mx.abs(spec)).astype(mx.float32)
        mel = power @ self._mel_fb_t  # [num_frames, num_mel_bins] with zero transposes
        if cfg.log:
            mel = mx.log(mel + cfg.log_zero_guard_value)

        seq_len = min(max(waveform.shape[0] // hop, 0), mel.shape[0])
        if cfg.pad_to == 0 and cfg.pad_value == 0.0 and seq_len > 0 and seq_len < mel.shape[0]:
            # Trim trailing zero-padded STFT frame(s): Conv2d(padding=1) zero-pads identically
            # to `pad_value=0.0`, while keeping `seq_len % 8 == 0` clips `all_valid=True` with
            # zero wasted encoder frame and mask-free SDPA across all 48+8 layers.
            mel = mel[:seq_len]

        if cfg.normalize == "per_feature" and seq_len > 0:
            valid = mel[:seq_len] if seq_len < mel.shape[0] else mel
            mean = mx.mean(valid, axis=0, keepdims=True)
            if seq_len > 1:
                var = mx.sum((valid - mean) ** 2, axis=0, keepdims=True) / (seq_len - 1)
            else:
                var = mx.zeros_like(mean)
            mel = (mel - mean) / (mx.sqrt(var) + 1e-5)

        if seq_len < mel.shape[0]:
            valid_mask = mx.arange(mel.shape[0])[:, None] < seq_len
            mel = mx.where(valid_mask, mel, cfg.pad_value)

        if cfg.pad_to > 0 and mel.shape[0] % cfg.pad_to != 0:
            pad_frames = cfg.pad_to - (mel.shape[0] % cfg.pad_to)
            mel = mx.pad(
                mel,
                ((0, pad_frames), (0, 0)),
                constant_values=cfg.pad_value,
            )
        return mel[None, :, :], mx.array([seq_len], dtype=mx.int32), seq_len

    def encode(
        self,
        audio_16k: np.ndarray | mx.array,
        *,
        check: Callable[..., None] | None = None,
        sync_stride: int | None = None,
        sync: bool = True,
    ) -> tuple[mx.array, mx.array | None]:
        """Run log-mel frontend + 48L FastConformer encoder + decoder bridge projection.

        When `sync=False`, skips the trailing `mx.eval(memory)` barrier so an immediately
        following `verify_and_continue` or `decode_greedy` call merges seamlessly into the
        same Metal command stream with zero CPU-GPU stall.
        """
        if check is not None:
            check()
        waveform = (
            audio_16k.astype(mx.float32)
            if isinstance(audio_16k, mx.array)
            else mx.array(audio_16k, dtype=mx.float32)
        )
        if waveform.size == 0:
            hidden = self.config.decoder_config["hidden_size"]
            return (
                mx.zeros((1, 0, hidden), dtype=self._encoder_dtype()),
                None,
            )
        features, lengths, seq_len_int = self._extract_features_fast(waveform)
        features = features.astype(self._encoder_dtype())
        encoded, valid, _ = self.model["encoder"](
            features,
            lengths,
            check=check,
            sync_stride=sync_stride,
            valid_len_int=seq_len_int,
        )
        memory = self.model["decoder"].proj(encoded)
        if sync:
            if valid is None:
                mx.eval(memory)
            else:
                mx.eval(memory, valid)
        return memory, valid

    def decode(
        self,
        ids: mx.array,
        memory: mx.array,
        valid: mx.array | None,
        cache: list[dict],
        *,
        start_pos: int = 0,
    ) -> mx.array:
        decoder = self.model["decoder"]
        if decoder._optimized is not None:
            h = decoder._optimized.forward_hidden(ids, memory, valid, cache)
            return decoder._optimized.project_logits(
                h,
                self.config.tie_word_embeddings,
                None if self.config.tie_word_embeddings else self.proj_out,
                start_pos=start_pos,
            )
        x = decoder(ids, memory, valid, cache)
        if start_pos != 0:
            x = x[:, start_pos:]
        return (
            decoder.embed_tokens.as_linear(x)
            if self.config.tie_word_embeddings
            else self.proj_out(x)
        )

    def _continue_greedy(
        self,
        accepted: list[int],
        seed_tok_id: int,
        remaining: int,
        memory: mx.array,
        valid: mx.array | None,
        cache: list[dict],
        *,
        check: Callable[..., None] | None = None,
    ) -> list[int]:
        """Async-pipelined greedy decode starting from `seed_tok_id` (not yet in KV cache)."""
        decoder = self.model["decoder"]
        bias = self._vocabulary_bias()
        if decoder._optimized is not None:
            accepted, _ = decoder._optimized.step_greedy_loop(
                accepted,
                seed_tok_id,
                remaining,
                memory,
                valid,
                cache,
                eos_id=self.config.eos_token_id,
                tie_word_embeddings=self.config.tie_word_embeddings,
                proj_out=None if self.config.tie_word_embeddings else self.proj_out,
                all_valid=cohere_decoder._all_valid_fast(valid),
                check=check,
                bias=bias,
            )
            return accepted
        if remaining <= 0:
            return accepted
        eos_id = self.config.eos_token_id
        if bias is not None:
            return self._continue_greedy_biased(
                accepted, seed_tok_id, remaining, memory, valid, cache, bias, check=check
            )
        if check is not None:
            check()
        logits = self.decode(mx.array([[seed_tok_id]], dtype=mx.int32), memory, valid, cache)
        next_tok = mx.argmax(logits[:, -1], axis=-1)
        mx.async_eval(next_tok)
        for step in range(remaining):
            if check is not None:
                check()
            if step + 1 < remaining:
                next_logits = self.decode(next_tok[:, None], memory, valid, cache)
                after_tok = mx.argmax(next_logits[:, -1], axis=-1)
                mx.async_eval(after_tok)
            tok = int(next_tok.item())
            if tok == eos_id:
                break
            accepted.append(tok)
            if step + 1 < remaining:
                next_tok = after_tok
        return accepted

    def _vocabulary_bias(self) -> vocabulary.VocabularyBias | None:
        """Personal-vocabulary bias, or `None` (one `os.stat`) when there is none."""
        return vocabulary.get_bias(self._tokenizer)

    def _continue_greedy_biased(
        self,
        accepted: list[int],
        seed_tok_id: int,
        remaining: int,
        memory: mx.array,
        valid: mx.array | None,
        cache: list[dict],
        bias: vocabulary.VocabularyBias,
        *,
        check: Callable[..., None] | None = None,
    ) -> list[int]:
        """Synchronous greedy continuation (unfused decoder) under personal-vocabulary bias."""
        eos_id = self.config.eos_token_id
        state = bias.state_after(accepted)
        cur = seed_tok_id
        for _ in range(remaining):
            if check is not None:
                check()
            logits = self.decode(mx.array([[cur]], dtype=mx.int32), memory, valid, cache)
            tok = bias.argmax_token(logits[:, -1], state)
            if tok == eos_id:
                break
            accepted.append(tok)
            state = bias.step(state, tok)
            cur = tok
        return accepted

    def decode_greedy(
        self,
        memory: mx.array,
        valid: mx.array | None,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 1024,
        check: Callable[..., None] | None = None,
    ) -> list[int]:
        """Async-pipelined greedy decoding from scratch."""
        decoder = self.model["decoder"]
        if decoder._optimized is not None:
            return cohere_decoder.decode_greedy_optimized(
                self,
                decoder._optimized,
                memory,
                valid,
                prompt_ids,
                max_tokens=max_tokens,
                check=check,
            )
        if memory.shape[1] == 0:
            return []
        budget = self._token_budget(prompt_ids, max_tokens)
        if budget <= 0:
            return []
        if check is not None:
            check()
        eos_id = self.config.eos_token_id
        cache = self.make_cache()
        ids = mx.array([list(prompt_ids)], dtype=mx.int32)
        logits = self.decode(ids, memory, valid, cache, start_pos=-1)
        bias = self._vocabulary_bias()
        if bias is not None:
            first_tok = bias.argmax_token(logits[:, -1], 0)
            if first_tok == eos_id:
                return []
            accepted = [first_tok]
            if budget <= 1:
                return accepted
            return self._continue_greedy_biased(
                accepted, first_tok, budget - 1, memory, valid, cache, bias, check=check
            )
        next_tok = mx.argmax(logits[:, -1], axis=-1)
        mx.async_eval(next_tok)
        tokens: list[int] = []
        for step in range(budget):
            if check is not None:
                check()
            if step + 1 < budget:
                next_logits = self.decode(next_tok[:, None], memory, valid, cache)
                after_tok = mx.argmax(next_logits[:, -1], axis=-1)
                mx.async_eval(after_tok)
            tok = int(next_tok.item())
            if tok == eos_id:
                break
            tokens.append(tok)
            if step + 1 < budget:
                next_tok = after_tok
        return tokens

    def verify_and_continue(
        self,
        memory: mx.array,
        valid: mx.array | None,
        prompt_ids: Sequence[int],
        draft_token_ids: Sequence[int],
        *,
        max_tokens: int = 1024,
        older: Sequence[Sequence[int]] = (),
        verification: Verification | None = None,
        check: Callable[..., None] | None = None,
    ) -> list[int]:
        """1-pass parallel teacher-forced verification of `draft_token_ids` against `memory`.

        Runs a single causal forward pass through the 8-layer decoder over
        `prompt_ids + draft_token_ids`, retains the longest exact matching prefix KV cache
        (trimming divergent draft positions while preserving cross-attention KV cache),
        and repairs mid-sentence suffix edits via mathematically exact parallel re-verification
        before greedily decoding any remaining tail tokens.
        """
        decoder = self.model["decoder"]
        if decoder._optimized is not None:
            return cohere_decoder.verify_and_continue_optimized(
                self,
                decoder._optimized,
                memory,
                valid,
                prompt_ids,
                draft_token_ids,
                max_tokens=max_tokens,
                older=older,
                verification=verification,
                check=check,
            )
        if memory.shape[1] == 0:
            return []
        budget = self._token_budget(prompt_ids, max_tokens)
        if budget <= 0:
            return []
        draft = [int(t) for t in draft_token_ids[:budget]]
        if not draft:
            return self.decode_greedy(
                memory, valid, prompt_ids, max_tokens=max_tokens, check=check
            )
        if check is not None:
            check()

        prompt = [int(t) for t in prompt_ids]
        prompt_len = len(prompt)
        draft_len = len(draft)
        eos_id = self.config.eos_token_id

        cache = self.make_cache()
        full_ids = mx.array([prompt + draft], dtype=mx.int32)
        logits = self.decode(full_ids, memory, valid, cache, start_pos=prompt_len - 1)
        bias = self._vocabulary_bias()
        if bias is None:
            preds = mx.argmax(logits[0], axis=-1).tolist()
        else:
            preds = bias.argmax_rows(logits[0], bias.states_along(draft))
        if check is not None:
            check()

        matched = 0
        while (
            matched < draft_len
            and preds[matched] == draft[matched]
            and draft[matched] != eos_id
        ):
            matched += 1

        if matched < draft_len:
            accepted = draft[:matched]
            next_tok_id = int(preds[matched])
            if next_tok_id == eos_id:
                return accepted
            accepted.append(next_tok_id)
            if len(accepted) >= budget:
                return accepted
            trim_n = draft_len - matched
            for layer_cache in cache:
                layer_cache["self"].trim(trim_n)
        else:
            accepted = list(draft)
            if len(accepted) >= budget:
                return accepted
            next_tok_id = int(preds[draft_len])
            if next_tok_id == eos_id:
                return accepted
            accepted.append(next_tok_id)
            if len(accepted) >= budget:
                return accepted

        remaining = budget - len(accepted)
        return self._continue_greedy(
            accepted, next_tok_id, remaining, memory, valid, cache, check=check
        )


Model = CohereAsrV2Model


def load_source_weights(model_path: Path) -> dict[str, mx.array]:
    """Load `model*.safetensors` weights (explicitly ignoring `fp8_scales.safetensors`)."""
    files = sorted(Path(model_path).glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No model*.safetensors found in {model_path}")
    weights: dict[str, mx.array] = {}
    for path in files:
        weights.update(mx.load(str(path)))
    return weights


def _compute_w8a8_cache_key(
    model_path: Path,
    *,
    encoder_quant: str,
    decoder_mode: str,
    load_alignment_heads: bool,
) -> str:
    """Compute a content-hashed cache key for pre-quantized fused encoder+decoder weights."""
    h = hashlib.sha256()
    h.update(f"nemo-cohere-v2-quant-cache:v{W8A8_CACHE_FORMAT_VERSION}\0".encode("utf-8"))
    h.update(f"{model_path.resolve()}\0".encode("utf-8"))
    h.update(f"{encoder_quant}\0{decoder_mode}\0{int(load_alignment_heads)}\0".encode("utf-8"))
    cfg_path = model_path / "config.json"
    st_cfg = cfg_path.stat()
    h.update(f"config.json:{st_cfg.st_size}:{st_cfg.st_mtime_ns}\0".encode("utf-8"))
    shard_paths = sorted(model_path.glob("model*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No model*.safetensors found in {model_path}")
    for path in shard_paths:
        st = path.stat()
        h.update(f"{path.name}:{st.st_size}:{st.st_mtime_ns}\0".encode("utf-8"))
    # Include engine quantization module bytes so any kernel/layout change invalidates safely.
    pkg_dir = Path(__file__).resolve().parent
    for fname in ("cohere_v2.py", "cohere_kernels.py", "cohere_decoder.py"):
        src = pkg_dir / fname
        try:
            h.update(fname.encode("utf-8"))
            h.update(b"\0")
            h.update(src.read_bytes())
            h.update(b"\0")
        except OSError:
            pass
    return h.hexdigest()[:24]


def _prune_w8a8_cache_dir(cache_dir: Path, *, keep_name: str) -> None:
    """Keep cache directory bounded to `MAX_W8A8_CACHE_ENTRIES` and reap stale temp files."""
    now = time.time()
    entries: list[tuple[float, Path]] = []
    try:
        items = list(cache_dir.iterdir())
    except OSError:
        return
    for item in items:
        name = item.name
        if name.startswith(".tmp-") and name.endswith(".safetensors"):
            try:
                if now - item.stat().st_mtime > 120.0:
                    item.unlink(missing_ok=True)
            except OSError:
                pass
            continue
        if not name.endswith(".safetensors") or name.startswith("."):
            continue
        if name == keep_name:
            continue
        try:
            entries.append((item.stat().st_mtime, item))
        except OSError:
            pass
    entries.sort(key=lambda pair: pair[0], reverse=True)
    max_others = max(0, MAX_W8A8_CACHE_ENTRIES - 1)
    for _, stale in entries[max_others:]:
        try:
            stale.unlink(missing_ok=True)
        except OSError:
            pass


def _save_w8a8_cache(
    cache_dir: Path,
    cache_key: str,
    model: CohereAsrV2Model,
    *,
    encoder_quant: str,
    decoder_mode: str,
    load_alignment_heads: bool,
) -> bool:
    """Atomically persist fused & quantized encoder+decoder weights to local cache."""
    decoder = model.model["decoder"]
    if not model.encoder_fused or decoder._optimized is None:
        return False
    tmp_path: Path | None = None
    try:
        created_dir = not cache_dir.exists()
        cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if created_dir:
            try:
                os.chmod(cache_dir, 0o700)
            except OSError:
                pass
        if not os.access(cache_dir, os.W_OK | os.X_OK):
            return False

        tensors: dict[str, mx.array] = {}
        for key, arr in tree_flatten(model.parameters()):
            tensors[f"p.{key}"] = arr
        enc_meta = model.model["encoder"].export_fused_state(tensors)
        for key, arr in tree_flatten(decoder._optimized.parameters()):
            tensors[f"d.{key}"] = arr

        metadata = {
            "format_version": str(W8A8_CACHE_FORMAT_VERSION),
            "cache_key": cache_key,
            "encoder_quant": encoder_quant,
            "decoder_mode": decoder_mode,
            "load_alignment_heads": "1" if load_alignment_heads else "0",
            "tensor_count": str(len(tensors)),
            "encoder_meta": json.dumps(enc_meta, separators=(",", ":")),
        }

        final_path = cache_dir / f"{cache_key}.safetensors"
        tmp_path = cache_dir / f".tmp-{os.getpid()}-{cache_key}.safetensors"
        mx.save_safetensors(str(tmp_path), tensors, metadata=metadata)
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, final_path)
        tmp_path = None
        _prune_w8a8_cache_dir(cache_dir, keep_name=final_path.name)
        return True
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return False


def _try_load_w8a8_cache(
    cache_path: Path,
    cache_key: str,
    model_path: Path,
    cfg: ModelConfig,
    *,
    wired_bytes: int,
    encoder_quant: str,
    decoder_mode: str,
    load_alignment_heads: bool,
) -> CohereAsrV2Model | None:
    """Load pre-quantized model from local disk cache; return None on any mismatch or error."""
    if not cache_path.is_file():
        return None
    try:
        loaded = mx.load(str(cache_path), return_metadata=True)
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            return None
        cached, meta = loaded
        if not isinstance(cached, dict) or not isinstance(meta, dict):
            return None
        if (
            meta.get("format_version") != str(W8A8_CACHE_FORMAT_VERSION)
            or meta.get("cache_key") != cache_key
            or meta.get("encoder_quant") != encoder_quant
            or meta.get("decoder_mode") != decoder_mode
            or meta.get("load_alignment_heads") != ("1" if load_alignment_heads else "0")
            or int(meta.get("tensor_count", "-1")) != len(cached)
        ):
            return None
        enc_meta = json.loads(meta["encoder_meta"])

        p_items: list[tuple[str, mx.array]] = []
        e_tensors: dict[str, mx.array] = {}
        d_items: list[tuple[str, mx.array]] = []
        for k, v in cached.items():
            if k.startswith("p."):
                p_items.append((k[2:], v))
            elif k.startswith("e."):
                e_tensors[k] = v
            elif k.startswith("d."):
                d_items.append((k[2:], v))
            else:
                return None

        model = CohereAsrV2Model(cfg, load_alignment_heads=load_alignment_heads)
        model.wired_limit_bytes = wired_bytes
        CohereAsrV2Model.post_load_hook(model, model_path)

        model.model["encoder"].load_fused_state(e_tensors, enc_meta)
        model.encoder_fused = True
        model.encoder_quant_mode = model.model["encoder"].quant_mode

        model.decoder_quantized = model.model["decoder"].load_optimized_from_cache(
            d_items,
            mode=decoder_mode,
            tokenizer=model._tokenizer,
        )
        model.load_weights(p_items, strict=True)
        model.eval()

        # Materialize all pre-quantized tensors into unified/wired GPU memory up front
        # so Dictation #1 never pays lazy mmap page-fault latency.
        mx.eval(*cached.values())
        mx.clear_cache()
        model.w8a8_cache_hit = True
        return model
    except Exception:
        return None


def load_model(
    model_path: Path,
    *,
    decoder_q8: bool | None = None,
    fuse_encoder: bool = True,
    encoder_quant: str | None = None,
    load_alignment_heads: bool | None = None,
    cache_limit_mb: int = DEFAULT_CACHE_LIMIT_MB,
    wired_limit_mb: int | None = None,
    disk_cache: bool | None = None,
    cache_dir: Path | str | None = None,
) -> CohereAsrV2Model:
    """Load Cohere Transcribe 2 with strict weight checking, wired residency, and optional quant."""
    model_path = Path(model_path)
    eff_encoder_quant = resolve_encoder_quant(encoder_quant) if fuse_encoder else "bf16"
    eff_decoder_q8 = resolve_decoder_q8(decoder_q8)
    eff_decoder_mode = cohere_decoder.resolve_decoder_mode(eff_decoder_q8)
    eff_load_heads = resolve_load_alignment_heads(load_alignment_heads)
    wired_bytes = _configure_metal_memory(
        cache_limit_mb=cache_limit_mb,
        wired_limit_mb=wired_limit_mb,
        encoder_quant=eff_encoder_quant,
    )

    cfg = ModelConfig.from_dict(
        json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    )

    use_disk_cache = (
        resolve_w8a8_disk_cache(disk_cache)
        and fuse_encoder
        and eff_encoder_quant != "bf16"
    )
    resolved_cache_dir: Path | None = None
    cache_key: str | None = None
    if use_disk_cache:
        try:
            resolved_cache_dir = resolve_w8a8_cache_dir(cache_dir)
            cache_key = _compute_w8a8_cache_key(
                model_path,
                encoder_quant=eff_encoder_quant,
                decoder_mode=eff_decoder_mode,
                load_alignment_heads=eff_load_heads,
            )
            cached_model = _try_load_w8a8_cache(
                resolved_cache_dir / f"{cache_key}.safetensors",
                cache_key,
                model_path,
                cfg,
                wired_bytes=wired_bytes,
                encoder_quant=eff_encoder_quant,
                decoder_mode=eff_decoder_mode,
                load_alignment_heads=eff_load_heads,
            )
            if cached_model is not None:
                return cached_model
        except Exception:
            resolved_cache_dir = None
            cache_key = None

    model = CohereAsrV2Model(cfg, load_alignment_heads=eff_load_heads)
    model.wired_limit_bytes = wired_bytes
    raw_weights = load_source_weights(model_path)
    weights = model.sanitize(raw_weights)
    del raw_weights
    model.load_weights(list(weights.items()), strict=True)
    del weights
    CohereAsrV2Model.post_load_hook(model, model_path)
    model.eval()

    if fuse_encoder:
        model.fuse_encoder(quant_mode=eff_encoder_quant)

    mx.eval(model.parameters())

    model.decoder_quantized = model.model["decoder"].optimize(
        quantize=eff_decoder_q8,
        mode=eff_decoder_mode,
        tokenizer=model._tokenizer,
    )

    mx.clear_cache()

    if (
        use_disk_cache
        and resolved_cache_dir is not None
        and cache_key is not None
        and model.encoder_quant_mode == eff_encoder_quant
    ):
        _save_w8a8_cache(
            resolved_cache_dir,
            cache_key,
            model,
            encoder_quant=eff_encoder_quant,
            decoder_mode=eff_decoder_mode,
            load_alignment_heads=eff_load_heads,
        )

    return model
