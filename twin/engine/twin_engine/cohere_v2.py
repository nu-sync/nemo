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

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer

from mlx_audio.lm.models.cache import KVCache
from mlx_audio.stt.models.cohere_asr.audio import CohereAudioFrontend
from mlx_audio.stt.models.cohere_asr.config import PreprocessorConfig

SAMPLE_RATE = 16_000
DEFAULT_CACHE_LIMIT_MB = 512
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
_GLU_MASK_FN = mx.compile(lambda a, b, m: (a * mx.sigmoid(b)) * m, shapeless=True)
_RES_HALF_FN = mx.compile(lambda x, y: x + 0.5 * y, shapeless=True)
_BN_SILU_FN = mx.compile(
    lambda x, s, b: nn.silu((x.astype(mx.float32) * s + b).astype(x.dtype)),
    shapeless=True,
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

    def fuse(self) -> None:
        if self._fused or not isinstance(self.gate_proj, nn.Linear):
            return
        self._gate_up_w = mx.concatenate(
            [self.gate_proj.weight, self.up_proj.weight], axis=0
        )
        if "bias" in self.gate_proj and "bias" in self.up_proj:
            self._gate_up_b = mx.concatenate(
                [self.gate_proj.bias, self.up_proj.bias], axis=0
            )
        del self.gate_proj
        del self.up_proj
        self._fused = True

    def __call__(self, x: mx.array) -> mx.array:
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
        if not cross:
            self.rope = nn.RoPE(
                self.head_dim,
                traditional=False,
                base=c.rope_parameters["rope_theta"],
            )
        self._fused = False
        self._qkv_w: mx.array | None = None
        self._q_dim = self.heads * self.head_dim
        self._kv_dim = self.kv_heads * self.head_dim

    def fuse(self) -> None:
        if (
            self._fused
            or not self.encoder
            or self.cross
            or not isinstance(self.q_proj, nn.Linear)
            or "bias" in self.q_proj
        ):
            return
        self._qkv_w = mx.concatenate(
            [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], axis=0
        )
        del self.q_proj
        del self.k_proj
        del self.v_proj
        self._fused = True

    def __call__(self, x: mx.array, mask=None, cache=None, memory=None) -> mx.array:
        b, t, _ = x.shape
        if self._fused:
            qkv = x @ self._qkv_w.T
            qd = self._q_dim
            kvd = self._kv_dim
            q = self.q_norm(
                qkv[..., :qd].reshape(b, t, self.heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            k = self.k_norm(
                qkv[..., qd : qd + kvd].reshape(b, t, self.kv_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            v = qkv[..., qd + kvd :].reshape(b, t, self.kv_heads, self.head_dim).transpose(
                0, 2, 1, 3
            )
            q = self.rope(q)
            k = self.rope(k)
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            return self.o_proj(y.transpose(0, 2, 1, 3).reshape(b, t, -1))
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
        return self.o_proj(y.transpose(0, 2, 1, 3).reshape(b, t, -1))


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
        self._bn_scale: mx.array | None = None
        self._bn_bias: mx.array | None = None

    def fuse(self) -> None:
        if self._fused:
            return
        self._pw1_w = self.pointwise_conv1.weight[:, 0, :]
        self._pw1_b = self.pointwise_conv1.bias if "bias" in self.pointwise_conv1 else None
        self._pw2_w = self.pointwise_conv2.weight[:, 0, :]
        self._pw2_b = self.pointwise_conv2.bias if "bias" in self.pointwise_conv2 else None
        self._dw_w = self.depthwise_conv.weight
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
        self._fused = True

    def __call__(
        self, x: mx.array, valid: mx.array, valid_f: mx.array | None = None
    ) -> mx.array:
        if self._fused:
            d = self.hidden_size
            ab = (
                mx.addmm(self._pw1_b, x, self._pw1_w.T)
                if self._pw1_b is not None
                else x @ self._pw1_w.T
            )
            mask = valid_f if valid_f is not None else valid[:, :, None].astype(ab.dtype)
            x = _GLU_MASK_FN(ab[..., :d], ab[..., d:], mask)
            x = mx.conv1d(x, self._dw_w, stride=1, padding=self.padding, groups=d)
            x = _BN_SILU_FN(x, self._bn_scale, self._bn_bias)
            return (
                mx.addmm(self._pw2_b, x, self._pw2_w.T)
                if self._pw2_b is not None
                else x @ self._pw2_w.T
            )
        a, b = mx.split(self.pointwise_conv1(x), 2, axis=-1)
        x = a * mx.sigmoid(b)
        x = x * valid[:, :, None].astype(x.dtype)
        return self.pointwise_conv2(nn.silu(self.norm(self.depthwise_conv(x))))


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

    def __call__(self, x: mx.array, lengths: mx.array) -> tuple[mx.array, mx.array]:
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
                valid = mx.arange(x.shape[1])[None, :] < lengths[:, None]
                x = x * valid[:, :, None, None].astype(x.dtype)
        # Match PyTorch's channel-major flattening within each time step.
        x = x.transpose(0, 1, 3, 2).reshape(x.shape[0], x.shape[1], -1)
        return self.linear(x), lengths


class EncoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.feed_forward1 = FeedForward(c)
        self.feed_forward2 = FeedForward(c)
        self.self_attn = Attention(c, encoder=True)
        self.conv = Convolution(c)
        for name in (
            "norm_feed_forward1",
            "norm_feed_forward2",
            "norm_self_att",
            "norm_conv",
        ):
            setattr(self, name, nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps))

    def fuse(self) -> None:
        self.feed_forward1.fuse()
        self.feed_forward2.fuse()
        self.self_attn.fuse()
        self.conv.fuse()

    def __call__(
        self,
        x: mx.array,
        valid: mx.array,
        attn_mask: mx.array,
        valid_f: mx.array,
    ) -> mx.array:
        x = _RES_HALF_FN(x, self.feed_forward1(self.norm_feed_forward1(x)))
        x = x + self.self_attn(self.norm_self_att(x), attn_mask)
        x = x + self.conv(self.norm_conv(x), valid, valid_f)
        return _RES_HALF_FN(x, self.feed_forward2(self.norm_feed_forward2(x)))


class Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.subsampler = Subsampler(c)
        self.layers = [EncoderLayer(c) for _ in range(c.num_hidden_layers)]
        self.out_norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def fuse(self) -> None:
        arrays: list[mx.array] = []
        for layer in self.layers:
            layer.fuse()
            for arr in (
                layer.feed_forward1._gate_up_w,
                layer.feed_forward1._gate_up_b,
                layer.feed_forward2._gate_up_w,
                layer.feed_forward2._gate_up_b,
                layer.self_attn._qkv_w,
                layer.conv._pw1_w,
                layer.conv._pw1_b,
                layer.conv._pw2_w,
                layer.conv._pw2_b,
                layer.conv._dw_w,
                layer.conv._bn_scale,
                layer.conv._bn_bias,
            ):
                if arr is not None:
                    arrays.append(arr)
        if arrays:
            mx.eval(*arrays)

    def __call__(
        self,
        features: mx.array,
        lengths: mx.array,
        capture: Sequence[int] = (),
        check: Callable[..., None] | None = None,
    ) -> tuple[mx.array, mx.array, dict[int, mx.array]]:
        if check is not None:
            check()
        x, lengths = self.subsampler(features, lengths)
        valid = mx.arange(x.shape[1])[None, :] < lengths[:, None]
        attn_mask = valid[:, None, None, :]
        valid_f = valid[:, :, None].astype(x.dtype)
        states: dict[int, mx.array] = {}
        n_layers = len(self.layers)
        # Single-graph execution on Stop (`check is None`); cooperative checkpoints
        # every 12 layers during background previews to cap Stop preemption wait.
        sync_stride = max(12, n_layers // 4) if n_layers >= 24 else n_layers
        for i, layer in enumerate(self.layers):
            x = layer(x, valid, attn_mask, valid_f)
            if i in capture:
                states[i] = x
            if check is not None:
                step = i + 1
                if step < n_layers and step % sync_stride == 0:
                    check(x, sync=True)
                elif step % 4 == 0:
                    check()
        return self.out_norm(x), valid, states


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
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = [DecoderLayer(c) for _ in range(c.num_hidden_layers)]
        self.norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.proj = nn.Linear(c.encoder_hidden_size, c.hidden_size, bias=False)

    def __call__(self, ids: mx.array, memory: mx.array, valid: mx.array, cache) -> mx.array:
        x = self.embed_tokens(ids)
        mask = "causal" if ids.shape[1] > 1 else None
        cross_mask = valid[:, None, None, :]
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

    def __init__(self, config: ModelConfig | dict):
        super().__init__()
        self.config = (
            ModelConfig.from_dict(config) if isinstance(config, dict) else config
        )
        c = self.config
        self.model = {
            "encoder": Encoder(SimpleNamespace(**c.encoder_config)),
            "decoder": Decoder(SimpleNamespace(**c.decoder_config)),
        }
        if not c.tie_word_embeddings:
            self.proj_out = nn.Linear(
                c.decoder_config["hidden_size"], c.vocab_size, bias=False
            )
        if c.word_timestamp_layer is not None:
            self.word_timestamp_head = [None] * c.word_timestamp_layer + [
                nn.Conv1d(
                    c.encoder_config["hidden_size"], c.word_timestamp_vocab_size, 1
                )
            ]
        if c.word_boundary_layer is not None:
            self.word_boundary_head = WordBoundaryHead(c)
        self._frontend = CohereAudioFrontend(PreprocessorConfig())
        self._tokenizer: Tokenizer | None = None
        self._prompt_cache: dict[tuple[str, str], tuple[int, ...]] = {}
        self.decoder_quantized: bool = False
        self.encoder_fused: bool = False

    def fuse_encoder(self) -> None:
        """Apply exact in-place encoder weight fusions (QKV, Gate+Up, 1x1 GEMM, eval BN)."""
        if self.encoder_fused:
            return
        self.model["encoder"].fuse()
        self.encoder_fused = True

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
                key = re.sub(
                    r"aux_ctc\.heads\.(\d+)\.net\.1\.", r"word_timestamp_head.\1.", key
                )
            elif key.startswith("aux_ctc.boundary_head."):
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
        return [
            {"self": KVCache(), "cross": None} for _ in self.model["decoder"].layers
        ]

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

    def encode(
        self,
        audio_16k: np.ndarray | mx.array,
        *,
        check: Callable[..., None] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Run log-mel frontend + 48L FastConformer encoder + decoder bridge projection."""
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
                mx.zeros((1, 0), dtype=mx.bool_),
            )
        features, lengths = self._frontend([waveform])
        features = features.astype(self._encoder_dtype())
        encoded, valid, _ = self.model["encoder"](features, lengths, check=check)
        memory = self.model["decoder"].proj(encoded)
        mx.eval(memory, valid)
        return memory, valid

    def decode(
        self, ids: mx.array, memory: mx.array, valid: mx.array, cache: list[dict]
    ) -> mx.array:
        decoder = self.model["decoder"]
        x = decoder(ids, memory, valid, cache)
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
        valid: mx.array,
        cache: list[dict],
        *,
        check: Callable[..., None] | None = None,
    ) -> list[int]:
        """Async-pipelined greedy decode starting from `seed_tok_id` (not yet in KV cache)."""
        if remaining <= 0:
            return accepted
        eos_id = self.config.eos_token_id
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

    def decode_greedy(
        self,
        memory: mx.array,
        valid: mx.array,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 1024,
        check: Callable[..., None] | None = None,
    ) -> list[int]:
        """Async-pipelined greedy decoding from scratch."""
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
        logits = self.decode(ids, memory, valid, cache)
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
        valid: mx.array,
        prompt_ids: Sequence[int],
        draft_token_ids: Sequence[int],
        *,
        max_tokens: int = 1024,
        check: Callable[..., None] | None = None,
    ) -> list[int]:
        """1-pass parallel teacher-forced verification of `draft_token_ids` against `memory`.

        Runs a single causal forward pass through the 8-layer decoder over
        `prompt_ids + draft_token_ids`, retains the longest exact matching prefix KV cache
        (trimming divergent draft positions while preserving cross-attention KV cache),
        and greedily decodes only from the first mismatched or trailing position.
        """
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
        logits = self.decode(full_ids, memory, valid, cache)
        # Position (prompt_len - 1 + i) predicts token i for i in 0..draft_len.
        preds = mx.argmax(logits[0, prompt_len - 1 :], axis=-1).tolist()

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
            # Trim divergent draft positions [prompt_len + matched .. prompt_len + draft_len - 1].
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


def load_model(
    model_path: Path,
    *,
    decoder_q8: bool | None = None,
    fuse_encoder: bool = True,
    cache_limit_mb: int = DEFAULT_CACHE_LIMIT_MB,
) -> CohereAsrV2Model:
    """Load Cohere Transcribe 2 with strict weight checking and optional 8-bit decoder quant."""
    model_path = Path(model_path)
    if cache_limit_mb > 0:
        mx.set_cache_limit(cache_limit_mb * 1024 * 1024)

    cfg = ModelConfig.from_dict(
        json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    )
    model = CohereAsrV2Model(cfg)
    raw_weights = load_source_weights(model_path)
    weights = model.sanitize(raw_weights)
    del raw_weights
    model.load_weights(list(weights.items()), strict=True)
    del weights
    CohereAsrV2Model.post_load_hook(model, model_path)
    model.eval()

    if fuse_encoder:
        model.fuse_encoder()

    mx.eval(model.parameters())

    if resolve_decoder_q8(decoder_q8):
        nn.quantize(model.model["decoder"], group_size=64, bits=8)
        mx.eval(model.model["decoder"].parameters())
        model.decoder_quantized = True

    mx.clear_cache()
    return model
