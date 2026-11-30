"""Reuse the numerically certified opening 56 prompt rows on the pinned Nemotron decoder.

The scan below extends mlx-audio’s initial SSM kernel, Copyright © 2025 Apple Inc.,
under the MIT license. Its prefix and suffix run in one FP32 accumulator.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from functools import cache
import hashlib
import mmap
import os

import mlx.core as mx
import numpy as np
from mlx_audio.lm.generate import generation_stream
from mlx_audio.lm.models.ssm import compute_dt_decay
from mlx_audio.stt.models.nemotron_transcribe.language_model import MambaCache
from mlx_audio.stt.models.nemotron_transcribe.nemotron_transcribe import resolve_prompt

ROWS = 56
TENSORS = 129
LOGICAL_BYTES = 15_642_624


@cache
def _scan_kernel():
    return mx.fast.metal_kernel(
        name="nemo_factors_resume",
        input_names=["X", "decay", "B", "C", "D", "dt", "sequence_length",
                     "prefix_x", "prefix_b", "prefix_dt", "prefix_decay"],
        output_names=["out", "state_out"],
        source=r"""
        auto length = static_cast<int>(sequence_length[0]);
        auto n = thread_position_in_grid.z;
        auto batch = n / H;
        auto head = n % H;
        auto group = head / HpG;
        auto d = thread_position_in_grid.y;
        auto lane = thread_position_in_threadgroup.x;
        constexpr int n_per_t = Ds / 32;

        auto output_state = state_out + n * Dh * Ds;
        float local_state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
            local_state[i] = 0.0f;
        }

        for (int t = 0; t < Cut; ++t) {
            auto token_head = (batch * Cut + t) * H + head;
            auto token_group = (batch * Cut + t) * Ng + group;
            auto x_ = static_cast<float>(prefix_x[token_head * Dh + d]);
            auto dt_ = static_cast<float>(prefix_dt[token_head]);
            auto dA = static_cast<float>(prefix_decay[token_head]);
            auto input_scale = x_ * dt_;
            auto B_ = prefix_b + token_group * Ds;

            for (int i = 0; i < n_per_t; ++i) {
                auto s = n_per_t * lane + i;
                auto next = dA * local_state[i]
                    + input_scale * static_cast<float>(B_[s]);
                local_state[i] = next;
            }
        }
        for (int t = 0; t < length; ++t) {
            auto token_head = (batch * length + t) * H + head;
            auto token_group = (batch * length + t) * Ng + group;
            auto x_ = static_cast<float>(X[token_head * Dh + d]);
            auto dt_ = static_cast<float>(dt[token_head]);
            auto dA = static_cast<float>(decay[token_head]);
            auto input_scale = x_ * dt_;
            auto B_ = B + token_group * Ds;
            auto C_ = C + token_group * Ds;
            float acc = 0.0f;

            for (int i = 0; i < n_per_t; ++i) {
                auto s = n_per_t * lane + i;
                auto next = dA * local_state[i]
                    + input_scale * static_cast<float>(B_[s]);
                local_state[i] = next;
                acc += next * C_[s];
            }
            acc = simd_sum(acc);
            if (thread_index_in_simdgroup == 0) {
                out[token_head * Dh + d] = static_cast<T>(
                    acc + x_ * D[head]);
            }
        }

        for (int i = 0; i < n_per_t; ++i) {
            auto s = n_per_t * lane + i;
            output_state[d * Ds + s] = static_cast<U>(local_state[i]);
        }
        """,
    )


class _MixerView:
    """Call the pinned mixer's forward method with request-local projection or scan overrides."""

    def __init__(self, native):
        self.native = native

    def __getattr__(self, name):
        return getattr(self.native, name)

    def __call__(self, x, mask, cache):
        return type(self.native).__call__(self, x, mask=mask, cache=cache)


class _PinnedAttention(_MixerView):
    def __init__(self, native, padding):
        super().__init__(native)
        self.padding = padding

    def k_proj(self, x):
        return self.native.k_proj(mx.concatenate([self.padding, x], axis=1))[:, ROWS:]

    def v_proj(self, x):
        return self.native.v_proj(mx.concatenate([self.padding, x], axis=1))[:, ROWS:]


class _RecurrentSuffix(_MixerView):
    def _ssm(self, hidden, b, c, dt, cache, mask):
        # cache[1] holds four fixed factors when this initial pass or its rollback starts.
        factors = cache[1]
        if mask is not None or not isinstance(factors, tuple) or len(factors) != 4:
            raise ValueError("unexpected Nemotron prefix scan state")
        if isinstance(cache, MambaCache) and cache.recording:
            cache.ssm_inputs = (hidden, b, c, dt, factors)
        t = hidden.shape[1]
        x = hidden.reshape(1, t, 64, 64).astype(mx.float32)
        b = b.reshape(1, t, 8, 128).astype(mx.float32)
        c = c.reshape(1, t, 8, 128).astype(mx.float32)
        dt, decay = compute_dt_decay(dt, self.dt_bias, self.A_log, self.time_step_limit)
        y, cache[1] = _scan_kernel()(
            inputs=[x, decay, b, c, self.D, dt, mx.array([t], dtype=mx.uint32), *factors],
            template=[("T", mx.float32), ("U", mx.float32), ("Dh", 64), ("Ds", 128),
                      ("H", 64), ("Ng", 8), ("HpG", 8), ("Cut", ROWS)],
            grid=(32, 64, 64), threadgroup=(32, 8, 1),
            output_shapes=[x.shape, (1, 64, 64, 128)], output_dtypes=[mx.float32, mx.float32],
        )
        return y.reshape(1, t, self.intermediate_size).astype(hidden.dtype)


class _SuffixLayer:
    def __init__(self, layer, mixer):
        self.block_type = layer.block_type
        self.norm = layer.norm
        self.mixer = mixer

    def __call__(self, hidden, *, mask, cache):
        return hidden + self.mixer(self.norm(hidden), mask, cache)


def matches(embeddings, tensors):
    return (len(tensors) == TENSORS and embeddings.dtype == mx.bfloat16
            and len(embeddings) > ROWS and embeddings.shape[1] == 2688
            and bool(mx.all(embeddings[:ROWS].view(mx.uint16) == tensors[0].view(mx.uint16)).item()))


def run_target(lm, full, caches, tensors, pin_kv, target_hidden):
    """Shorten just the first target pass. Return the layers needed to repair a partial hit."""
    arrays = iter(tensors[2:])
    states = iter(caches)
    layers = []
    padding = mx.zeros((1, ROWS, 2688), dtype=full.dtype) if pin_kv else None
    for layer in lm.backbone.layers:
        if layer.block_type == "M":
            state = next(states)
            conv = next(arrays)
            state.state = [conv, tuple(next(arrays) for _ in range(4))]
            layer = _SuffixLayer(layer, _RecurrentSuffix(layer.mixer))
        elif layer.block_type == "*":
            next(states).state = [next(arrays), next(arrays)]
            if pin_kv:
                layer = _SuffixLayer(layer, _PinnedAttention(layer.mixer, padding))
        layers.append(layer)
    if next(arrays, None) is not None:
        raise ValueError("unexpected number of fixed-prompt tensors")
    hidden = target_hidden(lm.backbone, full[:, ROWS:], caches, None, True, layers=layers)
    return mx.concatenate([tensors[1], hidden], axis=1), layers


def finish_verification(layers, caches, keep, rejected):
    states = iter(caches)
    for layer in layers:
        if layer.block_type == "M":
            next(states).finish_verification(layer.mixer, keep - ROWS, rejected)
        elif layer.block_type == "*":
            next(states).trim(rejected)


def _fixed_text(model):
    tag = model.config.audio_locator_tag
    prompt = resolve_prompt("asr", None, None, None, tag)
    turns = ["<|im_start|>system\n<|im_end|>\n", f"<|im_start|>user\n{prompt}<|im_end|>\n",
             "<|im_start|>assistant\n<think></think>"]
    ids = [i for turn in turns for i in model._tokenizer.encode(turn, add_special_tokens=False)]
    locator = model._tokenizer.convert_tokens_to_ids(tag)
    if ids.count(locator) != 1 or ids.index(locator) != ROWS:
        raise ValueError("unrecognized fixed transcription prompt")
    return model.llm.backbone.embeddings(mx.array([ids[:ROWS]]))[0]


def _capture(model, seed):
    import nemo_mtp as mtp

    if not mtp._routes_ready or not mtp._registers_ready or seed <= ROWS:
        raise ValueError("prefix preparation requires the routed and register kernels")
    lm = model.llm
    fixed = _fixed_text(model)
    pad = lm.backbone.embeddings(mx.array([[model.config.pad_token_id]]))
    zeros = mx.zeros((1, seed - ROWS - 1, fixed.shape[1]), dtype=fixed.dtype)
    full = mx.concatenate([fixed[None], zeros, pad], axis=1)
    caches = lm.make_cache()
    for state in caches:
        if isinstance(state, MambaCache):
            state.recording = True
    # The 264-position bank was captured with the scheduled-preview kernel policy.
    # The two other frozen banks used the ordinary final target.
    preview = seed == 264
    checkpoint = (lambda: None) if preview else None
    hidden = mtp.target_hidden(lm.backbone, full, caches, checkpoint, not preview)
    arrays = [fixed, hidden[:, :ROWS]]
    recurrent = []
    states = iter(caches)
    for layer in lm.backbone.layers:
        if layer.block_type == "M":
            state = next(states)
            mixer = layer.mixer
            # The native rollback input includes conv_kernel_size - 1 leading zeros.
            n = mixer.conv_kernel_size - 1
            conv = state.conv_inputs[:, ROWS:ROWS + n]
            x, b, _, raw_dt, initial = state.ssm_inputs
            if initial is not None:
                raise ValueError("expected an unseeded full prompt verifier")
            dt, decay = compute_dt_decay(raw_dt, mixer.dt_bias, mixer.A_log, mixer.time_step_limit)
            arrays.extend([conv, x.reshape(1, seed, 64, 64)[:, :ROWS], b.reshape(1, seed, 8, 128)[:, :ROWS],
                           dt[:, :ROWS], decay[:, :ROWS]])
            recurrent.append(True)
        elif layer.block_type == "*":
            k, v = next(states).state
            arrays.extend([k[:, :, :ROWS], v[:, :, :ROWS]])
            recurrent.append(False)
    if len(arrays) != TENSORS or len(recurrent) != 29 or sum(a.nbytes for a in arrays) != LOGICAL_BYTES:
        raise ValueError("unexpected fixed-prompt tensor layout")
    mx.eval(arrays)
    return arrays, recurrent


def build_sidecar(model, seed, path):
    """Create a deterministic, page-aligned bank in a caller-owned temporary file."""
    with mx.stream(generation_stream):
        arrays, mixers = _capture(model, seed)
        digest = hashlib.sha256()
        sections = []
        with path.open("xb") as file:
            for array in arrays:
                start = file.tell()
                # Materialize a contiguous logical layout for strided slices.
                raw = np.asarray(array.view(mx.uint8)).tobytes(order="C")
                kind = {mx.bfloat16: "bfloat16", mx.float32: "float32"}[array.dtype]
                sections.append([start, len(raw), list(array.shape), kind])
                file.write(raw)
                digest.update(raw)
            logical_bytes = file.tell()
            padding = bytes(-logical_bytes % mmap.PAGESIZE)
            file.write(padding)
            digest.update(padding)
            file.flush()
            os.fsync(file.fileno())
        return dict(sections=sections, mixers=mixers, logical_bytes=logical_bytes,
                    mapped_bytes=logical_bytes + len(padding), sha256=digest.hexdigest())
