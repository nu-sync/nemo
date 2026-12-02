"""Greedy Nemotron ASR with a smaller vocabulary projection for MTP proposals.

Cache handling follows mlx-audio's nemotron_transcribe/speculative.py at
7a0986280fe295f4cf40f64164bb23abed416a22.

Copyright (c) 2024 Prince Canuma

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
# Target layer traversal adapted from mlx-lm's nemotron_h.py, Copyright © 2025 Apple Inc. (MIT).
from functools import cache
import json
import os
import platform
import sys
from threading import Thread
import time

import mlx.core as mx
from mlx import nn
from mlx_audio.lm.generate import StreamingDetokenizer, generation_stream
from mlx_audio.lm.models.base import create_attention_mask, create_ssm_mask
from mlx_audio.lm.models.cache import KVCache
from mlx_audio.quantization.nvfp4 import ScaledQuantizedSwitchLinear
from mlx_audio.stt.models.nemotron_transcribe.language_model import MambaCache
from mlx_audio.stt.models.nemotron_transcribe.nemotron_transcribe import resolve_prompt
import nemo_registers


class Stages:
    """Where one request spends its time, for profiling with `NEMO_MLX_STAGES=1`.

    Each mark charges the time since the previous one to a stage. The marks sit where
    the decoder already waits for the GPU; mlx-audio's `_prepare_inputs` evaluates the
    audio embeddings before it returns, so `encoded` adds no wait. Compare builds
    without this clock all the same: it is a measuring tool, not a configuration.
    """

    def __init__(self):
        self.ms, self.counts, self.last = {}, {}, time.perf_counter()

    def mark(self, stage):
        now = time.perf_counter()
        self.ms[stage] = self.ms.get(stage, 0.0) + (now - self.last) * 1000
        self.last = now

    def count(self, **amounts):
        for name, amount in amounts.items():
            self.counts[name] = self.counts.get(name, 0) + amount

    def encoded(self, embeddings):
        self.mark("encode")
        self.count(prompt_positions=len(embeddings))


class NoStages:
    """The clock every ordinary request gets: it measures and evaluates nothing."""

    ms = counts = {}

    def mark(self, stage):
        pass

    def count(self, **amounts):
        pass

    def encoded(self, embeddings):
        pass


NO_STAGES = NoStages()


class SingleWindowEncoder(nn.Module):
    """Encode one complete acoustic window without constructing future speaker state."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def __call__(self, features, return_alignment=False):
        from mlx_audio.stt.models.nemotron_transcribe.perception import normalize_features

        encoder = self.encoder
        frames = features.shape[-1]
        factor = encoder._factor
        window = encoder._config.get("online_inference_length", 500) * factor
        if features.shape[0] != 1 or return_alignment or frames > window:
            return encoder(features, return_alignment=return_alignment)
        lengths = mx.array([frames])
        normalized = normalize_features(features).astype(encoder.asr_norm.weight.dtype)
        x, length = encoder.asr_encoder.pre_encode(normalized, lengths)
        encoded = encoder.asr_encoder(x, length)
        mx.async_eval(encoded)

        count = encoded.shape[1]
        # The streaming speaker head includes the padded final frame when pooling.
        high = encoder.diarization_model(features, mx.array([count * factor]))
        probabilities = high.astype(mx.float32).reshape(1, count, factor, -1).mean(axis=2)
        return encoder.fuse(encoded, probabilities)


def prepare_draft_head(model):
    head = model.llm.lm_head
    if model.llm.mtp is None or type(head) is not nn.Linear or "bias" in head:
        return None
    if head.weight.dtype != mx.bfloat16 or head.weight.shape[0] < 16 or head.weight.shape[1] % 64:
        return None
    draft = nn.QuantizedLinear.from_linear(head, group_size=64, bits=4)
    mx.eval(draft.parameters())
    return draft


def propose(hidden, draft, head):
    scores = draft(hidden)[0]
    # Ascending vocabulary order preserves argmax's first-index tie break.
    ids = mx.sort(mx.argpartition(-scores, kth=15)[:16])
    return ids[mx.argmax(hidden @ head.weight[ids].T)]


def routed_sum(sorted_rows, inverse, scores):
    """Reduce six routed expert outputs in the original router order."""
    width = sorted_rows.shape[-1]
    tokens = scores.shape[1]
    return route_sum_kernel()(
        inputs=[sorted_rows, inverse, scores], template=[("WIDTH", width), ("OUT", sorted_rows.dtype)],
        grid=(width, tokens, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, tokens, width)], output_dtypes=[sorted_rows.dtype],
    )[0]


# Stock MLX multiplies in FP32, reduces the six products in router order, then
# rounds once to the activation dtype. Keep the multiply separate from the addition.
@cache
def route_sum_kernel():
    return mx.fast.metal_kernel(
        name="nemo_sorted_routed_sum",
        input_names=["rows", "inverse", "scores"],
        output_names=["out"],
        compile_options={"math_mode": "safe"},
        source="""
            #pragma clang fp contract(off)
            #pragma clang fp reassociate(off)
            uint col = thread_position_in_grid.x;
            uint token = thread_position_in_grid.y;
            float total = 0;
            for (uint slot = 0; slot < 6; ++slot) {
                uint index = token * 6 + slot;
                volatile float product = float(rows[inverse[index] * WIDTH + col]) * scores[index];
                total = (product + 0.0f) + total;
            }
            out[token * WIDTH + col] = static_cast<OUT>(total);
        """,
    )


@cache
def pack_routes_kernel():
    return mx.fast.metal_kernel(
        name="nemo_pack_expert_routes",
        input_names=["hidden", "experts", "order"],
        output_names=["grouped", "sorted_ids", "inverse"],
        source="""
            uint col = thread_position_in_grid.x;
            uint row = thread_position_in_grid.y;
            uint slot = order[row];
            grouped[row * WIDTH + col] = hidden[(slot / 6) * WIDTH + col];
            if (col == 0) {
                sorted_ids[row] = experts[slot];
                inverse[slot] = row;
            }
        """,
    )


def pack_routes(hidden, indices):
    ids = indices.flatten()
    order = mx.argsort(ids)
    width = hidden.shape[-1]
    return pack_routes_kernel()(
        inputs=[hidden, ids, order], template=[("WIDTH", width)],
        grid=(width, ids.size, 1), threadgroup=(128, 1, 1),
        output_shapes=[(ids.size, 1, width), (ids.size,), (ids.size,)],
        output_dtypes=[hidden.dtype, ids.dtype, order.dtype],
    )


# The helper can use its ordinary MLX layers immediately. Enable the specializations
# only after Metal has compiled them for this model's activation type and width.
_routes_ready = False
_registers_ready = False


ROUTED_HIDDEN_SIZE = 2688


def prepare_routed_kernels():
    global _routes_ready
    try:
        with mx.stream(mx.new_stream(mx.gpu)):
            hidden = mx.zeros((1, 1, ROUTED_HIDDEN_SIZE), dtype=mx.bfloat16)
            indices = mx.arange(6, dtype=mx.uint32).reshape(1, 1, 6)
            rows, _, inverse = pack_routes(hidden, indices)
            mx.eval(routed_sum(rows, inverse, mx.ones((1, 1, 6))))
        _routes_ready = True
    except RuntimeError as error:
        print(f"[mlx-serve] using standard expert routing: {error}", flush=True)


def _prepare_registers():
    global _registers_ready
    try:
        with mx.stream(mx.new_stream(mx.gpu)):
            nemo_registers.prepare()
        _registers_ready = True
    except (OSError, RuntimeError, ValueError) as error:
        print(f"[mlx-serve] using standard expert projections: {error}", flush=True)


@cache
def start_register_preparation():
    # MLX compiles under a device-wide lock. Start once during the recording's
    # GPU hold, after replying, so a fresh helper can serve a direct final immediately.
    if (mx.device_info().get("device_name") == "Apple M5 Max"
            and tuple(map(int, platform.mac_ver()[0].split(".")[:2])) >= (26, 2)):
        Thread(target=_prepare_registers, daemon=True).start()


def register_layout(projection, inputs, outputs):
    return (type(projection) is ScaledQuantizedSwitchLinear
            and projection.mode == "nvfp4" and projection.group_size == 16 and projection.bits == 4
            and projection.weight.shape == (128, outputs, inputs // 8) and projection.weight.dtype == mx.uint32
            and projection.scales.shape == (128, outputs, inputs // 16) and projection.scales.dtype == mx.uint8
            and projection.global_scale.size in (1, 128) and "pre_quant_scale" not in projection
            and "bias" not in projection)


def sorted_expert_layer(layer, hidden, register_weights=False):
    mixer = layer.mixer
    x = layer.norm(hidden)
    indices, scores = mixer.gate(x)
    grouped, sorted_ids, inverse = pack_routes(x, indices)
    mlp = mixer.switch_mlp
    if register_weights and register_layout(mlp.fc1, 2688, 1856) and register_layout(mlp.fc2, 1856, 2688):
        starts = nemo_registers.offsets(sorted_ids, mlp.fc1.num_experts)
        activated = mlp.activation(nemo_registers.project(mlp.fc1, grouped, starts))
        rows = nemo_registers.project(mlp.fc2, activated, starts)
    else:
        activated = mlp.activation(mlp.fc1(grouped, sorted_ids, sorted_indices=True))
        rows = mlp.fc2(activated, sorted_ids, sorted_indices=True)
    routed = routed_sum(rows, inverse, scores)
    return hidden + (routed + mixer.shared_experts(x))


def target_hidden(backbone, hidden, cache, checkpoint=None, register_weights=False, *, layers=None):
    attention_mask = create_attention_mask(hidden, cache[backbone.fa_idx])
    recurrent_mask = create_ssm_mask(hidden, cache[backbone.ssm_idx])
    states = iter(cache)
    packed = (_routes_ready and hidden.dtype == mx.bfloat16 and hidden.shape[0] == 1
              and hidden.shape[-1] == ROUTED_HIDDEN_SIZE and hidden.shape[1] * 6 >= SORTED_MOE_ROWS)
    for index, layer in enumerate(backbone.layers if layers is None else layers, 1):
        state = next(states) if layer.block_type in ("M", "*") else None
        mask = attention_mask if layer.block_type == "*" else recurrent_mask
        if (packed and layer.block_type == "E" and layer.mixer.num_experts_per_tok == 6
                and layer.mixer.moe_latent_size is None and layer.mixer.config.n_shared_experts):
            hidden = sorted_expert_layer(layer, hidden, register_weights)
        else:
            hidden = layer(hidden, mask=mask, cache=state)
        if index % 12 == 0:
            if checkpoint is None:
                mx.async_eval(hidden)
            else:
                mx.eval(hidden)
                checkpoint()
    return backbone.norm_f(hidden)


def draft_tail(mtp, embeddings, hidden, cache):
    """Update the draft attention cache for every position, then score only the tail."""
    attention, experts = mtp.layers
    fused = attention.eh_proj(mx.concatenate(
        [attention.enorm(embeddings), attention.hnorm(hidden)], axis=-1
    ))
    attended = attention(fused, mask=create_attention_mask(fused, cache[0]), cache=cache[0])
    return experts.final_layernorm(experts(attended[:, -1:]))


PREVIEW_TOKENS = 64
PREFILL_CHUNK = 512
# MLX 0.32.4 multiplies sorted MoE rows (positions x experts per token) one expert at a
# time only from 512 rows; below that each row re-reads its expert's weights. On the M5
# Max one pass took 113 ms at 85 positions and 61 ms at 86, so a final request shorter
# than about 1.8 s with no preview hint is verified with filler up to that size.
SORTED_MOE_ROWS = 512


def sorted_padding(lm, positions):
    """Filler positions that bring a pass up to MLX's batched MoE kernel."""
    top_k = getattr(getattr(lm, "args", None), "num_experts_per_tok", 0)
    return max(0, -(-SORTED_MOE_ROWS // top_k) - positions) if top_k else 0


# A helper owns one loaded model. Configuring this only after sidecar authentication
# keeps ordinary and preview requests independent of the optional numerical path.
_native_verifier = None
_verifier_capture_dir = None
_continuation_capture_dir = None
_prefix_model = None
_prefix_provider = None


def configure_prefix_bank(lm, provider):
    global _prefix_model, _prefix_provider
    _prefix_model, _prefix_provider = (lm, provider) if provider is not None else (None, None)


def _verified_final_with_prefix(lm, embeddings, hint, checkpoint=None, eos=(), first_pass=None, min_rejected=17):
    total = len(embeddings) + len(hint)
    result = None
    try:
        lease = _prefix_provider.acquire(total)
        if lease is not None:
            with lease as (tensors, pin_kv):
                import nemo_prefix

                if nemo_prefix.matches(embeddings, tensors):
                    # A failed attempt may have scored the draft before rollback or
                    # release failed. Only publish observations from a completed lease.
                    observed = [] if first_pass is not None else None
                    result = _verify(lm, embeddings, hint, None, eos, observed, min_rejected,
                                     prefix=(nemo_prefix, tensors, pin_kv))
                del tensors
    except (ImportError, MemoryError, OSError, RuntimeError, TypeError, ValueError):
        # The ordinary retry creates fresh target and draft caches.
        result = None
    if result is not None:
        if first_pass is not None:
            first_pass.extend(observed)
        _prefix_provider.applied(total)
        return result
    return verified_preview(lm, embeddings, hint, checkpoint=checkpoint, eos=eos,
                            first_pass=first_pass, min_rejected=min_rejected)


def verified_preview(lm, embeddings, hint, checkpoint=None, eos=(), first_pass=None, min_rejected=17, capture=None):
    return _verify(lm, embeddings, hint, checkpoint, eos, first_pass, min_rejected, capture=capture)


def _verify(lm, embeddings, hint, checkpoint, eos, first_pass, min_rejected, prefix=None,
            capture=None, native=None):
    pinned = native is not None and native.pinned_draft
    cache = lm.make_cache() if native is None or pinned else None
    draft_cache = [KVCache()]
    for layer in cache or ():
        if isinstance(layer, MambaCache):
            layer.recording = True
    inputs = mx.concatenate([embeddings[None], lm.backbone.embeddings(mx.array([hint]))], axis=1)
    # Same layers as lm.backbone, but the GPU starts on each 12-layer group while Python
    # builds the next one (bit-identical; 2-5 ms faster per pass on the M5 Max).
    started = time.perf_counter() if capture is not None else 0
    if native is not None:
        predictions, hidden = native.score_hidden(inputs, len(hint) + 1, prefix=0)
    elif prefix is None:
        hidden = target_hidden(lm.backbone, inputs, cache, checkpoint, _registers_ready and checkpoint is None)
    else:
        kernel, tensors, pin_kv = prefix
        hidden, layers = kernel.run_target(lm, inputs, cache, tensors, pin_kv, target_hidden)
    if native is None:
        predictions = mx.argmax(lm.lm_head(hidden[:, -(len(hint) + 1):])[0], axis=-1).tolist()
    if capture is not None:
        capture.save(lm, inputs, hint, predictions, (time.perf_counter() - started) * 1000)
    accepted = next((i for i, t in enumerate(hint) if t != predictions[i]), len(hint))
    current = predictions[accepted]
    if native is not None:
        native.record_round(len(hint), accepted, current in eos)
    if first_pass is not None and current not in eos and len(hint) - accepted >= min_rejected:
        # The ordinary argmax already synchronized these IDs. Downstream IDs were
        # conditioned on the original rejected hint, so they can only choose a draft.
        first_pass.extend(predictions)
    # A terminal target prediction ends the request before any decode cache is read.
    if current in eos:
        return (None, None, None, current), hint[:accepted]
    keep = len(embeddings) + accepted
    if pinned:
        pinned_started = time.perf_counter()
        hidden = target_hidden(lm.backbone, inputs, cache, checkpoint, _registers_ready and checkpoint is None)
    if cache is not None:
        if prefix is None:
            lm.finish_verification(cache, keep, len(hint) - accepted)
        else:
            kernel.finish_verification(layers, cache, keep, len(hint) - accepted)
    shifted = mx.concatenate([inputs[:, 1:keep], lm.backbone.embeddings(mx.array([[current]]))], axis=1)
    tail = draft_tail(lm.mtp, shifted, hidden[:, :keep], draft_cache)
    mx.eval(tail, [layer.state for layer in cache or ()], draft_cache[0].state)
    if pinned:
        native.record_pinned(pinned_started, inputs.shape[1])
    return (cache, draft_cache, tail, current), hint[:accepted]


def prefill(lm, embeddings, checkpoint):
    cache, draft_cache = lm.make_cache(), [KVCache()]
    for start in range(0, len(embeddings), PREFILL_CHUNK):
        end = min(start + PREFILL_CHUNK, len(embeddings))
        inputs = embeddings[None, start:end]
        if checkpoint is not None:
            checkpoint()
        hidden = target_hidden(lm.backbone, inputs, cache, checkpoint)
        shifted = embeddings[None, start + 1:end + 1]
        if end == len(embeddings):
            current = mx.argmax(lm.lm_head(hidden[:, -1]), axis=-1).item()
            shifted = mx.concatenate([shifted, lm.backbone.embeddings(mx.array([[current]]))], axis=1)
        tail = draft_tail(lm.mtp, shifted, hidden, draft_cache)
        mx.eval(tail, [layer.state for layer in cache], draft_cache[0].state)
    return cache, draft_cache, tail, current


def unique_anchor(tokens, suffix, expected_end):
    width = len(suffix)
    matches = [end for end in range(width, len(tokens) + 1) if tokens[end - width:end] == suffix]
    if len(matches) == 1 and abs(matches[0] - expected_end) <= 4:
        return matches[0]
    return None


def reanchor_hint(offered, confirmed, depth, remaining):
    """Find a longer draft after a unique, nearby match to the verified output."""
    if len(confirmed) < 3:
        return []
    end = unique_anchor(offered, confirmed[-3:], len(confirmed))
    if end is None:
        return []
    draft = offered[end:end + min(24, remaining - 1)]
    return draft if len(draft) > depth else []


def alternate_draft(offered, alternates, confirmed, depth, remaining):
    """Join an older draft that contains the target's correction to the offered suffix."""
    position = len(confirmed)
    limit = min(48, remaining - 1)
    if limit <= depth:
        return []
    chosen = []
    for older in alternates:
        if older[:position] != confirmed:
            continue
        # Follow the older draft as far as possible before a unique, nearby rejoin.
        # The anchor must lie entirely after the correcting token.
        for end in range(len(older), position + 2, -1):
            anchor = older[end - 3:end]
            join = unique_anchor(offered, anchor, end)
            if join is None or join == len(offered) or unique_anchor(older, anchor, end) != end:
                continue
            proposals = (older[position:end] + offered[join:])[:limit]
            if len(proposals) > depth:
                if chosen and proposals != chosen:
                    return []
                chosen = proposals
                break
    return chosen


def extend_recovery_draft(proposals, offered, accepted, depth, remaining, limit, eos):
    """Spend another full MTP breadth only after the selected suffix matches the natural draft."""
    start = accepted + 1
    size = min(len(offered) - start, remaining - 1, limit)
    if not proposals or proposals[-1] in eos or size - len(proposals) < depth:
        return proposals
    if offered[start:start + len(proposals)] != proposals:
        return proposals
    return offered[start:start + size]


def supported_suffix_length(offered, first_pass, start, limit, eos):
    """Count the consecutive offered IDs the original verifier predicted at these same positions."""
    end = min(len(offered), start + limit)
    if not first_pass or len(first_pass) < end:
        return 0
    position = start
    while position < end and offered[position] == first_pass[position] and offered[position] not in eos:
        position += 1
    return position - start


def extend_verified_splice(proposals, offered, start, remaining, first_pass):
    """Extend the ordinary MTP draft from the original offer after a fully verified splice."""
    if (not proposals or len(first_pass or ()) != len(offered) + 1
            or offered[start:start + len(proposals)] != proposals):
        return proposals
    # Keep a supported EOS eligible. The verifier trims the combined draft at its first EOS.
    width = supported_suffix_length(offered, first_pass, start, min(24, remaining - 1), ())
    return offered[start:start + width] if width > len(proposals) else proposals


def supported_recovery_draft(proposals, offered, accepted, depth, remaining, limit, eos, first_pass, allow_shift=False):
    """Keep the full MTP proposal and append a suffix corroborated by its original target positions."""
    if not first_pass:
        return proposals
    end = accepted + 1 + len(proposals)
    candidate = extend_recovery_draft(proposals, offered, accepted, depth, remaining, limit, eos)
    if candidate is proposals:
        if not allow_shift or len(proposals) != depth or depth < 6 or proposals[-1] in eos:
            return proposals
        join = unique_anchor(offered, proposals[-6:], end)
        if join is None or join == end:
            return proposals
        end = join
        extra_limit = min(limit, remaining - 1) - len(proposals)
        candidate = proposals + offered[end:end + max(0, extra_limit)]
    width = len(candidate) - len(proposals)
    if width < depth:
        return proposals
    count = supported_suffix_length(offered, first_pass, end, width, eos)
    return candidate[:len(proposals) + count] if count >= depth else proposals


def punctuation_draft(tokenizer, offered, accepted, actual, remaining):
    """Offer the old suffix with the first word recased for the new punctuation."""
    period, comma = tokenizer.convert_tokens_to_ids([".", ","])
    previous = offered[accepted]
    if (previous, actual) not in ((comma, period), (period, comma)):
        return []
    proposals = offered[accepted + 1:accepted + min(25, remaining)]
    if len(proposals) <= 8:
        return []
    leading = tokenizer.decode(proposals[:1], clean_up_tokenization_spaces=False)
    stripped = leading.lstrip()
    if not stripped or not stripped[0].isalpha():
        return []
    letter = stripped[0].upper() if actual == period else stripped[0].lower()
    indent = leading[:len(leading) - len(stripped)]
    recased = indent + letter + stripped[1:]
    replacement = tokenizer.encode(recased, add_special_tokens=False)
    if len(replacement) != 1:
        return []
    return [replacement[0], *proposals[1:]]


def completed_pause_draft(offered, scheduled, accepted, current, width, remaining):
    """Propose one ordinary-width suffix after the target resolves an interior disagreement."""
    start = accepted + 1
    if (not scheduled or accepted < 3 or len(offered) != start + width or remaining <= width
            or len(scheduled) != len(offered) - 1 or scheduled[-1] != offered[-1]
            or scheduled[:accepted] != offered[:accepted] or scheduled[accepted] != current
            or len(scheduled) - 1 - start < 8 or scheduled[start:-1] != offered[start:-2]):
        return []
    return offered[start:]


def _offer_length(embeddings, hint, max_tokens):
    fit = PREFILL_CHUNK - len(embeddings)
    return min(len(hint), max(PREVIEW_TOKENS, min(80, fit)), max_tokens - 1)


def _native_continuation(verifier, model, embeddings, hint, max_tokens, stages, args):
    from nemo_cached_verifier import CachedRequest, ContinuationDeclined

    if not hint:
        print("[rust-verifier] no hint", file=sys.stderr, flush=True)
        return None
    if verifier.closed:
        print("[rust-verifier] continuation fallback reason=worker_closed", file=sys.stderr, flush=True)
        return None
    offer = min(len(hint), 512 - len(embeddings), max_tokens - 1)
    if offer <= 0 or not verifier.admission.admits(embeddings, offer):
        print("[rust-verifier] prefix bypass", file=sys.stderr, flush=True)
        return None
    if offer != _offer_length(embeddings, hint, max_tokens):
        print("[rust-verifier] continuation fallback reason=initial_context", file=sys.stderr, flush=True)
        return None
    attempt = CachedRequest(verifier, model.llm.lm_head.weight.shape[0])
    previous = (stages.ms.copy(), stages.counts.copy(), stages.last) if isinstance(stages, Stages) else None
    reason = None
    try:
        result = list(_verified_tokens(*args, native=attempt))
        if not result or result[-1] not in model.config.eos_token_id:
            raise ContinuationDeclined("token_limit")
    except ContinuationDeclined as error:
        reason = str(error)
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
        reason = "timeout" if isinstance(error, TimeoutError) else "worker_or_target_error"
        verifier.close()
    print("[rust-verifier] continuation trace " + json.dumps(attempt.trace),
          file=sys.stderr, flush=True)
    if reason is not None:
        if previous is not None:
            stages.ms, stages.counts, stages.last = previous
        print(f"[rust-verifier] continuation fallback reason={reason}", file=sys.stderr, flush=True)
        return None
    stages.count(rust_target_passes=attempt.scored,
                 pinned_draft_passes=sum(mark["target_hidden_source"] == "mlx" for mark in attempt.trace),
                 pinned_draft_rows=sum(mark.get("pinned_draft_rows", 0) for mark in attempt.trace))
    route = "final" if attempt.scored == 1 else "continuation final"
    print(f"[rust-verifier] {route} passes={attempt.scored} ids={len(result)}",
          file=sys.stderr, flush=True)
    return result


def _scheduled_native_hint(verifier, embeddings, hint, native_hint, max_tokens):
    if not native_hint or os.environ.get("NEMO_RUST_SCHEDULED_PARTIAL") != "1":
        return hint
    # The same request would already have been native. Do not widen a request
    # beyond the verified context or admit one that would have used ordinary MLX.
    for offer in (hint, native_hint):
        width = len(offer)
        if (not 0 < width <= 512 - len(embeddings) or width != _offer_length(embeddings, offer, max_tokens)
                or len(embeddings) + width not in verifier.admission.rows):
            return hint
    return native_hint


def verified_tokens(model, embeddings, draft, depth, max_tokens, hint=(), checkpoint=None,
                    stages=NO_STAGES, audio_seconds=0.0, pending=None, alternates=(), scheduled=(), native_hint=()):
    if max_tokens == 0:
        return
    args = (model, embeddings, draft, depth, max_tokens, hint, checkpoint,
            stages, audio_seconds, pending, alternates, scheduled)
    verifier = _native_verifier
    if hasattr(verifier, "for_final"):
        verifier = verifier.for_final()
    if verifier is not None and checkpoint is None:
        result = None
        if getattr(verifier, "continuation", False):
            offer = _scheduled_native_hint(verifier, embeddings, hint, native_hint, max_tokens)
            native_args = (model, embeddings, draft, depth, max_tokens, offer, checkpoint,
                           stages, audio_seconds, pending, alternates, scheduled)
            if hasattr(verifier, "run_continuation"):
                result = verifier.run_continuation(
                    lambda: _native_continuation(verifier, model, embeddings, offer, max_tokens, stages, native_args)
                )
            else:
                result = _native_continuation(verifier, model, embeddings, offer, max_tokens, stages, native_args)
        elif hint and len(embeddings) < 512:
            result = verifier.decode(model, embeddings, hint, max_tokens)
        if result is not None:
            yield from result
            return
    yield from _verified_tokens(*args)


def _verified_tokens(model, embeddings, draft, depth, max_tokens, hint, checkpoint,
                     stages, audio_seconds, pending, alternates, scheduled, *, native=None):
    if native is not None:
        # Final native attempts publish only after a complete result, unlike previews.
        pending = None
    lm = model.llm
    eos = model.config.eos_token_id
    fit = PREFILL_CHUNK - len(embeddings)
    k = _offer_length(embeddings, hint, max_tokens)
    hint = list(hint[:k])
    offered = hint
    long_recording = 15 < audio_seconds <= 30
    require_scores = bool(scheduled)
    first_pass = [] if checkpoint is None and depth == 8 and 5 <= audio_seconds <= 30 else None
    state = None
    capture = None
    capture_dir = _continuation_capture_dir if native is not None else _verifier_capture_dir
    if capture_dir is not None and checkpoint is None and hint and len(embeddings) + k <= 512:
        from nemo_verifier_capture import Capture

        capture = Capture(capture_dir, embeddings, eos, audio_seconds)
    with mx.stream(generation_stream):
        if hint and len(embeddings) + k <= PREFILL_CHUNK:
            verify = verified_preview
            if (lm is _prefix_model and checkpoint is None and 5 <= audio_seconds <= 15
                    and _routes_ready and _registers_ready):
                verify = _verified_final_with_prefix
            options = {"capture": capture} if capture is not None else {}
            if native is not None:
                verify = _verify
                options["native"] = native
            state, hint = verify(lm, embeddings, hint, checkpoint=checkpoint,
                                 eos=eos if checkpoint is None else (), first_pass=first_pass,
                                 min_rejected=8 if long_recording or require_scores else 17, **options)
            stages.mark("verify_hint")
        elif native is not None:
            from nemo_cached_verifier import ContinuationDeclined

            raise ContinuationDeclined("initial_context")
        elif checkpoint is None and 0 < (filler := sorted_padding(lm, len(embeddings))) < max_tokens:
            # Verification keeps a filler token only where greedy decoding emits it anyway,
            # and never more of them than the token limit allows.
            state, hint = verified_preview(lm, embeddings, [model.config.pad_token_id] * filler)
            stages.mark("prefill")
        if state is None:
            hint = []
            state = prefill(lm, embeddings, checkpoint)
            stages.mark("prefill")
    stages.count(hint_offered=k, hint_accepted=len(hint))
    rejected = k - len(hint)
    typical = 5 <= audio_seconds <= 15 and 3 <= len(hint) <= k <= PREVIEW_TOKENS
    # A long draft can disagree at the first word and still contain the rest.
    # Reanchor only after an ordinary target round verifies a unique three-token match.
    recover_hint = checkpoint is None and k <= fit and rejected >= 8 and (typical or long_recording)
    widened = recover_hint and typical and depth == 8 and rejected <= 16
    if len(hint) > PREVIEW_TOKENS and checkpoint is None and depth == 8:
        depth = 11
    elif widened:
        depth = 12
    cache, draft_cache, draft_hidden, current = state
    del state
    yield from hint
    yield current
    remaining = max_tokens - len(hint) - 1
    confirmed = [*hint, current] if recover_hint else []
    initial_draft = (punctuation_draft(model._tokenizer, offered, len(hint), current, remaining)
                     if recover_hint and typical else [])
    if alternates and recover_hint and long_recording:
        initial_draft = alternate_draft(offered, alternates, confirmed, depth, remaining)
        if initial_draft:
            stages.count(alternate_proposals=len(initial_draft))
    witness = (completed_pause_draft(offered, scheduled, len(hint), current, depth, remaining)
               if widened and not initial_draft else [])
    if witness and require_scores and supported_suffix_length(offered, first_pass, len(hint) + 1, depth, eos) != depth:
        witness = []
    first_recovery = True
    committed_rows = len(embeddings) + len(hint)
    pinned = native is not None and native.pinned_draft
    widen_next = False
    splice_start = None
    while remaining and current not in eos:
        # The caller handled the tokens yielded so far.
        stages.mark("emit")
        with mx.stream(generation_stream):
            if checkpoint is not None:
                checkpoint()
            offset = draft_cache[0].offset
            proposals = []
            if first_recovery:
                proposals = initial_draft
            elif recover_hint:
                proposals = reanchor_hint(offered, confirmed, depth, remaining)
            extend = (first_recovery and recover_hint and not proposals
                      and (long_recording or rejected - 1 >= 2 * depth))
            full_older_splice = first_recovery and long_recording and len(proposals) == 48 and bool(first_pass)
            first_recovery = False
            if proposals:
                recover_hint = False
            if witness:
                proposals, witness = witness, []
            count = 0 if proposals else min(12 if widen_next else depth, remaining - 1)
            if widen_next and count > depth:
                stages.count(widened_after_splice=1)
            widen_next = False
            draft_tokens = []
            for index in range(count):
                token = propose(draft_hidden[:, -1], draft, lm.lm_head)
                draft_tokens.append(token)
                if index + 1 < count:
                    embedding = lm.backbone.embeddings(token.reshape(1, 1))
                    draft_hidden = lm.mtp(embedding, draft_hidden[:, -1:], draft_cache)
            if draft_tokens:
                proposals = mx.stack(draft_tokens).tolist()
            resumed_width = 0
            if splice_start is not None:
                extended = extend_verified_splice(proposals, offered, splice_start, remaining, first_pass)
                if extended is not proposals:
                    stages.count(resumed_splice_extra=len(extended) - len(proposals))
                    resumed_width = len(extended)
                    proposals = extended
                splice_start = None
            stages.mark("draft")
            # Keep the original verification batch shape when a draft hits EOS.
            for i, token in enumerate(proposals):
                if token in eos:
                    proposals = proposals[:i + 1]
                    break
            if extend:
                limit = 48 if long_recording else 24
                extended = supported_recovery_draft(
                    proposals, offered, len(hint), depth, remaining, limit, eos, first_pass, allow_shift=long_recording)
                if extended is not proposals:
                    stages.count(agreement_extra=len(extended) - len(proposals))
                    proposals = extended

            for layer in cache or ():
                if isinstance(layer, MambaCache):
                    layer.recording = True
            inputs = lm.backbone.embeddings(mx.array([[current, *proposals]]))
            # Stop may interrupt target verification after the preview has already drafted
            # a continuation. The final request can verify those IDs against its own audio.
            if pending is not None:
                pending[:] = proposals[:-1] if proposals and proposals[-1] in eos else proposals
            started = time.perf_counter() if capture is not None else 0
            if native is not None:
                predictions, hidden = native.score_hidden(inputs, inputs.shape[1], prefix=committed_rows)
            else:
                hidden = target_hidden(lm.backbone, inputs, cache, checkpoint)
            if pending is not None:
                pending.clear()
            if native is None:
                predictions = mx.argmax(lm.lm_head(hidden)[0], axis=-1).tolist()
            if capture is not None:
                capture.save(lm, inputs, proposals, predictions, (time.perf_counter() - started) * 1000, current)
            stages.mark("verify")
            accepted = 0
            for proposal, prediction in zip(proposals, predictions):
                if proposal != prediction:
                    break
                accepted += 1
            output = predictions[:accepted + 1]
            if native is not None:
                native.record_round(len(proposals), accepted, any(token in eos for token in output))
            if depth == 8 and resumed_width >= 16 and accepted == resumed_width:
                # One wider rollout after the target proves the resumed suffix.
                widen_next = True
            if widened and accepted < 8:
                depth = 8
                widened = False
            if full_older_splice and accepted == 48:
                # The fully verified splice and its bonus locate the next old position.
                splice_start = unique_anchor(offered, output[-3:], len(confirmed) + len(output))
            if recover_hint:
                confirmed.extend(output)
            # The round that ends the transcript needs no caches for a next round.
            if not (len(output) >= remaining or any(token in eos for token in output)):
                if native is not None:
                    committed_rows += len(output)
                if pinned:
                    pinned_started = time.perf_counter()
                    hidden = target_hidden(lm.backbone, inputs, cache, checkpoint)
                if cache is not None:
                    lm.finish_verification(cache, len(output), len(proposals) - accepted)
                draft_cache[0].trim(draft_cache[0].offset - offset)
                draft_hidden = draft_tail(lm.mtp, lm.backbone.embeddings(mx.array([output])),
                                          hidden[:, :len(output)], draft_cache)
                mx.eval(draft_hidden, [layer.state for layer in cache or ()], draft_cache[0].state)
                if pinned:
                    native.record_pinned(pinned_started, inputs.shape[1])
            stages.mark("repair")
            stages.count(passes=1, proposed=len(proposals), accepted=accepted)
        for current in output:
            yield current
            if current in eos:
                return
        remaining -= len(output)


def audio_tokens(model, audio, draft, depth, max_tokens, hint=(), checkpoint=None,
                 stages=NO_STAGES, pending=None, alternates=(), scheduled=(), native_hint=()):
    prompt = resolve_prompt("asr", None, None, None, model.config.audio_locator_tag)
    # The helper keeps one wired limit for its lifetime (mlx-serve.py main), so requests do
    # not raise and restore it.
    _, embeddings = model._prepare_inputs(audio, prompt, None, False)
    # _prepare_inputs returns a lazy slice made on the default stream, and decoding runs
    # on generation_stream. An unevaluated input from another stream makes the first
    # decoder pass wait on a fence in a command buffer MLX commits only after encoding
    # much of that pass, so the GPU starts late. Evaluating the slice here costs nothing.
    mx.eval(embeddings)
    stages.encoded(embeddings)
    seconds = getattr(audio, "size", 0) / model.sample_rate if hint and checkpoint is None else 0.0
    yield from verified_tokens(model, embeddings, draft, depth, max_tokens, hint, checkpoint, stages,
                               seconds, pending, alternates, scheduled, native_hint)


def transcribe(model, audio, draft, depth, max_tokens, hint=(), stages=NO_STAGES, alternates=(),
               scheduled=(), native_hint=()):
    decoder = StreamingDetokenizer(model._tokenizer, skip_special_tokens=False)
    for token in audio_tokens(model, audio, draft, depth, max_tokens, hint, stages=stages,
                              alternates=alternates, scheduled=scheduled, native_hint=native_hint):
        if token in model.config.eos_token_id:
            break
        decoder.add_token(token)
        stages.count(tokens=1)
    decoder.finalize()
    stages.mark("emit")
    return decoder.text.strip()
