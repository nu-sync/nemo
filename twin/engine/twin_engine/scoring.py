"""Clean-room LLM forward, Layer-51 pruning, CTC-guided Bridge rewind, strict verification,
and fast `whole_from_instructions()` for <1 s clips.

Accuracy guarantees:
  - Always full 6-expert routing (NO 3-expert narrowing on >14.4 s clips).
  - NO batch-dependent `reroute(60%)` expert dropping.
  - Always `strict=True` (NEVER discards target-model corrections via `agreement()`).
"""

from copy import copy
from dataclasses import dataclass

from . import kernels


class Interrupted(Exception):
    pass


@dataclass
class Prefix:
    layers: list
    inputs: object
    hidden: object

    def fork(self, tr) -> "Prefix":
        layers = tr.model.make_cache()
        for dst, src in zip(layers, self.layers, strict=True):
            dst.state = list(src.state)
        return Prefix(layers, self.inputs, self.hidden)


@dataclass
class Bridge:
    matched: int
    template: int
    pairs: list
    hidden: object

    def slice_prefix(self, offered: int, *, keep_tail: int = 4) -> "Bridge | None":
        """Retain cached projections for up to `offered - keep_tail` tokens (CTC-guided)."""
        n = min(self.matched - 1, offered - keep_tail)
        if n <= 0:
            return None
        rows = self.template + n
        return Bridge(
            n + 1,
            self.template,
            [tuple(x[..., :rows, :] for x in pair) for pair in self.pairs],
            self.hidden[:, :rows],
        )


def build_instructions(tr) -> Prefix:
    """Precompute the constant 56-token instruction prefix once at engine startup."""
    import mlx.core as mx

    ids = tr.prompt_ids()
    with mx.stream(tr.gen_stream):
        inputs = tr.spec.bb.embeddings(mx.array(ids[: ids.index(tr.audio_token)]))
        layers = tr.model.make_cache()
        hidden = tr.spec._backbone(inputs[None], layers)
        mx.eval(inputs, hidden, [c.state for c in layers])
    return Prefix(layers, inputs, hidden)


def _join(x, part, split: int, axis: int = 1):
    import mlx.core as mx

    left, right = mx.split(x, [split], axis=axis)
    return mx.concatenate([left, part, right], axis=axis)


def _attend(m, x, layer, pair, split: int):
    import mlx.core as mx
    from mlx_audio.lm.models.base import scaled_dot_product_attention

    def project(p, heads):
        return p(x).reshape(1, x.shape[1], heads, -1).transpose(0, 2, 1, 3)

    q = project(m.q_proj, m.num_heads)
    k = _join(project(m.k_proj, m.num_key_value_heads), pair[0], split, 2)
    v = _join(project(m.v_proj, m.num_key_value_heads), pair[1], split, 2)
    prior = layer.offset + split
    k, v = layer.update_and_fetch(k, v)

    def query(q_, k_, v_):
        return scaled_dot_product_attention(q_, k_, v_, cache=layer, scale=m.scale, mask="causal")

    y = mx.concatenate(
        [query(q[:, :, :split], k[:, :, :prior], v[:, :, :prior]), query(q[:, :, split:], k, v)],
        axis=2,
    )
    return m.o_proj(y.transpose(0, 2, 1, 3).reshape(1, x.shape[1], -1))


def _recurrent(m, x, layer, pair, split: int, use_fusions: bool):
    import mlx.core as mx

    width = m.intermediate_size
    gate, raw, dt = mx.split(m.in_proj(x), [width, width + m.conv_dim], axis=-1)
    window, initial = layer[0], layer[1]
    if pair:
        raw = _join(raw, pair[0], split)
        dt = _join(dt, pair[1], split)
    conv = m._conv(raw, layer, None)
    args = (*mx.split(conv, [width, width + m.n_groups * m.ssm_state_size], axis=-1), dt)
    if initial is None:
        y = m._ssm(*args, layer, None)
    elif use_fusions:
        y, layer[1] = kernels.suffix_scan_bf16(m, *args, initial)
    else:
        y, layer[1] = _scan_fp32(m, *args, initial)
    if pair:
        y = mx.concatenate([y[:, :split], y[:, split + pair[0].shape[1] :]], axis=1)
    layer.advance(y.shape[1])
    return m.out_proj(m.norm(y, gate)), (m, window, raw, args, initial)


def _scan_fp32(m, x, b, c, dt, initial):
    import mlx.core as mx
    from mlx_audio.lm.models.ssm import compute_dt
    from nemo_mlx.spec import _SSM_M_SRC

    n = x.shape[1]
    h, d, g, s = m.num_heads, m.head_dim, m.n_groups, m.ssm_state_size
    k = mx.fast.metal_kernel(
        name="twin_scan_fp32_fallback",
        input_names=["X", "A_log", "B", "C", "D", "dt", "state_in", "length"],
        output_names=["out", "state_out"],
        source="const int M = length[0];\n" + _SSM_M_SRC,
    )
    f = mx.float32
    y, state = k(
        inputs=[
            x.astype(f),
            m.A_log,
            b.astype(f),
            c.astype(f),
            m.D,
            compute_dt(dt, m.dt_bias, m.time_step_limit),
            initial,
            mx.array([n], mx.int32),
        ],
        template=[("T", f), ("U", f), ("Dh", d), ("Ds", s), ("H", h), ("G", h // g), ("NG", g)],
        grid=(32, d, h),
        threadgroup=(32, 8, 1),
        output_shapes=[x.shape, initial.shape],
        output_dtypes=[f, f],
    )
    return y.astype(x.dtype), state


@dataclass
class ForwardResult:
    state: Prefix
    start: int
    history: dict
    pruned_tail: object | None = None

    def keep(self, tr, end: int, *, fork: bool = False, use_fusions: bool = True, check=None) -> Prefix:
        """Rewind KV and Mamba caches cleanly to `end` without mutating published state."""
        import mlx.core as mx
        from mlx_audio.lm.models.cache import KVCache

        n = end - self.start
        drop = len(self.state.inputs) - end
        if n <= 0 or drop <= 0:
            raise ValueError(f"Invalid rewind boundary end={end} start={self.start} len={len(self.state.inputs)}")
        state = self.state.fork(tr) if fork else self.state
        for i, entry in enumerate(state.layers):
            if isinstance(entry, KVCache):
                if entry.offset != end + drop or entry.trim(drop) != drop:
                    raise ValueError("Unexpected attention offset during rewind")
                continue
            m, window, raw, args, initial = self.history[i]
            if initial is None:
                entry[0] = raw[:, n - (m.conv_kernel_size - 1) : n]
                entry[1] = None
                m._ssm(*(x[:, :n] for x in args), entry, None)
            else:
                entry[0] = mx.concatenate([window, raw[:, :n]], axis=1)[:, -window.shape[1] :]
                if use_fusions:
                    _, entry[1] = kernels.suffix_scan_bf16(m, *(x[:, :n] for x in args), initial)
                else:
                    _, entry[1] = _scan_fp32(m, *(x[:, :n] for x in args), initial)
            if check and i % 8 == 7:
                check()
        state.inputs = state.inputs[:end]
        state.hidden = state.hidden[:, :end]
        mx.eval(state.inputs, state.hidden, [c.state for c in state.layers])
        return state

    def projections(self, start: int):
        pairs = []
        for i, entry in enumerate(self.state.layers):
            if i in self.history:
                _, _, raw, args, _ = self.history[i]
                pairs.append((raw[:, start - self.start :], args[3][:, start - self.start :]))
            else:
                pairs.append(tuple(x[:, :, start:] for x in entry.state))
        return pairs, self.state.hidden[:, start:]


def _shared_prefix(a, b) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def _build_bridge(views, proposal, corrected, template: int) -> Bridge | None:
    import mlx.core as mx

    n = _shared_prefix(proposal, corrected)
    if n < 2:
        return None
    pairs, hidden = views
    indices = mx.arange(template + n - 1)

    def own(arr):
        return mx.take(arr, indices, axis=arr.ndim - 2)

    result = Bridge(n, template, [tuple(own(x) for x in pair) for pair in pairs], own(hidden))
    mx.eval(result.hidden, result.pairs)
    return result


def forward(
    tr,
    inputs,
    *,
    prefix: Prefix | None = None,
    use_fusions: bool = True,
    bridge: Bridge | None = None,
    prompt_length: int = 0,
    prune_tail_rows: int = 0,
    check=None,
) -> ForwardResult:
    """Run all 52 blocks (full 6 experts) with 4-layer preemption and optional Layer-51 pruning."""
    import mlx.core as mx
    from mlx_audio.lm.models.base import create_attention_mask, create_ssm_mask

    bb = tr.spec.bb
    state = prefix.fork(tr) if prefix else Prefix(tr.model.make_cache(), None, None)
    start = len(prefix.inputs) if prefix else 0
    split = prompt_length - start - (bridge.template if bridge else 0)
    x = inputs[None]
    if bridge:
        if split <= 0 or split + bridge.hidden.shape[1] >= len(inputs):
            raise ValueError("Invalid text bridge")
        x = mx.concatenate([x[:, :split], x[:, split + bridge.hidden.shape[1] :]], axis=1)

    mask = create_attention_mask(x, state.layers[bb.fa_idx])
    if create_ssm_mask(x, state.layers[bb.ssm_idx]) is not None:
        raise ValueError("Expected unpadded prompt")

    history = {}
    cache_idx = 0
    n_layers = len(bb.layers)
    pruned_tail = None

    for j, layer in enumerate(bb.layers, 1):
        kind = layer.block_type
        is_last_expert = j == n_layers and kind == "E" and prune_tail_rows > 0

        if kind == "E":
            if is_last_expert and x.shape[1] > prune_tail_rows:
                # Layer 51 is position-independent: compute ONLY the scored tail rows!
                x_tail = x[:, -prune_tail_rows:]
                xn = layer.norm(x_tail)
                out_tail = (
                    kernels.run_moe_fused(layer.mixer, xn, x_tail)
                    if use_fusions
                    else kernels.run_moe_stock(layer.mixer, xn, x_tail)
                )
                pruned_tail = out_tail
                # Keep shape consistency on x for callers that slice hidden[:, :end]
                x = mx.concatenate([x[:, :-prune_tail_rows], out_tail], axis=1)
            else:
                xn = layer.norm(x)
                x = (
                    kernels.run_moe_fused(layer.mixer, xn, x)
                    if use_fusions
                    else kernels.run_moe_stock(layer.mixer, xn, x)
                )
                if is_last_expert:
                    pruned_tail = x[:, -prune_tail_rows:]
        else:
            entry = state.layers[cache_idx]
            pair = bridge.pairs[cache_idx] if bridge else None
            if kind == "M":
                y, history[cache_idx] = _recurrent(layer.mixer, layer.norm(x), entry, pair, split, use_fusions)
                x = x + y
            elif kind == "*":
                if pair:
                    x = x + _attend(layer.mixer, layer.norm(x), entry, pair, split)
                else:
                    x = layer(x, mask=mask, cache=entry)
            else:
                raise ValueError(f"Unexpected block type {kind!r}")
            cache_idx += 1

        # Zero-cost atomic stop check every 2 layers; sync 4x on large full refreshes (>=200 rows)
        # so Stop preempts refreshes in ~15-20 ms instead of ~40 ms, and 2x on normal small deltas.
        if check and j < n_layers:
            if x.shape[1] >= 200 and j in (10, 20, 30, 40):
                check(x, sync=True)
            elif x.shape[1] < 200 and j in (n_layers // 3, (2 * n_layers) // 3):
                check(x, sync=True)
            elif j % 2 == 0:
                check()

    if cache_idx != len(state.layers):
        raise ValueError("Incomplete target cache traversal")
    if bridge:
        x = _join(x, bridge.hidden, split)
    state.hidden = mx.concatenate([prefix.hidden, x], axis=1) if prefix else x
    state.inputs = mx.concatenate([prefix.inputs, inputs]) if prefix else inputs
    return ForwardResult(state, start, history, pruned_tail=pruned_tail)


def seed_mtp(m, h, e, cache):
    """Populate MTP attention KV cache while evaluating Q/SDPA/O/MoE on only the final row."""
    import mlx.core as mx
    from mlx_audio.lm.models.base import scaled_dot_product_attention

    x = m.eh_proj(mx.concatenate([m.enorm(e), m.hnorm(h)], axis=-1))
    a = m.attn.mixer
    hn = m.attn.norm(x)
    length = x.shape[1]
    k, v = (
        p(hn).reshape(1, length, a.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        for p in (a.k_proj, a.v_proj)
    )
    keys, values = cache.update_and_fetch(k, v)
    q = a.q_proj(hn[:, -1:]).reshape(1, 1, a.num_heads, -1).transpose(0, 2, 1, 3)
    y = scaled_dot_product_attention(q, keys, values, cache=cache, scale=a.scale, mask=None)
    return m.moe(x[:, -1:] + a.o_proj(y.transpose(0, 2, 1, 3).reshape(1, 1, -1)))


def decode_tail(tr, state: Prefix, next_id: int, remaining: int, *, mtp_k: int = 1, check=None):
    """Speculative greedy decode (always full 6 experts) using fresh MTP cache."""
    import mlx.core as mx
    from mlx_audio.lm.models.cache import KVCache

    if next_id in tr.eos or remaining <= 0:
        return []
    spec = copy(tr.spec)
    spec.k = mtp_k
    spec.stats = dict(spec.stats)
    first = mx.array([next_id], dtype=mx.uint32)
    following = mx.concatenate([state.inputs[1:], spec.bb.embeddings(first)])
    spec.mcache = KVCache()
    xm = seed_mtp(spec.mtp, spec._h(state.hidden), following[None], spec.mcache)
    drafts = [spec._draft_tok(xm)]
    for _ in range(mtp_k - 1):
        xm = spec._mtp_fast(xm[:, -1:], spec.bb.embeddings(drafts[-1])[None])
        drafts.append(spec._draft_tok(xm))

    build = spec._verify_build
    if check:
        def checked(*args):
            check()
            return build(*args)
        spec._verify_build = checked
    try:
        return spec.decode(state.layers, first, drafts, remaining)
    finally:
        if check:
            del spec._verify_build
        spec.mcache = None


def whole_from_instructions(tr, instructions: Prefix, rows, *, use_fusions: bool = True, mtp_k: int = 1):
    """Fast whole-utterance decode for <1 s clips: reuses 56-token `instructions`, fused 4-bit
    `_ROWS4`, Layer-51 single-row pruning, 1-row `seed_mtp`, and zero `mx.clear_cache()` stall."""
    import mlx.core as mx

    ids = tr.prompt_ids()
    tokens, emb = tr.build_inputs(ids, rows)
    n = len(instructions.inputs)
    with mx.stream(tr.gen_stream):
        res = forward(
            tr,
            emb[n:],
            prefix=instructions,
            use_fusions=use_fusions,
            prompt_length=len(tokens),
            prune_tail_rows=0,
        )
        last = res.state.hidden[:, -1:]
        next_id = mx.argmax(tr.spec.llm.lm_head(tr.spec.bb.norm_f(last))[0, -1]).item()
        out = decode_tail(tr, res.state, next_id, 512, mtp_k=mtp_k)
        return tuple(int(t) for t in out)


def initial_commit(tr, instructions: Prefix, rows, *, use_fusions: bool = True, mtp_k: int = 1, check=None):
    """First 30B-A4B commit (fully interruptible!), reusing `instructions` and forking 12 rows back."""
    import mlx.core as mx

    ids = tr.prompt_ids()
    audio_start = ids.index(tr.audio_token)
    keep = audio_start + rows.shape[1] - 12
    tokens, emb = tr.build_inputs(ids, rows)
    if rows.shape[1] <= 12:
        raise ValueError("Too short for initial commit")
    n = len(instructions.inputs)
    with mx.stream(tr.gen_stream):
        res = forward(
            tr,
            emb[n:],
            prefix=instructions,
            use_fusions=use_fusions,
            prompt_length=len(tokens),
            check=check,
        )
        fixed = res.keep(tr, keep, fork=True, use_fusions=use_fusions, check=check)
        last = res.state.hidden[:, -1:]
        next_id = mx.argmax(tr.spec.llm.lm_head(tr.spec.bb.norm_f(last))[0, -1]).item()
        try:
            if check:
                check()
            offer = decode_tail(tr, res.state, next_id, 512, mtp_k=mtp_k, check=check)
        except Interrupted:
            return fixed, (() if next_id in tr.eos else (next_id,)), True
        return fixed, tuple(int(t) for t in offer), False


FINISH_LINE_GRACE_ROUNDS = 6


def make_finish_line_check(
    check,
    *,
    final: bool,
    template: int,
    matched: int,
    offered: int,
    max_grace_rounds: int = FINISH_LINE_GRACE_ROUNDS,
):
    """Build `(keep_check, decode_check)` for post-forward commit completion.

    Only applies to non-final, non-refresh commits (`template > 0`) that already finished the
    52-layer forward pass with `matched >= offered - 4` (trailing <=4 token adjustment).
    `keep()` runs only the small delta rewind without interruption, while `decode_tail()` gets
    a strictly bounded grace budget (`max_grace_rounds` verify rounds after `stop_event`) so
    abrupt stops keep fast-accept without making long bursts or `Op::Cancel` uninterruptible.
    """
    if check is None or final or template <= 0 or matched < offered - 4:
        return check, check

    grace_used = 0

    def bounded_check(*args, **kwargs):
        nonlocal grace_used
        try:
            return check(*args, **kwargs)
        except Interrupted:
            grace_used += 1
            if grace_used > max_grace_rounds:
                raise
            return None

    return None, bounded_check


def capture_bridge(
    tr,
    rows,
    fixed: Prefix,
    offer: tuple[int, ...],
    *,
    partial_bridge: Bridge | None = None,
    template: int = 0,
    use_fusions: bool = True,
    check=None,
) -> Bridge | None:
    """Populate full Bridge projections for `offer` after an early rewind or refresh.

    Reuses any valid `partial_bridge` prefix and runs interruptibly from `fixed` (~12 audio rows),
    so subsequent commits and Stop hold the full verified prefix instead of re-scoring from an
    early token and oscillating on 1-ULP BF16 ties.
    """
    import mlx.core as mx

    if len(offer) < 2:
        return partial_bridge
    ids = tr.prompt_ids()
    tokens, emb = tr.build_inputs(ids, rows)
    n = len(fixed.inputs)
    if n >= len(tokens):
        return partial_bridge
    if check:
        check()
    br_in = None
    if (
        partial_bridge is not None
        and partial_bridge.template == template
        and partial_bridge.matched - 1 < len(offer)
        and len(tokens) - n - template > 0
    ):
        br_in = partial_bridge.slice_prefix(len(offer), keep_tail=1)
    with mx.stream(tr.gen_stream):
        text_emb = tr.spec.bb.embeddings(mx.array(offer, mx.uint32))
        inputs = mx.concatenate([emb[n:], text_emb])
        res = forward(
            tr,
            inputs,
            prefix=fixed,
            use_fusions=use_fusions,
            bridge=br_in,
            prompt_length=len(tokens),
            prune_tail_rows=0,
            check=check,
        )
        views = res.projections(len(tokens) - template)
        mx.eval(res.state.hidden, [layer.state for layer in res.state.layers])
        return _build_bridge(views, offer, offer, template)


def score_commit_or_final(
    tr,
    rows,
    prefix: Prefix,
    offer: tuple[int, ...],
    *,
    final: bool,
    use_fusions: bool = True,
    bridge: Bridge | None = None,
    template: int = 0,
    mtp_k: int = 1,
    check=None,
):
    """Full 6-expert strict verification & correction (NEVER discards target corrections)."""
    import mlx.core as mx

    ids = tr.prompt_ids()
    tokens, emb = tr.build_inputs(ids, rows)
    n = len(prefix.inputs)
    if n >= len(tokens) or not offer or any(t in tr.eos for t in offer):
        raise ValueError("Invalid proposal or prefix")
    if check:
        check()
    held = bridge.matched if bridge else 0
    scored_rows = len(offer) + 1 - held

    with mx.stream(tr.gen_stream):
        text_emb = tr.spec.bb.embeddings(mx.array(offer, mx.uint32))
        inputs = mx.concatenate([emb[n:], text_emb])
        # Keep full Layer-51 hidden states (`prune_tail_rows=0`) even on `final=True`: skipping
        # Layer 51 on audio/template rows corrupts `state.hidden` fed into `seed_mtp`, hurting
        # MTP draft acceptance and slowing `decode_tail` by ~25-30% for <2 ms saved on Layer 51.
        res = forward(
            tr,
            inputs,
            prefix=prefix,
            use_fusions=use_fusions,
            bridge=bridge,
            prompt_length=len(tokens),
            prune_tail_rows=0,
            check=check,
        )
        hidden = (
            res.pruned_tail
            if (final and res.pruned_tail is not None)
            else res.state.hidden[:, len(tokens) - 1 + held :]
        )
        predicted = mx.argmax(tr.spec.llm.lm_head(tr.spec.bb.norm_f(hidden))[0], axis=-1)
        mx.eval(
            predicted,
            res.state.inputs,
            res.state.hidden,
            [layer.state for layer in res.state.layers],
        )
        predictions = predicted.tolist()
        if len(predictions) != scored_rows:
            raise ValueError(f"Misaligned predictions: {len(predictions)} != {scored_rows}")
        # STRICT exact prefix agreement — never override target corrections!
        accepted = _shared_prefix(offer[held:], predictions)
        matched = held + accepted
        keep_check, decode_check = make_finish_line_check(
            check,
            final=final,
            template=template,
            matched=matched,
            offered=len(offer),
        )
        if keep_check:
            keep_check()
        if final:
            fixed = views = None
        else:
            keep = ids.index(tr.audio_token) + rows.shape[1] - 12
            fixed = res.keep(tr, keep, fork=True, use_fusions=use_fusions, check=keep_check) if keep > n else prefix
            views = res.projections(len(tokens) - template)

        state = (
            res.keep(tr, len(tokens) + matched, use_fusions=use_fusions, check=keep_check)
            if matched < len(offer)
            else res.state
        )
        tail = decode_tail(tr, state, predictions[accepted], 512 - matched, mtp_k=mtp_k, check=decode_check)
        corrected = tuple(offer[:matched]) + tuple(int(t) for t in tail)
        projected = _build_bridge(views, offer, corrected, template) if views else None
        return corrected, fixed, projected
