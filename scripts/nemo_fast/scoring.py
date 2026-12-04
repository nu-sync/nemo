"""Forkable target caches for one recording, with correction at any scored row.

Projection rows from previous text are inserted only at finalization. Each
forward owns its mutable cache containers. A stopped update can be discarded
without mutating the last publication.
"""
from dataclasses import dataclass
from functools import cache

from . import projection


class Interrupted(Exception):
    pass


@cache
def scan_kernel():
    # Use the pinned depth-one verifier's FP32 arithmetic, with row count a
    # runtime input so arbitrary suffix lengths share one Metal specialization.
    import mlx.core as mx
    from nemo_mlx.spec import _SSM_M_SRC

    return mx.fast.metal_kernel(
        name="nemo_suffix_scan", input_names=["X", "A_log", "B", "C", "D", "dt", "state_in", "length"],
        output_names=["out", "state_out"], source="const int M = length[0];\n" + _SSM_M_SRC)


def scan(m, x, b, c, dt, initial):
    import mlx.core as mx
    from mlx_audio.lm.models.ssm import compute_dt

    n = x.shape[1]
    h, d, g, s = m.num_heads, m.head_dim, m.n_groups, m.ssm_state_size
    if x.shape[0] != 1 or not n or initial.dtype != mx.float32:
        raise ValueError("Expected one nonempty continuation with FP32 recurrent state")
    f = mx.float32
    y, state = scan_kernel()(
        inputs=[x.astype(f), m.A_log, b.astype(f), c.astype(f), m.D,
                compute_dt(dt, m.dt_bias, m.time_step_limit), initial, mx.array([n], mx.int32)],
        template=[("T", f), ("U", f), ("Dh", d), ("Ds", s), ("H", h), ("G", h // g), ("NG", g)],
        grid=(32, d, h), threadgroup=(32, 8, 1), output_shapes=[x.shape, initial.shape],
        output_dtypes=[f, f])
    return y.astype(x.dtype), state


@dataclass
class Prefix:
    layers: list
    inputs: object
    hidden: object

    def fork(self, tr):
        layers = tr.model.make_cache()
        for dst, src in zip(layers, self.layers, strict=True):
            dst.state = list(src.state)
        return Prefix(layers, self.inputs, self.hidden)


@dataclass
class Bridge:
    """Previously matched text projections, optionally including the fixed template."""

    matched: int
    template: int
    pairs: list
    hidden: object

    def ending(self, offered):
        n = min(self.matched - 1, offered - 4)
        if n <= 0:
            return None
        rows = self.template + n
        return Bridge(n + 1, self.template,
                      [tuple(x[..., :rows, :] for x in pair) for pair in self.pairs],
                      self.hidden[:, :rows])


def instructions(tr):
    import mlx.core as mx

    ids = tr.prompt_ids()
    with mx.stream(tr.gen_stream):
        inputs = tr.spec.bb.embeddings(mx.array(ids[:ids.index(tr.audio_token)]))
        layers = tr.model.make_cache()
        hidden = tr.spec._backbone(inputs[None], layers)
        mx.eval(inputs, hidden, [c.state for c in layers])
    return Prefix(layers, inputs, hidden)


def join(x, part, split, axis=1):
    import mlx.core as mx

    left, right = mx.split(x, [split], axis=axis)
    return mx.concatenate([left, part, right], axis=axis)


def attend(m, x, layer, pair, split):
    """Prompt queries cannot see inserted text. Ending queries see the full prefix."""
    import mlx.core as mx
    from mlx_audio.lm.models.base import scaled_dot_product_attention

    def project(p, heads):
        return p(x).reshape(1, x.shape[1], heads, -1).transpose(0, 2, 1, 3)

    q = project(m.q_proj, m.num_heads)
    k = join(project(m.k_proj, m.num_key_value_heads), pair[0], split, 2)
    v = join(project(m.v_proj, m.num_key_value_heads), pair[1], split, 2)
    prior = layer.offset + split
    k, v = layer.update_and_fetch(k, v)

    def query(q, k, v):
        return scaled_dot_product_attention(q, k, v, cache=layer, scale=m.scale, mask="causal")

    y = mx.concatenate([query(q[:, :, :split], k[:, :, :prior], v[:, :, :prior]),
                        query(q[:, :, split:], k, v)], axis=2)
    return m.o_proj(y.transpose(0, 2, 1, 3).reshape(1, x.shape[1], -1))


def recurrent(m, x, layer, pair, split):
    import mlx.core as mx

    width = m.intermediate_size
    gate, raw, dt = mx.split(m.in_proj(x), [width, width + m.conv_dim], axis=-1)
    window, initial = layer[0], layer[1]
    if pair:
        raw = join(raw, pair[0], split)
        dt = join(dt, pair[1], split)
    conv = m._conv(raw, layer, None)
    args = (*mx.split(conv, [width, width + m.n_groups * m.ssm_state_size], axis=-1), dt)
    if initial is None:
        y = m._ssm(*args, layer, None)
    else:
        y, layer[1] = scan(m, *args, initial)
    if pair:
        y = mx.concatenate([y[:, :split], y[:, split + pair[0].shape[1]:]], axis=1)
    layer.advance(y.shape[1])
    return m.out_proj(m.norm(y, gate)), (m, window, raw, args, initial)


@dataclass
class Forward:
    state: Prefix
    start: int
    history: dict

    def keep(self, tr, end, *, fork=False):
        """Restore a boundary without reprojecting rows or modifying a published cache."""
        import mlx.core as mx
        from mlx_audio.lm.models.cache import KVCache

        n = end - self.start
        drop = len(self.state.inputs) - end
        if n <= 0 or drop <= 0:
            raise ValueError("Invalid rewind boundary")
        state = self.state.fork(tr) if fork else self.state
        for i, entry in enumerate(state.layers):
            if isinstance(entry, KVCache):
                if entry.offset != end + drop or entry.trim(drop) != drop:
                    raise ValueError("Unexpected attention offset")
                continue
            m, window, raw, args, initial = self.history[i]
            if initial is None:
                entry[0] = raw[:, n - (m.conv_kernel_size - 1):n]
                entry[1] = None
                m._ssm(*(x[:, :n] for x in args), entry, None)
            else:
                entry[0] = mx.concatenate([window, raw[:, :n]], axis=1)[:, -window.shape[1]:]
                _, entry[1] = scan(m, *(x[:, :n] for x in args), initial)
        state.inputs = state.inputs[:end]
        state.hidden = state.hidden[:, :end]
        mx.eval(state.inputs, state.hidden, [c.state for c in state.layers])
        return state

    def projections(self, start):
        """Save views before correction rewinds attention. Copy only the matching rows later."""
        pairs = []
        for i, entry in enumerate(self.state.layers):
            if i in self.history:
                _, _, raw, args, _ = self.history[i]
                pairs.append((raw[:, start - self.start:], args[3][:, start - self.start:]))
            else:
                pairs.append(tuple(x[:, :, start:] for x in entry.state))
        return pairs, self.state.hidden[:, start:]


def matching(views, proposal, corrected, template):
    import mlx.core as mx

    n = shared(proposal, corrected)
    if n < 2:
        return None
    pairs, hidden = views
    indices = mx.arange(template + n - 1)

    def own(x):
        return mx.take(x, indices, axis=x.ndim - 2)

    result = Bridge(n, template, [tuple(own(x) for x in pair) for pair in pairs], own(hidden))
    mx.eval(result.hidden, result.pairs)
    return result


def forward(tr, inputs, *, prefix=None, bank=None, narrow=False, final=False,
            bridge=None, prompt_length=0, check=None):
    """Run a single unpadded prompt or continuation on the generation stream."""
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
        x = mx.concatenate([x[:, :split], x[:, split + bridge.hidden.shape[1]:]], axis=1)
    mask = create_attention_mask(x, state.layers[bb.fa_idx])
    if create_ssm_mask(x, state.layers[bb.ssm_idx]) is not None:
        raise ValueError("Expected an unpadded prompt")
    history = {}
    i = 0
    for j, layer in enumerate(bb.layers, 1):
        kind = layer.block_type
        if kind == "E":
            if bank is None:
                x = layer(x)
            else:
                x = x + projection.experts(layer.mixer, layer.norm(x), bank, narrow=narrow, final=final)
        else:
            entry = state.layers[i]
            pair = bridge.pairs[i] if bridge else None
            if kind == "M":
                y, history[i] = recurrent(layer.mixer, layer.norm(x), entry, pair, split)
                x = x + y
            elif kind == "*":
                if pair:
                    x = x + attend(layer.mixer, layer.norm(x), entry, pair, split)
                else:
                    x = layer(x, mask=mask, cache=entry)
            else:
                raise ValueError("Unexpected target block")
            i += 1
        if check and j in (len(bb.layers) // 4, len(bb.layers) // 2, len(bb.layers) * 3 // 4):
            check(x)
    if i != len(state.layers):
        raise ValueError("Incomplete target history")
    if bridge:
        x = join(x, bridge.hidden, split)
    state.hidden = mx.concatenate([prefix.hidden, x], axis=1) if prefix else x
    state.inputs = mx.concatenate([prefix.inputs, inputs]) if prefix else inputs
    return Forward(state, start, history)


def shared(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def agreement(offer, ids, eos):
    """Return the accepted length and how many predictions the offer overrode."""
    if len(ids) != len(offer)+1 or any(t in eos for t in offer):
        raise ValueError("Invalid offer or prediction count")
    pos = skipped = 0
    while pos < len(offer):
        if offer[pos] == ids[pos]:
            pos += 1
            continue
        run = differing = 0
        for j in range(pos, min(pos+14, len(offer))):
            if ids[j] in eos:
                break
            if offer[j] == ids[j]:
                run += 1
            else:
                differing += 1
                run = 0
            if differing > 3 or skipped+differing > 8:
                break
            if run == 6:
                skipped += differing
                pos = j+1
                break
        if run != 6:
            break
    return pos, skipped


def seed(m, h, e, cache):
    """Populate all draft keys and values, evaluating only the final query."""
    import mlx.core as mx
    from mlx_audio.lm.models.base import scaled_dot_product_attention

    x = m.eh_proj(mx.concatenate([m.enorm(e), m.hnorm(h)], axis=-1))
    a = m.attn.mixer
    hn = m.attn.norm(x)
    length = x.shape[1]
    k, v = (p(hn).reshape(1, length, a.num_key_value_heads, -1).transpose(0, 2, 1, 3)
            for p in (a.k_proj, a.v_proj))
    keys, values = cache.update_and_fetch(k, v)
    q = a.q_proj(hn[:, -1:]).reshape(1, 1, a.num_heads, -1).transpose(0, 2, 1, 3)
    y = scaled_dot_product_attention(q, keys, values, cache=cache, scale=a.scale, mask=None)
    return m.moe(x[:, -1:] + a.o_proj(y.transpose(0, 2, 1, 3).reshape(1, 1, -1)))


def decode(tr, state, next_id, remaining, *, initial=False, narrow=False, check=None):
    """Use fresh speculative state. Only target verification narrows on long prompts."""
    from copy import copy

    import mlx.core as mx
    from mlx_audio.lm.models.cache import KVCache

    if next_id in tr.eos or remaining <= 0:
        return []
    spec = copy(tr.spec)
    spec.stats = dict(spec.stats)
    first = mx.array([next_id], dtype=mx.uint32)
    following = mx.concatenate([state.inputs[1:], spec.bb.embeddings(first)])
    spec.mcache = KVCache()
    args = (spec._h(state.hidden), following[None], spec.mcache)
    predicted = spec._draft_tok(spec.mtp(*args) if initial else seed(spec.mtp, *args))
    gates = [b.mixer.gate for b in spec.bb.layers if b.block_type == "E"] if narrow else []
    original = [g.top_k for g in gates]
    build = spec._verify_build
    if check:
        def checked(*args):
            check()
            return build(*args)
        spec._verify_build = checked
    try:
        # Only this engine's dedicated inference thread enters the target.
        for gate in gates:
            gate.top_k = 3
        return spec.decode(state.layers, first, [predicted], remaining)
    finally:
        for gate, width in zip(gates, original):
            gate.top_k = width
        # Break the bound-method cycle and release this utterance's cache.
        if check:
            del spec._verify_build
        spec.mcache = None


def initial(tr, rows, *, stopped=None):
    """Fork the stock first prefill twelve speech rows back, before decoding mutates it."""
    import mlx.core as mx

    def check():
        if stopped():
            raise Interrupted

    ids = tr.prompt_ids()
    keep = ids.index(tr.audio_token) + rows.shape[1] - 12
    tokens, emb = tr.build_inputs(ids, rows)
    if rows.shape[1] <= 12 or len(tokens) - 1 > tr.prefill_step_size:
        raise ValueError("Unsupported initial prompt length")
    with mx.stream(tr.gen_stream):
        first = forward(tr, emb[:-1])
        fixed = first.keep(tr, keep, fork=True)
        state = first.state
        last = tr.spec._backbone(emb[None, -1:], state.layers)
        next_id = mx.argmax(tr.spec.llm.lm_head(tr.spec.bb.norm_f(last))).item()
        state.inputs = emb
        state.hidden = mx.concatenate([state.hidden, last], axis=1)
        try:
            if stopped is not None:
                check()
            offer = decode(tr, state, next_id, 512, initial=True,
                           check=check if stopped is not None else None)
        except Interrupted:
            # The fork predates decode. Retain it and one tentative token,
            # but never accept that fragment without scoring the full ending.
            return fixed, (() if next_id in tr.eos else (next_id,)), True
    return fixed, tuple(offer), False


def score(tr, bank, rows, prefix, offer, *, final, bridge=None, check=None, template=0, strict=False):
    """Correct a proposal. Only final scoring can retain text or accept bounded disagreement."""
    import mlx.core as mx

    ids = tr.prompt_ids()
    tokens, emb = tr.build_inputs(ids, rows)
    n = len(prefix.inputs)
    if n >= len(tokens) or not offer or any(t in tr.eos for t in offer):
        raise ValueError("Invalid proposal or acoustic prefix")
    narrow = n > 224
    if check:
        check()
    with mx.stream(tr.gen_stream):
        text = tr.spec.bb.embeddings(mx.array(offer, mx.uint32))
        inputs = mx.concatenate([emb[n:], text])
        result = forward(tr, inputs, prefix=prefix, bank=bank, narrow=narrow, final=final,
                         bridge=bridge, prompt_length=len(tokens), check=check)
        held = bridge.matched if bridge else 0
        hidden = result.state.hidden[:, len(tokens) - 1 + held:]
        predicted = mx.argmax(tr.spec.llm.lm_head(tr.spec.bb.norm_f(hidden))[0], axis=-1)
        mx.eval(predicted, result.state.inputs, result.state.hidden,
                [layer.state for layer in result.state.layers])
        predictions = predicted.tolist()
        if len(predictions) != len(offer) + 1 - held:
            raise ValueError("Misaligned proposal")
        if check:
            check()
        if final:
            if strict:
                accepted = shared(offer[held:], predictions)
            else:
                accepted, _ = agreement(offer[held:], predictions, tr.eos)
            fixed = views = None
        else:
            accepted = shared(offer, predictions)
            keep = ids.index(tr.audio_token) + rows.shape[1] - 12
            fixed = result.keep(tr, keep, fork=True) if keep > n else prefix
            views = result.projections(len(tokens) - template)
        matched = held + accepted
        state = (result.keep(tr, len(tokens) + matched) if matched < len(offer)
                 else result.state)
        tail = decode(tr, state, predictions[accepted], 512 - matched, narrow=narrow, check=check)
        corrected = tuple(offer[:matched]) + tuple(tail)
        projected = matching(views, offer, corrected, template) if views else None
        return corrected, fixed, projected
