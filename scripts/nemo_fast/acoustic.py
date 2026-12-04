"""Recompute speech around the published boundary with full-recording normalization."""


def encode(tr, audio, prefix, *, final, check):
    import mlx.core as mx
    from mlx_audio.stt.models.nemotron_transcribe.perception import normalize_features

    if check:
        check()
    p = tr.model.perception
    enc = p.encoder
    mel = p.preprocessor(mx.array(audio, dtype=mx.float32))
    factor = enc._factor
    total = (mel.shape[-1] + factor - 1) // factor
    if factor != 8 or total > enc._config.get("online_inference_length", 500):
        # Multiple speech windows cannot provide the single-window ending evidence.
        result = p.proj(enc(mel))
        mx.eval(result)
        return result, None

    ids = tr.prompt_ids()
    start = ids.index(tr.audio_token)
    retained = len(prefix.inputs) - start
    short = len(ids) - 1 + retained <= 224
    overlap = 16 if short else 48
    skip = 0
    if (final or not short) and overlap < retained < total:
        skip = retained - overlap
    tail = mel[:, :, skip * factor:]
    normalized = normalize_features(mel)[:, :, skip * factor:].astype(enc.asr_norm.weight.dtype)
    model = enc.asr_encoder
    x, lengths = model.pre_encode(normalized, mx.array([tail.shape[-1]]))
    if check:
        # Same single-window encoder, with Stop checks after each third.
        valid = mx.arange(x.shape[1])[None, :] < lengths[:, None]
        mask = valid[:, None, None, :]
        x = model.embed_norm(x * model._scale)
        n = len(model.layers)
        for j, layer in enumerate(model.layers, 1):
            x = layer(x, mask)
            if j in (n // 3, 2 * n // 3, n):
                check(x)
        speech = model.final_norm(x)
    else:
        speech = model(x, lengths)
    mx.async_eval(speech)
    rows = speech.shape[1]
    if rows + skip != total:
        raise ValueError("Incomplete speech window")
    speaker = enc.diarization_model(tail, mx.array([rows * factor]))
    pooled = speaker.astype(mx.float32).reshape(1, rows, factor, -1).mean(axis=2)
    fused = enc.fuse(speech, pooled)
    if skip:
        fresh = p.proj(fused[:, overlap:])
        old = prefix.inputs[None, start:]
        result = mx.concatenate([old.astype(fresh.dtype), fresh], axis=1)
    else:
        result = p.proj(fused)
    if result.shape[1] != total:
        raise ValueError("Incomplete acoustic coverage")
    mx.eval(result)
    return result, (speech, pooled)
