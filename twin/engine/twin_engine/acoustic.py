"""Staged acoustic encoder: runs 32-layer ASR encoder FIRST so Fast Pulses and Stop CTC
accepts completely skip the 31-layer Sortformer diarization encoder + fuse + projection!
"""

from dataclasses import dataclass


@dataclass
class AsrStage:
    mel: object
    tail_mel: object
    speech: object
    total_rows: int
    skip_rows: int
    overlap_rows: int
    multi_window: bool = False


def encode_asr_stage(tr, audio_16k, *, retained_rows: int, overlap_rows: int, allow_skip: bool, check=None) -> AsrStage:
    """Run log-mel + 32-layer ASR encoder only (interruptible every 8 layers)."""
    import mlx.core as mx
    from mlx_audio.stt.models.nemotron_transcribe.perception import normalize_features

    if check:
        check()
    p = tr.model.perception
    enc = p.encoder
    mel = p.preprocessor(mx.array(audio_16k, dtype=mx.float32))
    factor = enc._factor
    total = (mel.shape[-1] + factor - 1) // factor
    max_window = enc._config.get("online_inference_length", 500)
    if factor != 8 or total > max_window:
        return AsrStage(mel=mel, tail_mel=mel, speech=None, total_rows=total, skip_rows=0, overlap_rows=0, multi_window=True)

    skip = 0
    if allow_skip and overlap_rows < retained_rows < total:
        skip = retained_rows - overlap_rows
    tail = mel[:, :, skip * factor :]
    normalized = normalize_features(mel)[:, :, skip * factor :].astype(enc.asr_norm.weight.dtype)

    model = enc.asr_encoder
    x, lengths = model.pre_encode(normalized, mx.array([tail.shape[-1]]))
    if check:
        valid = mx.arange(x.shape[1])[None, :] < lengths[:, None]
        mask = valid[:, None, None, :]
        x = model.embed_norm(x * model._scale)
        n_layers = len(model.layers)
        for j, layer in enumerate(model.layers, 1):
            x = layer(x, mask)
            # Zero-cost atomic stop check every 4 layers; only 1 mid-encoder GPU sync!
            if j == n_layers // 2:
                check(x, sync=True)
            elif j % 4 == 0:
                check()
        speech = model.final_norm(x)
    else:
        speech = model(x, lengths)
    mx.eval(speech)
    if speech.shape[1] + skip != total:
        raise ValueError(f"Incomplete speech window: {speech.shape[1]} + {skip} != {total}")
    return AsrStage(
        mel=mel,
        tail_mel=tail,
        speech=speech,
        total_rows=total,
        skip_rows=skip,
        overlap_rows=overlap_rows if skip else 0,
        multi_window=False,
    )


def complete_fusion(tr, stage: AsrStage, prefix_inputs, audio_start: int, *, check=None):
    """Run Sortformer diarization + fusion + modality projection only when needed."""
    import mlx.core as mx

    p = tr.model.perception
    enc = p.encoder
    if stage.multi_window:
        result = p.proj(enc(stage.mel))
        mx.eval(result)
        return result, None

    if check:
        check()
    rows = stage.speech.shape[1]
    factor = enc._factor
    speaker = enc.diarization_model(stage.tail_mel, mx.array([rows * factor]))
    if check:
        check()
    pooled = speaker.astype(mx.float32).reshape(1, rows, factor, -1).mean(axis=2)
    fused = enc.fuse(stage.speech, pooled)
    if stage.skip_rows:
        fresh = p.proj(fused[:, stage.overlap_rows :])
        old = prefix_inputs[None, audio_start:]
        result = mx.concatenate([old.astype(fresh.dtype), fresh], axis=1)
    else:
        result = p.proj(fused)
    if result.shape[1] != stage.total_rows:
        raise ValueError(f"Incomplete acoustic coverage: {result.shape[1]} != {stage.total_rows}")
    mx.eval(result)
    return result, pooled
