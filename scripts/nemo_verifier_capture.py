"""Opt-in capture of final-request target passes for NVR1 replay."""

import json
from pathlib import Path
import struct
import tempfile

import mlx.core as mx
import numpy as np


class Capture:
    def __init__(self, root, embeddings, eos, audio_seconds):
        self.directory = Path(tempfile.mkdtemp(dir=root, prefix="request-"))
        self.embeddings = embeddings
        self.eos = list(eos)
        self.audio_seconds = audio_seconds
        self.committed = []
        self.index = 0

    def save(self, lm, inputs, proposal, predictions, elapsed_ms, current=None):
        accepted = next((i for i, pair in enumerate(zip(proposal, predictions))
                         if pair[0] != pair[1]), len(proposal))
        cached_rows = inputs.shape[1]
        if current is not None:
            history = lm.backbone.embeddings(mx.array(self.committed))[None] if self.committed else None
            prefix = [self.embeddings[None]]
            if history is not None:
                prefix.append(history)
            inputs = mx.concatenate([*prefix, inputs], axis=1)
        rows, width = inputs.shape[1:]
        if width != 2688 or inputs.dtype != mx.bfloat16:
            raise ValueError("capture expected 2688-wide BF16 embeddings")
        if rows > 512:
            return
        heads = len(predictions)
        stem = self.directory / f"{self.index:02d}"
        with stem.with_suffix(".nvr1").open("wb") as stream:
            stream.write(struct.pack("<II", rows, heads))
            stream.write(np.ascontiguousarray(inputs[0].view(mx.uint16), dtype="<u2").data)
        stem.with_suffix(".json").write_text(json.dumps({
            "audio_seconds": self.audio_seconds,
            "rows": rows, "scored_rows": heads, "mlx_pass_rows": cached_rows,
            "prefix_rows": rows - len(proposal), "audio_prompt_rows": len(self.embeddings),
            "proposal": proposal, "committed_before": self.committed,
            "current": current, "mlx_ids": predictions, "accepted": accepted,
            "first_rejection": accepted if accepted < len(proposal) else None,
            "eos": self.eos, "mlx_target_ms": elapsed_ms,
        }, indent=2) + "\n")
        if current is not None:
            self.committed.append(current)
        self.committed.extend(predictions[:accepted])
        self.index += 1
