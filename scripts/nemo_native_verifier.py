"""Resident Rust/Metal target scorer used by the experimental final-request path."""

import atexit
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys


class NativeVerifier:
    def __init__(self, executable, weights, native_recovery=False, *, cached=False):
        self.native_recovery = native_recovery
        self.cached = cached
        self.child = subprocess.Popen(
            [executable, weights, *(["--cached"] if cached else [])],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        try:
            if self.child.stdout.read(4) != (b"NVR2" if cached else b"NVR1"):
                raise RuntimeError("Rust verifier startup failed")
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def close(self):
        try:
            self.child.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        self.child.stdout.close()

    def score(self, lm, embeddings, hint):
        import mlx.core as mx
        import numpy as np

        inputs = (
            embeddings
            if not hint
            else mx.concatenate([embeddings, lm.backbone.embeddings(mx.array(hint))], axis=0)
        )
        rows, width = inputs.shape
        if width != 2688 or inputs.dtype != mx.bfloat16 or rows > 512:
            raise ValueError("Unsupported Rust verifier input")
        heads = len(hint) + 1
        return self.score_request(rows, heads, np.ascontiguousarray(inputs.view(mx.uint16)).data)

    def score_request(self, rows, heads, payload, *, prefix=0):
        self.child.stdin.write(struct.pack("<III", rows, heads, prefix) if self.cached
                               else struct.pack("<II", rows, heads))
        self.child.stdin.write(payload)
        self.child.stdin.flush()
        data = self.child.stdout.read(heads * 4)
        if len(data) != heads * 4:
            raise RuntimeError("Rust verifier stopped during scoring")
        return struct.unpack(f"<{heads}I", data)

    def decode(self, model, embeddings, hint, limit):
        # A pass checks every proposed position against the same full-audio
        # prefix. A disagreement commits exactly one target correction.
        emitted = []
        rounds = 0
        offer = list(hint)
        while len(emitted) < limit:
            fit = 512 - len(embeddings)
            if len(emitted) >= fit:
                return None
            proposal = (emitted + offer)[: min(fit, limit - 1)]
            predictions = self.score(model.llm, embeddings, proposal)
            rounds += 1
            end = len(emitted)
            while end < len(proposal) and proposal[end] == predictions[end]:
                if proposal[end] in model.config.eos_token_id:
                    return proposal[: end + 1]
                end += 1
            emitted = proposal[:end] + [predictions[end]]
            if emitted[-1] in model.config.eos_token_id:
                print(
                    f"[rust-verifier] final passes={rounds} ids={len(emitted)}",
                    file=sys.stderr,
                    flush=True,
                )
                return emitted
            if not self.native_recovery and len(emitted) < limit:
                print("[rust-verifier] nonterminal draft; using MLX recovery", file=sys.stderr, flush=True)
                return None
            offer = proposal[end + 1 :]
        return emitted


def configured(model_dir):
    executable = os.environ.get("NEMO_RUST_VERIFIER")
    if not executable:
        return None
    weights = Path(os.environ["NEMO_RUST_VERIFIER_WEIGHTS"])
    provenance = json.loads((weights / "source.json").read_text())
    index = model_dir / "model.safetensors.index.json"
    if (
        model_dir.resolve() != Path(provenance["model"])
        or hashlib.sha256(index.read_bytes()).hexdigest() != provenance["index_sha256"]
    ):
        raise ValueError("Rust verifier weights must come from the active MLX model directory")
    return NativeVerifier(executable, weights, os.environ.get("NEMO_RUST_VERIFIER_NATIVE_RECOVERY") == "1")
