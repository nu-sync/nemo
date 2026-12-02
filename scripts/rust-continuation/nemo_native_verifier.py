"""Resident Rust/Metal target scorer used by the experimental final-request path."""

import atexit
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys


class FixedPrefixAdmission:
    ROWS = 56
    WIDTH = 2688

    def __init__(self, prefix, rows):
        self.rows = frozenset(rows)
        if len(prefix) != self.ROWS * self.WIDTH * 2 or not self.rows:
            raise ValueError("invalid native fixed-prefix receipt")
        self.prefix = prefix

    @classmethod
    def configured(cls):
        return cls(
            Path(os.environ["NEMO_RUST_VERIFIER_PREFIX_EMBEDDINGS"]).read_bytes(),
            (int(row) for row in os.environ["NEMO_RUST_VERIFIER_PREFIX_ROWS"].split(",")),
        )

    def admits(self, embeddings, offer_length):
        rows, width = embeddings.shape
        # The bank also requires the first scored row (rows - 1) to lie
        # strictly after the immutable prefix.
        if rows <= self.ROWS or width != self.WIDTH or rows + offer_length not in self.rows:
            return False
        import mlx.core as mx
        import numpy as np

        return (embeddings.dtype == mx.bfloat16
                and np.ascontiguousarray(embeddings[:self.ROWS].view(mx.uint16)).tobytes() == self.prefix)


class NativeVerifier:
    def __init__(self, executable, weights, native_recovery=False, *, cached=False, admission=None,
                 tokens=None):
        self.native_recovery = native_recovery
        self.admission = admission
        self.cached = cached
        self.tokens = tokens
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

        if self.tokens is not None and hint:
            rows, width = embeddings.shape
            if width == 2688 and embeddings.dtype == mx.bfloat16 and rows + len(hint) <= 512:
                if (draft_bytes := self.tokens.embed(hint)) is not None:
                    base_bytes = np.ascontiguousarray(embeddings.view(mx.uint16)).data
                    ids = self.score_request(rows + len(hint), len(hint) + 1, base_bytes,
                                             draft_payload=draft_bytes)
                    print(f"[rust-tokens] embedded ids={len(hint)}", flush=True)
                    return ids
            print("[rust-tokens] draft embedding fallback", flush=True)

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

    def score_request(self, rows, heads, payload, *, prefix=0, draft_payload=b""):
        self.child.stdin.write(struct.pack("<III", rows, heads, prefix) if self.cached
                               else struct.pack("<II", rows, heads))
        self.child.stdin.write(payload)
        if draft_payload:
            self.child.stdin.write(draft_payload)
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
            if (self.admission is not None and not self.native_recovery
                    and not self.admission.admits(embeddings, len(proposal))):
                print("[rust-verifier] prefix bypass", file=sys.stderr, flush=True)
                return None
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


def configured(model_dir, *, tokens=None, acoustic=None):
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
    native_recovery = os.environ.get("NEMO_RUST_VERIFIER_NATIVE_RECOVERY") == "1"
    admission = None
    if not native_recovery and os.environ.get("NEMO_RUST_VERIFIER_REQUIRE_PREFIX") == "1":
        admission = FixedPrefixAdmission.configured()
    if os.environ.get("NEMO_RUST_VERIFIER_DUAL") == "1":
        from nemo_dual_verifier import DualVerifier

        try:
            if admission is None or acoustic is None or tokens is not None:
                raise ValueError("mixed verifier requires certified acoustic and terminal profiles")
            return DualVerifier.from_acoustic(executable, weights, admission, acoustic)
        except (OSError, RuntimeError, ValueError):
            print("[rust-verifier] continuation fallback reason=startup", file=sys.stderr, flush=True)
            return None
    if os.environ.get("NEMO_RUST_VERIFIER_CACHED_RECOVERY") == "1":
        from nemo_cached_verifier import CachedVerifier

        if admission is None:
            raise ValueError("Rust continuation requires the qualified fixed-prefix admission")
        try:
            return CachedVerifier(executable, weights, admission,
                                  pinned_draft=os.environ.get("NEMO_RUST_VERIFIER_PINNED_DRAFT") == "1")
        except (OSError, RuntimeError):
            print("[rust-verifier] continuation fallback reason=startup", file=sys.stderr, flush=True)
            return None
    return NativeVerifier(executable, weights, native_recovery, admission=admission, tokens=tokens)
