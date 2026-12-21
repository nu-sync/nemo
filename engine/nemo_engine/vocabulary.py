# Copyright (c) 2026 Nemo contributors.
# Licensed under the Apache License, Version 2.0.
"""Personal vocabulary: exact greedy-compatible subword trie logit biasing.

Cohere Transcribe 2 decodes by pure greedy `argmax`, so names and identifiers that are
not in its training data (`FastKVCache`, `NTM2`, `SwiGLU`, `mbx`, ...) are mangled.
This module lets the user list such terms in a plain-text file, one per line, and nudges
the decoder towards them with *shallow fusion*: while the tokens written so far follow a
listed term, every token that continues some listed term receives a small additive logit
bonus before the argmax.

Design rules
------------
* **Local and private.** The list is read from `NEMO_VOCABULARY_PATH`, else
  `<NEMO_DATA_DIR>/vocabulary.txt`, else
  `~/Library/Application Support/Nemo/vocabulary.txt`. Terms never leave this module:
  nothing here logs, prints or exports an entry (only counts are ever observable).
* **Zero cost when unused.** `get_bias` is a single `os.stat` when the file is absent or
  empty, and returns `None`. Callers then touch no tensor, so transcripts stay bit-identical.
* **Cheap hot reload.** The compiled automaton is cached by `(path, mtime_ns, size)` (plus
  the bonus weight and tokenizer identity), so editing the file takes effect on the next
  decode call with no restart.
* **Exact under speculation.** The bias for the token at position `i` depends only on the
  automaton state reached after tokens `[0, i)` of the *output*. Along a teacher-forced
  draft that state is known for every position in advance (`states_along`), so one batched
  scatter (`argmax_rows`) reproduces what token-by-token greedy decoding would compute.
  `verify_and_continue` therefore stays a single parallel pass and stays identical to
  greedy decoding from scratch under the same vocabulary.

Why the bonus is a constant per step (potential-based shaping, greedy form)
---------------------------------------------------------------------------
Reward shaping with potential `phi(state) = weight * depth(state)` pays
`phi(next) - phi(state)` per token, so a path that matches `k` tokens and then falls off
the trie nets exactly zero. In a *beam* that cancellation is a subtraction on the failing
hypothesis. In *greedy* decoding the subtraction would land on every competing token at
the failing step and make the commitment grow with depth (the on-trie token would lead by
`weight * (depth + 1)`), which is the very trap it is meant to prevent. So the revocation
here is the state reset: on a mismatch the automaton falls back along its failure links to
the longest suffix that is still a prefix of a listed term (often the root), nothing is
owed, and the bonus never exceeds `weight` for any single token regardless of depth.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import numpy as np

DEFAULT_WEIGHT = 2.5
MAX_WEIGHT = 12.0
MAX_ENTRIES = 500
MAX_ENTRY_CHARS = 120
MAX_ENTRY_TOKENS = 32
MAX_FILE_BYTES = 256 * 1024
MAX_STATES = 40_000

_ENV_PATH = "NEMO_VOCABULARY_PATH"
_ENV_DATA_DIR = "NEMO_DATA_DIR"
_ENV_WEIGHT = "NEMO_VOCABULARY_BIAS"
_FILE_NAME = "vocabulary.txt"
_PROBE_PREFIX = "x."


def vocabulary_path() -> str:
    """Resolve where the vocabulary file lives (it need not exist)."""
    explicit = os.environ.get(_ENV_PATH, "").strip()
    if explicit:
        return os.path.expanduser(explicit)
    data_dir = os.environ.get(_ENV_DATA_DIR, "").strip()
    if data_dir:
        return os.path.join(data_dir, _FILE_NAME)
    return os.path.join(
        os.path.expanduser("~"), "Library", "Application Support", "Nemo", _FILE_NAME
    )


def resolve_weight() -> float:
    """Per-step logit bonus (`NEMO_VOCABULARY_BIAS`); `0` switches biasing off."""
    raw = os.environ.get(_ENV_WEIGHT, "").strip()
    if not raw:
        return DEFAULT_WEIGHT
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_WEIGHT
    if not np.isfinite(value):
        return DEFAULT_WEIGHT
    return min(MAX_WEIGHT, max(0.0, value))


def parse_entries(text: str) -> list[str]:
    """One term or phrase per line; blank lines and `#` comments are ignored."""
    entries: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        term = " ".join(line.split())
        if not term or term.startswith("#") or len(term) > MAX_ENTRY_CHARS:
            continue
        if "<|" in term or term in seen:
            continue
        seen.add(term)
        entries.append(term)
        if len(entries) >= MAX_ENTRIES:
            break
    return entries


def _token_variants(term: str, tokenizer: Any) -> list[tuple[int, ...]]:
    """Token sequences a term may take in the transcript.

    The tokenizer already adds the word-initial `▁`, so `encode(term)` is the standalone
    spelling. When it is glued to a preceding character (`(term`, `a.term`) the first
    piece loses its `▁`; that spelling is recovered by encoding behind a probe prefix and
    cutting the prefix tokens off again.
    """
    enc = tokenizer.encode(term, add_special_tokens=False)
    ids = tuple(int(i) for i in enc.ids)
    if not ids or len(ids) > MAX_ENTRY_TOKENS:
        return []
    variants = [ids]
    tokens = getattr(enc, "tokens", None)
    if tokens:
        try:
            base = tokenizer.encode(_PROBE_PREFIX, add_special_tokens=False)
            probed = tokenizer.encode(_PROBE_PREFIX + term, add_special_tokens=False)
            n = len(base.ids)
            if n and list(probed.ids[:n]) == list(base.ids):
                glued = tuple(int(i) for i in probed.ids[n:])
                if glued and glued != ids and len(glued) <= MAX_ENTRY_TOKENS:
                    variants.append(glued)
        except Exception:
            pass
    return variants


class VocabularyBias:
    """Aho-Corasick automaton over subword token ids with a constant per-step bonus."""

    __slots__ = ("weight", "entries", "n_states", "_children", "_fail", "_reward_cache")

    def __init__(self, sequences: list[tuple[int, ...]], weight: float, entries: int):
        self.weight = float(weight)
        self.entries = int(entries)
        children: list[dict[int, int]] = [{}]
        for seq in sequences:
            node = 0
            for tok in seq:
                nxt = children[node].get(tok)
                if nxt is None:
                    if len(children) >= MAX_STATES:
                        break
                    nxt = len(children)
                    children.append({})
                    children[node][tok] = nxt
                node = nxt
        fail = [0] * len(children)
        queue = list(children[0].values())
        head = 0
        while head < len(queue):
            node = queue[head]
            head += 1
            for tok, child in children[node].items():
                f = fail[node]
                while f and tok not in children[f]:
                    f = fail[f]
                fail[child] = children[f].get(tok, 0)
                if fail[child] == child:
                    fail[child] = 0
                queue.append(child)
        self._children = children
        self._fail = fail
        self.n_states = len(children)
        self._reward_cache: dict[int, np.ndarray] = {}

    # ---- automaton -----------------------------------------------------------------

    def step(self, state: int, tok: int) -> int:
        """State after emitting `tok` from `state` (longest suffix that is a term prefix)."""
        children, fail = self._children, self._fail
        while True:
            nxt = children[state].get(tok)
            if nxt is not None:
                return nxt
            if state == 0:
                return 0
            state = fail[state]

    def state_after(self, tokens, state: int = 0) -> int:
        for tok in tokens:
            state = self.step(state, int(tok))
        return state

    def states_along(self, tokens, state: int = 0) -> list[int]:
        """`[s_0, ..., s_n]`: the state before predicting each position, and after the last."""
        out = [state]
        for tok in tokens:
            state = self.step(state, int(tok))
            out.append(state)
        return out

    def reward_ids(self, state: int) -> np.ndarray:
        """Sorted unique token ids that continue some listed term from `state`."""
        cached = self._reward_cache.get(state)
        if cached is not None:
            return cached
        parts = []
        node = state
        while True:
            if self._children[node]:
                parts.append(np.fromiter(self._children[node], dtype=np.int64))
            if node == 0:
                break
            node = self._fail[node]
        ids = (
            np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
        )
        self._reward_cache[state] = ids
        return ids

    # ---- logits --------------------------------------------------------------------

    def argmax_token(self, logits_row, state: int) -> int:
        """Biased greedy token for one position (`logits_row`: `(V,)` or `(1, V)`)."""
        import mlx.core as mx

        row = logits_row.astype(mx.float32).reshape(-1)
        ids = self.reward_ids(state)
        ids = ids[ids < row.shape[0]]
        if ids.size:
            row = row.at[mx.array(ids.astype(np.int32))].add(self.weight)
        return int(mx.argmax(row).item())

    def argmax_rows(self, logits, states) -> list[int]:
        """Biased greedy tokens for `R` positions at once (`logits`: `(R, V)`).

        Row `r` is biased exactly like `argmax_token(logits[r], states[r])`, so the batched
        verification and the one-token-at-a-time loop choose the same token whenever their
        unbiased logits agree.
        """
        import mlx.core as mx

        rows, vocab = int(logits.shape[0]), int(logits.shape[1])
        flat_parts = []
        for r in range(rows):
            ids = self.reward_ids(states[r])
            ids = ids[ids < vocab]
            if ids.size:
                flat_parts.append(ids + r * vocab)
        flat = logits.astype(mx.float32).reshape(-1)
        if flat_parts:
            index = np.concatenate(flat_parts).astype(np.int32)
            flat = flat.at[mx.array(index)].add(self.weight)
        return mx.argmax(flat.reshape(rows, vocab), axis=-1).tolist()


# ---- loading -----------------------------------------------------------------------

_LOCK = threading.Lock()
# Single slot: `(path, mtime_ns, size, weight, tokenizer, bias_or_None)`.
_SLOT: tuple[Any, ...] | None = None


def compile_bias(entries: list[str], tokenizer: Any, weight: float) -> VocabularyBias | None:
    sequences: set[tuple[int, ...]] = set()
    for term in entries:
        try:
            sequences.update(_token_variants(term, tokenizer))
        except Exception:
            continue  # one unusable term must not disable the rest
    if not sequences:
        return None
    return VocabularyBias(sorted(sequences), weight, len(entries))


def get_bias(tokenizer: Any) -> VocabularyBias | None:
    """The compiled vocabulary for `tokenizer`, or `None` when biasing is off.

    Off means no file, an empty file, no usable term or `NEMO_VOCABULARY_BIAS=0`; the
    caller must then leave all tensors untouched.
    """
    global _SLOT
    if tokenizer is None:
        return None
    path = vocabulary_path()
    try:
        st = os.stat(path)
    except OSError:
        return None
    if st.st_size <= 0 or st.st_size > MAX_FILE_BYTES:
        return None
    weight = resolve_weight()
    if weight <= 0.0:
        return None
    slot = _SLOT
    if (
        slot is not None
        and slot[0] == path
        and slot[1] == st.st_mtime_ns
        and slot[2] == st.st_size
        and slot[3] == weight
        and slot[4] is tokenizer
    ):
        return slot[5]
    with _LOCK:
        bias: VocabularyBias | None = None
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                entries = parse_entries(handle.read(MAX_FILE_BYTES))
            if entries:
                bias = compile_bias(entries, tokenizer, weight)
        except Exception:
            bias = None
        _SLOT = (path, st.st_mtime_ns, st.st_size, weight, tokenizer, bias)
        return bias


def reset_cache() -> None:
    """Forget the compiled vocabulary (tests)."""
    global _SLOT
    with _LOCK:
        _SLOT = None
