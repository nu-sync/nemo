"""Pinned 50M CTC timestamp head & full-span English alignment verifier.

Unlike v1's 2-word `same_ending()` (which discarded 95% of already-decoded CTC output),
`align_span()` verifies the entire decoded CTC span against the 30B-A4B draft to catch
both trailing abrupt words AND earlier word substitutions/deletions, and returns the
earliest divergent word ratio so `Bridge` can rewind cleanly.
"""

from dataclasses import dataclass
from hashlib import file_digest
import json
import math
import re

CTC_SHA256 = "fd902c40ab19dcb1a9f0a77a70043a2e5a3cadf682d0aa28ad10d57ce978f42e"
_WORD_RE = re.compile(r"[+−-]?\d+(?:[.,]\d+)*|[^\W_]+(?:'[^\W_]+)*")


@dataclass
class SpanAlignment:
    accepted: bool
    reason: str
    ctc_words: tuple[str, ...]
    # Estimated fraction [0.0, 1.0] of proposal words before first mismatch (1.0 = full match).
    match_ratio: float = 1.0


def load_weights(path):
    """Load pinned BF16 CTC weights and release the duplicate `upsample.weight` tensor."""
    import mlx.core as mx

    if not path.is_file():
        return None
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != CTC_SHA256:
            raise ValueError("Changed CTC weights SHA-256")
    arrays, meta = mx.load(str(path), return_metadata=True)
    cfg = json.loads(meta["ctc_timestamp_decoder_config"])
    if (cfg["n_heads"], cfg["n_layers"], cfg["rotary_fraction"], cfg["upsampling_factor"]) != (
        16,
        2,
        0.5,
        2,
    ):
        raise ValueError("Unexpected CTC layout")
    w = {
        k.removeprefix("ctc_timestamp.decoder."): v.astype(mx.bfloat16)
        for k, v in arrays.items()
        if k.startswith("ctc_timestamp.decoder.")
    }
    w["upsample.matrix"] = w.pop("upsample.weight").transpose(0, 2, 1).reshape(1280, -1)
    mx.eval(list(w.values()))
    return w, cfg["vocabulary"]


def predict_text(speech, weights, *, drop_rows: int = 0) -> str:
    """Run the 2-layer BF16 CTC decoder (~0.8 ms on M5 Max) over ASR encoder output.

    When `drop_rows > 0`, the transformer still attends across the full `speech` window for
    left-context conditioning, then trims the noisy unconditioned left-edge warmup frames
    (`drop_rows * 2` CTC frames at upsampling_factor=2) before greedy collapse.
    """
    import mlx.core as mx
    import mlx.nn as nn

    w, vocab = weights
    x = speech.astype(mx.bfloat16)

    def linear(y, k):
        z = y @ w[k + ".weight"].T
        return z + w[k + ".bias"] if (k + ".bias") in w else z

    def norm(y, k):
        return mx.fast.layer_norm(y, w[k + ".weight"], w[k + ".bias"], 1e-5)

    x = (x @ w["upsample.matrix"]).reshape(1, -1, 1280) + w["upsample.bias"]
    y = norm(x, "transformer.embed_norm")
    for i in range(2):
        root = f"transformer.layers.{i}."
        a = root + "attn."
        qkv = linear(norm(y, root + "norm1"), a + "w_qkv")
        parts = qkv.reshape(1, -1, 3, 16, 80).transpose(2, 0, 3, 1, 4)
        q, k, v = parts[0], parts[1], parts[2]
        q = mx.fast.rope(norm(q, a + "q_norm"), 40, traditional=False, base=10000.0, scale=1.0, offset=0)
        k = mx.fast.rope(norm(k, a + "k_norm"), 40, traditional=False, base=10000.0, scale=1.0, offset=0)
        z = mx.fast.scaled_dot_product_attention(q, k, v, scale=80**-0.5)
        y = y + linear(z.transpose(0, 2, 1, 3).reshape(1, -1, 1280), a + "out_proj")
        y = y + linear(nn.gelu(linear(norm(y, root + "norm2"), root + "ffn.net.0")), root + "ffn.net.3")
    y = x + w["residual_scale"] * norm(y, "transformer.final_norm")
    logits = y @ w["decoder_layers.0.weight"][:, :, 0].T + w["decoder_layers.0.bias"]
    ids = mx.argmax(logits, axis=-1)[0].tolist()
    if drop_rows > 0:
        ids = ids[min(len(ids), drop_rows * 2) :]
    parts = [vocab[t] for j, t in enumerate(ids) if t < len(vocab) and (not j or t != ids[j - 1])]
    return " ".join(re.sub(r"<[^>]+>", " ", "".join(parts)).replace("▁", " ").split())


def normalize_words(text: str) -> tuple[str, ...]:
    return tuple(_WORD_RE.findall(text.casefold().replace("’", "'")))


def count_new_words(prev_words: tuple[str, ...], cur_words: tuple[str, ...]) -> int:
    """Count newly spoken words in `cur_words` relative to `prev_words` (handles windowed tails
    and incomplete final syllables at the audio edge)."""
    if not cur_words:
        return 0
    if not prev_words:
        return len(cur_words)
    if cur_words == prev_words:
        return 0
    # Check exact prefix extension first (handles non-windowed repeats cleanly).
    if len(cur_words) >= len(prev_words) and cur_words[: len(prev_words)] == prev_words:
        return len(cur_words) - len(prev_words)
    # Prefer stronger multi-word anchors (3 -> 2 -> 1) across edge offsets before falling back
    # to fragile 1-word matches (prevents a 1-letter partial word like "g" at prev[-1] from
    # matching a clipped left-edge fragment instead of anchoring on prev[:-1] = ("to","close","the")).
    for anchor_len in (3, 2, 1):
        max_drop = 2 if anchor_len >= 2 else 1
        for edge_offset in range(max_drop + 1):
            ref = prev_words[:-edge_offset] if edge_offset else prev_words
            if len(ref) < anchor_len or len(cur_words) < anchor_len:
                continue
            anchor = ref[-anchor_len:]
            matches = [
                idx
                for idx in range(len(cur_words) - anchor_len + 1)
                if cur_words[idx : idx + anchor_len] == anchor
            ]
            if not matches:
                continue
            # If the anchor repeated at the tail (e.g. "close the gate, close the gate"),
            # prefer the earlier match that aligns with the start of the window over the repeat.
            if len(matches) >= 2 and matches[0] <= 1 and matches[-1] == len(cur_words) - anchor_len:
                idx = matches[0]
            else:
                idx = matches[-1]
            return max(0, len(cur_words) - (idx + anchor_len) - edge_offset)
    return len(cur_words)


def align_span(
    proposal_text: str,
    ctc_text: str,
    *,
    full_window: bool,
    prev_ctc_words: tuple[str, ...] | None = None,
    min_anchor: int = 2,
) -> SpanAlignment:
    """Verify ending agreement against the 30B-A4B draft AND interior stability via CTC-delta.

    Comparing `ctc_now` against `prev_ctc_words` (same 50M CTC model!) avoids false rescores
    whenever the weaker 50M CTC misspells a hard word that 30B-A4B already got right, while
    still catching real late-context acoustic revisions (e.g., "Tuesday" -> "Thursday") and
    abrupt trailing words.
    """
    prop = normalize_words(proposal_text)
    heard = normalize_words(ctc_text)
    if proposal_text.rstrip().endswith("-"):
        return SpanAlignment(False, "partial_hyphen", heard, 0.85)
    if len(prop) < min_anchor or len(heard) < min_anchor:
        # On windowed CTC (`full_window=False`), `heard` only covers the last ~2-4 s of audio,
        # so a 1-word window must not report `match_ratio=0.0` and discard a 100-token Bridge.
        return SpanAlignment(False, "too_short", heard, 0.0 if full_window else 0.85)

    if heard[-min_anchor:] != prop[-min_anchor:]:
        return SpanAlignment(False, "ending_mismatch", heard, 0.85)

    # Start with the `min_anchor`-word ending; if it is short (<5 alnum chars, e.g. "on me")
    # or repeated earlier in the utterance, escalate to a stronger 3- or 4-word exact ending
    # anchor when available so clean multi-word tail matches are not falsely rejected.
    max_anchor = min(len(prop), len(heard), max(min_anchor, 4))
    anchor_len = None
    last_reject = "ending_mismatch"
    for cand_len in range(min_anchor, max_anchor + 1):
        cand = prop[-cand_len:]
        if heard[-cand_len:] != cand:
            break
        if sum(ch.isalnum() for w in cand for ch in w) < 5:
            last_reject = "weak_anchor"
            continue
        if any(
            any(seq[i : i + cand_len] == cand for i in range(len(seq) - cand_len))
            for seq in (prop, heard)
        ):
            last_reject = "non_unique_anchor"
            continue
        anchor_len = cand_len
        break
    if anchor_len is None:
        return SpanAlignment(False, last_reject, heard, 0.85)

    # 1. If the entire decoded CTC span already matches 30B-A4B verbatim, accept immediately.
    check_len = len(heard) if full_window else min(len(prop), max(min_anchor, len(heard) - 1))
    if len(prop) >= check_len and prop[-check_len:] == heard[-check_len:]:
        return SpanAlignment(True, "span_exact", heard, 1.0)

    # 2. Otherwise check CTC-vs-CTC interior stability: did the acoustic CTC transcript itself
    #    change since the last 30B-A4B commit? If unchanged, 30B already verified the interior!
    if prev_ctc_words and len(prev_ctc_words) >= min_anchor:
        skip_left = 0 if full_window else 1
        req_exact = len(heard) if full_window else max(min_anchor, len(heard) - skip_left)
        exact_len_ok = (
            len(prev_ctc_words) == len(heard) if full_window else len(prev_ctc_words) >= req_exact
        )
        if exact_len_ok:
            if prev_ctc_words[-req_exact:] == heard[-req_exact:]:
                return SpanAlignment(True, "ctc_stable", heard, 1.0)
            # Ending anchor (`heard[-min_anchor:] == prop[-min_anchor:]`) is already verified
            # against 30B; allow the final word of `prev_ctc_words` to have completed from a
            # partial syllable (e.g. "me" -> "meeting") if the entire required interior is unchanged.
            if (
                req_exact > 1
                and prev_ctc_words[-req_exact:-1] == heard[-req_exact:-1]
                and heard[-1].startswith(prev_ctc_words[-1])
            ):
                return SpanAlignment(True, "ctc_stable", heard, 1.0)

        # Allow a newly completed trailing word that had not yet appeared in `prev_ctc_words`
        # (30B predicted ahead), provided `prev_ctc_words` covers the full required interior.
        req_interior = len(heard) - 1 if full_window else max(1, len(heard) - 1 - skip_left)
        interior_len_ok = (
            len(prev_ctc_words) == req_interior
            if full_window
            else len(prev_ctc_words) >= req_interior
        )
        if (
            interior_len_ok
            and req_interior >= 1
            and len(heard) >= req_interior + 1
            and prev_ctc_words[-req_interior:] == heard[-(req_interior + 1) : -1]
        ):
            return SpanAlignment(True, "ctc_stable", heard, 1.0)

        # Genuine interior acoustic revision (or length shift) detected between commit and Stop!
        overlap = min(len(prev_ctc_words), req_exact)
        diff_in_ov = next(
            (i for i, (a, b) in enumerate(zip(prev_ctc_words[-overlap:], heard[-overlap:])) if a != b),
            0 if not exact_len_ok else overlap,
        )
        prop_diff = max(0, len(prop) - overlap + diff_in_ov)
        return SpanAlignment(False, "acoustic_revision", heard, prop_diff / max(1, len(prop)))

    # No prior CTC baseline to confirm stability; fall back to full span check.
    diff_in_suffix = next(
        (i for i, (a, b) in enumerate(zip(prop[-check_len:], heard[-check_len:])) if a != b),
        check_len,
    )
    prop_diff = max(0, len(prop) - check_len + diff_in_suffix)
    return SpanAlignment(False, "interior_mismatch", heard, prop_diff / max(1, len(prop)))


def speaker_inactive(encoder, pooled, total_rows: int, boundary_samples_16k: int) -> bool:
    """Check Sortformer speaker activity from `boundary - 60 ms` through recording end."""
    import mlx.core as mx

    cfg = encoder._config
    threshold = cfg.get("speaker_activity_threshold")
    if (
        encoder._factor != 8
        or cfg.get("speaker_feature_mode") != "thresholded"
        or threshold is None
        or not math.isfinite(threshold)
        or not 0 < threshold <= 1
        or pooled.ndim != 3
        or pooled.shape[0] != 1
        or not pooled.shape[2]
    ):
        return False
    # 16 kHz: 60 ms = 960 samples; 1 row = 80 ms = 1,280 samples.
    start_sample = max(0, boundary_samples_16k - 960)
    avail = pooled.shape[1]
    first = start_sample // 1280 - (total_rows - avail)
    if total_rows < avail or not (0 <= first < avail):
        return False
    tail = pooled[:, first:]
    return bool(mx.all((tail >= 0) & (tail < threshold)).item())
