"""Optional local NVIDIA timestamp head and the two approximate ending checks."""
from hashlib import file_digest
import json
import math
import re


HASH = "fd902c40ab19dcb1a9f0a77a70043a2e5a3cadf682d0aa28ad10d57ce978f42e"


def load_weights(path):
    """Use only the pinned auxiliary head alongside the selected model."""
    import mlx.core as mx

    if not path.is_file():
        return None
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != HASH:
            raise ValueError("Changed CTC weights")
    arrays, meta = mx.load(str(path), return_metadata=True)
    cfg = json.loads(meta["ctc_timestamp_decoder_config"])
    if (cfg["n_heads"], cfg["n_layers"], cfg["rotary_fraction"], cfg["upsampling_factor"]) != (16, 2, 0.5, 2):
        raise ValueError("Unexpected CTC layout")
    w = {k.removeprefix("ctc_timestamp.decoder."): v.astype(mx.bfloat16)
         for k, v in arrays.items() if k.startswith("ctc_timestamp.decoder.")}
    w["upsample.matrix"] = w["upsample.weight"].transpose(0, 2, 1).reshape(1280, -1)
    mx.eval(list(w.values()))
    return w, cfg["vocabulary"]


def predict(x, weights):
    import mlx.core as mx
    import mlx.nn as nn

    w, vocab = weights
    x = x.astype(mx.bfloat16)

    def up(y):
        return (y @ w["upsample.matrix"]).reshape(1, -1, 1280) + w["upsample.bias"]

    def linear(y, k):
        z = y @ w[k + ".weight"].T
        return z + w[k + ".bias"] if k + ".bias" in w else z

    def norm(y, k):
        return mx.fast.layer_norm(y, w[k + ".weight"], w[k + ".bias"], 1e-5)

    x = up(x)
    y = norm(x, "transformer.embed_norm")
    for i in range(2):
        root = f"transformer.layers.{i}."
        a = root + "attn."
        qkv = linear(norm(y, root + "norm1"), a + "w_qkv")
        parts = qkv.reshape(1, -1, 3, 16, 80).transpose(2, 0, 3, 1, 4)
        q, k, v = (parts[j] for j in range(3))

        def rope(z):
            return mx.fast.rope(z, 40, traditional=False, base=10000., scale=1., offset=0)

        z = mx.fast.scaled_dot_product_attention(rope(norm(q, a + "q_norm")), rope(norm(k, a + "k_norm")),
                                                v, scale=80**-0.5)
        y = y + linear(z.transpose(0, 2, 1, 3).reshape(1, -1, 1280), a + "out_proj")
        y = y + linear(nn.gelu(linear(norm(y, root + "norm2"), root + "ffn.net.0")), root + "ffn.net.3")
    y = x + w["residual_scale"] * norm(y, "transformer.final_norm")
    logits = y @ w["decoder_layers.0.weight"][:, :, 0].T + w["decoder_layers.0.bias"]
    ids = mx.argmax(logits, axis=-1)[0].tolist()
    parts = [vocab[t] for j, t in enumerate(ids) if t < len(vocab) and (not j or t != ids[j - 1])]
    return " ".join(re.sub(r"<[^>]+>", " ", "".join(parts)).replace("▁", " ").split())


def words(text):
    return re.findall(r"[+−-]?\d+(?:[.,]\d+)*|[^\W_]+(?:'[^\W_]+)*", text.casefold().replace("’", "'"))


def same_ending(proposal, heard, count):
    if type(count) is not int or count < 2:
        raise ValueError("Need two or more words")
    left, right = words(proposal), words(heard)
    if min(len(left), len(right)) < count:
        return False
    anchor = left[-count:]
    if right[-count:] != anchor or sum(ch.isalnum() for word in anchor for ch in word) < 5:
        return False
    return all(not any(seq[i:i + count] == anchor for i in range(len(seq) - count))
               for seq in (left, right))


def first_row(total, available, boundary, rate=48000):
    """Include the row touching 60 ms before the publication's audio boundary.

    The speech encoder emits one row per eight 10 ms frames. A missing
    part of the required interval forces a miss.
    """
    start = max(0, boundary * 1000 - 60 * rate)
    first = start // (80 * rate) - (total - available)
    return first if total >= available and 0 <= first < available else None


def inactive(encoder, p, total, boundary, rate):
    import mlx.core as mx

    cfg = encoder._config
    threshold = cfg.get("speaker_activity_threshold")
    if (encoder._factor != 8 or cfg.get("speaker_feature_mode") != "thresholded"
            or threshold is None or not math.isfinite(threshold) or not 0 < threshold <= 1
            or p.ndim != 3 or p.shape[0] != 1 or not p.shape[2]):
        return False
    start = first_row(total, p.shape[1], boundary, rate)
    if start is None:
        return False
    tail = p[:, start:]
    return bool(mx.all((tail >= 0) & (tail < threshold)).item())
