"""Select and verify optional expert projections once on the inference worker."""

from hashlib import sha256
from math import prod
import os
from pathlib import Path
import re
import subprocess

from . import projection


def wired_limit(mx):
    recommended = mx.device_info()["max_recommended_working_set_size"]
    value = os.environ.get("NEMO_MLX_WIRED", "")
    requested = int(value) if value.isascii() and value.isdecimal() else 0
    limit = min(requested or recommended, recommended)
    # The pinned Transcriber already selected the recommendation at load.
    if limit != recommended:
        mx.set_wired_limit(limit)
    return limit


def memory_available():
    """Conservative snapshot of free and potentially reclaimable pages."""
    def read(*args):
        return subprocess.check_output(args, text=True, timeout=2, stderr=subprocess.DEVNULL,
                                       env={"LC_ALL": "C"})

    if read("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip() != "1":
        return 0
    stats = read("/usr/bin/vm_stat")
    page_size = re.search(r"page size of (\d+) bytes", stats)
    if not page_size:
        raise ValueError("Missing VM page size")
    pages = dict(re.findall(r"^([^:]+):\s+(\d+)\.", stats, re.MULTILINE))
    reclaimable = min(int(pages["Pages inactive"]), int(pages["File-backed pages"]))
    return (int(pages["Pages free"]) + reclaimable) * int(page_size[1])


# The pinned NumPy draw order is recorded in generate_nemo_fast_projection_fixture.py.
_VERIFIER_FIXTURE = Path(__file__).with_name("projection-verifier.bin")
_VERIFIER_FIXTURE_SHA256 = "1b82c745e12771e6a21c58cbc35b0ef0e9235d1fd79d5fdc41a288c4c0abea4c"


def _verification_draws():
    data = _VERIFIER_FIXTURE.read_bytes()
    if sha256(data).hexdigest() != _VERIFIER_FIXTURE_SHA256:
        raise ValueError("Invalid projection verifier fixture")

    import numpy as np

    offset = 0

    def take(shape, dtype):
        nonlocal offset
        count = prod(shape)
        # Codes retain uint8. The other draws fit in signed bytes on disk
        # and are restored to the original int64 before verifier arithmetic.
        stored = np.uint8 if dtype == np.uint8 else np.int8
        values = np.frombuffer(data, dtype=stored, count=count, offset=offset)
        offset += count
        return values.reshape(shape).astype(dtype)

    yield take((8, 64, 128), np.uint8)
    yield take((8, 64, 2), np.int64)
    yield take((8, 64, 2), np.int64)
    for width in (3, 6):
        yield take((41, width), np.int64)
        yield take((41, 128), np.int64)
        yield take((41 * width, 128), np.int64)
    if offset != len(data):
        raise ValueError("Invalid projection verifier fixture size")


def verify_math(mode, width=3):
    """Compare the real kernels to independent, exactly representable BF16 fixtures."""
    import mlx.core as mx
    import numpy as np

    class Matrix(dict):
        bits = width
        group_size = 64
        mode = "affine"

    draws = iter(tuple(_verification_draws()))
    experts, n = 8, 64
    codes = next(draws)
    if width == 4:
        # Spread the three-bit fixture over all sixteen codes without new draws.
        codes = ((codes << 1) | (np.arange(codes.shape[-1], dtype=np.uint8) & 1)) & 15
    bits = ((codes[..., None] >> np.arange(width)) & 1).reshape(experts, n, -1)
    words = np.packbits(bits, axis=-1, bitorder="little").view(np.uint32)
    scales = next(draws).astype(np.float32) / 8
    biases = -next(draws).astype(np.float32) / 4
    reference = codes * scales.repeat(64, axis=-1) + biases.repeat(64, axis=-1)
    w = Matrix()
    w.weight = mx.array(words)
    w.scales = mx.array(scales, mx.bfloat16)
    w.biases = mx.array(biases, mx.bfloat16)
    packed = projection.pack(w) if mode == "packed" else None
    for width in (3, 6):
        routes = next(draws)
        order = np.argsort(routes.ravel()).astype(np.uint32)
        ids = routes.ravel()[order].astype(np.uint32)
        blocks = projection.tiles(mx.array(ids), experts)
        for gather in (True, False):
            x = next(draws).astype(np.float32) / 4
            source = x[order // width] if gather else x
            expected = mx.array(np.einsum("rk,rnk->rn", source, reference[ids]), mx.bfloat16)
            actual = projection.project(w, packed, mx.array(x, mx.bfloat16), mx.array(order),
                                        mx.array(ids), blocks, gather, width)[:, 0]
            if not mx.all(mx.isfinite(actual) & (actual == expected)).item():
                raise ValueError("Projection parity failed")


def prepare(tr, info):
    import mlx.core as mx

    device = mx.device_info()
    requested = os.environ.get("NEMO_FAST_PROJECTION", "auto")
    info.update(architecture=device.get("architecture"), device=device.get("device_name"),
                requested=requested if requested in ("auto", "mlx", "direct", "packed") else "invalid",
                selected="mlx", packed_bytes=0, memory="unused", parity="skipped", reason="requested")
    if requested == "auto":
        if (info["device"], info["architecture"]) != ("Apple M5 Max", "applegpu_g17s"):
            info["reason"] = "unqualified_gpu"
            return {}
        requested = "auto"
    elif requested not in ("packed", "direct"):
        return {}

    info["reason"] = "unsupported_weights"
    layers = [block.mixer.switch_mlp for block in tr.spec.bb.layers if block.block_type == "E"]
    if not layers:
        return {}
    size = 0
    widths = set()
    for layer in layers:
        for w in (layer.fc1, layer.fc2):
            projection.validate(w)
            if w.scales.dtype != mx.bfloat16 or w.biases.dtype != mx.bfloat16:
                return {}
            size += w.weight.nbytes
            widths.add(w.bits)
    if len(widths) != 1:
        return {}
    width = widths.pop()
    info.update(bank_bytes=size, bits=width)
    # Four-bit rows are read in place, so there is no packed copy to allocate.
    if requested == "auto" or width == 4:
        requested = "packed" if width == 3 else "direct"
    if width == 4:
        info["reason"] = "incompatible_layout"
        if not projection.packed_layout_matches():
            return {}
    if requested == "packed":
        info.update(reason="memory_unknown", memory="unknown")
        available = memory_available()
        info["available_bytes"] = available
        if available < size + (4 << 30):
            info.update(reason="insufficient_headroom", memory="denied")
            return {}
        info.update(memory="allowed", reason="incompatible_layout")
        if not projection.packed_layout_matches():
            return {}

    info.update(reason="parity_failed", parity="failed")
    verify_math(requested, width)
    info.update(parity="passed", reason="allocation_failed")
    bank = {}
    for layer in layers:
        # None for each projection selects original-row reads. An empty bank
        # delegates to SwitchMLP while retaining all rolling scoring policies.
        weights = (None, None)
        if requested == "packed":
            weights = projection.pack(layer.fc1), projection.pack(layer.fc2)
            mx.eval(*weights)
        bank[id(layer)] = weights
    info.update(selected=requested, packed_bytes=size if requested == "packed" else 0, reason="verified")
    return bank
