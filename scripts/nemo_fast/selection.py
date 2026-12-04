"""Select and verify optional expert projections once on the inference worker."""

import os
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


def verify_math(mode):
    """Compare the real kernels to independent, exactly representable BF16 fixtures."""
    import mlx.core as mx
    import numpy as np

    class Matrix(dict):
        bits = 3
        group_size = 64
        mode = "affine"

    rng = np.random.default_rng(2718)
    experts, k, n = 8, 128, 64
    codes = rng.integers(0, 8, (experts, n, k), dtype=np.uint8)
    bits = ((codes[..., None] >> np.arange(3)) & 1).reshape(experts, n, -1)
    words = np.packbits(bits, axis=-1, bitorder="little").view(np.uint32)
    scales = rng.integers(1, 5, (experts, n, 2)).astype(np.float32) / 8
    biases = -rng.integers(1, 8, scales.shape).astype(np.float32) / 4
    reference = codes * scales.repeat(64, axis=-1) + biases.repeat(64, axis=-1)
    w = Matrix()
    w.weight = mx.array(words)
    w.scales = mx.array(scales, mx.bfloat16)
    w.biases = mx.array(biases, mx.bfloat16)
    packed = projection.pack(w) if mode == "packed" else None
    for width in (3, 6):
        routes = np.array([rng.choice(experts, width, replace=False) for _ in range(41)])
        order = np.argsort(routes.ravel()).astype(np.uint32)
        ids = routes.ravel()[order].astype(np.uint32)
        blocks = projection.tiles(mx.array(ids), experts)
        for gather in (True, False):
            rows = len(routes) if gather else len(ids)
            x = rng.integers(-3, 4, (rows, k)).astype(np.float32) / 4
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
        requested = "packed"
    if requested not in ("packed", "direct"):
        return {}

    info["reason"] = "unsupported_weights"
    layers = [block.mixer.switch_mlp for block in tr.spec.bb.layers if block.block_type == "E"]
    if not layers:
        return {}
    size = 0
    for layer in layers:
        for w in (layer.fc1, layer.fc2):
            projection.validate(w)
            if w.scales.dtype != mx.bfloat16 or w.biases.dtype != mx.bfloat16:
                return {}
            size += w.weight.nbytes
    info["bank_bytes"] = size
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
    verify_math(requested)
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
