# /// script
# requires-python = "==3.12.*"
# dependencies = ["mlx==0.32.4", "numpy==2.5.5"]
# ///
"""Rebuild Nemo Fast's 4-bit expert checkpoint from its two pinned sources.

The Divergent Labs package supplies every tensor except the routed experts.
NVIDIA's NVFP4 release supplies the experts, which are decoded exactly and
requantized to MLX affine 4-bit with group 64. The output matches the
published checkpoint pinned in models/manifest.json; pass --check to compare.

    uv run --locked --script scripts/convert-nemo-fast-4bit.py \
        --base <divergent package> --nvfp4 <NVIDIA NVFP4 folder> --out <new folder> --check
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np

BASE = {"repository": "divergentlabs/Nemotron-3.5-Transcribe-30B-A4B-MLX",
        "revision": "40d4c323933d0a324ed9ab3f2112942903c7c1d5"}
REFERENCE = {"repository": "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4",
             "revision": "66c6adc4020179567074d0399cda2a4eeb2bb347"}
EXPERTS, GROUP, BITS, LAYERS_PER_SHARD = 128, 64, 4, 6
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def e4m3():
    table = np.zeros(256, np.float32)
    for byte in range(256):
        sign, exponent, mantissa = byte >> 7, (byte >> 3) & 15, byte & 7
        value = (mantissa / 8) * 2.0**-6 if exponent == 0 else (1 + mantissa / 8) * 2.0 ** (exponent - 7)
        # E4M3 has no infinities. Its single NaN code never appears in valid block scales.
        table[byte] = 0 if (exponent == 15 and mantissa == 7) else (-value if sign else value)
    return table


class Shards:
    """Read tensors by name, holding one source shard at a time."""

    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.cache = {}

    def get(self, key):
        name = self.index[key]
        if name not in self.cache:
            self.cache = {name: mx.load(str(self.root / name))}
        return self.cache[name][key]


def decode(reference, layer, projection, lut4, lut8):
    """All experts of one NVFP4 projection as BF16 [experts, out, in]."""
    rows = []
    for expert in range(EXPERTS):
        key = f"backbone.layers.{layer}.mixer.experts.{expert}.{projection}"
        codes = reference.get(key + ".weight")
        scales = reference.get(key + ".weight_scale")
        global_scale = reference.get(key + ".weight_scale_2")
        # Each byte holds two codes, the even element in the low nibble.
        values = mx.stack([mx.take(lut4, (codes & 15).astype(mx.uint32)),
                           mx.take(lut4, (codes >> 4).astype(mx.uint32))], -1).reshape(codes.shape[0], -1)
        scale = mx.repeat(mx.take(lut8, scales.astype(mx.uint32)), 16, axis=1)
        rows.append((values * scale * global_scale.astype(mx.float32)).astype(mx.bfloat16))
    dense = mx.stack(rows)
    mx.eval(dense)
    return dense


def convert(base, nvfp4, out):
    out.mkdir(parents=True, exist_ok=False)
    index = json.loads((base / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    experts = {key for key in weights if ".switch_mlp." in key}
    layers = sorted({int(key.split(".")[3]) for key in experts})

    for shard in sorted(set(weights.values())):
        tensors = mx.load(str(base / shard))
        kept = {key: value for key, value in tensors.items() if key not in experts}
        mx.save_safetensors(str(out / shard), kept, metadata={"format": "mlx"})
        print(f"rewrote {shard}: kept {len(kept)} of {len(tensors)}", flush=True)
        del tensors, kept
    for key in experts:
        del weights[key]

    reference = Shards(nvfp4)
    lut4, lut8 = mx.array(E2M1), mx.array(e4m3())
    for start in range(0, len(layers), LAYERS_PER_SHARD):
        shard = f"experts-4bit-{start // LAYERS_PER_SHARD:02d}.safetensors"
        tensors = {}
        for layer in layers[start:start + LAYERS_PER_SHARD]:
            for fc, projection in (("fc1", "up_proj"), ("fc2", "down_proj")):
                dense = decode(reference, layer, projection, lut4, lut8)
                q, scales, biases = mx.quantize(dense, group_size=GROUP, bits=BITS)
                mx.eval(q, scales, biases)
                key = f"llm.backbone.layers.{layer}.mixer.switch_mlp.{fc}"
                tensors.update({key + ".weight": q, key + ".scales": scales, key + ".biases": biases})
                del dense
        mx.save_safetensors(str(out / shard), tensors, metadata={"format": "mlx"})
        weights.update({key: shard for key in tensors})
        print(f"wrote {shard}", flush=True)
        del tensors

    index["metadata"] = {**index.get("metadata", {}),
                         "total_size": sum(p.stat().st_size for p in out.glob("*.safetensors"))}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    config = json.loads((base / "config.json").read_text())
    for section in ("quantization", "quantization_config"):
        for key, value in config.get(section, {}).items():
            if ".switch_mlp." in key and isinstance(value, dict):
                value["bits"] = BITS
    (out / "config.json").write_text(json.dumps(config, indent=2))

    conversion = json.loads((base / "conversion.json").read_text())
    conversion.update(expert_bits=BITS, expert_source=(
        "Experts decoded from NVIDIA NVFP4 and requantized to MLX affine 4-bit (group 64); "
        "all other tensors unchanged from the Divergent Labs package"))
    conversion.pop("parameter_bytes", None)
    conversion.update(base_package=BASE, expert_reference=REFERENCE)
    (out / "conversion.json").write_text(json.dumps(conversion, indent=2) + "\n")

    for item in base.iterdir():
        if item.name in ("config.json", "conversion.json", "model.safetensors.index.json", "install.lock",
                         "README.md") or item.name.endswith(".safetensors"):
            continue
        if item.is_dir():
            shutil.copytree(item, out / item.name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(item, out / item.name)
    for name in ("LICENSE", "licenses"):
        source = nvfp4 / name
        if source.is_dir():
            shutil.copytree(source, out / name, dirs_exist_ok=True)
        elif source.exists():
            shutil.copy2(source, out / name)


def check(out):
    """Compare every produced file pinned for the nemo-fast profile."""
    manifest = json.loads((Path(__file__).resolve().parents[1] / "models/manifest.json").read_text())
    mismatched = 0
    for entry in manifest["profiles"]["nemo-fast"]["files"]:
        path = out / entry["name"]
        if "source" in entry or not path.exists():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while block := f.read(1 << 24):
                digest.update(block)
        ok = digest.hexdigest() == entry["sha256"] and path.stat().st_size == entry["bytes"]
        mismatched += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {entry['name']}", flush=True)
    if mismatched:
        raise SystemExit(f"{mismatched} files differ from the manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", type=Path, required=True, help="Divergent Labs package at the pinned revision")
    parser.add_argument("--nvfp4", type=Path, required=True, help="NVIDIA NVFP4 release at the pinned revision")
    parser.add_argument("--out", type=Path, required=True, help="new folder for the 4-bit package")
    parser.add_argument("--check", action="store_true", help="compare the output with models/manifest.json")
    args = parser.parse_args()
    convert(args.base.resolve(), args.nvfp4.resolve(), args.out)
    if args.check:
        check(args.out)


if __name__ == "__main__":
    main()
