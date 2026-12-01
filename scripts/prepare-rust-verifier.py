"""Export the resident target weights once for the experimental Rust verifier."""

import argparse
import hashlib
from importlib.metadata import distribution
import json
from pathlib import Path
import shlex
import runpy
import tempfile

import mlx.core as mx
import numpy as np
from mlx_audio.stt import load
import nemo_registers


def write_launcher(directory, weights):
    repo = Path(__file__).resolve().parents[1]
    launcher = directory / "run-helper.sh"
    launcher.write_text(
        "#!/bin/sh\n"
        f"export NEMO_RUST_VERIFIER={shlex.quote(str(repo / 'target/release/nemo-metal-verifier'))}\n"
        f"export NEMO_RUST_VERIFIER_WEIGHTS={shlex.quote(str(weights.resolve()))}\n"
        f'exec {shlex.quote(str(repo / "scripts/mlx-runner.sh"))} "$@"\n'
    )
    launcher.chmod(0o755)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--packed-projections-only", action="store_true",
                      help="export packed shared-expert and attention projections")
    mode.add_argument("--shared-projections-only", action="store_true",
                        help="export only the packed shared-expert sidecar")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Choose a new output directory")
    helper = runpy.run_path(str(Path(__file__).with_name("mlx-serve.py")))
    source = helper["weights"]("")
    model = helper["load_local_model"](source, load).llm
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        root = Path(temporary) / "weights"
        root.mkdir()

        def write(name, value):
            if value.dtype == mx.bfloat16:
                value = value.view(mx.uint16)
            np.asarray(value).tofile(root / name)

        identity = {
            "model": str(source.resolve()),
            "index_sha256": hashlib.sha256(
                (source / "model.safetensors.index.json").read_bytes()
            ).hexdigest(),
        }
        (root / "source.json").write_text(json.dumps(identity))
        if args.shared_projections_only or args.packed_projections_only:
            for index, layer in enumerate(model.backbone.layers):
                if layer.block_type == "E":
                    shared = layer.mixer.shared_experts
                    projections = (("up", shared.up_proj), ("down", shared.down_proj))
                elif layer.block_type == "*" and args.packed_projections_only:
                    projections = ((key, getattr(layer.mixer, key + "_proj")) for key in "qkvo")
                else:
                    continue
                for name, projection in projections:
                    if (projection.mode != "nvfp4" or projection._quantize_activations
                            or projection.group_size != 16 or projection.bits != 4
                            or projection._scale_name != "weight_scale_2"
                            or "pre_quant_scale" in projection or "bias" in projection):
                        raise ValueError(f"Unsupported packed projection {index}.{name}")
                    key = f"{index}.{name}"
                    write(key + ".w", projection.weight)
                    write(key + ".scales", projection.scales)
                    write(key + ".global", projection.global_scale.astype(mx.float32))
            if args.packed_projections_only:
                (root / "attention").touch()
            root.rename(args.output)
            return

        def linear(name, module):
            w = module.weight
            if hasattr(module, "scales"):
                if module.mode != "nvfp4" or "pre_quant_scale" in module:
                    raise ValueError(name)
                w = mx.dequantize(
                    w, module.scales, group_size=16, bits=4, mode="nvfp4", dtype=mx.float32
                )
                factor = module.global_scale.astype(mx.float32)
                write(
                    name + ".scale",
                    1 / factor if module._scale_name == "weight_global_scale" else factor,
                )
            write(name, w)

        blocks = []
        for index, layer in enumerate(model.backbone.layers):
            kind, mixer = layer.block_type, layer.mixer
            blocks.append(kind)
            prefix = f"{index}."
            write(prefix + "norm", layer.norm.weight)
            if kind == "M":
                for key, value in (
                    ("conv", mixer.conv1d.weight),
                    ("bias", mixer.conv1d.bias),
                    ("dt", mixer.dt_bias),
                    ("a", mixer.A_log),
                    ("skip", mixer.D),
                    ("gate_norm", mixer.norm.weight),
                ):
                    write(prefix + key, value)
                linear(prefix + "in", mixer.in_proj)
                linear(prefix + "out", mixer.out_proj)
            elif kind == "*":
                for key in ("q", "k", "v", "o"):
                    linear(prefix + key, getattr(mixer, key + "_proj"))
            elif kind == "E":
                write(prefix + "router", mixer.gate.weight)
                write(prefix + "correction", mixer.gate.e_score_correction_bias)
                linear(prefix + "up", mixer.shared_experts.up_proj)
                linear(prefix + "down", mixer.shared_experts.down_proj)
                for key in ("fc1", "fc2"):
                    proj = getattr(mixer.switch_mlp, key)
                    write(prefix + key, proj.weight)
                    write(prefix + key + ".scales", proj.scales)
                    scale = proj.global_scale.astype(mx.float32)
                    write(
                        prefix + key + ".factor",
                        2688 / scale if proj._scale_name == "weight_global_scale" else 2688 * scale,
                    )
            else:
                raise ValueError(kind)
        write("final_norm", model.backbone.norm_f.weight)
        linear("head", model.lm_head)
        for k, n in ((2688, 1856), (1856, 2688)):
            (root / f"{n}.metal").write_text(nemo_registers.standalone_source(k, n))
        (root / "blocks").write_text("".join(blocks))
        # The standalone projection shaders incorporate the pinned MLX Metal headers.
        (root / "MLX-LICENSE").write_text(distribution("mlx").read_text("licenses/LICENSE"))
        write_launcher(root, args.output)
        root.rename(args.output)


if __name__ == "__main__":
    main()
