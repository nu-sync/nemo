"""Create a local Rust/Metal launcher or isolated profile from a qualified replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex


REQUIRED_FLAGS = (
    "NEMO_RUST_VERIFIER_PARALLEL_ROUTING",
    "NEMO_RUST_VERIFIER_ROUTED_SCALE_LUT",
    "NEMO_RUST_VERIFIER_STATIC_TILE_DESCRIPTORS",
    "NEMO_RUST_VERIFIER_REQUIRE_PREFIX",
)
UNQUALIFIED_SETTINGS = (
    "NEMO_RUST_VERIFIER_NATIVE_RECOVERY",
    "NEMO_RUST_VERIFIER_CAPTURE_DIR",
    "NEMO_RUST_VERIFIER_PROFILE",
    "NEMO_MLX_TOKEN_LIB",
    "NEMO_MLX_MODEL",
    "NEMO_MLX_DRAFT",
    "NEMO_MLX_COMPILE",
    "NEMO_MLX_WARMUP",
)


def verify_file(path, expected, *, executable=False):
    if not path.is_file() or (executable and not os.access(path, os.X_OK)):
        raise ValueError(f"Missing {'executable' if executable else 'file'}: {path}")
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def absolute_path(value):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"Receipt paths must be absolute: {path}")
    return path


def prepare(evidence, output, *, launcher_only=False):
    evidence = evidence.resolve(strict=True)
    receipt = json.loads((evidence / "identities.json").read_text())
    worker = absolute_path(receipt["native_worker"])
    controller = absolute_path(receipt["controller"])
    model = absolute_path(receipt["model"])
    standard_runner = absolute_path(receipt["runner"])
    runner = evidence / "runner.sh"
    settings = receipt["native_worker_settings"]
    if settings.get("NEMO_RUST_VERIFIER") != str(worker):
        raise ValueError("Receipt worker does not match its verifier setting.")
    if any(settings.get(flag) != "1" for flag in REQUIRED_FLAGS):
        raise ValueError("Receipt must enable parallel routing, scale lookup, tile descriptors and prefix admission.")
    if receipt["audio_warmup"] is not True:
        raise ValueError("Receipt must enable Rust audio warmup.")
    recovery = "NEMO_RUST_VERIFIER_NATIVE_RECOVERY"
    if (settings.get(recovery) not in (None, "", "0")
            or any(flag != recovery and flag in settings for flag in UNQUALIFIED_SETTINGS)):
        raise ValueError("Receipt contains settings outside the qualified optional profile.")
    verify_file(runner, receipt["launcher_sha256"], executable=True)
    verify_file(standard_runner, receipt["runner_sha256"], executable=True)
    verify_file(worker, receipt["native_worker_sha256"], executable=True)
    verify_file(controller, receipt["controller_sha256"], executable=True)
    verify_file(model / "model.safetensors.index.json", receipt["model_index_sha256"])

    output = output.absolute()
    output.mkdir()
    launcher = output / "run-helper.sh"
    launcher.write_text(
        "#!/bin/sh\nset -eu\n"
        f"unset {' '.join(UNQUALIFIED_SETTINGS)}\n"
        "export NEMO_MLX_STAGES=1\n"
        f"export NEMO_RUST_VERIFIER={shlex.quote(str(worker))}\n"
        f'exec {shlex.quote(str(runner))} "$@"\n'
    )
    launcher.chmod(0o700)
    if launcher_only:
        return launcher

    models = output / "models"
    models.mkdir()
    (models / "main").symlink_to(model, target_is_directory=True)
    (output / "config.toml").write_text(
        'backend = "mlx-audio"\n'
        f"mlx_runtime = {json.dumps(str(standard_runner), ensure_ascii=False)}\n"
        "rust_metal = true\n"
        f"rust_metal_runtime = {json.dumps(str(launcher), ensure_ascii=False)}\n"
        "paste = false\n"
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="paced replay directory with identities.json and runner.sh")
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--launcher-only", action="store_true",
                        help="write the Rust/Metal launcher and print its absolute path for registration")
    args = parser.parse_args()
    try:
        prepared = prepare(args.evidence, args.output, launcher_only=args.launcher_only)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(prepared)


if __name__ == "__main__":
    main()
