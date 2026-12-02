"""Import a measured Rust continuation profile into a private, self-contained runtime."""

import argparse
import ctypes
import errno
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


SCRIPTS = Path(__file__).resolve().parent
PROFILE = SCRIPTS / "rust-continuation"
FILES = {
    "worker": "bin/worker",
    "audio_lib": "lib/libnemo_mlx_audio.dylib",
    "mlx_c": "lib/libmlxc.dylib",
    "fixed_prefix": "fixed-prefix.bf16",
}
# Bank identities are machine-specific. Recreate them only after checking the
# actual model, helper, graph and weight bytes against the committed identities.
BANKS = {
    "weights": ("weights", {"source.json", "run-helper.sh"}),
    "packed": ("packed", {"source.json"}),
    "prefix_bank": ("prefix-bank", {"receipt.json"}),
    "acoustic_bank": ("acoustic-bank", {"manifest.json"}),
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return actual


def copy_asset(source, destination):
    """APFS clones retain their bytes if the original research artifact is removed."""
    source = source.resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"Expected a regular file at {source}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    clone = ctypes.CDLL(None, use_errno=True).clonefile
    if clone(os.fsencode(source), os.fsencode(destination), 0) != 0:
        error = ctypes.get_errno()
        if error not in (errno.EXDEV, errno.ENOTSUP):
            raise OSError(error, os.strerror(error), str(destination))
        shutil.copy2(source, destination)


def import_bank(source, target, skip, seal):
    entries = sorted(path for path in source.iterdir() if path.name not in skip)
    if len(entries) != seal["count"]:
        raise ValueError(f"Unexpected number of files in {source}")
    target.mkdir()
    checksum = hashlib.sha256()
    for path in entries:
        dest = target / path.name
        copy_asset(path, dest)
        checksum.update(path.name.encode() + b"\0" + bytes.fromhex(digest(dest)))
    if checksum.hexdigest() != seal["sha256"]:
        raise ValueError(f"Prepared bank bytes differ for {target.name}")


def stage_runtime(root, seal):
    scripts = root / "scripts"
    scripts.mkdir()
    for name, expected in seal["helpers"].items():
        source = PROFILE / name
        if not source.is_file():
            source = SCRIPTS / name
        shutil.copy(source, scripts / name)
        verify(scripts / name, expected)
    shutil.copy(SCRIPTS.parent / "models/manifest.json", root / "model-manifest.json")
    shutil.copytree(PROFILE / "mamba-dt", root / "mamba-dt")
    shader = seal["shader"]
    verify(root / "mamba-dt" / f"{shader}.metal", shader)
    for name in ("runtime.sh", "run-helper.sh"):
        shutil.copy(PROFILE / name, root / name)


def model_identity(root, model):
    source = root / "scripts/nemo_prepare_prompt_banks.py"
    spec = importlib.util.spec_from_file_location("nemo_continuation_identity", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._model_identity(model, module._profile_files(), verify=True)


def prepare_python(root, seal):
    uv = shutil.which("uv")
    if uv is None:
        raise ValueError("Preparing the locked continuation environment requires uv")
    command = [uv, "export", "--offline", "--locked", "--script", str(root / "scripts/mlx-serve.py"),
               "--format", "pylock.toml", "--output-file", str(root / "pylock.toml")]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    venv = root / ".venv"
    subprocess.run([uv, "venv", "--offline", "--relocatable", "--python", "3.12", str(venv)], check=True)
    subprocess.run([uv, "pip", "sync", "--offline", "--python", str(venv / "bin/python"),
                    str(root / "pylock.toml")], check=True)
    lib = venv / "lib/python3.12/site-packages/mlx/lib"
    for name, expected in seal["mlx"].items():
        verify(lib / name, expected)


def prepare(asset_map, model, output):
    assets = {name: Path(value).expanduser().resolve(strict=True) for name, value in read(asset_map).items()}
    if set(assets) != FILES.keys() | BANKS.keys():
        raise ValueError(f"Asset map must give paths for {', '.join(sorted(FILES.keys() | BANKS.keys()))}")
    model = model.expanduser().resolve(strict=True)
    output = output.expanduser().absolute()
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    seal = read(PROFILE / "profile.json")
    lockfile = output.parent / f".{output.name}.lock"
    with lockfile.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.lexists(output):
            raise ValueError(f"Choose a new destination; already exists: {output}")
        with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
            root = Path(temp) / "profile"
            root.mkdir(mode=0o700)
            stage_runtime(root, seal)
            verify(model / "model.safetensors.index.json", seal["model_index"])
            identity = model_identity(root, model)
            for key, name in FILES.items():
                dest = root / name
                copy_asset(assets[key], dest)
                verify(dest, seal[key])
            for key, (name, skip) in BANKS.items():
                import_bank(assets[key], root / name, skip, seal[key])
            for name in ("weights", "packed"):
                source = read(assets[name] / "source.json")
                if source.get("index_sha256") != seal["model_index"]:
                    raise ValueError(f"{name} export came from an unexpected checkpoint")
                write(root / name / "source.json", {"model": str(model), "index_sha256": seal["model_index"]})
            write(root / "prefix-bank/receipt.json", identity)
            acoustic = dict(seal["acoustic_metadata"], model=str(model), model_identity=identity)
            write(root / "acoustic-bank/manifest.json", acoustic)
            prepare_python(root, seal)
            subprocess.run([root / "run-helper.sh", "--nemo-prepare-runtime"], check=True)
            shutil.copy(PROFILE / "profile.json", root / "profile.json")
            root.rename(output)
    return output / "run-helper.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="JSON map of the eight prepared input paths")
    parser.add_argument("--model", type=Path, required=True, help="installed, pinned MLX model directory")
    parser.add_argument("--output", type=Path, required=True, help="new versioned profile directory")
    args = parser.parse_args()
    try:
        print(prepare(args.assets, args.model, args.output))
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    os.umask(0o077)
    main()
