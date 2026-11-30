"""Prepare the three certified prompt banks from an existing local NVFP4 checkpoint."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile


# Binds the numerical certification to the full MLX file list in Nemo's manifest.
PROFILE_SHA256 = "b5f23ce0f49899dc2c51adeb0a73b865e9f79ed80a5904b7ea6b87a0929d78a0"
FORMAT = "nemo-prompt-banks-v1"
BANK_BYTES = 15_646_720
NUMERICAL_SOURCES = ("nemo_mtp.py", "nemo_registers.py", "nemo_prefix.py")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _profile_files():
    parent = Path(__file__).resolve().parent.parent
    manifests = (parent / "model-manifest.json", parent / "models" / "manifest.json")
    manifest = next((path for path in manifests if path.is_file()), None)
    if manifest is None:
        raise ValueError("Nemo's bundled model manifest is missing")
    profile = json.loads(manifest.read_bytes())["profiles"]["mlx-audio"]
    if hashlib.sha256(_canonical(profile)).hexdigest() != PROFILE_SHA256:
        raise ValueError("the managed model profile differs from the certified checkpoint")
    return profile["files"]


def _stamp(info):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("expected a regular checkpoint file")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _model_identity(model_dir, files, *, verify=False):
    model_dir = Path(model_dir).resolve(strict=True)
    # mlx-audio loads every top-level safetensors shard. Reject other representations
    # and optional tokenizer overrides that could change what the helper loads.
    shards = {item["name"] for item in files if item["name"].endswith(".safetensors")}
    if {p.name for p in model_dir.glob("*.safetensors")} != shards or any(
        (model_dir / name).exists()
        for name in ("packed_manifest.json", "added_tokens.json", "special_tokens_map.json", "tokenizer.model")
    ):
        raise ValueError("unrecognized files in the managed checkpoint")
    stamps = {}
    for item in files:
        name = item["name"]
        path = model_dir / name
        before = _stamp(path.stat())
        if before[2] != item["bytes"]:
            raise ValueError(f"unexpected checkpoint file size: {name}")
        if verify:
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
                after = _stamp(os.fstat(handle.fileno()))
            if before != after or after != _stamp(path.stat()) or digest != item["sha256"]:
                raise ValueError(f"checkpoint verification failed: {name}")
        stamps[name] = before
    runtime = Path(__file__).resolve().parent
    sources = {name: _digest(runtime / name) for name in NUMERICAL_SOURCES}
    return dict(format=FORMAT, model=str(model_dir), profile_sha256=PROFILE_SHA256,
                files=stamps, numerical_sources=sources)


def matches_model(model_dir, directory):
    """Check a prepared receipt cheaply. Changed or inaccessible weights use stock."""
    try:
        receipt = json.loads((Path(directory) / "receipt.json").read_bytes())
        return receipt == _model_identity(model_dir, _profile_files())
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _replace_generated_files(model, directory, identity, bank_seeds):
    from nemo_prefix import build_sidecar
    from nemo_prefix_storage import LAYOUT_DIGEST

    with tempfile.TemporaryDirectory(dir=directory, prefix=".nemo-prepare-") as tmp:
        stage = Path(tmp)
        layout = None
        names = []
        for seed, digest in bank_seeds.items():
            name = digest + ".bin"
            path = stage / name
            result = build_sidecar(model, seed, path)
            if (result["sha256"] != digest or path.stat().st_size != BANK_BYTES
                    or _digest(path) != digest):
                raise ValueError(f"generated prompt bank differs from its certified bytes at seed {seed}")
            spec = {key: result[key] for key in ("sections", "mixers")}
            if layout is not None and spec != layout:
                raise ValueError("prompt banks have inconsistent tensor layouts")
            layout = spec
            names.append(name)
        if hashlib.sha256(_canonical([layout["sections"], layout["mixers"]])).hexdigest() != LAYOUT_DIGEST:
            raise ValueError("generated prompt bank tensor layout is not certified")
        (stage / "layout.json").write_bytes(_canonical(layout))
        (stage / "receipt.json").write_bytes(_canonical(identity))
        if _model_identity(identity["model"], _profile_files()) != identity:
            raise ValueError("checkpoint changed while preparing the prompt banks")
        # All digest-named files are interchangeable with a prior successful
        # generation. Publish the receipt last, after every generated file passed.
        for name in [*names, "layout.json", "receipt.json"]:
            (stage / name).replace(directory / name)


def prepare(model, model_dir, directory):
    """Called only by explicit preparation, outside the serving process."""
    from nemo_prefix_storage import SUPPORTED_BANKS

    directory = Path(directory)
    if not directory.is_absolute():
        raise ValueError("prompt bank directory must be an absolute path")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Do not overwrite unrelated receipt/layout files in a caller-selected directory.
    # Keep the lock across preparation and publication to serialize concurrent calls.
    lock = directory / ".nemo-prompt-banks.lock"
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        marker = handle.read()
        if marker != FORMAT.encode():
            if marker or any((directory / name).exists() for name in ("layout.json", "receipt.json")):
                raise ValueError("prompt bank directory contains unrelated metadata")
            handle.write(FORMAT.encode())
            handle.flush()
        identity = _model_identity(model_dir, _profile_files(), verify=True)
        _replace_generated_files(model, directory, identity, SUPPORTED_BANKS)
    return identity
