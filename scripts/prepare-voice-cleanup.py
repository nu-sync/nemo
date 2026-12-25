#!/usr/bin/env python3
"""Stage pinned Apple Silicon voice cleanup files once, outside the app."""

import argparse
import hashlib
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(path, spec):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")


def fetch(spec, path):
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--proto",
            "=https",
            "--max-time",
            "300",
            "-o",
            path,
            spec["url"],
        ],
        check=True,
    )
    verify(path, spec)


def prepare(root, source=None):
    spec = json.loads((root / "models/voice-cleanup.json").read_text())
    target = root / "vendor/voice-cleanup"
    if target.exists():
        for name, pin in spec["files"].items():
            verify(target / Path(name).name, pin)
        return target

    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp) / "files"
        staging.mkdir()
        wheel = Path(temp) / "core.whl"
        need_wheel = source is None and any(
            "url" not in pin for pin in spec["files"].values()
        )
        if need_wheel:
            fetch(spec["wheel"], wheel)
        for name, pin in spec["files"].items():
            path = staging / Path(name).name
            if source is not None:
                path.write_bytes((source / path.name).read_bytes())
            elif "url" in pin:
                fetch(pin, path)
            else:
                with zipfile.ZipFile(wheel) as archive:
                    path.write_bytes(archive.read(f"sherpa_onnx/lib/{path.name}"))
            verify(path, pin)
        staging.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-dir", type=Path, help="Use local unpacked files with no downloads"
    )
    print(f"Verified {prepare(ROOT, parser.parse_args().from_dir)}")
