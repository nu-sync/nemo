"""Build one retained native continuation variant into an isolated directory."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from stage_profile import digest


HERE = Path(__file__).resolve().parent
PATCHES = {
    "archived": (),
    "pinned-sdpa": ("pinned-sdpa.patch",),
    "combined": ("pinned-sdpa.patch", "combined-experts-ssd.patch"),
    "exact-dense": ("pinned-sdpa.patch", "combined-experts-ssd.patch", "pinned-dense-ssm.patch"),
}
MLX_SHA = "d8c9393d584e781393c3effccfccd8ba85ad0c70264edaf9f897dca9875375c6"


def build(out, variant, mlx_root, boundary_patches, expected):
    patches = [HERE / "patches" / name for name in PATCHES[variant]]
    patches.extend(boundary_patches)
    if mlx_root:
        runtime = mlx_root / "lib/libmlx.dylib"
        if digest(runtime) != MLX_SHA:
            raise ValueError(f"unexpected pinned MLX library: {runtime}")
    source = out / "source"
    out.mkdir()
    shutil.copytree(HERE / "src", source / "src")
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copy2(HERE / name, source / name)
    subprocess.run(["git", "init", "-q"], cwd=source, check=True)
    for patch in patches:
        subprocess.run(["git", "apply", "--check", str(patch)], cwd=source, check=True)
        subprocess.run(["git", "apply", str(patch)], cwd=source, check=True)
    target = out / "target"
    environment = dict(os.environ, CARGO_TARGET_DIR=str(target))
    environment.pop("NEMO_MAMBA_FAULT_TEST_BUILD", None)
    if mlx_root:
        environment["NEMO_MLX_ROOT"] = str(mlx_root)
    with (out / "build.log").open("w") as log:
        subprocess.run(["cargo", "build", "--release", "--locked", "--offline"],
                       cwd=source, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    worker = target / "release/nemo-metal-verifier"
    worker_sha = digest(worker)
    if expected and worker_sha != expected:
        raise ValueError(f"rebuilt worker digest {worker_sha} differs from {expected}")
    sources = [source / "Cargo.toml", source / "Cargo.lock", *sorted((source / "src").glob("*"))]
    if (build_script := source / "build.rs").exists():
        sources.append(build_script)
    receipt = {"variant": variant, "worker": str(worker), "worker_sha256": worker_sha,
               "source_sha256": {str(path.relative_to(source)): digest(path) for path in sources},
               "patch_sha256": {str(path): digest(path) for path in patches}}
    if mlx_root:
        receipt["mlx_dylib"] = str(runtime)
        receipt["mlx_dylib_sha256"] = MLX_SHA
    (out / "worker.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(worker_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=PATCHES, required=True)
    parser.add_argument("--mlx-root", type=Path)
    parser.add_argument("--boundary-patch", type=Path, action="append", default=[])
    parser.add_argument("--expect-worker-sha256")
    args = parser.parse_args()
    uses_mlx = args.variant in ("combined", "exact-dense")
    if uses_mlx != bool(args.mlx_root):
        parser.error("--mlx-root is required for the combined and dense workers")
    if args.boundary_patch and not uses_mlx:
        parser.error("the boundary fix applies to the combined source")
    build(args.output.resolve(), args.variant,
          args.mlx_root.resolve(strict=True) if args.mlx_root else None,
          [patch.resolve(strict=True) for patch in args.boundary_patch],
          args.expect_worker_sha256)


if __name__ == "__main__":
    main()
