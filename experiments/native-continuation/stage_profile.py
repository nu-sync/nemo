"""Create an isolated continuation launcher from a qualified NVR1 receipt."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1] / "scripts"
ARCHIVED_SHA = "cc888d0f976b316b5ea8f0e57cadffa34e7e6bbac8a8dfa8fed675ca6ed7c3ca"
JACCL_SHA = "7890e84a96e3121c8c1c2f351e41e46ba4d92e7b7bc6275fc2b38c2773891032"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def executable(path, body):
    path.write_text(body)
    path.chmod(0o700)


def environment(line, value):
    return line + shlex.quote(str(value))


def bank_model_identity(original, scripts):
    spec = importlib.util.spec_from_file_location(
        "continuation_prompt_receipt", scripts / "nemo_prepare_prompt_banks.py")
    receipts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(receipts)
    candidate = receipts._model_identity(original["model"], receipts._profile_files())
    prior = original["numerical_sources"]
    changed = {name for name, digest in candidate["numerical_sources"].items() if digest != prior[name]}
    assert changed == {"nemo_mtp.py"} and dict(candidate, numerical_sources=prior) == original
    return candidate


def acoustic(original, path, scripts):
    receipt = json.loads((original / "manifest.json").read_text())
    receipt["model_identity"] = bank_model_identity(receipt["model_identity"], scripts)
    path.mkdir()
    for name, identity in receipt["files"].items():
        source = original / name
        assert source.stat().st_size == identity["bytes"] and digest(source) == identity["sha256"]
        (path / name).symlink_to(source)
    (path / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")


def prefix(original, path, scripts):
    receipt = bank_model_identity(json.loads((original / "receipt.json").read_text()), scripts)
    path.mkdir()
    for source in original.iterdir():
        if source.suffix == ".bin":
            assert digest(source) == source.stem
        elif source.name != "layout.json":
            continue
        (path / source.name).symlink_to(source)
    (path / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def stage(out, worker, expected, trace, profile, control, controller, pinned_draft, mlxc,
          combined_mlx, dense_ssm, no_stage_timing):
    seal = json.loads((profile / "identities.json").read_text())
    launcher = profile / "runner.sh"
    for path, value in ((launcher, seal["launcher_sha256"]),
                        (Path(seal["runner"]), seal["runner_sha256"]),
                        (Path(seal["native_worker"]), seal["native_worker_sha256"]),
                        (worker, expected)):
        assert digest(path) == value, f"identity mismatch: {path}"
    if mlxc is not None:
        library, expected_library = mlxc
        assert digest(library) == expected_library, f"identity mismatch: {library}"
    if combined_mlx is not None:
        mlx_runtime, expected_runtime = combined_mlx
        assert digest(mlx_runtime) == expected_runtime, f"identity mismatch: {mlx_runtime}"
    if dense_ssm:
        jaccl = mlx_runtime.parent / "libjaccl.dylib"
        assert digest(jaccl) == JACCL_SHA, f"identity mismatch: {jaccl}"
    assert worker.is_file() and worker.stat().st_mode & 0o111
    out.mkdir()
    script = launcher.read_text()
    substitutions = (("NEMO_MLX_AUDIO_BANK", acoustic, "acoustic-bank"),
                     ("NEMO_MLX_PREFIX_BANK_DIR", prefix, "prefix-bank"))
    for var, bind, directory in substitutions:
        key = f"  export {var}="
        old = next(line for line in script.splitlines() if line.startswith(key))
        src = Path(shlex.split(old.removeprefix(key))[0])
        if var == "NEMO_MLX_AUDIO_BANK":
            assert digest(src / "manifest.json") == seal["audio_bank_manifest_sha256"]
        dst = out / directory
        bind(src, dst, SCRIPTS)
        script = script.replace(old, environment(key, dst))
    marker = "  unset NEMO_MLX_SCRIPT\n"
    assert script.count(marker) == 1
    script = script.replace(marker, environment("  export NEMO_MLX_SCRIPT=", SCRIPTS / "mlx-serve.py") + "\n")
    executable(out / "profile.sh", script)
    outer = control.read_text()
    if no_stage_timing:
        stages = "export NEMO_MLX_STAGES=1"
        assert outer.count(stages) == 1
        outer = outer.replace(stages, "unset NEMO_MLX_STAGES")
    terminal = outer if no_stage_timing else f'#!/bin/sh\nexec {shlex.quote(str(control))} "$@"\n'
    original_worker = environment("export NEMO_RUST_VERIFIER=", seal["native_worker"])
    assert outer.count(original_worker) == 1 and outer.count(str(launcher)) == 1
    replacement = environment("export NEMO_RUST_VERIFIER=", worker)
    replacement += "\nexport NEMO_RUST_VERIFIER_CACHED_RECOVERY=1"
    if pinned_draft:
        replacement += "\nexport NEMO_RUST_VERIFIER_PINNED_DRAFT=1"
    if mlxc is not None:
        replacement += "\nexport NEMO_RUST_VERIFIER_PINNED_SDPA=1"
        replacement += "\n" + environment("export NEMO_RUST_VERIFIER_MLX_C=", library)
    if combined_mlx is not None:
        replacement += "\nexport NEMO_RUST_VERIFIER_PINNED_SHORT_EXPERTS=1"
        replacement += "\nexport NEMO_RUST_VERIFIER_MLX_SSM=1"
    if dense_ssm:
        replacement += "\nexport NEMO_RUST_VERIFIER_MLX_SSM_DENSE=1"
    if trace is not None:
        replacement += "\n" + environment("export NEMO_NVR3_TRACE_DIR=", trace)
    outer = outer.replace(original_worker, replacement).replace(str(launcher),
                                                               shlex.quote(str(out / "profile.sh")))
    executable(out / "run-helper.sh", outer)
    executable(out / "terminal-control.sh", terminal)
    files = (out / "run-helper.sh", out / "profile.sh", out / "terminal-control.sh",
             worker, controller, SCRIPTS / "mlx-serve.py", SCRIPTS / "mlx-serve.py.lock",
             SCRIPTS / "nemo_native_verifier.py", SCRIPTS / "nemo_cached_verifier.py",
             SCRIPTS / "nemo_mtp.py", out / "acoustic-bank/manifest.json",
             out / "prefix-bank/receipt.json")
    if mlxc is not None:
        files += (library,)
    if combined_mlx is not None:
        files += (mlx_runtime,)
    if dense_ssm:
        files += (jaccl,)
    receipt = {"qualified_profile_receipt": str(profile),
               "protocol": "NVR2" if pinned_draft else "NVR3",
               "target_hidden": "pinned_mlx" if pinned_draft else "rust",
               "pinned_sdpa": mlxc is not None,
               "pinned_short_experts_and_ssd": combined_mlx is not None,
               "dense_ssm": dense_ssm,
               "stage_timing": not no_stage_timing,
               "experimental_trace": str(trace) if trace else None,
               "sha256": {str(path): digest(path) for path in files}}
    (out / "identities.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile-receipt", type=Path, required=True)
    parser.add_argument("--control-launcher", type=Path, required=True)
    parser.add_argument("--controller", type=Path, required=True)
    worker_source = parser.add_mutually_exclusive_group(required=True)
    worker_source.add_argument("--worker", type=Path)
    worker_source.add_argument("--build-receipt", type=Path)
    parser.add_argument("--worker-sha256")
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--pinned-draft", action="store_true")
    parser.add_argument("--pinned-sdpa-mlxc", type=Path)
    parser.add_argument("--pinned-sdpa-mlxc-sha256")
    parser.add_argument("--combined-mlx-dylib", type=Path)
    parser.add_argument("--combined-mlx-dylib-sha256")
    parser.add_argument("--dense-ssm", action="store_true")
    parser.add_argument("--no-stage-timing", action="store_true")
    args = parser.parse_args()
    if args.build_receipt:
        receipt = json.loads(args.build_receipt.read_text())
        args.worker = Path(receipt["worker"])
        if args.worker_sha256 and args.worker_sha256 != receipt["worker_sha256"]:
            parser.error("--worker-sha256 disagrees with the build receipt")
        args.worker_sha256 = receipt["worker_sha256"]
        if receipt["variant"] in ("combined", "exact-dense"):
            if args.combined_mlx_dylib or args.combined_mlx_dylib_sha256:
                parser.error("the build receipt already identifies the combined MLX dylib")
            args.combined_mlx_dylib = Path(receipt["mlx_dylib"])
            args.combined_mlx_dylib_sha256 = receipt["mlx_dylib_sha256"]
        args.dense_ssm |= receipt["variant"] == "exact-dense"
        if receipt["variant"] != "archived" and not args.pinned_sdpa_mlxc:
            parser.error("the native arithmetic variant needs the pinned MLX C library")
    if bool(args.pinned_sdpa_mlxc) != bool(args.pinned_sdpa_mlxc_sha256):
        parser.error("pinned SDPA needs both the MLX C library and its SHA-256")
    if bool(args.combined_mlx_dylib) != bool(args.combined_mlx_dylib_sha256):
        parser.error("the combined worker needs both libmlx.dylib and its SHA-256")
    if args.combined_mlx_dylib and not args.pinned_sdpa_mlxc:
        parser.error("the combined worker also needs the pinned MLX C library")
    if args.dense_ssm and not args.combined_mlx_dylib:
        parser.error("the dense SSM projection needs the combined MLX runtime")
    mlxc = ((args.pinned_sdpa_mlxc.resolve(strict=True), args.pinned_sdpa_mlxc_sha256)
            if args.pinned_sdpa_mlxc else None)
    combined_mlx = ((args.combined_mlx_dylib.resolve(strict=True), args.combined_mlx_dylib_sha256)
                    if args.combined_mlx_dylib else None)
    stage(args.output.absolute(), args.worker.resolve(strict=True), args.worker_sha256 or ARCHIVED_SHA,
          args.trace_dir.resolve(strict=True) if args.trace_dir else None,
          args.profile_receipt.resolve(strict=True), args.control_launcher.resolve(strict=True),
          args.controller.resolve(strict=True), args.pinned_draft, mlxc, combined_mlx,
          args.dense_ssm, args.no_stage_timing)


if __name__ == "__main__":
    main()
