"""Create an isolated continuation launcher from a qualified NVR1 receipt."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pwd
import shlex
import shutil


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1] / "scripts"
ARCHIVED_SHA = "cc888d0f976b316b5ea8f0e57cadffa34e7e6bbac8a8dfa8fed675ca6ed7c3ca"
JACCL_SHA = "7890e84a96e3121c8c1c2f351e41e46ba4d92e7b7bc6275fc2b38c2773891032"
MAMBA_DT_SOURCE_SHA = "fd53ebccfa44061a153166731bc02394c48c428dca89b6735ed75515204a4837"
PREPARED_ROWS = (160, 197, 199, 229, 231, 289)
HELPER_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
HELPER_FILES = (
    "mlx-serve.py", "mlx-serve.py.lock", "nemo_cached_verifier.py", "nemo_mlx_audio.py",
    "nemo_mtp.py", "nemo_native_verifier.py", "nemo_prefix.py", "nemo_prefix_storage.py",
    "nemo_prepare_prompt_banks.py", "nemo_registers.py", "nemo_verifier_capture.py",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def executable(path, body):
    path.write_text(body)
    path.chmod(0o700)


def environment(line, value):
    return line + shlex.quote(str(value))


def sealed_entrypoint(body, home, checks):
    preflight = []
    for flag, path in checks:
        message = shlex.quote(f"Pinned runtime asset is unavailable at {path}")
        asset = shlex.quote(str(path))
        preflight += [f"if [ ! -f {asset} ] || [ ! {flag} {asset} ]; then",
                      f"  printf '%s\\n' {message} >&2", "  exit 78", "fi"]
    script = "\n".join(["set -eu", *preflight, body])
    # The exec chain keeps the PID the controller owns. The sealed profile
    # supplies runtime options after this boundary, including explicit traces.
    shell_env = shlex.join([f"HOME={home}", f"PATH={HELPER_PATH}"])
    return f'#!/bin/sh\nexec /usr/bin/env -i {shell_env} /bin/sh -c {shlex.quote(script)} "$0" "$@"\n'


def snapshot_helper(out):
    scripts = out / "helper/scripts"
    scripts.mkdir(parents=True)
    files = [scripts / name for name in HELPER_FILES]
    for path in files:
        shutil.copyfile(SCRIPTS / path.name, path)
    manifest = scripts.parent / "model-manifest.json"
    shutil.copyfile(SCRIPTS.parent / "models/manifest.json", manifest)
    return scripts, [*files, manifest]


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
          combined_mlx, dense_ssm, no_stage_timing, repair_only_ssm=False, native_mamba_dense=False,
          prepared_prefill=None, async_ssm=False, prepared_geometry=False, in_stream_store=False,
          vector_prefill_scan=False, prepared_expert_waves=False, scheduled_partial=False,
          mamba_dt_source=None):
    seal = json.loads((profile / "identities.json").read_text())
    launcher = profile / "runner.sh"
    runner = Path(seal["runner"])
    terminal_worker = Path(seal["native_worker"])
    for path, value in ((launcher, seal["launcher_sha256"]),
                        (runner, seal["runner_sha256"]),
                        (terminal_worker, seal["native_worker_sha256"]),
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
    if prepared_prefill is not None:
        prepared_prefix, expected_prefix = prepared_prefill
        assert digest(prepared_prefix) == expected_prefix, f"identity mismatch: {prepared_prefix}"
    if mamba_dt_source is not None:
        assert mamba_dt_source.suffix == ".metal", "Mamba dt registration needs Metal source"
        assert digest(mamba_dt_source) == MAMBA_DT_SOURCE_SHA, f"identity mismatch: {mamba_dt_source}"
    assert worker.is_file() and worker.stat().st_mode & 0o111
    out.mkdir()
    scripts, helper_files = snapshot_helper(out)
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
        bind(src, dst, scripts)
        script = script.replace(old, environment(key, dst))
    marker = "  unset NEMO_MLX_SCRIPT\n"
    assert script.count(marker) == 1
    script = script.replace(marker, environment("  export NEMO_MLX_SCRIPT=", scripts / "mlx-serve.py") + "\n")
    executable(out / "profile.sh", script)
    outer = control.read_text()
    if no_stage_timing:
        stages = "export NEMO_MLX_STAGES=1"
        assert outer.count(stages) == 1
        outer = outer.replace(stages, "unset NEMO_MLX_STAGES")
    terminal = outer
    original_worker = environment("export NEMO_RUST_VERIFIER=", seal["native_worker"])
    original_exec = f'exec {shlex.quote(str(launcher))} "$@"'
    assert outer.splitlines().count(original_worker) == outer.splitlines().count(original_exec) == 1
    replacement = environment("export NEMO_RUST_VERIFIER=", worker)
    replacement += "\nexport NEMO_RUST_VERIFIER_CACHED_RECOVERY=1"
    if pinned_draft:
        replacement += "\nexport NEMO_RUST_VERIFIER_PINNED_DRAFT=1"
    if mlxc is not None:
        replacement += "\nexport NEMO_RUST_VERIFIER_PINNED_SDPA=1"
        replacement += "\n" + environment("export NEMO_RUST_VERIFIER_MLX_C=", library)
    if combined_mlx is not None:
        replacement += "\nexport NEMO_RUST_VERIFIER_PINNED_SHORT_EXPERTS=1"
        ssm_mode = "repair" if repair_only_ssm else "1"
        replacement += environment("\nexport NEMO_RUST_VERIFIER_MLX_SSM=", ssm_mode)
    if dense_ssm:
        replacement += "\nexport NEMO_RUST_VERIFIER_MLX_SSM_DENSE=1"
    if native_mamba_dense:
        replacement += "\nexport NEMO_RUST_VERIFIER_NATIVE_MAMBA_DENSE=1"
    if async_ssm:
        replacement += "\nexport NEMO_RUST_VERIFIER_MLX_SSM_ASYNC=1"
    if in_stream_store:
        replacement += "\nexport NEMO_RUST_VERIFIER_MLX_SSM_INSTREAM=1"
    if prepared_prefill is not None:
        replacement += environment("\nexport NEMO_RUST_VERIFIER_PREPARED_PREFIX=", prepared_prefix)
        if prepared_geometry:
            replacement += "\nexport NEMO_RUST_VERIFIER_PREPARED_GEOMETRY=1"
        else:
            replacement += environment("\nexport NEMO_RUST_VERIFIER_PREPARED_ROWS=", ",".join(map(str, PREPARED_ROWS)))
    if vector_prefill_scan:
        replacement += "\nexport NEMO_RUST_VERIFIER_VECTOR_PREFILL_SCAN=1"
    if prepared_expert_waves:
        replacement += "\nexport NEMO_RUST_VERIFIER_PREPARED_EXPERT_WAVES=1"
    if scheduled_partial:
        replacement += "\nexport NEMO_RUST_SCHEDULED_PARTIAL=1"
    if mamba_dt_source is not None:
        replacement += environment("\nexport NEMO_RUST_VERIFIER_MAMBA_DT_LIBRARY=", mamba_dt_source)
    if trace is not None:
        replacement += "\n" + environment("export NEMO_NVR3_TRACE_DIR=", trace)
    candidate_exec = f'exec {shlex.quote(str(out / "profile.sh"))} "$@"'
    outer = outer.replace(original_worker + "\n", replacement + "\n").replace(original_exec, candidate_exec)
    common_checks = [("-x", runner)]
    terminal_checks = [*common_checks, ("-x", terminal_worker), ("-x", launcher)]
    candidate_checks = [*common_checks, ("-x", worker), ("-x", out / "profile.sh")]
    if mlxc is not None:
        candidate_checks.append(("-r", library))
    if combined_mlx is not None:
        candidate_checks.append(("-r", mlx_runtime))
    if dense_ssm:
        candidate_checks.append(("-r", jaccl))
    if prepared_prefill is not None:
        candidate_checks.append(("-r", prepared_prefix))
    if mamba_dt_source is not None:
        candidate_checks.append(("-r", mamba_dt_source))
    home = pwd.getpwuid(os.getuid()).pw_dir
    executable(out / "run-helper.sh", sealed_entrypoint(outer, home, candidate_checks))
    executable(out / "terminal-control.sh", sealed_entrypoint(terminal, home, terminal_checks))
    files = (out / "run-helper.sh", out / "profile.sh", out / "terminal-control.sh",
             worker, terminal_worker, runner, launcher, controller, *helper_files,
             out / "acoustic-bank/manifest.json", out / "prefix-bank/receipt.json")
    if mlxc is not None:
        files += (library,)
    if combined_mlx is not None:
        files += (mlx_runtime,)
    if dense_ssm:
        files += (jaccl,)
    if prepared_prefill is not None:
        files += (prepared_prefix,)
    if mamba_dt_source is not None:
        files += (mamba_dt_source,)
    receipt = {"qualified_profile_receipt": str(profile),
               "protocol": "NVR2" if pinned_draft else "NVR3",
               "target_hidden": "pinned_mlx" if pinned_draft else "rust",
               "pinned_sdpa": mlxc is not None,
               "pinned_short_experts_and_ssd": combined_mlx is not None,
               "mlx_ssm_mode": ssm_mode if combined_mlx is not None else None,
               "dense_ssm": dense_ssm,
               "native_mamba_dense": native_mamba_dense,
               "async_ssm": async_ssm,
               "in_stream_ssm_store": in_stream_store,
               "prepared_geometry": prepared_geometry,
               "vector_prefill_scan": vector_prefill_scan,
               "prepared_expert_waves": prepared_expert_waves,
               "scheduled_partial": scheduled_partial,
               "mamba_dt_source": str(mamba_dt_source) if mamba_dt_source else None,
               "prepared_prefill_rows": (PREPARED_ROWS
                                         if prepared_prefill is not None and not prepared_geometry else None),
               "stage_timing": not no_stage_timing,
               "experimental_trace": str(trace) if trace else None,
               "launch_environment": {"HOME": home, "PATH": HELPER_PATH},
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
    parser.add_argument("--native-mamba-dense", action="store_true")
    parser.add_argument("--async-ssm", action="store_true")
    parser.add_argument("--in-stream-ssm-store", action="store_true")
    parser.add_argument("--prepared-prefill-prefix", type=Path)
    parser.add_argument("--prepared-prefill-prefix-sha256")
    parser.add_argument("--prepared-geometry", action="store_true")
    parser.add_argument("--vector-prefill-scan", action="store_true")
    parser.add_argument("--prepared-expert-waves", action="store_true")
    parser.add_argument("--scheduled-partial", action="store_true")
    parser.add_argument("--mamba-dt-source", type=Path)
    parser.add_argument("--repair-only-ssm", action="store_true")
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
    if args.native_mamba_dense and not args.dense_ssm:
        parser.error("the native Mamba projection needs dense SSM")
    if args.async_ssm and not args.native_mamba_dense:
        parser.error("asynchronous SSM needs native Mamba projections")
    if args.in_stream_ssm_store and not args.async_ssm:
        parser.error("in-stream SSM stores need asynchronous SSM")
    if args.mamba_dt_source and not args.in_stream_ssm_store:
        parser.error("Mamba dt source registration needs in-stream SSM")
    if bool(args.prepared_prefill_prefix) != bool(args.prepared_prefill_prefix_sha256):
        parser.error("prepared prefill needs the prefix file and its SHA-256")
    if args.prepared_prefill_prefix and not args.repair_only_ssm:
        parser.error("prepared prefill needs repair-only SSM")
    if args.prepared_geometry and not args.prepared_prefill_prefix:
        parser.error("prepared geometry needs the pinned prefill prefix")
    if args.vector_prefill_scan and not args.prepared_prefill_prefix:
        parser.error("the vector prefill scan needs the pinned prefill prefix")
    if args.prepared_expert_waves and not args.prepared_geometry:
        parser.error("prepared expert waves need the prepared geometry")
    if args.repair_only_ssm and not args.combined_mlx_dylib:
        parser.error("repair-only SSM needs the combined MLX runtime")
    mlxc = ((args.pinned_sdpa_mlxc.resolve(strict=True), args.pinned_sdpa_mlxc_sha256)
            if args.pinned_sdpa_mlxc else None)
    combined_mlx = ((args.combined_mlx_dylib.resolve(strict=True), args.combined_mlx_dylib_sha256)
                    if args.combined_mlx_dylib else None)
    prepared_prefill = ((args.prepared_prefill_prefix.resolve(strict=True), args.prepared_prefill_prefix_sha256)
                        if args.prepared_prefill_prefix else None)
    stage(args.output.resolve(), args.worker.resolve(strict=True), args.worker_sha256 or ARCHIVED_SHA,
          args.trace_dir.resolve(strict=True) if args.trace_dir else None,
          args.profile_receipt.resolve(strict=True), args.control_launcher.resolve(strict=True),
          args.controller.resolve(strict=True), args.pinned_draft, mlxc, combined_mlx,
          args.dense_ssm, args.no_stage_timing, args.repair_only_ssm, args.native_mamba_dense,
          prepared_prefill, args.async_ssm, args.prepared_geometry, args.in_stream_ssm_store,
          args.vector_prefill_scan, args.prepared_expert_waves, args.scheduled_partial,
          args.mamba_dt_source.resolve(strict=True) if args.mamba_dt_source else None)


if __name__ == "__main__":
    main()
