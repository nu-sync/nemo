"""Exercise the staged entry points without loading any real helper or model."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import stage_profile as profile


class LauncherTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="native profile test ")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.qualified = self.root / "qualified profile"
        self.qualified.mkdir()
        self.runtime_source = self.root / "helper source/scripts"
        self.runtime_source.mkdir(parents=True)
        for name in profile.HELPER_FILES:
            (self.runtime_source / name).write_text(name)
        model_metadata = self.runtime_source.parent / "models"
        model_metadata.mkdir()
        (model_metadata / "manifest.json").write_text("{}")
        self.runner = self.executable(
            "pinned runner",
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "for key in ('NEMO_NVR3_TRACE_DIR', 'NEMO_RUST_VERIFIER_CAPTURE_DIR',"
            " 'NEMO_RUST_VERIFIER_TRACE_BLOCKS', 'NEMO_RUST_VERIFIER_TRACE_SDPA',"
            " 'NEMO_PREFILL_STATE_TRACE', 'NEMO_RUST_VERIFIER_TRACE_EXPERT_WAVES'):\n"
            "    if path := os.getenv(key):\n"
            "        (Path(path) / 'fake-capture').touch()\n"
            "print(json.dumps({'runner': sys.argv[0], 'args': sys.argv[1:], 'env': dict(os.environ)}))\n",
        )
        self.worker = self.executable("exact worker", "#!/bin/sh\nexit 1\n")
        self.terminal = self.executable("qualified worker", "#!/bin/sh\nexit 1\n")
        acoustic = self.root / "original acoustic bank"
        acoustic.mkdir()
        manifest = acoustic / "manifest.json"
        manifest.write_text(json.dumps({"model_identity": {}, "files": {}}))
        prefix = self.root / "original prefix bank"
        prefix.mkdir()
        (prefix / "receipt.json").write_text("{}")
        launcher = self.qualified / "runner.sh"
        launcher.write_text(
            "#!/bin/sh\nset -eu\nif [ -n \"${NEMO_RUST_VERIFIER:-}\" ]; then\n"
            f"  export NEMO_MLX_AUDIO_BANK={shlex.quote(str(acoustic))}\n"
            f"  export NEMO_MLX_PREFIX_BANK_DIR={shlex.quote(str(prefix))}\n"
            "  unset NEMO_MLX_SCRIPT\n"
            '  export NEMO_RUST_VERIFIER_REQUIRE_PREFIX=1\n'
            "fi\n"
            f'exec {shlex.quote(str(self.runner))} "$@"\n'
        )
        launcher.chmod(0o700)
        self.control = self.executable(
            "original control",
            "#!/bin/sh\nset -eu\nunset NEMO_RUST_VERIFIER_CAPTURE_DIR\n"
            "export NEMO_MLX_STAGES=1\n"
            f"export NEMO_RUST_VERIFIER={shlex.quote(str(self.terminal))}\n"
            f'exec {shlex.quote(str(launcher))} "$@"\n',
        )
        (self.qualified / "identities.json").write_text(json.dumps({
            "launcher_sha256": profile.digest(launcher),
            "runner": str(self.runner), "runner_sha256": profile.digest(self.runner),
            "native_worker": str(self.terminal), "native_worker_sha256": profile.digest(self.terminal),
            "audio_bank_manifest_sha256": profile.digest(manifest),
        }))
        self.private = self.root / "poisoned capture directory"
        self.private.mkdir()
        self.foreign = self.executable("unselected runner", "#!/bin/sh\nexit 91\n")
        shell_startup = self.executable(
            "unselected shell startup",
            f"/usr/bin/touch {shlex.quote(str(self.private / 'shell-startup'))}\n",
        )
        self.poison = {
            "NEMO_RUST_VERIFIER_PINNED_DRAFT": "1",
            "NEMO_NVR3_TRACE_DIR": str(self.private),
            "NEMO_RUST_VERIFIER_CAPTURE_DIR": str(self.private),
            "NEMO_RUST_VERIFIER_TRACE_BLOCKS": str(self.private),
            "NEMO_RUST_VERIFIER_TRACE_SDPA": str(self.private),
            "NEMO_RUST_VERIFIER": str(self.foreign),
            "NEMO_RUST_VERIFIER_MLX_C": str(self.foreign),
            "NEMO_RUST_VERIFIER_MLX_METALLIB": str(self.foreign),
            "NEMO_RUST_VERIFIER_CACHED_RECOVERY": "1",
            "NEMO_RUST_VERIFIER_PINNED_SDPA": "1",
            "NEMO_RUST_VERIFIER_MLX_SSM": "1",
            "NEMO_RUST_VERIFIER_NATIVE_MAMBA_DENSE": "1",
            "NEMO_RUST_VERIFIER_MLX_SSM_ASYNC": "1",
            "NEMO_RUST_VERIFIER_MLX_SSM_INSTREAM": "1",
            "NEMO_RUST_VERIFIER_VECTOR_PREFILL_SCAN": "1",
            "NEMO_RUST_VERIFIER_PREPARED_EXPERT_WAVES": "1",
            "NEMO_RUST_VERIFIER_TRACE_EXPERT_WAVES": str(self.private),
            "NEMO_RUST_SCHEDULED_PARTIAL": "1",
            "NEMO_RUST_VERIFIER_MAMBA_DT_LIBRARY": str(self.foreign),
            "NEMO_RUST_VERIFIER_MAMBA_DT_SHA256": "ambient",
            "NEMO_MAMBA_FAULT_TEST_BUILD": "1",
            "NEMO_RUST_VERIFIER_PREPARED_PREFIX": str(self.foreign),
            "NEMO_RUST_VERIFIER_PREPARED_ROWS": "161",
            "NEMO_RUST_VERIFIER_PREPARED_GEOMETRY": "1",
            "NEMO_PREFILL_STATE_TRACE": str(self.private),
            "NEMO_PREFILL_VERIFY_GEOMETRY": "1",
            "NEMO_RUST_VERIFIER_MLX_SSM_DENSE": "1",
            "NEMO_RUST_VERIFIER_REQUIRE_PREFIX": "0",
            "NEMO_MLX_SCRIPT": str(self.foreign),
            "NEMO_MLX_STAGES": "1",
            "NEMO_MLX_WIRED": "1",
            "NEMO_MLX_CACHE": "1",
            "NEMO_ENGINE_CAP": "1",
            "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS": "1",
            "MLX_METAL_FAST_SYNCH": "1",
            "DYLD_LIBRARY_PATH": str(self.private),
            "UV_CACHE_DIR": str(self.private),
            "UV_PYTHON": str(self.foreign),
            "PYTHONPATH": str(self.private),
            "VIRTUAL_ENV": str(self.private),
            "ENV": str(shell_startup),
            "BASH_ENV": str(shell_startup),
            "HOME": str(self.private),
            "PATH": str(self.private),
        }

    def executable(self, name, text):
        path = self.root / name
        path.write_text(text)
        path.chmod(0o700)
        return path

    def stage(self, name, *, pinned=False, trace=None, mlxc=None, mlx=None, dense=False,
              no_stage_timing=True, repair_only=False, native_mamba=False, prepared=None,
              async_ssm=False, prepared_geometry=False, in_stream_store=False,
              vector_prefill_scan=False, prepared_expert_waves=False, scheduled_partial=False,
              mamba_dt_source=None):
        out = self.root / name
        with (patch.object(profile, "bank_model_identity", return_value={}),
              patch.object(profile, "SCRIPTS", self.runtime_source)):
            profile.stage(out, self.worker, profile.digest(self.worker), trace,
                          self.qualified, self.control, self.worker, pinned, mlxc, mlx, dense,
                          no_stage_timing, repair_only, native_mamba, prepared, async_ssm,
                          prepared_geometry, in_stream_store, vector_prefill_scan,
                          prepared_expert_waves, scheduled_partial, mamba_dt_source)
        return out

    def run_launcher(self, launcher, poisoned=False):
        return subprocess.run(
            [launcher, "--model", str(self.root / "input $model")],
            env=self.poison if poisoned else {"HOME": str(Path.home()), "PATH": os.defpath},
            capture_output=True, text=True, timeout=5,
        )

    def assert_same_environment(self, launcher):
        neutral = self.run_launcher(launcher)
        poisoned = self.run_launcher(launcher, poisoned=True)
        self.assertEqual(neutral.returncode, 0, neutral.stderr)
        self.assertEqual(poisoned.returncode, 0, poisoned.stderr)
        expected = json.loads(neutral.stdout)
        self.assertEqual(json.loads(poisoned.stdout), expected)
        self.assertEqual(expected["runner"], str(self.runner))
        self.assertEqual(expected["args"], ["--model", str(self.root / "input $model")])
        self.assertFalse((self.private / "fake-capture").exists())
        self.assertFalse((self.private / "shell-startup").exists())
        return expected["env"]

    def test_candidate_and_terminal_control_ignore_ambient_worker_and_capture_switches(self):
        out = self.stage("standard")
        candidate = self.assert_same_environment(out / "run-helper.sh")
        terminal = self.assert_same_environment(out / "terminal-control.sh")
        self.assertEqual(candidate["NEMO_RUST_VERIFIER"], str(self.worker))
        self.assertEqual(candidate["NEMO_RUST_VERIFIER_CACHED_RECOVERY"], "1")
        self.assertEqual(candidate["NEMO_RUST_VERIFIER_REQUIRE_PREFIX"], "1")
        self.assertEqual(terminal["NEMO_RUST_VERIFIER"], str(self.terminal))
        self.assertNotIn("NEMO_RUST_VERIFIER_CACHED_RECOVERY", terminal)
        self.assertNotIn("NEMO_MLX_SCRIPT", terminal)
        for environment in (candidate, terminal):
            self.assertNotIn("NEMO_MLX_STAGES", environment)
            self.assertNotIn("NEMO_NVR3_TRACE_DIR", environment)
            self.assertNotIn("NEMO_RUST_VERIFIER_PINNED_DRAFT", environment)
            self.assertNotIn("UV_PYTHON", environment)
            self.assertNotIn("UV_CACHE_DIR", environment)
            self.assertNotIn("NEMO_RUST_VERIFIER_NATIVE_MAMBA_DENSE", environment)
            self.assertNotIn("NEMO_RUST_VERIFIER_MLX_SSM_ASYNC", environment)
            self.assertNotIn("NEMO_RUST_VERIFIER_MLX_SSM_INSTREAM", environment)
            self.assertNotIn("NEMO_RUST_VERIFIER_VECTOR_PREFILL_SCAN", environment)
            self.assertNotIn("NEMO_RUST_VERIFIER_PREPARED_EXPERT_WAVES", environment)
            self.assertNotIn("NEMO_RUST_VERIFIER_TRACE_EXPERT_WAVES", environment)
            self.assertNotIn("NEMO_RUST_SCHEDULED_PARTIAL", environment)
            self.assertNotIn("NEMO_RUST_VERIFIER_MAMBA_DT_LIBRARY", environment)
            self.assertNotIn("NEMO_RUST_VERIFIER_MAMBA_DT_SHA256", environment)
            self.assertNotIn("NEMO_RUST_VERIFIER_PREPARED_PREFIX", environment)
            self.assertNotIn("NEMO_RUST_VERIFIER_PREPARED_ROWS", environment)
            self.assertNotIn("NEMO_RUST_VERIFIER_PREPARED_GEOMETRY", environment)

    def test_explicit_pinned_and_trace_settings_remain_selected(self):
        trace = self.root / "explicit trace"
        trace.mkdir()
        self.poison["NEMO_RUST_VERIFIER_PINNED_DRAFT"] = "0"
        self.poison["NEMO_MLX_STAGES"] = "0"
        out = self.stage("diagnostic", pinned=True, trace=trace, no_stage_timing=False)
        candidate = self.assert_same_environment(out / "run-helper.sh")
        terminal = self.assert_same_environment(out / "terminal-control.sh")
        self.assertEqual(candidate["NEMO_RUST_VERIFIER_PINNED_DRAFT"], "1")
        self.assertEqual(candidate["NEMO_NVR3_TRACE_DIR"], str(trace))
        self.assertTrue((trace / "fake-capture").exists())
        self.assertEqual(candidate["NEMO_MLX_STAGES"], "1")
        self.assertEqual(terminal["NEMO_MLX_STAGES"], "1")
        self.assertNotIn("NEMO_NVR3_TRACE_DIR", terminal)

    def test_staged_helper_identity_survives_edits_at_staging_source(self):
        out = self.stage("snapshot")
        script = out / "helper/scripts/mlx-serve.py"
        self.assertEqual(script.read_text(), "mlx-serve.py")
        (self.runtime_source / "mlx-serve.py").write_text("different source")
        self.assertEqual(script.read_text(), "mlx-serve.py")
        run = self.assert_same_environment(out / "run-helper.sh")
        self.assertEqual(run["NEMO_MLX_SCRIPT"], str(script))
        receipts = json.loads((out / "identities.json").read_text())
        self.assertEqual(receipts["sha256"][str(script)], profile.digest(script))
        self.assertEqual(run["HOME"], receipts["launch_environment"]["HOME"])
        self.assertEqual(run["PATH"], receipts["launch_environment"]["PATH"])

    def test_repair_only_ssm_is_explicit_and_pinned_across_shell_environments(self):
        mlx = self.root / "libmlx.dylib"
        mlxc = self.root / "libmlxc.dylib"
        mlx.write_bytes(b"mock MLX library")
        mlxc.write_bytes(b"mock MLX C library")
        options = dict(mlx=(mlx, profile.digest(mlx)), mlxc=(mlxc, profile.digest(mlxc)))
        for repair_only, name, expected in ((True, "repair", "repair"), (False, "all", "1")):
            with self.subTest(name=name):
                out = self.stage(name, repair_only=repair_only, **options)
                candidate = self.assert_same_environment(out / "run-helper.sh")
                self.assertEqual(candidate["NEMO_RUST_VERIFIER_MLX_SSM"], expected)
                receipt = json.loads((out / "identities.json").read_text())
                self.assertEqual(receipt["mlx_ssm_mode"], expected)
                terminal = self.assert_same_environment(out / "terminal-control.sh")
                self.assertNotIn("NEMO_RUST_VERIFIER_MLX_SSM", terminal)

    def test_native_mamba_flag_only_selects_the_candidate_projection(self):
        mlx = self.root / "libmlx.dylib"
        mlxc = self.root / "libmlxc.dylib"
        jaccl = self.root / "libjaccl.dylib"
        for library in (mlx, mlxc, jaccl):
            library.write_text(library.name)
        self.poison["NEMO_RUST_VERIFIER_NATIVE_MAMBA_DENSE"] = "0"
        with patch.object(profile, "JACCL_SHA", profile.digest(jaccl)):
            out = self.stage("native", mlxc=(mlxc, profile.digest(mlxc)), mlx=(mlx, profile.digest(mlx)),
                             dense=True, repair_only=True, native_mamba=True)
        candidate = self.assert_same_environment(out / "run-helper.sh")
        self.assertEqual(candidate["NEMO_RUST_VERIFIER_NATIVE_MAMBA_DENSE"], "1")
        self.assertEqual(candidate["NEMO_RUST_VERIFIER_MLX_SSM"], "repair")
        self.assertNotIn("NEMO_RUST_VERIFIER_NATIVE_MAMBA_DENSE",
                         self.assert_same_environment(out / "terminal-control.sh"))
        self.assertTrue(json.loads((out / "identities.json").read_text())["native_mamba_dense"])

    def test_prepared_prefill_uses_only_the_sealed_shapes_and_prefix(self):
        mlx = self.root / "libmlx.dylib"
        mlxc = self.root / "libmlxc.dylib"
        prefix = self.root / "fixed-prefix.bf16"
        for asset in (mlx, mlxc, prefix):
            asset.write_text(asset.name)
        out = self.stage("prepared", mlxc=(mlxc, profile.digest(mlxc)), mlx=(mlx, profile.digest(mlx)),
                         repair_only=True, prepared=(prefix, profile.digest(prefix)))
        selected = self.assert_same_environment(out / "run-helper.sh")
        self.assertEqual(selected["NEMO_RUST_VERIFIER_PREPARED_PREFIX"], str(prefix))
        self.assertEqual(selected["NEMO_RUST_VERIFIER_PREPARED_ROWS"], "160,197,199,229,231,289")
        self.assertNotIn("NEMO_RUST_VERIFIER_PREPARED_GEOMETRY", selected)
        self.assertNotIn("NEMO_PREFILL_STATE_TRACE", selected)
        stock = self.assert_same_environment(out / "terminal-control.sh")
        self.assertNotIn("NEMO_RUST_VERIFIER_PREPARED_PREFIX", stock)
        receipt = json.loads((out / "identities.json").read_text())
        self.assertEqual(receipt["prepared_prefill_rows"], [160, 197, 199, 229, 231, 289])
        self.assertEqual(receipt["sha256"][str(prefix)], profile.digest(prefix))
        prefix.unlink()
        missing = self.run_launcher(out / "run-helper.sh")
        self.assertEqual(missing.returncode, 78)
        self.assertIn(str(prefix), missing.stderr)

    def test_geometry_prefill_uses_its_own_mode_and_scrubs_diagnostic_settings(self):
        mlx = self.root / "libmlx.dylib"
        mlxc = self.root / "libmlxc.dylib"
        prefix = self.root / "fixed-prefix.bf16"
        for asset in (mlx, mlxc, prefix):
            asset.write_text(asset.name)
        self.poison["NEMO_RUST_VERIFIER_PREPARED_GEOMETRY"] = "0"
        out = self.stage("geometry", mlxc=(mlxc, profile.digest(mlxc)), mlx=(mlx, profile.digest(mlx)),
                         repair_only=True, prepared=(prefix, profile.digest(prefix)), prepared_geometry=True)
        selected = self.assert_same_environment(out / "run-helper.sh")
        self.assertEqual(selected["NEMO_RUST_VERIFIER_PREPARED_GEOMETRY"], "1")
        self.assertEqual(selected["NEMO_RUST_VERIFIER_PREPARED_PREFIX"], str(prefix))
        self.assertNotIn("NEMO_RUST_VERIFIER_PREPARED_ROWS", selected)
        self.assertNotIn("NEMO_PREFILL_VERIFY_GEOMETRY", selected)
        self.assertNotIn("NEMO_PREFILL_STATE_TRACE", selected)
        receipt = json.loads((out / "identities.json").read_text())
        self.assertTrue(receipt["prepared_geometry"])
        self.assertIsNone(receipt["prepared_prefill_rows"])

    def test_prepared_expert_waves_are_selected_only_by_the_seal(self):
        mlx = self.root / "libmlx.dylib"
        mlxc = self.root / "libmlxc.dylib"
        prefix = self.root / "fixed-prefix.bf16"
        for asset in (mlx, mlxc, prefix):
            asset.write_text(asset.name)
        self.poison["NEMO_RUST_VERIFIER_PREPARED_EXPERT_WAVES"] = "0"
        out = self.stage("expert waves", mlxc=(mlxc, profile.digest(mlxc)), mlx=(mlx, profile.digest(mlx)),
                         repair_only=True, prepared=(prefix, profile.digest(prefix)),
                         prepared_geometry=True, prepared_expert_waves=True)
        candidate = self.assert_same_environment(out / "run-helper.sh")
        self.assertEqual(candidate["NEMO_RUST_VERIFIER_PREPARED_EXPERT_WAVES"], "1")
        self.assertNotIn("NEMO_RUST_VERIFIER_TRACE_EXPERT_WAVES", candidate)
        self.assertNotIn("NEMO_RUST_VERIFIER_PREPARED_EXPERT_WAVES",
                         self.assert_same_environment(out / "terminal-control.sh"))
        self.assertTrue(json.loads((out / "identities.json").read_text())["prepared_expert_waves"])

    def test_scheduled_partial_is_an_independent_candidate_only_option(self):
        self.poison["NEMO_RUST_SCHEDULED_PARTIAL"] = "0"
        out = self.stage("scheduled partial", scheduled_partial=True)
        candidate = self.assert_same_environment(out / "run-helper.sh")
        self.assertEqual(candidate["NEMO_RUST_SCHEDULED_PARTIAL"], "1")
        self.assertNotIn("NEMO_RUST_VERIFIER_PREPARED_EXPERT_WAVES", candidate)
        self.assertNotIn("NEMO_RUST_SCHEDULED_PARTIAL",
                         self.assert_same_environment(out / "terminal-control.sh"))
        self.assertTrue(json.loads((out / "identities.json").read_text())["scheduled_partial"])

    def test_registered_metal_source_is_pinned_and_never_selected_by_the_control(self):
        source = self.root / "pinned dt source.metal"
        source.write_text("pinned fixture")
        expected = profile.digest(source)
        with patch.object(profile, "MAMBA_DT_SOURCE_SHA", expected):
            out = self.stage("source registration", mamba_dt_source=source)
            source.write_text("unattested fixture")
            with self.assertRaisesRegex(AssertionError, "identity mismatch"):
                self.stage("unattested source", mamba_dt_source=source)
            source.write_text("pinned fixture")
        candidate = self.assert_same_environment(out / "run-helper.sh")
        self.assertEqual(candidate["NEMO_RUST_VERIFIER_MAMBA_DT_LIBRARY"], str(source))
        self.assertNotIn("NEMO_RUST_VERIFIER_MAMBA_DT_SHA256", candidate)
        control = self.assert_same_environment(out / "terminal-control.sh")
        self.assertNotIn("NEMO_RUST_VERIFIER_MAMBA_DT_LIBRARY", control)
        receipt = json.loads((out / "identities.json").read_text())
        self.assertEqual(receipt["mamba_dt_source"], str(source))
        self.assertEqual(receipt["sha256"][str(source)], expected)
        source.unlink()
        missing = self.run_launcher(out / "run-helper.sh", poisoned=True)
        self.assertEqual(missing.returncode, 78)
        self.assertIn(str(source), missing.stderr)
        self.assertEqual(missing.stdout, "")
        self.assert_same_environment(out / "terminal-control.sh")

    def test_async_ssm_seal_leaves_prepared_prefill_an_independent_choice(self):
        mlx = self.root / "libmlx.dylib"
        mlxc = self.root / "libmlxc.dylib"
        jaccl = self.root / "libjaccl.dylib"
        for asset in (mlx, mlxc, jaccl):
            asset.write_text(asset.name)
        self.poison["NEMO_RUST_VERIFIER_MLX_SSM_ASYNC"] = "0"
        with patch.object(profile, "JACCL_SHA", profile.digest(jaccl)):
            out = self.stage("async", mlxc=(mlxc, profile.digest(mlxc)), mlx=(mlx, profile.digest(mlx)),
                             dense=True, repair_only=True, native_mamba=True, async_ssm=True)
        candidate = self.assert_same_environment(out / "run-helper.sh")
        self.assertEqual(candidate["NEMO_RUST_VERIFIER_MLX_SSM_ASYNC"], "1")
        self.assertNotIn("NEMO_RUST_VERIFIER_PREPARED_ROWS", candidate)
        stock = self.assert_same_environment(out / "terminal-control.sh")
        self.assertNotIn("NEMO_RUST_VERIFIER_MLX_SSM_ASYNC", stock)
        receipt = json.loads((out / "identities.json").read_text())
        self.assertTrue(receipt["async_ssm"])
        self.assertIsNone(receipt["prepared_prefill_rows"])

    def test_in_stream_store_and_vector_scan_can_be_sealed_independently(self):
        mlx = self.root / "libmlx.dylib"
        mlxc = self.root / "libmlxc.dylib"
        jaccl = self.root / "libjaccl.dylib"
        prefix = self.root / "fixed-prefix.bf16"
        for asset in (mlx, mlxc, jaccl, prefix):
            asset.write_text(asset.name)
        options = dict(mlxc=(mlxc, profile.digest(mlxc)), mlx=(mlx, profile.digest(mlx)),
                       dense=True, repair_only=True, native_mamba=True, async_ssm=True,
                       prepared=(prefix, profile.digest(prefix)), prepared_geometry=True)
        with patch.object(profile, "JACCL_SHA", profile.digest(jaccl)):
            store = self.stage("in stream", in_stream_store=True, **options)
            vector = self.stage("vector prefill", vector_prefill_scan=True, **options)
            combined = self.stage("combined", in_stream_store=True, vector_prefill_scan=True, **options)
        cases = ((store, True, False), (vector, False, True), (combined, True, True))
        for out, store_enabled, vector_enabled in cases:
            with self.subTest(profile=out.name):
                candidate = self.assert_same_environment(out / "run-helper.sh")
                self.assertEqual(candidate["NEMO_RUST_VERIFIER_MLX_SSM_ASYNC"], "1")
                self.assertEqual(candidate["NEMO_RUST_VERIFIER_PREPARED_GEOMETRY"], "1")
                self.assertEqual(candidate.get("NEMO_RUST_VERIFIER_MLX_SSM_INSTREAM"),
                                 "1" if store_enabled else None)
                self.assertEqual(candidate.get("NEMO_RUST_VERIFIER_VECTOR_PREFILL_SCAN"),
                                 "1" if vector_enabled else None)
                self.assertNotIn("NEMO_MAMBA_FAULT_TEST_BUILD", candidate)
                receipt = json.loads((out / "identities.json").read_text())
                self.assertEqual(receipt["in_stream_ssm_store"], store_enabled)
                self.assertEqual(receipt["vector_prefill_scan"], vector_enabled)

    def test_moved_runtime_library_fails_before_launching_any_candidate(self):
        mlxc = self.root / "libmlxc.dylib"
        mlx = self.root / "libmlx.dylib"
        jaccl = self.root / "libjaccl.dylib"
        for library in (mlxc, mlx, jaccl):
            library.write_text(library.name)
        with patch.object(profile, "JACCL_SHA", profile.digest(jaccl)):
            out = self.stage("dense", mlxc=(mlxc, profile.digest(mlxc)),
                             mlx=(mlx, profile.digest(mlx)), dense=True)
        for library in (mlxc, mlx, jaccl):
            with self.subTest(library=library.name):
                moved = library.with_suffix(".moved")
                library.rename(moved)
                try:
                    failed = self.run_launcher(out / "run-helper.sh", poisoned=True)
                    self.assertEqual(failed.returncode, 78, failed.stderr)
                    self.assertEqual(failed.stdout, "")
                    self.assertIn(str(library), failed.stderr)
                    self.assert_same_environment(out / "terminal-control.sh")
                finally:
                    moved.rename(library)


if __name__ == "__main__":
    unittest.main()
