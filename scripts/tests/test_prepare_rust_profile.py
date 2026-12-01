import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "prepare-rust-profile.py"


class RustProfilePreparationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.evidence = self.root / "paced evidence 'with' spaces"
        self.evidence.mkdir()
        self.output = self.root / 'opt-in "Rust" 🦀'
        self.model = self.root / "model weights"
        self.model.mkdir()
        index = self.model / "model.safetensors.index.json"
        index.write_text("{}\n")
        worker = self.executable(self.root / "native worker 'release'", "#!/bin/sh\nexit 0\n")
        controller = self.executable(self.root / "Nemo controller", "#!/bin/sh\nexit 0\n")
        standard_runner = self.executable(
            self.root / "standard MLX launcher", """#!/bin/sh
printf '%s\n' standard-mlx "${NEMO_RUST_VERIFIER-unset}" "$@"
""")
        runner = self.executable(self.evidence / "runner.sh", """#!/bin/sh
printf '%s\n' "$NEMO_RUST_VERIFIER" "$NEMO_MLX_STAGES" "$PROFILE_TEST_SETTING" \
    "${NEMO_RUST_VERIFIER_NATIVE_RECOVERY-unset}" "${NEMO_RUST_VERIFIER_CAPTURE_DIR-unset}" \
    "${NEMO_RUST_VERIFIER_PROFILE-unset}" "${NEMO_MLX_TOKEN_LIB-unset}" "$@"
""")
        self.receipt = {
            "native_worker": str(worker),
            "controller": str(controller),
            "model": str(self.model),
            "runner": str(standard_runner),
            "runner_sha256": self.digest(standard_runner),
            "audio_warmup": True,
            "native_worker_settings": {
                "NEMO_RUST_VERIFIER": str(worker),
                "NEMO_RUST_VERIFIER_PARALLEL_ROUTING": "1",
                "NEMO_RUST_VERIFIER_ROUTED_SCALE_LUT": "1",
                "NEMO_RUST_VERIFIER_STATIC_TILE_DESCRIPTORS": "1",
                "NEMO_RUST_VERIFIER_REQUIRE_PREFIX": "1",
            },
            "native_worker_sha256": self.digest(worker),
            "controller_sha256": self.digest(controller),
            "launcher_sha256": self.digest(runner),
            "model_index_sha256": self.digest(index),
        }

    @staticmethod
    def executable(path, contents):
        path.write_text(contents)
        path.chmod(0o700)
        return path

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def prepare(self, *args):
        (self.evidence / "identities.json").write_text(json.dumps(self.receipt))
        return subprocess.run(
            [sys.executable, SCRIPT, *args, self.evidence, self.output],
            capture_output=True, text=True,
        )

    def test_creates_opt_in_profile_for_exact_worker_model_and_arguments(self):
        result = self.prepare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), str(self.output))
        config = tomllib.loads((self.output / "config.toml").read_text())
        launcher = self.output / "run-helper.sh"
        self.assertEqual(config, {
            "backend": "mlx-audio",
            "mlx_runtime": self.receipt["runner"],
            "rust_metal": True,
            "rust_metal_runtime": str(launcher),
            "paste": False,
        })
        model_link = self.output / "models/main"
        self.assertTrue(model_link.is_symlink())
        self.assertEqual(model_link.readlink(), self.model)
        arguments = ["--model", str(model_link), "text with 'quotes'", "$(exit 37)"]
        env = dict(os.environ,
                   NEMO_RUST_VERIFIER="/inherited-worker",
                   NEMO_RUST_VERIFIER_NATIVE_RECOVERY="1",
                   NEMO_RUST_VERIFIER_CAPTURE_DIR="/inherited-capture",
                   NEMO_RUST_VERIFIER_PROFILE="1",
                   NEMO_MLX_TOKEN_LIB="/inherited-token-library",
                   NEMO_MLX_STAGES="0",
                   PROFILE_TEST_SETTING="preserved")
        invocation = subprocess.run([launcher, *arguments], env=env, check=True,
                                    capture_output=True, text=True)
        self.assertEqual(invocation.stdout.splitlines(), [
            self.receipt["native_worker"], "1", "preserved",
            "unset", "unset", "unset", "unset", *arguments,
        ])
        standard = subprocess.run([config["mlx_runtime"], *arguments], env={}, check=True,
                                  capture_output=True, text=True)
        self.assertEqual(standard.stdout.splitlines(), ["standard-mlx", "unset", *arguments])

    def test_launcher_only_writes_the_same_executable_without_a_profile(self):
        result = self.prepare()
        self.assertEqual(result.returncode, 0, result.stderr)
        isolated = self.output / "run-helper.sh"

        self.output = self.root / "registered launcher"
        result = self.prepare("--launcher-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        launcher = self.output / "run-helper.sh"
        self.assertEqual(result.stdout.strip(), str(launcher))
        self.assertEqual(list(self.output.iterdir()), [launcher])
        self.assertEqual(launcher.read_bytes(), isolated.read_bytes())
        self.assertTrue(os.access(launcher, os.X_OK))

    def test_launcher_only_verifies_the_receipt_before_writing(self):
        self.receipt["launcher_sha256"] = "0" * 64
        result = self.prepare("--launcher-only")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256 mismatch", result.stderr)
        self.assertFalse(self.output.exists())

    def test_rejects_each_mismatched_digest_before_creating_profile(self):
        for key in ("native_worker_sha256", "controller_sha256", "launcher_sha256",
                    "runner_sha256", "model_index_sha256"):
            with self.subTest(key=key):
                expected = self.receipt[key]
                self.receipt[key] = "0" * 64
                result = self.prepare()
                self.receipt[key] = expected
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("SHA-256 mismatch", result.stderr)
                self.assertFalse(self.output.exists())

    def test_rejects_relative_standard_launcher_before_creating_profile(self):
        self.receipt["runner"] = "relative/run-helper.sh"
        result = self.prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Receipt paths must be absolute", result.stderr)
        self.assertFalse(self.output.exists())

    def test_rejects_unqualified_options_before_creating_profile(self):
        settings = self.receipt["native_worker_settings"]
        for key in ("NEMO_RUST_VERIFIER_PARALLEL_ROUTING", "NEMO_RUST_VERIFIER_ROUTED_SCALE_LUT",
                    "NEMO_RUST_VERIFIER_STATIC_TILE_DESCRIPTORS", "NEMO_RUST_VERIFIER_REQUIRE_PREFIX"):
            with self.subTest(key=key):
                value = settings.pop(key)
                result = self.prepare()
                settings[key] = value
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Receipt must enable", result.stderr)
        settings["NEMO_RUST_VERIFIER_NATIVE_RECOVERY"] = "1"
        result = self.prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("outside the qualified optional profile", result.stderr)
        del settings["NEMO_RUST_VERIFIER_NATIVE_RECOVERY"]
        self.receipt["audio_warmup"] = False
        result = self.prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Receipt must enable Rust audio warmup", result.stderr)
        self.assertFalse(self.output.exists())

    def test_existing_profile_is_preserved(self):
        self.output.mkdir()
        existing = self.output / "config.toml"
        existing.write_text("existing profile\n")
        result = self.prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(existing.read_text(), "existing profile\n")
        self.assertEqual(list(self.output.iterdir()), [existing])


if __name__ == "__main__":
    unittest.main()
