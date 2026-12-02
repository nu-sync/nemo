import hashlib
import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_continuation", SCRIPTS / "prepare-rust-continuation.py")
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)


class ContinuationProfileTests(unittest.TestCase):
    def test_help_and_invalid_commands_exit_before_model_start(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("run-helper.sh", "runtime.sh"):
                shutil.copy(profile.PROFILE / name, root / name)
            for args, status in [(["--help"], 0), (["serve", "-h"], 0), ([], 64),
                                 (["unknown"], 64), (["--nemo-prepare-runtime", "extra"], 64)]:
                with self.subTest(args=args):
                    result = subprocess.run([root / "run-helper.sh", *args], capture_output=True, text=True)
                    self.assertEqual(result.returncode, status)
                    self.assertIn("Usage:", result.stdout if status == 0 else result.stderr)

    def test_shared_and_continuation_sources_match_measured_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            seal = profile.read(profile.PROFILE / "profile.json")
            profile.stage_runtime(root, seal)
            self.assertEqual(len(seal["helpers"]), 12)
            self.assertEqual(profile.digest(root / "scripts/nemo_mtp.py"), seal["helpers"]["nemo_mtp.py"])
            self.assertTrue((root / "mamba-dt/LICENSE-APACHE").is_file())
            for name in ("LICENSE", "LICENSE-PYTORCH-METAL", "LICENSE-PYTORCH-FLOAT8",
                         "LICENSE-FUNCTIONAL-ALGORITHMS", "README.md"):
                with self.subTest(notice=name):
                    asset = Path("mamba-dt") / name
                    self.assertEqual((root / asset).read_bytes(), (profile.PROFILE / asset).read_bytes())

    def test_imported_bank_survives_removal_of_its_input(self):
        data = b"verified bank"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bank = root / "source"
            bank.mkdir()
            (root / "original").write_bytes(data)
            (bank / "a.bin").symlink_to(root / "original")
            (bank / "receipt.json").write_text("{}")
            expected = hashlib.sha256(b"a.bin\0" + hashlib.sha256(data).digest()).hexdigest()
            profile.import_bank(bank, root / "imported", {"receipt.json"}, {"count": 1, "sha256": expected})
            (root / "original").unlink()
            self.assertEqual((root / "imported/a.bin").read_bytes(), data)
            self.assertFalse((root / "imported/a.bin").is_symlink())

    def test_import_rejects_changed_bank_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bank = root / "source"
            bank.mkdir()
            (bank / "a.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Prepared bank bytes differ"):
                profile.import_bank(bank, root / "imported", set(), {"count": 1, "sha256": "0" * 64})
