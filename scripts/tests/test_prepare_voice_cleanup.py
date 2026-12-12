"""Verify staging and fail-closed pin checks without downloading any artifacts."""

import hashlib
import json
import runpy
import tempfile
import unittest
from pathlib import Path

prepare = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "prepare-voice-cleanup.py")
)["prepare"]


class TestVoiceCleanupStaging(unittest.TestCase):
    def test_only_publish_complete_verified_sets_and_recheck_cached_files(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            source = base / "files"
            source.mkdir()
            (base / "models").mkdir()
            pins = {
                "files": {
                    "Resources/example.onnx": {
                        "sha256": hashlib.sha256(b"model").hexdigest()
                    },
                    "Frameworks/example.dylib": {
                        "sha256": hashlib.sha256(b"lib").hexdigest()
                    },
                }
            }
            (base / "models/voice-cleanup.json").write_text(json.dumps(pins))
            (source / "example.onnx").write_bytes(b"model")
            library = source / "example.dylib"
            library.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                prepare(base, source)
            self.assertFalse((base / "vendor/voice-cleanup").exists())
            library.write_bytes(b"lib")
            dest = prepare(base, source)
            self.assertEqual(prepare(base), dest)
            (dest / "example.onnx").write_bytes(b"modified")
            with self.assertRaises(ValueError):
                prepare(base)
