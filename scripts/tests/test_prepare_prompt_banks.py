import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nemo_prepare_prompt_banks as banks


class PromptBankPreparationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.model = root / "model"
        self.model.mkdir()
        self.shard = self.model / "model.safetensors"
        self.shard.write_bytes(b"original")
        self.files = [dict(name=self.shard.name, bytes=8, sha256=hashlib.sha256(b"original").hexdigest())]
        self.out = root / "cache"
        self.out.mkdir()
        self.enterContext(patch.object(banks, "_profile_files", return_value=self.files))

    def prepare_stub(self, bad_second=False):
        payloads = {3: b"012", 6: b"345"}
        digests = {seed: hashlib.sha256(text).hexdigest() for seed, text in payloads.items()}
        layout = dict(sections=[[0, 3, [3], "uint8"]], mixers=[])

        def build(model, seed, path):
            data = b"bad" if bad_second and seed == 6 else payloads[seed]
            path.write_bytes(data)
            return dict(sha256=hashlib.sha256(data).hexdigest(), **layout)

        layout_digest = hashlib.sha256(banks._canonical([layout["sections"], []])).hexdigest()
        storage = types.SimpleNamespace(SUPPORTED_BANKS=digests, LAYOUT_DIGEST=layout_digest)
        with patch.dict(sys.modules, nemo_prefix=types.SimpleNamespace(build_sidecar=build), nemo_prefix_storage=storage):
            with patch.object(banks, "BANK_BYTES", 3):
                return banks.prepare(object(), self.model, self.out)

    def test_readiness_rejects_checkpoint_replacement_and_unmanaged_shards(self):
        self.prepare_stub()
        self.assertTrue(banks.matches_model(self.model, self.out))
        extra = self.model / "extra.safetensors"
        extra.write_bytes(b"extra")
        self.assertFalse(banks.matches_model(self.model, self.out))
        extra.unlink()
        self.assertTrue(banks.matches_model(self.model, self.out))
        replacement = self.model / "new"
        replacement.write_bytes(b"modified")
        replacement.replace(self.shard)
        self.assertFalse(banks.matches_model(self.model, self.out))
        with self.assertRaisesRegex(ValueError, "checkpoint verification failed"):
            self.prepare_stub()

    def test_readiness_binds_all_numerical_helper_sources_and_rejects_old_receipts(self):
        runtime = self.out.parent / "runtime"
        runtime.mkdir()
        for name in banks.NUMERICAL_SOURCES:
            (runtime / name).write_bytes(name.encode())
        with patch.object(banks, "__file__", str(runtime / "nemo_prepare_prompt_banks.py")):
            identity = self.prepare_stub()
            self.assertEqual(set(identity["numerical_sources"]),
                             {"nemo_mtp.py", "nemo_registers.py", "nemo_prefix.py"})
            for name in banks.NUMERICAL_SOURCES:
                source = runtime / name
                source.write_bytes(b"changed")
                self.assertFalse(banks.matches_model(self.model, self.out))
                source.write_bytes(name.encode())
                self.assertTrue(banks.matches_model(self.model, self.out))
            del identity["numerical_sources"]
            (self.out / "receipt.json").write_text(json.dumps(identity))
            self.assertFalse(banks.matches_model(self.model, self.out))

    def test_failed_generation_never_partially_replaces_a_ready_cache(self):
        with self.assertRaisesRegex(ValueError, "certified bytes"):
            self.prepare_stub(bad_second=True)
        self.assertFalse(banks.matches_model(self.model, self.out))
        self.assertFalse(list(self.out.glob("*.bin")))
        self.prepare_stub()
        contents = {p: p.read_bytes() for p in self.out.iterdir() if p.is_file()}
        with self.assertRaisesRegex(ValueError, "certified bytes"):
            self.prepare_stub(bad_second=True)
        self.assertEqual(contents, {p: p.read_bytes() for p in self.out.iterdir() if p.is_file()})
        self.assertTrue(banks.matches_model(self.model, self.out))

    def test_existing_unrelated_receipt_is_preserved(self):
        path = self.out / "receipt.json"
        path.write_text(json.dumps({"another": "application"}))
        with self.assertRaisesRegex(ValueError, "unrelated metadata"):
            self.prepare_stub()
        self.assertEqual(json.loads(path.read_text()), {"another": "application"})
