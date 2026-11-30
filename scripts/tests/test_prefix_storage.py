import ctypes
import hashlib
import io
import json
import mmap
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from contextlib import redirect_stdout
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nemo_prefix_storage as storage


def wav(frames, rate=48000):
    data_bytes = 2 * frames
    header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + data_bytes, b"WAVE", b"fmt ",
                         16, 1, 1, rate, 2 * rate, 2, 16, b"data", data_bytes)
    return header + bytes(data_bytes)


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.mtp = SimpleNamespace(PREFILL_CHUNK=512, PREVIEW_TOKENS=64, sorted_padding=Mock(return_value=3),
                                   _routes_ready=True, _registers_ready=True)

    def test_geometry_uses_entire_final_and_clamps_the_selected_hint(self):
        predict = lambda audio, count, budget: storage.predicted_total(audio, range(count), budget, None, self.mtp)
        self.assertEqual(predict(wav(5 * 48000), 26, 2048), 153)
        self.assertEqual(predict(wav(15 * 48000), 40, 2048), 292)
        self.assertEqual(predict(wav(5 * 48000), 100, 2048), 207)
        self.assertEqual(predict(wav(5 * 48000), 100, 30), 156)
        self.assertEqual(predict(wav(5 * 48000), 100, 2), 128)
        self.assertIsNone(predict(wav(5 * 48000), 0, 2048))
        self.assertIsNone(predict(wav(5 * 48000), 3, 1))
        self.assertIsNone(predict(wav(5 * 48000 - 1), 26, 2048))
        self.assertIsNone(predict(wav(15 * 48000 + 1), 40, 2048))
        self.assertIsNone(predict(wav(5 * 48000, 16000), 26, 2048))
        self.assertIsNone(predict(wav(5 * 48000)[:-2], 26, 2048))

    def test_runtime_rejects_another_platform_chip_and_kernel_version(self):
        mx = Mock()
        with patch.object(storage.platform, "system", return_value="Linux"):
            self.assertFalse(storage.qualified_runtime(mx))
        mx.device_info.assert_not_called()
        with patch.object(storage.platform, "system", return_value="Darwin"), \
             patch.object(storage.platform, "machine", return_value="arm64"), \
             patch.object(storage.mmap, "PAGESIZE", 16384):
            mx.device_info.return_value = dict(device_name="Apple M5 Max", architecture="other",
                                              memory_size=128 * 2**30)
            self.assertFalse(storage.qualified_runtime(mx))
            mx.device_info.return_value["architecture"] = "applegpu_g17s"
            with patch.object(storage.metadata, "version", return_value="0.0"):
                self.assertFalse(storage.qualified_runtime(mx))

    def test_private_clone_is_authenticated_before_first_use(self):
        # Sidecar does not use numpy until after authenticating the mapped bytes.
        lib = Mock()
        lib.clonefile.side_effect = lambda source, target, mode: 0 if shutil.copyfile(source, target) else -1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bank"
            path.write_bytes(b"x" * mmap.PAGESIZE)
            with patch.object(storage, "MAPPED_BYTES", mmap.PAGESIZE), patch.dict(sys.modules, numpy=Mock()):
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    storage.Sidecar(path, hashlib.sha256(b"untrusted").hexdigest(), lib)
            self.assertEqual(path.read_bytes(), b"x" * mmap.PAGESIZE)
        lib.msync.assert_not_called()

    def storage_with_cpu_bank(self):
        source = ctypes.create_string_buffer(b"bank")
        bank = SimpleNamespace(address=ctypes.addressof(source), source=source, evict=Mock(),
                               resident=Mock(return_value=0), mem=Mock())
        provider = storage.PrefixStorage.__new__(storage.PrefixStorage)
        provider.lm, provider.mx, provider.mtp = object(), Mock(), self.mtp
        provider.banks = {154: bank}
        provider.pending = provider.total = None
        provider.used, provider.enabled_trace = False, True
        return provider, bank

    def test_read_failure_keeps_stock_path_and_joins_worker_at_final(self):
        provider, bank = self.storage_with_cpu_bank()
        log = io.StringIO()
        with patch.object(storage, "MAPPED_BYTES", 4), patch.object(ctypes, "memmove", side_effect=OSError("read")), \
             redirect_stdout(log), provider.final(wav(5 * 48000), range(26), 2048):
            read = provider.pending
            self.assertIsNone(provider.acquire(153))
            self.assertIsNotNone(read.error)
        self.assertIsNone(provider.pending)
        self.assertIsNone(read.buffer)
        self.assertFalse(read.thread.is_alive())
        self.assertFalse(provider.banks)
        self.assertEqual(bank.evict.call_count, 1)
        trace = json.loads(log.getvalue().split("] ", 1)[1])
        self.assertFalse(trace["applied"])
        self.assertEqual(trace["resident_pages"], 0)
        self.assertFalse(trace["worker_alive"])
        self.assertTrue(trace["buffer_released"])

    def test_wrong_prediction_and_interrupted_consumer_release_request_storage(self):
        provider, bank = self.storage_with_cpu_bank()
        provider.enabled_trace = False
        with patch.object(storage, "MAPPED_BYTES", 4):
            with self.assertRaisesRegex(ValueError, "interruption"):
                with provider.final(wav(5 * 48000), range(26), 2048):
                    read = provider.pending
                    read.thread.join()
                    self.assertEqual(read.buffer[:], b"bank")
                    self.assertIsNone(provider.acquire(154))
                    raise ValueError("interruption")
            self.assertIsNone(provider.total)
            self.assertIsNone(provider.pending)
            self.assertIsNone(read.buffer)
            self.assertFalse(read.thread.is_alive())
            self.assertEqual(bank.evict.call_count, 1)
            self.mtp._registers_ready = False
            with provider.final(wav(5 * 48000), range(26), 2048):
                self.assertIsNone(provider.pending)
            self.mtp._registers_ready = True
            with provider.final(wav(5 * 48000), range(28), 2048):  # 155 is admitted
                self.assertIsNotNone(provider.pending)
            with provider.final(wav(5 * 48000), range(30), 2048):  # 157 is absent
                self.assertIsNone(provider.pending)
            self.assertEqual(bank.evict.call_count, 2)

    def test_source_residency_is_checked_even_when_anonymous_buffer_cannot_close(self):
        provider, bank = self.storage_with_cpu_bank()
        log = io.StringIO()
        with patch.object(storage, "MAPPED_BYTES", 4), redirect_stdout(log):
            with provider.final(wav(5 * 48000), range(26), 2048):
                read = provider.pending
                read.thread.join()
                exported = memoryview(read.buffer)
                bank.resident.reset_mock()
            try:
                bank.resident.assert_called_once_with()
                self.assertFalse(provider.banks)
                trace = json.loads(log.getvalue().split("] ", 1)[1])
                self.assertEqual(trace["resident_pages"], 0)
                self.assertFalse(trace["buffer_released"])
            finally:
                exported.release()
                read.close()
        self.assertIsNone(read.buffer)

    def test_unavailable_final_residency_check_is_unknown_and_disables_bank(self):
        provider, bank = self.storage_with_cpu_bank()
        log = io.StringIO()
        with patch.object(storage, "MAPPED_BYTES", 4), redirect_stdout(log):
            with provider.final(wav(5 * 48000), range(26), 2048):
                provider.pending.thread.join()
                bank.resident.side_effect = OSError("mincore")
        self.assertFalse(provider.banks)
        trace = json.loads(log.getvalue().split("] ", 1)[1])
        self.assertIsNone(trace["resident_pages"])
        self.assertFalse(trace["worker_alive"])
        self.assertTrue(trace["buffer_released"])
