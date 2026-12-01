"""Exercise the snapshot and fallback hooks without importing a device runtime."""

import ast
import contextlib
import io
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


HELPER = Path(__file__).resolve().parents[2] / "scripts"
SEED = list(range(8))
LONGER = tuple(range(12))


class ScheduledPreviewTest(unittest.TestCase):
    def setUp(self):
        self.helper = runpy.run_path(str(HELPER / "mlx-serve.py"))
        self.handler = object.__new__(self.helper["Handler"])
        self.handler.server = SimpleNamespace()
        self.handler.headers = {"X-Nemo-Scheduled-Preview": "17-4"}
        self.handler.rust_audio = None
        self.handler.draft_head = object()
        self.handler.draft = 8
        self.handler.model = SimpleNamespace(sample_rate=16000, config=SimpleNamespace(eos_token_id=(90,)))
        self.handler.preview_checkpoint = lambda: None
        hooks = self.handler.preview.__func__.__globals__
        hooks["resample_capture"] = lambda audio, _: audio
        hooks["stage_clock"] = lambda: SimpleNamespace(mark=lambda _: None, count=lambda **_: None)
        hooks["log_stages"] = lambda *_: None

    def test_interrupted_preview_offers_only_yielded_ids_once_for_its_own_tag(self):
        interrupted = self.helper["PreviewInterrupted"]

        def verify(*_, **options):
            self.assertIsNone(options["pending"])
            yield from LONGER
            raise interrupted()

        mtp = SimpleNamespace(PREVIEW_TOKENS=48, audio_tokens=verify)
        with patch.dict(sys.modules, {"nemo_mtp": mtp}), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(interrupted):
                self.handler.preview([], SEED)
            self.assertEqual(self.handler.scheduled_partial_at_stop(SEED), LONGER)
            self.assertEqual(self.handler.scheduled_partial_at_stop(SEED), ())

    def test_other_recordings_pause_and_changed_seed_cannot_reuse_the_snapshot(self):
        disjoint_headers = (
            ({"X-Nemo-Scheduled-Preview": "18-4"}, SEED),
            ({"X-Nemo-Scheduled-Preview": "17-4", "X-Nemo-Pause-Preview": "17-5"}, SEED),
            ({"X-Nemo-Scheduled-Preview": "17-4"}, [*SEED[:-1], 90]),
        )
        for headers, hint in disjoint_headers:
            with self.subTest(headers=headers, hint=hint), contextlib.redirect_stdout(io.StringIO()):
                self.handler.server.scheduled_partial_hint = "17-4", LONGER
                self.handler.headers = headers
                self.assertEqual(self.handler.scheduled_partial_at_stop(hint), ())
                self.assertIsNone(self.handler.server.scheduled_partial_hint)

    def test_completed_preview_clears_prior_snapshot_and_returns_normally(self):
        mtp = SimpleNamespace(PREVIEW_TOKENS=48, audio_tokens=lambda *a, **kw: iter([*LONGER, 90]))
        self.handler.server.scheduled_partial_hint = "17-4", SEED
        with patch.dict(sys.modules, {"nemo_mtp": mtp}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.handler.preview([], SEED), {"tokens": list(LONGER)})
            self.assertIsNone(self.handler.server.scheduled_partial_hint)


class PartialOfferTest(unittest.TestCase):
    def setUp(self):
        names = {"_offer_length", "_scheduled_native_hint", "verified_tokens"}
        file = HELPER / "nemo_mtp.py"
        module = ast.parse(file.read_text())
        module.body = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names]
        self.rows = set((149, 153))
        self.calls = []
        self.namespace = dict(
            os=os, NO_STAGES=object(), PREFILL_CHUNK=512, PREVIEW_TOKENS=48,
            _native_verifier=SimpleNamespace(continuation=True, admission=SimpleNamespace(rows=self.rows)),
            _native_continuation=self.record_native, _verified_tokens=self.record_fallback,
        )
        exec(compile(module, str(file), "exec"), self.namespace)

    def record_native(self, verifier, model, rows, hint, cap, stage, args):
        self.assertEqual(hint, args[5])
        self.calls.append(("native", tuple(hint)))
        return None

    def record_fallback(self, *args):
        self.calls.append(("fallback", tuple(args[5])))
        return [42]

    def run_final(self, flag, caps=2048):
        with patch.dict(os.environ, {"NEMO_RUST_SCHEDULED_PARTIAL": flag}):
            self.assertEqual(list(self.namespace["verified_tokens"](
                None, [None] * 141, None, 8, caps, hint=SEED, native_hint=LONGER)), [42])

    def test_fallback_uses_the_published_offer_even_if_native_gets_the_longer_offer(self):
        self.run_final("1")
        self.assertEqual(self.calls, [("native", LONGER), ("fallback", tuple(SEED))])

    def test_control_missing_geometry_and_cap_keep_the_old_offer(self):
        self.run_final("0")
        self.run_final("1", caps=11)
        self.rows.remove(153)
        self.run_final("1")
        self.assertEqual(self.calls, [("native", tuple(SEED)), ("fallback", tuple(SEED))] * 3)


if __name__ == "__main__":
    unittest.main()
