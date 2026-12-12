# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "sherpa-onnx==2.0.4"]
# ///
"""Local tests for the optional voice trials. No network, user recordings or model weights."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import blind_audio as blind
import neural_trial as trial
import numpy as np
from scipy.io import wavfile


class DelayLine:
    """Hold a hop until flush and insert the separate model delay."""

    def __init__(self, hop, delay):
        self.hop = hop
        self.delay = delay

    def reset(self):
        self.buffer = np.zeros(self.delay, dtype="f")
        self.first = True

    def run(self, x, rate):
        n = len(x) - (self.hop if self.first else 0)
        self.first = False
        full = np.r_[self.buffer, x]
        self.buffer = full[n:]
        return SimpleNamespace(samples=full[:n])

    def flush(self):
        return SimpleNamespace(samples=self.buffer[: self.hop])


def engine():
    model = trial.Enhancer.__new__(trial.Enhancer)
    model.rate = 48000
    model.hop = 480
    model.delay = 4 * model.hop
    model.session = DelayLine(model.hop, model.delay)
    return model


class VoiceTrials(unittest.TestCase):
    def test_compensates_delay_drains_partial_tail_and_resets(self):
        model = engine()
        for n in (1, 479, 480, 481, 10583, 48771):
            x = np.linspace(-0.62, 0.77, n, dtype="f")
            for batch in (1, 30):
                with self.subTest(n=n, batch=batch):
                    np.testing.assert_array_equal(model.process(x, 48000, batch=batch), x)
                    empty = np.zeros_like(x)
                    np.testing.assert_array_equal(model.process(empty, 48000, batch=batch), empty)

    def test_rejects_bad_geometry_and_unknown_weights_or_source(self):
        x = np.ones(1000, "f")
        with self.assertRaises(ValueError):
            engine().process(x, 16000)
        with self.assertRaises(ValueError):
            engine().process(x, 48000, batch=0)
        with self.assertRaises(ValueError):
            engine().process(np.array([np.nan]), 48000)
        with self.assertRaises(ValueError):
            trial.blend(x, x[:-1], 0.5)
        with self.assertRaises(ValueError):
            trial.blend(x, x, 1.5)
        np.testing.assert_array_equal(trial.blend(x, -x, 0.5), np.zeros_like(x))
        with TemporaryDirectory() as d:
            fake = Path(d) / "dpdfnet2.onnx"
            fake.write_bytes(b"wrong model")
            with self.assertRaisesRegex(ValueError, "digest"):
                trial.Enhancer(fake)
            with self.assertRaisesRegex(ValueError, "synthetic"):
                blind.synthesize(fake)

    def test_high_band_option_preserves_both_wanted_and_unwanted_treble(self):
        rate = 48000
        t = np.arange(rate + 17) / rate
        treble = (0.15 * np.sin(2 * np.pi * 6100 * t)).astype("f")
        bass = (0.2 * np.sin(2 * np.pi * 160 * t)).astype("f")
        x = treble + bass
        result = trial.preserve_high_band(x, np.zeros_like(x), rate)
        np.testing.assert_allclose(result[48:-48], treble[48:-48], atol=0.001)
        np.testing.assert_array_equal(trial.preserve_high_band(x, x, rate), x)
        self.assertEqual(len(result), len(x))
        with self.assertRaises(ValueError):
            trial.preserve_high_band(x, treble, 16000)
        with self.assertRaises(ValueError):
            trial.preserve_high_band(x, treble[1:], rate)

    def test_speech_pair_preserves_gain_ratio_and_frame_count(self):
        x = (1.15 * np.sin(np.arange(41921) * 0.06)).astype("f")
        for rate in (48000, 16000):
            with self.subTest(rate=rate), TemporaryDirectory() as tmp:
                out = Path(tmp)
                stats = trial.write_pair(out, x, 0.5 * x, rate, "One two.")
                self.assertLess(stats["asr_shared_gain"], 1)
                case = json.loads((out / "case.json").read_text())[0]
                self.assertEqual(case["reference"], "One two.")
                sr, a = wavfile.read(out / case["variants"]["original"])
                sr2, b = wavfile.read(out / case["variants"]["candidate"])
                self.assertEqual((sr, sr2), (16000, 16000))
                self.assertEqual(a.dtype, np.int16)
                self.assertEqual(len(a), (len(x) + rate // 16000 - 1) // (rate // 16000))
                np.testing.assert_allclose(a * 0.5, b, atol=1)
                with self.assertRaises(FileExistsError):
                    trial.write_pair(out, x, x, rate, "Test")
                with self.assertRaises(ValueError):
                    trial.write_pair(out, x, x, rate, "  ")

    def test_blinded_timeline_both_orders_and_aac_round_trip(self):
        class RemoveToneWindows:
            label = "Synthetic test"
            sha256 = "fake"

            def process(self, raw, rate):
                copy = raw.copy()
                for s, _ in blind.TONES:
                    copy[round(s * rate) : round((s + 0.33) * rate)] = 0
                return copy

        for order, raw in (("original-first", "A"), ("enhanced-first", "B")):
            with self.subTest(order=order), TemporaryDirectory() as tmp:
                out = Path(tmp) / "check"
                blind.render(blind.CORPUS, RemoveToneWindows(), out, order)
                key = json.loads((out / "key.json").read_text())
                self.assertEqual(
                    key["m4a_sha256"], hashlib.sha256((out / "Pair.m4a").read_bytes()).hexdigest()
                )
                self.assertEqual(key["timeline"]["B"]["start_s"], 9)
                self.assertEqual([p[1] for p in key["tone_offsets_s_hz"]], [1175, 659])
                self.assertEqual(len(key["click_offsets_s"]), 3)
                original = key["timeline"][raw]
                processed = key["timeline"]["A" if raw == "B" else "B"]
                self.assertEqual(original["version"], "original")
                self.assertEqual(processed["version"], "enhanced")
                self.assertGreater(min(original["event_projections"][:2]), 0.9)
                self.assertLess(max(abs(v) for v in processed["event_projections"][:2]), 0.02)
                self.assertGreater(min(original["tone_window_dbfs"]), -35)
                self.assertLess(max(processed["tone_window_dbfs"]), -55)


if __name__ == "__main__":
    unittest.main()
