# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3"]
# ///
"""Synthetic checks for the renderer. No microphone, network or user recordings."""

import base64
import json
import subprocess
import sys
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import audio_lab as lab
import numpy as np


def mixture(rate=48000):
    # Keep an independent tail for evaluation and a protected cue in the middle.
    t = np.arange(rate * 3 + 91) / rate
    envelope = np.zeros_like(t)
    start, stop = int(0.6 * rate), int(1.9 * rate)
    envelope[start:stop] = np.sin(np.linspace(0, np.pi, stop - start))
    voice = envelope * (0.3 * np.sin(2 * np.pi * 170 * t) + 0.1 * np.sin(2 * np.pi * 422 * t))
    cue = 0.03 * np.sin(2 * np.pi * 2040 * t) * ((t > 2.08) & (t < 2.24))
    clean = (voice + cue).astype("f")
    rng = np.random.default_rng(43)
    noisy = clean + 0.022 * np.sin(2 * np.pi * 59 * t) + 0.004 * rng.normal(size=len(t))
    return noisy.astype("f"), clean, rate


REGIONS = {
    "fit": [[0.06, 0.46]],
    "voice": [[0.61, 1.89]],
    "room": [[2.5, 2.94]],
    "event": [[2.08, 2.24]],
}


class SignalChecks(unittest.TestCase):
    def test_identity_including_edges_and_processing_seams(self):
        for rate in (8000, 16000, 44100, 48000, 96000):
            for size in (rate // 10, rate * 3 + 17, rate * 4):
                with self.subTest(rate=rate, size=size):
                    x = np.random.default_rng(size).uniform(-0.8, 0.8, size).astype("f")
                    y = lab.filter_clip(x, rate, shelf=False)
                    np.testing.assert_allclose(y, x, atol=5e-7)

    def test_room_profile_cannot_see_other_regions(self):
        x, _, rate = mixture()
        a, b = rate // 10, rate // 2
        changed = x.copy()
        changed[:a] = 1
        changed[b:] = -1
        for tone in (None, 59):
            p = lab.profile(x, rate, [(a, b)], tone)
            np.testing.assert_array_equal(p, lab.profile(changed, rate, [(a, b)], tone))
        with self.assertRaises(ValueError):
            lab.profile(x, rate, [(a, a + rate // 10)])

    def test_known_target_and_protected_event(self):
        x, clean, rate = mixture()
        marks = lab.marks_for(REGIONS, len(x), rate)
        report, signals = lab.render_clip(x, rate, "pcm", marks, [4], [], clean, 59)
        raw, _, narrow, gentle, reference = report["stats"].values()
        self.assertIsNone(reference["si_sdr_db"])
        self.assertIn("Clean reference", signals)
        self.assertEqual([len(x)] * 5, list(map(len, signals.values())))
        self.assertEqual(raw["room_change_db"], 0)
        self.assertGreater(narrow["si_sdr_db"], raw["si_sdr_db"] + 8)
        self.assertLess(gentle["room_change_db"], -8)
        # The window contains both a chime and noise. Check the known target
        # component, even though the mixture in this interval gets quieter.
        self.assertLess(gentle["event_change_db"][0], -1)
        self.assertLess(abs(gentle["reference_event_gain_db"][0]), 0.1)
        self.assertIsNone(lab.reference_gain(clean[:200], clean[:200]))
        self.assertGreater(gentle["si_sdr_db"], raw["si_sdr_db"])
        self.assertAlmostEqual(report["room_lines_hz"][0], 59, delta=1.2)
        self.assertLess(abs(lab.si_sdr(0.5 * x, clean) - lab.si_sdr(x, clean)), 0.001)

    def test_energy_bands_report_shares_without_implying_extra_bandwidth(self):
        for rate in (8000, 16000, 44100, 48000):
            t = np.arange(rate * 2 + 23) / rate
            x = np.sin(2 * np.pi * 60 * t) + 2 * np.sin(2 * np.pi * 460 * t)
            bands = lab.band_share(x.astype("f"), rate, [(0, len(x))])
            self.assertAlmostEqual(sum(bands), 1)
            self.assertAlmostEqual(bands[0], 0.2, delta=0.003)
            self.assertAlmostEqual(bands[2], 0.8, delta=0.003)
            self.assertEqual(len(bands), 4 if rate <= 16000 else 5)
            self.assertIsNone(lab.band_share(x * 0, rate, [(0, len(x))]))

    def test_off_target_tone_does_not_erase_the_fundamental(self):
        t = np.arange(48000 * 2) / 48000
        x = np.sin(2 * np.pi * 94 * t).astype("f")
        y = lab.subtract_tone(x, 48000, 59)
        self.assertLess(lab.db(lab.power((x - y)[8000:-8000])), -52)

    def test_same_matching_gain_over_all_regions_and_difference_headroom(self):
        x, _, rate = mixture()
        marks = lab.marks_for(REGIONS, len(x), rate)
        band = lab.spectrum(x, rate)
        select = lab.voice_frames(band, rate, marks["voice"])
        matched, stats = lab.compare(x, x * 0.8, rate, marks, band, select)
        np.testing.assert_allclose(matched, x, atol=1e-6)
        self.assertFalse(stats["match_limited"])
        self.assertTrue(lab.compare(x, x * 0.1, rate, marks, band, select)[1]["match_limited"])
        reports, blocks = [], []
        for gain in (4, 0.5):
            info, signals = lab.render_clip(gain * x, rate, "pcm", marks, [4], [], None)
            reports.append(info)
            blocks.append(signals)
        packed = lab.audition(reports, blocks, True)
        self.assertEqual(packed[0]["Original"], packed[1]["Original"])
        for versions in packed:
            tracks = [
                np.frombuffer(base64.b64decode(data), "<i2").astype("i")
                for data in versions.values()
            ]
            for track in tracks:
                self.assertLessEqual(abs(track).max(), 29165)
                self.assertLessEqual(abs(tracks[0] - track).max(), 29165)

    def test_silence_and_unmarked_input(self):
        x = np.zeros(16000, dtype="f")
        marks = lab.marks_for({}, len(x), 16000)
        report, audio = lab.render_clip(x, 16000, "pcm", marks, [4], [], None)
        self.assertIsNone(report["contrast_db"])
        self.assertIsNone(report["voice_band_dbfs"])
        self.assertIsNone(report["stats"]["Original"]["si_sdr_db"])
        self.assertEqual(len(audio), 2)
        self.assertTrue(all(np.all(y == 0) for y in audio.values()))
        json.dumps(report, allow_nan=False)
        with self.assertRaises(ValueError):
            lab.audition([report], [audio], True)

    def test_reject_bad_marks(self):
        for invalid in (
            {"fit": [[0.1, 0.4]], "room": [[0.3, 0.6]]},
            {"event": [[-0.1, 0.2]]},
            {"room": [[0.4, 1.01]]},
            {"voice": [[0.1, 0.11]]},
            {"voice": [[0, True]]},
            {"voice": [[0.5, float("nan")]]},
            {"voice": {}},
            {"bogus": []},
        ):
            with self.subTest(invalid=invalid), self.assertRaises((ValueError, TypeError)):
                lab.marks_for(invalid, 16000, 16000)


class FileChecks(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.x, self.clean, self.rate = mixture(16000)
        self.source = self.write("private-source", self.x)
        self.out = self.root / "review"

    def write(self, name, x, channels=1, rate=None):
        path = self.root / (name + ".wav")
        with wave.open(str(path), "wb") as f:
            f.setparams((channels, 2, rate or self.rate, 0, "NONE", ""))
            f.writeframes((np.repeat(x, channels) * 32767).round().astype("<i2").tobytes())
        return path

    def run_cli(self, *flags, success=True):
        result = subprocess.run(
            [sys.executable, "-B", lab.__file__, self.source, *flags, "--out", self.out],
            cwd=self.root,
            check=False,
            capture_output=True,
            text=True,
            timeout=25,
        )
        self.assertEqual(result.returncode == 0, success, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result

    def test_cli_private_files_no_embedded_path_and_exact_review_audio(self):
        before = self.source.read_bytes()
        (self.root / "marks.json").write_text(json.dumps([REGIONS]))
        name = "</script><script>bad()</script>"
        (self.root / "labels.json").write_text(json.dumps([name]))
        self.run_cli(
            "--tone-hz",
            "59",
            "--marks",
            "marks.json",
            "--wav",
            "--labels",
            "labels.json",
            "--reference",
            self.write("clean", self.clean),
            "--candidate",
            "Extra",
            self.write("test", self.x * 0.9),
        )
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(self.out.stat().st_mode & 0o077, 0)
        self.assertTrue(all(p.stat().st_mode & 0o077 == 0 for p in self.out.iterdir()))
        page = (self.out / "index.html").read_text()
        self.assertNotIn(name, page)
        self.assertNotIn(self.source.stem, page)
        packet = json.loads(page.split('id="recordings">', 1)[1].split("</script>", 1)[0])
        reports = json.loads((self.out / "metrics.json").read_text())
        self.assertEqual(packet["clips"], reports)
        info = reports[0]
        self.assertEqual(info["label"], name)
        self.assertIn("Extra", info["stats"])
        self.assertIn("Clean reference", packet["media"][0])
        self.assertAlmostEqual(
            info["stats"]["Extra"]["si_sdr_db"], info["stats"]["Original"]["si_sdr_db"], delta=0.05
        )
        for n, data in enumerate(packet["media"][0].values()):
            with wave.open(str(self.out / f"clip-1-v{n}.wav")) as review:
                self.assertEqual(review.getnframes(), len(self.x))
                self.assertEqual(review.getframerate(), self.rate)
                self.assertEqual(review.readframes(len(self.x)), base64.b64decode(data))
        self.run_cli(success=False)
        self.assertEqual(page, (self.out / "index.html").read_text())

    def test_do_not_compare_displaced_inverted_or_unrelated_audio(self):
        for data in (
            np.roll(self.x, 1),
            -self.x,
            self.x[:-1],
            self.x * 0,
            np.random.default_rng(12).uniform(-0.1, 0.1, len(self.x)),
        ):
            with self.assertRaises(ValueError):
                lab.same_timeline(self.x, self.rate, self.write("other", data))
        with self.assertRaises(ValueError):
            lab.decode(self.write("stereo", self.x, channels=2))
        with self.assertRaises(ValueError):
            lab.same_timeline(self.x, self.rate, self.write("different-rate", self.x, rate=48000))

    def test_transfer_profile_to_independent_take_and_reject_circular_fit(self):
        marks = REGIONS.copy()
        del marks["fit"]
        marks["fit_from"] = 2
        (self.root / "marks.json").write_text(json.dumps([marks, REGIONS]))
        other = self.write("separate", self.x * 0.92)
        self.run_cli(other, "--marks", "marks.json", "--tone-hz", "59", "--match-across")
        reports = json.loads((self.out / "metrics.json").read_text())
        self.assertEqual([m["fit_from"] for m in reports], [2, 2])
        self.assertTrue(all(m["matched_across"] for m in reports))
        self.assertEqual(len(reports[0]["stats"]), 5)
        self.out = self.root / "invalid"
        (self.root / "marks.json").write_text(json.dumps([marks, {"fit_from": 1}]))
        self.run_cli(other, "--marks", "marks.json", success=False)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
