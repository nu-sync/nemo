"""Exercise the paired audio scorer without loading the speech model or the GPU."""

import importlib.util
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "audio_front_end", SCRIPTS / "benchmark-audio-front-end.py"
)
bench = importlib.util.module_from_spec(SPEC)
with mock.patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    SPEC.loader.exec_module(bench)


def case(n=0):
    return {
        "id": str(n),
        "speaker": "one",
        "reference": "Sam packed pens",
        "condition": "clean",
        "variants": {"original": "source.wav", "test": "test.wav"},
    }


def result(n, speaker, reference, original, test):
    return {
        "id": str(n),
        "condition": "clean",
        "speaker": speaker,
        "results": {
            name: {**bench.word_errors(reference, text), "ms": 3}
            for name, text in [("original", original), ("test", test)]
        },
    }


def write(path, frames=161, rate=16000):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(bytes(2 * frames))


class AudioFrontEndTests(unittest.TestCase):
    def test_manifest_requires_unique_paired_cases(self):
        bench.check_manifest([case(), case(1)])
        for rows in [
            [],
            [case(), case()],
            [dict(case(), reference="?!")],
            [dict(case(), variants={"test": "t.wav"})],
            [dict(case(), variants={"original": "t.wav"})],
            [case(), dict(case(2), variants={"original": "x", "other": "y"})],
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                bench.check_manifest(rows)

    def test_frame_count_rate_path_and_short_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a, b = root / "source.wav", root / "test.wav"
            write(a)
            write(b, 160)
            self.assertEqual(len(bench.read_pcm(a)), 322)
            with self.assertRaisesRegex(ValueError, "Frame count"):
                bench.run_cases(root, [case()], None, True, False, 1)
            write(b, rate=48000)
            with self.assertRaisesRegex(ValueError, "16 kHz"):
                bench.read_pcm(b)
            write(b)
            b.write_bytes(b.read_bytes()[:-2])
            with self.assertRaisesRegex(ValueError, "Truncated"):
                bench.read_pcm(b)
            inner = root / "folder"
            inner.mkdir()
            with self.assertRaises(ValueError):
                bench.local_file(inner, "../source.wav")

    def test_identical_control_is_required_and_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write(root / "source.wav")
            write(root / "test.wav")
            with (
                mock.patch.object(bench, "recognize", side_effect=[("a", 1), ("b", 1)]),
                self.assertRaisesRegex(ValueError, "A/A"),
            ):
                bench.run_cases(root, [case()], None, True, False, 4)
            with mock.patch.object(bench, "recognize", return_value=("Sam packed pens.", 1)) as fn:
                records, control = bench.run_cases(root, [case()], None, True, False, 4)
            self.assertTrue(control["equal"])
            self.assertEqual([c.args[2] for c in fn.call_args_list], [1, 2, 3, 4])
            self.assertTrue(all(c.args[3] for c in fn.call_args_list))
            self.assertEqual(len(records), 1)
            self.assertNotIn("reference", records[0])
            self.assertNotIn("text", records[0]["results"]["test"])
            one = bench.summarize(records)["clean"]["arms"]["test"]
            self.assertIsNone(one["change_ci95_pp"])
            self.assertEqual((one["reference_words"], one["tied"]), (3, 1))

    def test_pool_words_and_resample_whole_speakers(self):
        data = [
            result(0, "a", "one", "one", "two"),
            result(1, "a", "two", "two", "one"),
            result(2, "b", "a b c d e f g h", "b c d e f g h", "a b c d e f g h"),
        ]
        # Speaker a contributes two errors over two words, speaker b removes one over eight.
        group = bench.summarize(data, draws=1000)["clean"]
        self.assertEqual(group, bench.summarize(list(reversed(data)), draws=1000)["clean"])
        self.assertEqual((group["speakers"], group["cases"]), (2, 3))
        a = group["arms"]["test"]
        self.assertEqual((a["wer_pct"], a["change_pp"]), (20, 10))
        self.assertEqual((a["improved"], a["worse"], a["tied"]), (1, 2, 0))
        self.assertEqual(a["change_ci95_pp"], [-12.5, 100.0])
        with self.assertRaises(ValueError):
            bench.summarize(data + data)
        data[0]["results"]["test"]["reference_words"] = 2
        with self.assertRaises(ValueError):
            bench.summarize(data)
        del data[0]["results"]["test"]
        with self.assertRaises(ValueError):
            bench.summarize(data)


if __name__ == "__main__":
    unittest.main()
