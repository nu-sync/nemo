import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from speech_corpus import DEFAULT_CORPUS, distribution, load_corpus, prepare_audio, sha256, word_errors, words


def module(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), SCRIPTS / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class AccuracyTests(unittest.TestCase):
    def test_scores_substitution_and_insertion_in_the_returned_transcript(self):
        self.assertEqual(word_errors("The quick brown fox.", "the fast brown fox jumps"),
                         {"reference_words": 4, "hypothesis_words": 5, "substitutions": 1,
                          "deletions": 0, "insertions": 1, "errors": 2, "wer": .5})

    def test_missing_all_words_is_not_a_fast_success(self):
        self.assertEqual(word_errors("Sounds good.", ""),
                         {"reference_words": 2, "hypothesis_words": 0, "substitutions": 0,
                          "deletions": 2, "insertions": 0, "errors": 2, "wer": 1.0})

    def test_only_case_and_punctuation_are_normalized(self):
        self.assertEqual(words("DON’T leave; twenty-five café cups!"),
                         ["don't", "leave", "twenty", "five", "café", "cups"])
        self.assertEqual(word_errors("The centre.", "the center")["wer"], .5)

    def test_percentiles_use_nearest_rank_not_a_median_labelled_p95(self):
        self.assertEqual(distribution(list(range(1, 101))),
                         {"n": 100, "p50": 50, "p95": 95, "p99": 99, "min": 1, "max": 100,
                          "p95_sample_warning": False})
        self.assertEqual(distribution([10, 30, 20])["p95"], 30)
        self.assertIsNone(distribution([]))

    def test_duration_fitting_brackets_rates_instead_of_oscillating(self):
        class Engine:
            def create(self, text, voice, speed, lang):
                # A nonlinear duration curve that makes proportional updates overshoot.
                seconds = 50 * (.82 / speed) ** 2
                return bytes(round(seconds * 1000)), 1000
        audio, rate, attempts = module("generate-speech-corpus").fit_speech(
            Engine(), "Original complete passage.", "voice", "en-us", 50)
        self.assertEqual(rate, 1000)
        self.assertTrue(48500 <= len(audio) <= 50000, attempts)
        self.assertEqual(attempts[0], {"speed": 1.0, "seconds": 33.62})

    def test_actual_log_reports_dispatch_without_adding_guessed_overhead(self):
        report = module("latency-report").latency_report([
            'Ready', '{bad json', '[]',
            json.dumps(dict(event="transcription", success=True, audio_seconds=5,
                            request_ms=350, reused_model=True)),
            json.dumps(dict(event="transcription", success=False)),
            json.dumps(dict(event="delivery", success=True, stop_to_dispatch_ms=390)),
            json.dumps(dict(event="transcription", success=True, audio_seconds=5, request_ms=float('nan'))),
        ])
        self.assertEqual(report["transcriptions"]["request_ms"]["p95"], 350)
        self.assertEqual(report["transcriptions"]["n"], 1)
        self.assertEqual(report["stop_to_dispatch_ms"]["p95"], 390)
        self.assertEqual(report["failures"], {"transcription": 1, "delivery": 0})
        self.assertEqual([bucket["n"] for bucket in report["duration_buckets"]], [0, 0, 1, 0, 0, 0, 0])


class FrozenCorpusTests(unittest.TestCase):
    def test_frozen_asr_evidence_is_bound_to_the_actual_audio_and_references(self):
        manifest = load_corpus(DEFAULT_CORPUS)
        fixtures = {fixture["id"]: fixture for fixture in manifest["fixtures"]}
        for name in ("reference-check.json", "nemo-check.json"):
            report = json.loads((DEFAULT_CORPUS / name).read_text())
            self.assertEqual(report["state"], "complete")
            self.assertEqual(report["corpus_manifest_sha256"], sha256(DEFAULT_CORPUS / "manifest.json"))
            self.assertEqual({row["fixture"] for row in report["records"]}, set(fixtures))
            for row in report["records"]:
                fixture = fixtures[row["fixture"]]
                reference = (DEFAULT_CORPUS / fixture["text"]).read_text()
                self.assertEqual(word_errors(reference, row["text"]), row["accuracy"])
                if name == "reference-check.json":
                    self.assertEqual(row["audio_sha256"], fixture["audio_sha256"])
                    self.assertEqual(row["text_sha256"], fixture["text_sha256"])
                    self.assertEqual(row["status"], "ok")


@unittest.skipUnless(Path("/usr/bin/afconvert").is_file(), "macOS audio conversion required")
class CorpusDriftTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nemo-corpus-test-")
        self.addCleanup(temporary.cleanup)
        self.corpus = Path(temporary.name)
        pcm = b"\x00\x01" * 16000
        wav = self.corpus / "source.wav"
        with wave.open(str(wav), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(pcm)
        flac = self.corpus / "one.flac"
        subprocess.run(["/usr/bin/afconvert", str(wav), str(flac), "-f", "flac", "-d", "flac"],
                       check=True, capture_output=True)
        (self.corpus / "one.txt").write_text("Sounds good.\n")
        self.fixture = {"id": "one", "target_seconds": 1, "audio": "one.flac", "text": "one.txt",
                        "audio_sha256": sha256(flac), "text_sha256": sha256(self.corpus / "one.txt"),
                        "pcm_sha256": hashlib.sha256(pcm).hexdigest()}
        (self.corpus / "manifest.json").write_text(
            json.dumps({"schema_version": 1, "fixtures": [self.fixture]}))

    def test_an_unchanged_corpus_decodes(self):
        fixtures = load_corpus(self.corpus)["fixtures"]
        self.assertEqual(list(prepare_audio(self.corpus, fixtures, self.corpus)), ["one"])

    def test_reference_drift_is_rejected(self):
        (self.corpus / "one.txt").write_text("A different reference.")
        with self.assertRaisesRegex(ValueError, "text checksum mismatch"):
            load_corpus(self.corpus)

    def test_decoder_rejects_pcm_drift_even_with_matching_container_hash(self):
        with self.assertRaisesRegex(ValueError, "decoded PCM checksum mismatch"):
            prepare_audio(self.corpus, [dict(self.fixture, pcm_sha256="0" * 64)], self.corpus)


if __name__ == "__main__":
    unittest.main()
