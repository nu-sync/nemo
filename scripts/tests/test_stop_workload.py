import array
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
import wave

SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
import stop_workload as workload  # noqa: E402

RATE = workload.SAMPLE_RATE


def speech(*seconds):
    """Alternating speech and silence, starting with speech, each lasting the given seconds."""
    pcm = array.array("h")
    for index, length in enumerate(seconds):
        pcm.extend([0 if index % 2 else 3000] * round(length * RATE))
    return pcm


class StopWorkloadTests(unittest.TestCase):
    def test_pauses_are_quiet_stretches_of_at_least_150_ms(self):
        runs = workload.quiet_runs(speech(1, .1, 1, .5, 1))
        self.assertEqual(runs, [(round(2.1 * RATE), round(2.6 * RATE))])

    def test_silence_that_reaches_the_end_is_a_pause_at_any_length(self):
        pcm = speech(1, .05)
        self.assertEqual(workload.quiet_runs(pcm), [(RATE, len(pcm))])

    def test_a_clip_has_its_exact_length_and_starts_and_ends_inside_pauses(self):
        pcm = speech(3, .5, 4.5, .6, 5.4, .5, 5.5)
        runs = workload.quiet_runs(pcm)
        (clip,) = workload.choose({"walk": (len(pcm), runs)}, [5.3])
        self.assertEqual(clip["end_frame"] - clip["start_frame"], round(5.3 * RATE))
        self.assertEqual(clip["seconds"], 5.3)
        first, second = runs[0], runs[1]
        self.assertTrue(first[0] < clip["start_frame"] < first[1], "starts in the pause before the speech")
        self.assertTrue(second[0] < clip["end_frame"] < second[1], "ends in the pause after the speech")
        self.assertGreaterEqual(clip["lead_seconds"], .05)
        self.assertGreaterEqual(clip["tail_seconds"], .10)

    def test_clips_spread_over_recordings_and_do_not_share_audio(self):
        pcm = speech(.5, .5, 5, .5, 5, .5, 5, .5, 1)
        recordings = {name: (len(pcm), workload.quiet_runs(pcm)) for name in ("first", "second")}
        clips = workload.choose(recordings, [5.4, 5.4, 5.4, 5.4])
        self.assertEqual(sorted(clip["fixture"] for clip in clips), ["first", "first", "second", "second"])
        for index, clip in enumerate(clips):
            for other in clips[index + 1:]:
                apart = clip["end_frame"] <= other["start_frame"] or other["end_frame"] <= clip["start_frame"]
                self.assertTrue(clip["fixture"] != other["fixture"] or apart)

    def test_a_second_clip_moves_within_its_pauses_rather_than_share_audio(self):
        pcm = speech(0, .5, 5, .35, 5, .5, 1)
        first, second = workload.choose({"walk": (len(pcm), workload.quiet_runs(pcm))}, [5.45, 5.45])
        self.assertEqual((first["start_frame"], first["end_frame"]), (round(.35 * RATE), round(5.8 * RATE)))
        self.assertEqual((second["start_frame"], second["end_frame"]), (round(5.8 * RATE), round(11.25 * RATE)))

    def test_a_clip_may_start_at_the_first_frame_of_a_recording(self):
        pcm = speech(4, .5, 4)
        (clip,) = workload.choose({"walk": (len(pcm), workload.quiet_runs(pcm))}, [4.3])
        self.assertEqual((clip["start_frame"], clip["lead_seconds"]), (0, 0.0))

    def test_a_length_no_pause_pair_can_supply_is_an_error(self):
        pcm = speech(2, .5, 2)
        with self.assertRaisesRegex(ValueError, "no pause-to-pause clip of 9"):
            workload.choose({"short": (len(pcm), workload.quiet_runs(pcm))}, [9])

    def test_target_lengths_follow_the_quantiles_of_real_lengths(self):
        lengths = [5 + index / 10 for index in range(100)]
        self.assertEqual(workload.quantile_targets(lengths, 4), [6.2, 8.7, 11.2, 13.7])

    def test_capture_conversion_matches_what_nemo_sends(self):
        samples = array.array("h", [-32768, -2, -1, 0, 1, 2, 32767])
        self.assertEqual(list(workload.captured(samples)), [-32767, -1, 0, 0, 0, 1, 32766])
        # `captured` mirrors these two expressions. If either changes, change it too.
        self.assertIn("(sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16", (ROOT / "src/audio.rs").read_text())
        self.assertIn("f32::from(*value) / 32_768.0", (ROOT / "src/replay.rs").read_text())

    def test_recording_replay_wav_starts_from_source_and_produces_the_manifest_capture(self):
        from unittest.mock import patch

        # Include clipping limits and samples whose distinct input values all become zero.
        source = array.array("h", [-32768, -100, -2, -1, 0, 1, 2, 100, 32767]) * 1600
        expected = array.array("h", [-32767, -99, -1, 0, 0, 0, 1, 99, 32766]) * 1600
        digest = hashlib.sha256(expected.tobytes()).hexdigest()
        entry = {"id": "contract", "fixture": "sample", "suite": "short", "start_frame": 0,
                 "end_frame": len(source) // workload.SCALE, "capture_sha256": digest}
        with patch.object(workload, "capture_recordings", return_value={"sample": source}):
            (clip,) = workload.prepare(Path("."), {"clips": [entry]}, {"sample": {}}, ("short",))

        with wave.open(io.BytesIO(workload.recording_replay_wav(clip)), "rb") as audio:
            self.assertEqual((audio.getframerate(), audio.getnchannels(), audio.getsampwidth()), (48000, 1, 2))
            original = audio.readframes(audio.getnframes())
        self.assertEqual(original, source.tobytes())
        captured = workload.captured(array.array("h", original)).tobytes()
        self.assertEqual(hashlib.sha256(captured).hexdigest(), clip["capture_sha256"])
        with self.assertRaisesRegex(ValueError, "original source PCM"):
            workload.recording_replay_wav({"pcm": clip["pcm"]})

    def test_wav_bytes_hold_the_samples_at_the_capture_rate(self):
        pcm = array.array("h", [1, -2, 3]).tobytes()
        with wave.open(io.BytesIO(workload.wav_bytes(pcm)), "rb") as audio:
            self.assertEqual((audio.getframerate(), audio.getnchannels(), audio.getsampwidth()), (48000, 1, 2))
            self.assertEqual(audio.readframes(3), pcm)

    def test_the_checked_in_workload_covers_each_suite_without_shared_audio(self):
        manifest, fixtures = workload.load_workload()
        clips = manifest["clips"]
        for suite, (shortest, longest, count) in workload.SUITES.items():
            mine = [clip for clip in clips if clip["suite"] == suite]
            self.assertEqual(len(mine), count, suite)
            for clip in mine:
                self.assertTrue(shortest <= clip["seconds"] < longest, clip["id"])
        for index, clip in enumerate(clips):
            self.assertIn(clip["fixture"], fixtures)
            for other in clips[index + 1:]:
                apart = clip["end_frame"] <= other["start_frame"] or other["end_frame"] <= clip["start_frame"]
                self.assertTrue(clip["fixture"] != other["fixture"] or apart, (clip["id"], other["id"]))

    @unittest.skipUnless(Path("/usr/bin/afconvert").exists(), "requires macOS afconvert")
    def test_the_checked_in_clips_decode_to_the_audio_the_workload_records(self):
        manifest, fixtures = workload.load_workload()
        clips = workload.prepare(workload.DEFAULT_CORPUS, manifest, fixtures, ("short",))
        self.assertEqual(len(clips), workload.SUITES["short"][2])
        for clip in clips:
            self.assertEqual(len(clip["pcm"]), round(clip["seconds"] * 48000) * 2)
            self.assertEqual(len(clip["source"]), len(clip["pcm"]))

    @unittest.skipUnless(Path("/usr/bin/afconvert").exists(), "requires macOS afconvert")
    def test_decoded_clips_are_read_back_from_the_cache_and_a_damaged_one_is_decoded_again(self):
        import tempfile
        from unittest.mock import patch

        manifest, fixtures = workload.load_workload()
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache"
            decoded = workload.prepare(workload.DEFAULT_CORPUS, manifest, fixtures, ("short",), cache)
            with patch.object(workload, "capture_recordings", side_effect=AssertionError("decoded again")):
                cached = workload.prepare(workload.DEFAULT_CORPUS, manifest, fixtures, ("short",), cache)
            self.assertEqual([clip["pcm"] for clip in cached], [clip["pcm"] for clip in decoded])
            self.assertNotIn("source", cached[0])
            (cache / f"{decoded[0]['capture_sha256']}.pcm").write_bytes(b"damaged")
            again = workload.prepare(workload.DEFAULT_CORPUS, manifest, fixtures, ("short",), cache)
            self.assertEqual(again[0]["pcm"], decoded[0]["pcm"])

    def test_extended_long_workload_includes_the_original_six_and_eighteen_new_excerpts(self):
        standard, _ = workload.load_workload()
        extended, _ = workload.load_workload(path=workload.DEFAULT_CORPUS / "long-stop-workload.json")
        original = {c["id"]: c for c in standard["clips"] if c["suite"] == "long"}
        clips = extended["clips"]
        self.assertEqual({c["id"]: c for c in clips if c["id"] in original}, original)
        self.assertEqual(len({c["capture_sha256"] for c in clips}), 24)
        self.assertEqual(len(clips), 24)
        self.assertTrue(all(c["suite"] == "long" and 15 <= c["seconds"] <= 30 and c["text"] for c in clips))

    def test_a_clip_outside_its_recording_is_rejected(self):
        import tempfile
        from unittest.mock import patch

        clip = {"id": "typical-01-walk", "suite": "typical", "fixture": "walk", "start_frame": 0, "end_frame": 900}
        corpus = {"fixtures": [{"id": "walk", "frames": 800}]}
        with tempfile.TemporaryDirectory() as directory, patch.object(workload, "load_corpus", return_value=corpus):
            (Path(directory) / workload.WORKLOAD).write_text(json.dumps({"schema_version": 1, "clips": [clip]}))
            with self.assertRaisesRegex(ValueError, "outside its recording"):
                workload.load_workload(directory)
            clip["end_frame"] = 800
            (Path(directory) / workload.WORKLOAD).write_text(json.dumps({"schema_version": 1, "clips": [clip]}))
            self.assertEqual(workload.load_workload(directory)[0]["clips"], [clip])


if __name__ == "__main__":
    unittest.main()
