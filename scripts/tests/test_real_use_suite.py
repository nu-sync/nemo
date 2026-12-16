"""The manifest and the schedule of the real-use suite. The audio checks need numpy and skip without it."""

from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import real_use_suite as suite  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.clips = suite.load_clips()

    def test_lengths_follow_real_use_and_stay_in_range(self):
        lengths = [clip["seconds"] for clip in self.clips]
        self.assertTrue(5 <= min(lengths) and max(lengths) <= 15)
        # 31% of real dictations between 5 and 15 s last 11 s or longer.
        self.assertAlmostEqual(sum(length >= 11 for length in lengths) / len(lengths), 0.31, delta=0.04)

    def test_speakers_are_different_and_a_third_of_the_clips_end_in_a_pause(self):
        self.assertEqual(len({clip["id"].split("-")[0] for clip in self.clips}), len(self.clips))
        pauses = [clip["ending_ms"] for clip in self.clips if clip["ending"] == "pause"]
        self.assertEqual(len(pauses) * 3, len(self.clips))
        self.assertTrue(400 <= min(pauses) and max(pauses) <= 1500)
        self.assertTrue(all(clip["ending_ms"] <= 50 for clip in self.clips if clip["ending"] == "word"))

    def test_every_clip_meets_every_room_once_and_a_short_run_is_balanced(self):
        plays = [(clip["id"], room) for clip, room in suite.schedule(self.clips)]
        self.assertEqual(len(set(plays)), len(self.clips) * len(suite.ROOMS))
        for limit in (9, 12, 24):
            kinds = Counter((room, clip["ending"]) for clip, room in suite.schedule(self.clips, limit=limit))
            self.assertEqual(len(kinds), 6, f"--limit {limit} misses a kind: {kinds}")
        self.assertEqual(len({clip["id"] for clip, _room in suite.schedule(self.clips, limit=24)}), 24)
        parts = [suite.schedule(self.clips, limit=24, skip=skip) for skip in (0, 24, 48)]
        self.assertEqual(sum(parts, []), suite.schedule(self.clips))


@unittest.skipIf(np is None, "needs numpy")
class AudioTests(unittest.TestCase):
    def test_rooms_have_their_stated_level_below_the_speech(self):
        time = np.arange(2 * suite.RATE) / suite.RATE
        spoken = (8000 * np.sin(2 * np.pi * 300 * time)).astype("<i2")
        pcm = np.concatenate([spoken, np.zeros(suite.RATE, "<i2")])
        for room, below in suite.ROOMS.items():
            audio = suite.render(pcm, 1000, room, seed=3)
            self.assertAlmostEqual(len(audio) / suite.RATE, 3, delta=0.01)
            pause = audio[-suite.RATE + 400:]
            level = 20 * np.log10(np.sqrt(np.mean(pause**2)) / suite.loudest_frame(audio))
            self.assertAlmostEqual(level, below, delta=1.5, msg=room)
            self.assertAlmostEqual(20 * np.log10(suite.loudest_frame(audio)), suite.SPEECH_DBFS, delta=0.6)

    def test_noise_is_the_same_every_time_and_differs_between_clips(self):
        self.assertTrue(np.array_equal(suite.room_noise(1600, 1), suite.room_noise(1600, 1)))
        self.assertFalse(np.array_equal(suite.room_noise(1600, 1), suite.room_noise(1600, 2)))


if __name__ == "__main__":
    unittest.main()
