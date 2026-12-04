"""Characterize Fast's live queue with paced silence and a gated inference call."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Event
from time import sleep
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from nemo_fast import Transcript
from nemo_fast.helper import Sessions, Stale
from nemo_fast.live import LiveEngine


class GatedRuntime:
    def __init__(self):
        self.stop_seen = Event()
        self.release = Event()
        self.final_started = Event()

    def update(self, pcm, rate, elapsed, previous, stopped):
        # Simulate a preview that observes interruption but cannot unwind yet.
        for _ in range(1000):
            if stopped():
                self.stop_seen.set()
                break
            sleep(0.01)
        if not self.release.wait(5):
            raise TimeoutError("preview gate was never released")

    def finish(self, pcm, rate, saved):
        self.final_started.set()
        return Transcript("synthetic", (), {})


class PreviewQueue(unittest.TestCase):
    def test_stop_queues_final_and_session_cancel_discards_late_reply(self):
        runtime = GatedRuntime()
        engine = LiveEngine(lambda: runtime)
        self.addCleanup(engine.close)
        sessions = Sessions(engine)
        rate = 16000
        chunk = bytes(rate // 10 * 2)
        for i in range(50):
            sleep(0.1)
            sessions.chunk(1, i * (rate // 10), rate, chunk)
        with ThreadPoolExecutor(1) as caller:
            result = caller.submit(sessions.finish, 1, rate, chunk * 50)
            try:
                self.assertTrue(runtime.stop_seen.wait(2))
                self.assertFalse(runtime.final_started.wait(0.25))
                self.assertFalse(result.done())
                sessions.cancel(1)
            finally:
                runtime.release.set()
            with self.assertRaises(Stale):
                result.result(timeout=2)
            self.assertTrue(runtime.final_started.is_set())
        sessions.chunk(2, 0, rate, chunk)
        self.assertEqual(sessions.finish(2, rate, chunk).text, "synthetic")


if __name__ == "__main__":
    unittest.main()
