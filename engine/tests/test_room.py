"""Pauses and soft speech in quiet and noisy rooms. All levels are RMS in dBFS."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nemo_engine.protocol import Decision, FinalMetrics, Reuse
from test_cohere_scheduler import (
    HAS_MLX_DEPS,
    _FakeModel,
    _make_mock_runtime,
    _stream_deterministic,
    cs,
    np,
)

if HAS_MLX_DEPS:
    from nemo_engine.room import Room

SR = 16_000
AFTER_PAUSE = (Reuse.SOUND_AFTER_DRAFT, Reuse.SOUND_AT_STOP)


def noise(seconds: float, db: float, low: float = 0, high: float = 8000, seed: int = 1, slope=0.0):
    """Steady noise between two frequencies, weaker with frequency if there is a slope."""
    n = round(seconds * SR)
    hz = np.fft.rfftfreq(n, 1 / SR)
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spectrum *= (hz >= low) & (hz <= high)
    out = np.fft.irfft(spectrum / (1 + (hz / 200) ** slope), n)
    return (out / np.sqrt(np.mean(out**2)) * 10 ** (db / 20)).astype("<f4")


def hiss(seconds: float, db: float) -> np.ndarray:
    return noise(seconds, db)


def fan(seconds: float, db: float) -> np.ndarray:
    return noise(seconds, db, slope=1.5)


def voice(seconds: float, db: float) -> np.ndarray:
    """Four syllables a second without a pause between them."""
    out = noise(seconds, db, 100, 3800, seed=5)
    return out * (0.35 + 0.65 * np.sin(np.pi * 4 * np.arange(len(out)) / SR) ** 2).astype("<f4")


def soft(seconds: float, db: float, low: float = 500, high: float = 4000) -> np.ndarray:
    """A whispered word ending, or a soft consonant."""
    return noise(seconds, db, low, high, seed=9)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(round(seconds * SR), "<f4")


def over(room: np.ndarray, *pieces: np.ndarray) -> np.ndarray:
    """The pieces one after the other, in a room."""
    audio = np.concatenate(pieces)
    return audio + room[: len(audio)]


def a_word_per_syllable(audio: np.ndarray, _mode: str) -> str:
    frames = np.sqrt(np.mean(audio[: len(audio) // 320 * 320].reshape(-1, 320) ** 2, axis=1))
    return " ".join(["word"] * int(np.sum(frames > 0.2 * frames.max()) // 12)) + "."


def a_word_per_loud_syllable(audio: np.ndarray, _mode: str) -> str:
    """Writes nothing for a room without a voice."""
    frames = np.sqrt(np.mean(audio[: len(audio) // 320 * 320].reshape(-1, 320) ** 2, axis=1))
    return " ".join(["word"] * int(np.sum(frames > 0.02) // 12))


@unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
class RoomTests(unittest.TestCase):
    def runtime(self, text=a_word_per_syllable) -> tuple[cs.CohereRuntime, _FakeModel]:
        model = _FakeModel(text_fn=text)
        rt = _make_mock_runtime(model)
        self.addCleanup(rt.executor.shutdown)
        return rt, model

    @staticmethod
    def draft(end: float, text: str, quiet_ms: float = 200) -> cs.DraftState:
        samples = round(end * SR)
        return cs.DraftState(
            chunk_start=0, audio_samples=samples, tokens=(1,), text=text, clean_mode=False,
            language="en", peak_rms=0.1, trailing_silence_ms=quiet_ms, settled=True,
            words_since=samples, unwritten_since=samples,
        )

    def stop(self, audio, **options) -> FinalMetrics:
        return _stream_deterministic(self.runtime()[0], 1, audio, **options)[1]

    def assertInstant(self, audio, **options):
        metrics = self.stop(audio, **options)
        self.assertEqual(Reuse(metrics.reuse_code), Reuse.REUSED)
        self.assertEqual(metrics.decision_code, Decision.SPEAKER)

    def assertRefused(self, audio, *reasons, **options) -> FinalMetrics:
        metrics = self.stop(audio, **options)
        self.assertNotEqual(metrics.decision_code, Decision.SPEAKER)
        self.assertIn(Reuse(metrics.reuse_code), reasons)
        return metrics

    def test_a_pause_is_noticed_at_every_voice_and_room_level(self):
        # Without the room, 27 of these 36 pauses go unnoticed.
        for speech, room in ((-20, -75), (-20, -50), (-20, -42), (-26, -50), (-30, -54), (-34, -57)):
            for sound in (hiss, fan):
                for pause in (0.4, 0.8, 1.4):
                    with self.subTest(speech=speech, room=room, sound=sound.__name__, pause=pause):
                        self.assertInstant(over(sound(4, room), voice(2, speech), silence(pause)))

    def test_a_soft_ending_after_a_pause_is_heard(self):
        # (room, its level, ending): a whisper in silence, and an "s" that adds 0.4 dB to a fan.
        for sound, room, ending in (
            (hiss, -75, soft(0.03, -50)),
            (hiss, -75, soft(0.06, -50)),
            (fan, -42, soft(0.06, -52, 4000, 7500)),
        ):
            for after in (0.0, 0.02, 0.1):
                with self.subTest(room=room, ending=len(ending), after=after):
                    audio = over(
                        sound(4, room), voice(2, -20), silence(0.5), ending, silence(after)
                    )
                    metrics = self.assertRefused(audio, *AFTER_PAUSE, tail_ms=200)
                    self.assertGreater(metrics.over_limit_db, 2)

    def test_quiet_speech_counts_after_one_loud_word(self):
        # 42 dB under the loud word, but only 20 dB under the rest.
        loud, quiet = voice(0.4, -10), voice(5, -32)
        audio = over(hiss(8, -80), loud, silence(0.1), quiet, silence(0.5), soft(0.06, -52))
        self.assertRefused(audio, *AFTER_PAUSE, tail_ms=100)

    def test_speech_without_a_pause_is_not_a_room(self):
        sess = cs.CohereSession(session_id=1, room=Room())
        audio = over(hiss(10, -60), voice(10, -24))
        for start in range(0, len(audio), 800):
            sess.append_f32_bytes(audio[start : start + 800].tobytes())
            self.assertFalse(sess.room.known)
        self.assertRefused(audio, Reuse.ROOM_UNKNOWN)

    def test_a_voice_hardly_louder_than_the_room_is_reported_as_an_unknown_room(self):
        audio = over(hiss(6, -35), voice(3, -30), silence(1.5))
        metrics = self.assertRefused(audio, Reuse.ROOM_UNKNOWN)
        self.assertEqual(metrics.over_limit_db, 0)

    def test_how_soft_a_sound_may_be(self):
        # A change of 3 dB to a limit has to fail. The tones lie in one pitch band each.
        def tone(seconds, hz, db):
            t = np.arange(round(seconds * SR)) / SR
            return np.sqrt(2) * 10 ** (db / 20) * np.sin(2 * np.pi * hz * t).astype("<f4")

        def heard(background, sound, look):
            audio = over(background, voice(2, -20), silence(1), sound, silence(0.1))
            room = Room()
            room.push(audio, len(audio))
            return look(room, audio) is not None

        def at_stop(room, audio):
            return room.sound_before_stop(audio, round(2.5 * SR))

        def in_a_pause(room, _audio):
            return room.first_sound(round(2.5 * SR))

        quiet, loud = hiss(4, -90), hiss(4, -50)
        for background in (quiet, loud):
            room = Room()
            room.push(over(background, voice(2, -20), silence(1)), 3 * SR)
            if background is quiet:
                spoken = 10 * np.log10(room.voice)
            else:
                floor = 10 * np.log10(room.floor)
        for name, background, seconds, hz, ignored, noticed, look in (
            ("43 dB under the voice at Stop", quiet, 0.1, 800, spoken - 44.5, spoken - 41.5, at_stop),
            ("53 dB under the voice in a pause", quiet, 0.1, 800, spoken - 54.5, spoken - 51.5, in_a_pause),
            # In a noisy room the noise adds to the tone.
            ("for 60 ms or more", loud, 0.2, 200, floor[0] + 1, floor[0] + 5, at_stop),
            ("for 20 ms", loud, 0.02, 6700, floor[7] - 1, floor[7] + 4, at_stop),
        ):
            with self.subTest(name):
                self.assertFalse(heard(background, tone(seconds, hz, ignored), look))
                self.assertTrue(heard(background, tone(seconds, hz, noticed), look))

    def test_a_whisper_that_the_draft_skipped_is_looked_for_again(self):
        # The model writes the whisper only once it has heard 250 ms of the pause after it.
        whisper = soft(0.8, -42)
        audio = over(hiss(6, -70), voice(2, -20), silence(0.6), whisper, silence(1))
        written_from = round((2 + 0.6 + 0.8 + 0.25) * SR)

        def text(heard, mode):
            return a_word_per_syllable(heard, mode) + " Whisper." * (len(heard) >= written_from)

        for pause, reason in ((0.24, Reuse.UNWRITTEN_SOUND), (0.6, Reuse.REUSED)):
            with self.subTest(pause=pause):
                rt, _ = self.runtime(text)
                heard = audio[: round((3.4 + pause) * SR)]
                written, metrics, _ = _stream_deterministic(rt, 1, heard)
                self.assertEqual(Reuse(metrics.reuse_code), reason)
                self.assertEqual(written.endswith("Whisper."), len(heard) >= written_from)

    def test_two_drafts_agree_only_about_the_same_pause(self):
        before, after = self.draft(2.3, "Word."), self.draft(3.6, "Word.")
        before.words_since = after.words_since = before.unwritten_since = round(1.9 * SR)
        for between, since in ((silence(0.8), 3.6), (soft(0.8, -42), 1.9)):
            room = Room()
            audio = over(hiss(4, -70), voice(2, -20), silence(0.4), between, silence(0.5))
            room.push(audio, len(audio))
            self.assertEqual(cs.CohereRuntime._unwritten_since(room, before, after), since * SR)

    def test_a_second_draft_that_agrees_makes_stop_instant(self):
        # A long sigh that is not a word costs one more draft, not one after the other.
        audio = over(hiss(6, -70), voice(2, -20), silence(0.6), soft(0.8, -42), silence(1.4))
        rt, model = self.runtime()
        _, metrics, _ = _stream_deterministic(rt, 1, audio)
        self.assertEqual(Reuse(metrics.reuse_code), Reuse.REUSED)
        after = [samples for samples, _ in model.encode_calls if samples > 3.45 * SR]
        self.assertEqual(len(after), 2)  # the pause was noticed, and the second draft

    def test_a_fan_that_starts_while_someone_talks_becomes_the_room(self):
        louder = np.clip((np.arange(6 * SR) / SR - 1.5) / 0.3, 0, 1)
        background = hiss(6, -72) + fan(6, -46) * louder.astype("<f4")
        audio = over(background, voice(1, -20), silence(0.4), voice(1.6, -20), silence(1.5))
        with mock.patch.object(Room, "learn"):
            self.assertRefused(audio, Reuse.NOT_SETTLED)
        self.assertInstant(audio)

    def test_an_um_that_the_model_leaves_out_is_not_a_room(self):
        room = Room()
        audio = over(hiss(8, -70), voice(2, -20), silence(0.4), voice(1.2, -30), silence(0.1))
        room.push(audio, len(audio))
        before = room.floor.copy()
        room.learn(round(2.4 * SR), round(3.6 * SR))
        np.testing.assert_array_equal(room.floor, before)

    def test_a_click_delays_an_instant_stop_by_a_moment_only(self):
        click = soft(0.015, -24, 1000, 6000)
        for after, instant in ((0.02, False), (0.5, True)):
            audio = over(hiss(4, -60), voice(2, -20), silence(0.4), click, silence(after))
            with self.subTest(after=after):
                if instant:
                    self.assertInstant(audio)
                else:
                    self.assertRefused(audio, Reuse.SOUND_AT_STOP, tail_ms=60)

    def test_a_long_pause_stays_instant_and_then_leaves_the_gpu_alone(self):
        runs = {}
        for pause in (1.0, 2.5, 6.0, 9.0, 30.0):
            rt, model = self.runtime()
            audio = over(hiss(40, -60), voice(2, -20), silence(pause))
            _, metrics, _ = _stream_deterministic(rt, 1, audio)
            runs[pause] = len(model.encode_calls)
            with self.subTest(pause=pause):
                instant = metrics.decision_code == Decision.SPEAKER
                self.assertEqual(instant, pause < 10)
                self.assertEqual(metrics.reuse_code, Reuse.REUSED if instant else Reuse.EXPIRED)
        self.assertLessEqual(runs[9.0] - runs[1.0], 6)
        self.assertLessEqual(runs[30.0] - runs[9.0], 2)  # one more renewal, and Stop

    def test_small_noises_hardly_use_the_gpu_once_nobody_speaks(self):
        swell = 10 ** (8 / 20 * np.sin(np.pi / 2 * np.arange(70 * SR) / SR))  # 4 s
        for name, background in (
            ("a room that gets louder and softer", hiss(70, -62) * swell.astype("<f4")),
            ("an ordinary room, also once the voice is forgotten", hiss(70, -50)),
        ):
            with self.subTest(name):
                rt, model = self.runtime(a_word_per_loud_syllable)
                runs = []
                audio = over(background, voice(2, -20), silence(60), voice(1, -20))
                for start in range(0, len(audio), 800):
                    block = memoryview(audio[start : start + 800].tobytes())
                    # Shown drafts keep the regular 200 ms rhythm this test counts.
                    rt.push_audio(1, start, block, True, lambda *_: None)
                    rt.executor.submit(lambda: None).result()
                    runs.append(len(model.encode_calls))
                self.assertLessEqual(runs[62 * 20 - 1] - runs[13 * 20], 49 / 1.5 + 2)
                # Someone speaks again, and the next draft comes at once.
                self.assertGreaterEqual(runs[-1] - runs[62 * 20 - 1], 4)

    def test_stop_does_not_wait_for_a_renewal(self):
        rt, _ = self.runtime()
        audio = over(hiss(5, -50), voice(2, -20), silence(1.8))
        sess = cs.CohereSession(session_id=1, room=Room())
        sess.append_f32_bytes(audio.tobytes())
        sess.in_flight, sess.in_flight_samples = True, round(3.7 * SR)
        sess.in_flight_trailing_silence_ms = 1000
        self.assertTrue(rt._can_adopt_inflight_preview(sess, audio, sess.rms_view(), False))
        sess.draft = self.draft(2.2, "Done.")
        self.assertFalse(rt._can_adopt_inflight_preview(sess, audio, sess.rms_view(), False))

    def test_an_offset_and_a_silent_opening_change_nothing(self):
        audio = over(hiss(5, -55), voice(2, -20), silence(0.6))
        audio[:320] = 0
        self.assertInstant(audio)
        self.assertInstant(audio + np.float32(0.02))

    def test_a_sentence_is_frozen_once_the_next_word_is_written(self):
        sentence = [voice(5.2, -20), silence(0.9)]
        click = [soft(0.015, -24, 1000, 6000), silence(0.6)]
        for name, after, frozen in (
            ("more speech", [voice(0.6, -20)], 1),
            ("a click, then silence", click, 0),
            ("a click, then more speech", [*click, voice(0.6, -20)], 1),
        ):
            with self.subTest(name):
                audio = over(hiss(9, -50), *sentence, *after)
                rt, _ = self.runtime()
                for start in range(0, len(audio), 800):
                    block = memoryview(audio[start : start + 800].tobytes())
                    rt.push_audio(1, start, block, False, None)
                    rt.executor.submit(lambda: None).result()
                chunks = rt.sessions[1].frozen_chunks
                self.assertEqual(len(chunks), frozen)
                for chunk in chunks:  # at least 180 ms after the sentence, before the next word
                    self.assertTrue(5.35 <= chunk.end / SR <= len(audio) / SR - 0.6)

    def test_a_sentence_is_frozen_only_if_the_next_draft_continues_it(self):
        for name, text, rest, closed, frozen in (
            ("one word more", "We meet at two. Then", voice(1, -20), False, 1),
            ("only other punctuation", "We meet at two!", voice(1, -20), False, 0),
            ("the sentence was rewritten", "We meet at ten with Bob", voice(1, -20), False, 0),
            ("Stop was pressed", "We meet at two. Then", voice(1, -20), True, 0),
            ("the rest would be skipped as silence", "We meet at two. Then", silence(1), False, 0),
        ):
            with self.subTest(name):
                rt, _ = self.runtime()
                audio = over(hiss(9, -90), voice(5.2, -20), silence(0.9), rest)
                sess = cs.CohereSession(session_id=1, room=Room(), closed=closed)
                sess.append_f32_bytes(audio.tobytes())
                sess.sentence = self.draft(5.5, "We meet at two."), round(5.9 * SR)
                sess.draft = self.draft(len(audio) / SR, text)
                rt._freeze_if_speech_went_on(sess, sess.draft, cs._plain_words(text))
                self.assertEqual([c.text for c in sess.frozen_chunks], ["We meet at two."] * frozen)

    def test_a_sentence_is_not_cut_where_its_draft_heard_a_sound(self):
        rt, _ = self.runtime()
        click = soft(0.02, -30)
        for at, cut in ((None, True), (5.95, False)):
            with self.subTest(click=at):
                audio = over(hiss(9, -70), voice(5.2, -20), silence(1), voice(0.5, -20))
                if at:
                    audio[round(at * SR) :][: len(click)] += click
                sess = cs.CohereSession(session_id=1, room=Room())
                sess.append_f32_bytes(audio.tobytes())
                draft = self.draft(6.1, "We meet at two.", quiet_ms=880)
                self.assertEqual(rt._finished_sentence(sess, draft) is not None, cut)

    def test_a_gap_in_the_audio_forgets_the_sentence(self):
        rt, _ = self.runtime()
        rt.push_audio(1, 0, memoryview(hiss(0.05, -50).tobytes()), False, None)
        rt.sessions[1].sentence = self.draft(0.05, "We meet at two."), 320
        rt.push_audio(1, 1600, memoryview(hiss(0.05, -50).tobytes()), False, None)
        self.assertIsNone(rt.sessions[1].sentence)

    def test_the_room_hardly_depends_on_how_audio_arrives(self):
        audio = over(fan(4, -50), voice(2, -22), silence(0.6))
        floors = []
        for step in (160, 333, 800, len(audio)):
            room = Room()
            for end in [*range(step, len(audio), step), len(audio)]:
                room.push(audio, end)
            floors.append(10 * np.log10(room.floor))
            self.assertIsNone(room.sound_before_stop(audio, round(2.3 * SR)))
            self.assertAlmostEqual(room.quiet_ms(), 600, delta=60)
        self.assertLess(np.ptp(floors, axis=0).max(), 0.5)

    def test_the_off_switch_restores_the_level_rules(self):
        audio = over(hiss(4, -50), voice(2, -26), silence(0.8))
        self.assertInstant(audio)
        with mock.patch.object(cs, "ROOM_ENABLED", False):
            self.assertRefused(audio, Reuse.NOT_SETTLED)

    def test_metrics_stay_48_bytes(self):
        sent = FinalMetrics(decision_code=2, streamed=1, reuse_code=9, over_limit_db=6.4).encode()
        self.assertEqual((len(sent), sent[36:40]), (48, bytes([2, 1, 9, 13])))


if __name__ == "__main__":
    unittest.main()
