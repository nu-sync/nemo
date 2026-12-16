"""Tell a pause from speech by comparing the sound with the room the microphone stands in.

A fixed level cannot do this. In a noisy room nothing ever falls below it, and in a quiet one a
whisper does. `Room` measures the level of eight pitch bands every 10 ms and remembers how quiet
each band gets. A sound is whatever rises above that in any band. Soft consonants stand out in
the high bands even when a fan is louder than they are.

The caller holds the scheduler lock for `push` and `learn`. Nothing here touches the GPU.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000
HOP = 160  # 10 ms between measurements
WINDOW = 320  # 20 ms per measurement
BAND_EDGES_HZ = (100, 300, 600, 1000, 1600, 2500, 3800, 5500, 7900)
BANDS = len(BAND_EDGES_HZ) - 1


def power(db):
    return 10.0 ** (db / 10.0)


# How far a band must rise above the room to count as a sound, alone and averaged over 60 ms.
# Steady noise reaches 2 to 4 dB less in its loudest 1% of frames. Low bands are narrow, so
# they fluctuate more.
OVER_ROOM = power(np.array([10.5, 9.5, 8.5, 7.5, 6.5, 5.5, 5.0, 4.5])).astype(np.float32)
OVER_ROOM_60MS = power(np.array([6.5, 5.5, 5.0, 4.5, 4.0, 4.0, 4.0, 4.0])).astype(np.float32)
LONG_HOPS = 5  # five 20 ms windows, 10 ms apart, span 60 ms

# How far under the voice a sound may be ignored. A pause ends early, because another preview
# costs little. Reusing a draft at Stop tolerates a little more, such as a breath.
WAKE_BELOW_VOICE = power(-53)
REFUSE_BELOW_VOICE = power(-43)

ROOM_HOPS = 20  # the room is the quietest 200 ms per band
ROOM_MEMORY_HOPS = 1000  # of the last 10 s
ROOM_MARGIN = power(10)  # what is not this far under the voice may be speech, not a room
VOICE_HOPS = 5  # the voice is the loudest level that lasted 60 ms: a click is shorter
VOICE_MEMORY_HOPS = 3000
# It fades by 5 dB per second of sound, so that one loud word stops counting after a while.
VOICE_FADE = power(-0.05 * np.arange(VOICE_MEMORY_HOPS)).astype(np.float32)
UNWRITTEN_HOPS = 16  # the model may not have written the last 160 ms yet
LEARN_HOPS = 40  # 400 ms without a new word are a pause
LEARN_MARGIN = power(20)  # an "um" that the model leaves out is closer to the voice than this
QUIET_SEARCH_HOPS = 100
DIGITAL_SILENCE = power(-130)


def _band_tools() -> tuple[np.ndarray, np.ndarray]:
    hann = np.hanning(WINDOW + 1)[:WINDOW].astype(np.float32)
    bins = np.searchsorted(np.fft.rfftfreq(WINDOW, 1 / SAMPLE_RATE), BAND_EDGES_HZ)
    to_bands = np.zeros((WINDOW // 2 + 1, BANDS), np.float32)
    for band, (low, high) in enumerate(zip(bins[:-1], bins[1:])):
        to_bands[low:high, band] = 2.0 / (WINDOW * float(np.sum(hann**2)))
    return hann, to_bands


_HANN, _TO_BANDS = _band_tools()


def band_power(windows: np.ndarray) -> np.ndarray:
    """Mean square per band, so that a full-scale sine is 0.5."""
    spectrum = np.fft.rfft(windows * _HANN, axis=1)
    return (spectrum.real**2 + spectrum.imag**2) @ _TO_BANDS


def _running_sum(values: np.ndarray, hops: int) -> np.ndarray:
    total = np.cumsum(values, axis=0, dtype=np.float64)
    out = total[hops - 1 :].copy()
    out[1:] -= total[:-hops]
    return out


class Room:
    def __init__(self) -> None:
        self.samples = 0
        self.hops = 0
        # One row per hop. The arrays grow as needed.
        self.power = np.zeros((1024, BANDS), np.float32)
        self.average = np.full((1024, BANDS), np.inf, np.float32)  # of the 200 ms up to here
        self.level = np.zeros(1024, np.float32)  # all bands together
        self.held = np.zeros(1024, np.float32)  # the least of the last 60 ms
        self.started: int | None = None  # some microphones open with digital silence
        self.since = 0  # averages before this hop describe an older room
        self.floor = np.full(BANDS, np.inf, np.float32)
        self.voice = 0.0

    def push(self, audio: np.ndarray, samples: int) -> None:
        """Measure what arrived. `audio[:samples]` is the recording so far."""
        self.samples = samples
        old, hops = self.hops, max(0, (samples - WINDOW) // HOP + 1)
        if hops <= old:
            return
        if hops > len(self.level):
            extra = (0, max(hops, 2 * len(self.level)) - len(self.level))
            self.power = np.pad(self.power, (extra, (0, 0)))
            self.average = np.pad(self.average, (extra, (0, 0)), constant_values=np.inf)
            self.level, self.held = np.pad(self.level, extra), np.pad(self.held, extra)
        self.hops = hops

        new = audio[old * HOP : (hops - 1) * HOP + WINDOW]
        windows = np.lib.stride_tricks.sliding_window_view(new, WINDOW)[::HOP]
        self.power[old:hops] = band_power(windows)
        self.level[old:hops] = self.power[old:hops].sum(axis=1)
        first = max(0, old - VOICE_HOPS + 1)
        if hops - first >= VOICE_HOPS:
            levels = np.lib.stride_tricks.sliding_window_view(self.level[first:hops], VOICE_HOPS)
            self.held[first + VOICE_HOPS - 1 : hops] = levels.min(axis=1)

        if self.started is None:
            heard = np.flatnonzero(self.level[old:hops] > DIGITAL_SILENCE)
            if not heard.size:
                return
            self.started = old + int(heard[0]) + 1
        first = max(self.started, old - ROOM_HOPS + 1)
        if hops - first >= ROOM_HOPS:
            averages = _running_sum(self.power[first:hops], ROOM_HOPS) / ROOM_HOPS
            self.average[first + ROOM_HOPS - 1 : hops] = averages
            self._compare()

    def _compare(self) -> None:
        """Find the room, and then the voice in it."""
        first = min(max(self.since, self.hops - ROOM_MEMORY_HOPS), self.hops - 1)
        self.floor = self.average[first : self.hops].min(axis=0)
        first = max(0, self.hops - VOICE_MEMORY_HOPS)
        sounds = self.level[first : self.hops] > float(self.floor.sum()) * ROOM_MARGIN
        sounds_since = np.cumsum(sounds[::-1])[::-1] - sounds
        self.voice = float((self.held[first : self.hops] * VOICE_FADE[sounds_since]).max())

    def learn(self, begin: int, end: int) -> None:
        """The model heard the samples from `begin` to `end` and wrote no new word for them.

        That makes them the room, even if it got louder, such as when a fan starts.
        """
        first = self._hop_after(begin)
        last = (end - WINDOW) // HOP + 1 - UNWRITTEN_HOPS
        since = first + ROOM_HOPS - 1
        if last - first < LEARN_HOPS or since <= self.since:
            return
        level = float(self.average[since : self.hops].min(axis=0).sum())
        if level * LEARN_MARGIN <= self.voice:
            self.since = since
            self._compare()

    @property
    def known(self) -> bool:
        """Whether there was a pause yet, so that the quietest moment is not speech."""
        return float(self.floor.sum()) * ROOM_MARGIN <= self.voice

    @staticmethod
    def _hop_after(sample: int) -> int:
        """The first measurement that lies mostly after `sample`."""
        return max(0, -(-(sample - HOP) // HOP))

    def _limits(self, below_voice: float) -> tuple[np.ndarray, np.ndarray]:
        least = self.voice * below_voice
        return (
            np.maximum(self.floor * OVER_ROOM, least),
            np.maximum(self.floor * OVER_ROOM_60MS, least) * LONG_HOPS,
        )

    def _sounds(self, first: int, below_voice: float) -> np.ndarray:
        """Which hops from `first` on are sounds."""
        limit, long_limit = self._limits(below_voice)
        sounds = (self.power[first : self.hops] > limit).any(axis=1)
        begin = max(0, first - LONG_HOPS + 1)
        if sounds.size and self.hops - begin >= LONG_HOPS:
            held = _running_sum(self.power[begin : self.hops], LONG_HOPS) > long_limit
            sounds[sounds.size - len(held) :] |= held.any(axis=1)
        return sounds

    def first_sound(self, sample: int, below_voice: float = WAKE_BELOW_VOICE) -> int | None:
        """Where the first sound after `sample` begins."""
        first = self._hop_after(sample)
        sounds = np.flatnonzero(self._sounds(first, below_voice))
        return (first + int(sounds[0])) * HOP if sounds.size else None

    def sounds_ms(self, begin: int, end: int) -> float:
        """How much of the audio between two samples is sound. Zero while the room is unknown."""
        first, last = self._hop_after(begin), (end - WINDOW) // HOP + 1
        if not self.known or last <= first:
            return 0.0
        sounds = self._sounds(first, REFUSE_BELOW_VOICE)[: last - first]
        return int(sounds.sum()) * HOP * 1000 / SAMPLE_RATE

    def quiet_ms(self) -> float:
        """How long it has been quiet now, up to a second. Zero while the room is unknown."""
        if not self.known:
            return 0.0
        first = max(0, self.hops - QUIET_SEARCH_HOPS)
        sounds = np.flatnonzero(self._sounds(first, REFUSE_BELOW_VOICE))
        since = (first + int(sounds[-1])) * HOP + WINDOW - HOP // 2 if sounds.size else first * HOP
        return max(0.0, (self.samples - since) * 1000 / SAMPLE_RATE)

    def sound_before_stop(self, audio: np.ndarray, sample: int) -> int | None:
        """Where the first sound after `sample` begins, up to the very last sample of `audio`."""
        start = self.first_sound(sample, REFUSE_BELOW_VOICE)
        if start is not None:
            return start
        # A window hardly notices its edges. Look at the last 20 ms, and at the last 10 ms
        # followed by their mirror image, which puts the end of the recording in the middle.
        end = audio[self.samples - WINDOW : self.samples]
        mirrored = np.concatenate([end[HOP:], end[: HOP - 1 : -1]])
        heard = band_power(np.stack([end, mirrored])) > self._limits(REFUSE_BELOW_VOICE)[0]
        return self.samples - HOP if heard.any() else None

    def over_limit_db(self, begin: int, end: int) -> float:
        """How far the loudest 20 ms between two samples rise above the limit at Stop."""
        part = self.power[self._hop_after(begin) : max(0, (end - WINDOW) // HOP + 1)]
        limit = self._limits(REFUSE_BELOW_VOICE)[0]
        if not self.known or not part.size or not limit.all():
            return 0.0
        return 10.0 * float(np.log10(max(1.0, float((part / limit).max()))))
