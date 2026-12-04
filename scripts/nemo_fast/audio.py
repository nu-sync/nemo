"""Convert captured mono PCM16 to the model's 16 kHz waveform."""

from copy import copy
from functools import lru_cache

MODEL_RATE = 16_000
CAPTURE_RATE = 48_000
DOWNSAMPLE = CAPTURE_RATE // MODEL_RATE


def normalize(pcm):
    import numpy as np

    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    samples *= 1 / 32768
    return samples


@lru_cache(maxsize=1)
def capture_filter():
    from mlx_audio.resample import _polyphase_filter

    _, _, filter_taps = _polyphase_filter(CAPTURE_RATE, MODEL_RATE)
    return filter_taps


class CaptureAudio:
    """Keep the upstream FIR's right context until it arrives or capture ends."""

    def __init__(self, sample_rate, streaming):
        if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
            raise ValueError("Expected mono PCM16 at 8–192 kHz")
        streaming = streaming and sample_rate in (CAPTURE_RATE, MODEL_RATE)
        self.sample_rate = sample_rate
        self.streaming = streaming
        self._parts = []
        self._pending = bytearray()
        self._left_frames = 0
        self.frames = 0
        if streaming and sample_rate == CAPTURE_RATE:
            # Align the full FIR radius to the input decimation phase.
            self._halo = ((len(capture_filter()) // 2 + DOWNSAMPLE - 1)
                          // DOWNSAMPLE * DOWNSAMPLE)

    def fork(self):
        """Share completed float arrays, copying only mutable pending conversion state."""
        other = copy(self)
        other._parts = self._parts.copy()
        other._pending = self._pending.copy()
        return other

    def push(self, pcm):
        if len(pcm) % 2:
            raise ValueError("PCM16 chunks must contain whole samples")
        if not pcm:
            return
        self.frames += len(pcm) // 2
        if not self.streaming:
            self._pending.extend(pcm)
        elif self.sample_rate == MODEL_RATE:
            self._parts.append(normalize(pcm))
        else:
            self._pending.extend(pcm)
            self._convert_ready(final=False)

    def _convert_ready(self, *, final):
        from scipy.signal import resample_poly

        available = len(self._pending) // 2 - self._left_frames
        ready = available if final else (available - self._halo) // DOWNSAMPLE * DOWNSAMPLE
        if ready <= 0:
            return
        segment = normalize(self._pending)
        converted = resample_poly(segment, 1, DOWNSAMPLE, window=capture_filter(), padtype="edge")
        start = self._left_frames // DOWNSAMPLE
        end = start + (ready + DOWNSAMPLE - 1) // DOWNSAMPLE
        self._parts.append(converted[start:end].astype("float32"))
        if not final:
            drop = max(0, self._left_frames + ready - self._halo)
            self._left_frames += ready - drop
            del self._pending[:drop * 2]

    def finish(self):
        import numpy as np
        from mlx_audio.resample import resample_audio_array

        if not self.frames:
            raise ValueError("No audio was captured")
        if not self.streaming:
            return resample_audio_array(normalize(self._pending), self.sample_rate, MODEL_RATE)
        if self.sample_rate == CAPTURE_RATE:
            self._convert_ready(final=True)
        return np.concatenate(self._parts)
