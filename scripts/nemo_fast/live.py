"""One inference owner. Audio delivery and Stop never wait on a running preview."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
from threading import Event, Lock
from time import perf_counter

from .rolling import Interrupted, PREPARE_MS

log = logging.getLogger(__name__)

FIRST_PREVIEW_MS = 1000


def slot(ms):
    """Latest eligible elapsed boundary. Busy slots are skipped."""
    if ms < FIRST_PREVIEW_MS:
        return PREPARE_MS if ms >= PREPARE_MS else 0
    if ms < 12000:
        return min(10000, ms // 250 * 250)
    return ms // 500 * 500


@dataclass
class Recording:
    rate: int
    pcm: bytearray = field(default_factory=bytearray)
    stop: Event = field(default_factory=Event)
    last: int = 0
    pending: object = None
    # Only the inference owner reads or writes the publication.
    saved: object = None
    earlier_ms: float = 0
    updates: int = 0
    disabled: bool = False


class LiveEngine:
    def __init__(self, load):
        self._lock = Lock()
        self._active = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nemo")
        try:
            self._runtime = self._pool.submit(load).result()
        except BaseException:
            self._pool.shutdown()
            raise

    def warm(self):
        self._pool.submit(self._runtime.warm).result()

    def start(self, sample_rate):
        if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
            raise ValueError("Expected mono PCM16 at 8–192 kHz")
        with self._lock:
            if self._active is not None:
                raise RuntimeError("A recording is already active")
            self._active = Recording(sample_rate)

    def push_audio(self, pcm16_le):
        if len(pcm16_le) % 2:
            raise ValueError("PCM16 chunks must contain whole samples")
        with self._lock:
            r = self._recording()
            r.pcm.extend(pcm16_le)
            elapsed = slot(len(r.pcm) * 500 // r.rate)
            if elapsed <= r.last or r.disabled:
                return
            r.last = elapsed
            if r.pending is not None and not r.pending.done():
                return
            end = (elapsed * r.rate // 1000) * 2
            r.pending = self._pool.submit(self._update, r, bytes(r.pcm[:end]), elapsed)

    def _recording(self):
        if self._active is None:
            raise RuntimeError("No active recording")
        return self._active

    def _update(self, r, pcm, elapsed):
        if r.stop.is_set():
            return
        start = perf_counter()
        try:
            new = self._runtime.update(pcm, r.rate, elapsed, r.saved, r.stop.is_set)
            if new is not None:
                r.saved = new
        except Interrupted:
            pass
        except Exception as exc:
            # Never publish possibly damaged state. The final WAV is always available.
            r.saved = None
            r.disabled = True
            log.warning("Preview disabled for this recording (%s).", type(exc).__name__)
        finally:
            if elapsed != PREPARE_MS:
                r.updates += 1
            r.earlier_ms += (perf_counter() - start) * 1000

    def submit_finish(self, pcm=None, rate=None):
        """Close input immediately. A supplied final waveform is authoritative."""
        start = perf_counter()
        with self._lock:
            r = self._recording()
            self._active = None
            r.stop.set()
            if pcm is None:
                pcm, rate = bytes(r.pcm), r.rate
            reuse = rate == r.rate and pcm.startswith(r.pcm)
            r.pcm.clear()
            return self._pool.submit(self._finish, r, pcm, rate, reuse, start)

    def _finish(self, r, pcm, rate, reuse, start):
        pending = (perf_counter() - start) * 1000
        try:
            result = self._runtime.finish(pcm, rate, r.saved if reuse else None)
            result.stages_ms.update(pending=pending, earlier=r.earlier_ms, updates=r.updates)
            return result
        finally:
            r.saved = None

    def submit_whole(self, pcm, rate):
        return self._pool.submit(self._runtime.finish, pcm, rate, None)

    def finish(self):
        return self.submit_finish().result()

    def cancel(self):
        with self._lock:
            if self._active is not None:
                r, self._active = self._active, None
                r.stop.set()
                r.pcm.clear()
                self._pool.submit(setattr, r, "saved", None)

    def close(self):
        self.cancel()
        self._pool.shutdown()
