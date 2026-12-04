"""One inference owner. Stop queues immediately, then waits behind any running preview."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import logging
import os
from threading import Event, Lock
from time import perf_counter, time_ns

from . import Transcript
from .rolling import Interrupted, PREPARE_MS

log = logging.getLogger(__name__)
stages = logging.getLogger(__name__ + ".stages")
clock_start = perf_counter()


def stage(event, session):
    # StreamHandler flushes every line. A killed helper cannot report timings
    # in response headers, so record each boundary as it happens.
    if stages.isEnabledFor(logging.INFO):
        stages.info(json.dumps(dict(event=event, session=session, helper_pid=os.getpid(),
                                    unix_ms=time_ns() // 1_000_000,
                                    monotonic_ms=(perf_counter() - clock_start) * 1000)))

FIRST_PREVIEW_MS = 1000
WINDOW_SECONDS = 100
QUIET_REFRESH_SECONDS = 2


def quiet_cut(pcm, rate, start_ms, end_ms):
    """Pick a low-energy boundary using 200 ms around each candidate."""
    samples = memoryview(pcm).cast("h")  # PCM16 little endian on Apple silicon
    radius = rate // 10
    def energy(ms):
        center = ms * rate // 1000
        return sum(v * v for v in samples[center-radius:center+radius:max(1, rate // 2000)])
    ms = min(range(start_ms, end_ms + 1, 250), key=energy)
    return (ms * rate // 1000) * 2


def joined(parts, tail):
    if not parts:
        return tail
    all_parts = [*parts, tail]
    return Transcript(" ".join(p.text for p in all_parts if p.text),
                      tuple(t for p in all_parts for t in p.tokens),
                      dict(tail.stages_ms), tail.mode, "segmented")


def slot(ms):
    """Latest eligible elapsed boundary. Busy slots are skipped."""
    if ms < FIRST_PREVIEW_MS:
        return PREPARE_MS if ms >= PREPARE_MS else 0
    if ms < 12000:
        return min(10000, ms // 250 * 250)
    return ms // 500 * 500


class SpeechActivity:
    """Gate speculative work only. Every sample still reaches Stop."""

    def __init__(self, rate):
        self.window = max(1, rate // 50)
        self.scanned = 0
        self.levels = deque(maxlen=50)
        self.last_voice = None
        self.rate = rate
        self.asleep = False

    def observe(self, pcm):
        # Fixed 20 ms windows make the result independent of transport chunking.
        # Sample at about 4 kHz for a cheap level estimate on the audio receiver.
        samples = memoryview(pcm).cast("h")
        while self.scanned + self.window <= len(samples):
            end = self.scanned + self.window
            block = samples[self.scanned:end:max(1, self.rate // 4000)]
            power = sum(x * x for x in block) / len(block)
            self.levels.append(power)
            # Adapt to steady room noise. Err toward extra previews on loud input.
            floor = min(self.levels) if len(self.levels) == 50 else 0
            active = self.last_voice is not None and end - self.last_voice < self.rate // 5
            threshold = max(16 ** 2, min(750 ** 2, floor * (3 if active else 6)))
            if power >= threshold:
                self.last_voice = end
            self.scanned = end

    def settled(self, previous_end):
        # Allow a trailing preview with at least 350 ms of right context.
        return self.last_voice is None or previous_end >= self.last_voice + self.rate * 35 // 100


@dataclass
class Recording:
    rate: int
    session: int | None = None
    observed: bool = False
    pcm: bytearray = field(default_factory=bytearray)
    stop: Event = field(default_factory=Event)
    last: int = 0
    pending: object = None
    # Only the inference owner reads or writes the publication.
    saved: object = None
    earlier_ms: float = 0
    updates: int = 0
    disabled: bool = False
    show_draft: bool = False
    draft: str = ""
    gate: SpeechActivity | None = None
    visible_work: bool = False
    submitted_end: int = 0
    offset: int = 0
    completed: list = field(default_factory=list)

    def request_stop(self):
        if self.pending is not None and not self.pending.done():
            stage("preview_stop_requested", self.session)
        self.stop.set()

    def stopped(self):
        # Only the inference worker calls this checkpoint.
        if not self.stop.is_set():
            return False
        if not self.observed:
            self.observed = True
            stage("preview_stop_observed", self.session)
        return True


class LiveEngine:
    def __init__(self, load):
        self.quiet_previews = False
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

    def start(self, sample_rate, *, show_draft=False, session=None):
        if type(sample_rate) is not int or not 8000 <= sample_rate <= 192000:
            raise ValueError("Expected mono PCM16 at 8–192 kHz")
        with self._lock:
            if self._active is not None:
                raise RuntimeError("A recording is already active")
            gate = SpeechActivity(sample_rate) if self.quiet_previews else None
            self._active = Recording(sample_rate, show_draft=show_draft, session=session, gate=gate)

    def draft(self):
        # Only immutable text crosses the worker boundary. Never wait for inference.
        with self._lock:
            r = self._recording()
            return r.draft, r.visible_work and r.pending is not None and not r.pending.done()

    def push_audio(self, pcm16_le):
        if len(pcm16_le) % 2:
            raise ValueError("PCM16 chunks must contain whole samples")
        with self._lock:
            r = self._recording()
            r.pcm.extend(pcm16_le)
            if r.disabled:
                return
            ms = (len(r.pcm) - r.offset) * 500 // r.rate
            elapsed = slot(ms)
            maintenance = convert_only = False
            if r.gate is not None:
                r.gate.observe(r.pcm)
                if ms >= WINDOW_SECONDS * 1000:
                    # Bound long recordings even if an entire window is quiet.
                    maintenance = r.gate.settled(r.submitted_end)
                elif r.gate.settled(r.submitted_end):
                    r.gate.asleep = True
                    # Refresh the acoustic prefix occasionally after speech. The
                    # cheaper conversion steps in between also stay off the UI.
                    refresh = (r.gate.last_voice is not None and
                               len(r.pcm) // 2 - r.submitted_end >= QUIET_REFRESH_SECONDS * r.rate)
                    elapsed = ms if refresh else ms // 500 * 500
                    convert_only = not refresh and elapsed > PREPARE_MS
                    maintenance = True
                elif r.gate.asleep and ms >= FIRST_PREVIEW_MS:
                    # Resume on the next chunk, including the gap between 10 and 12 s.
                    elapsed = ms
                elif 10000 < ms < 12000 and r.gate.settled(len(r.pcm) // 2):
                    # Finish the trailing draft now. Waiting for the 12 s slot
                    # would restart the spinner well into an otherwise quiet pause.
                    elapsed = ms
                elif 10000 < ms < 12000 and r.last > 10000:
                    # Keep following resumed speech until the regular cadence returns.
                    elapsed = ms // 500 * 500
            if elapsed <= r.last:
                return
            if r.pending is not None and not r.pending.done():
                if r.gate is None or not r.gate.asleep:
                    r.last = elapsed
                return
            r.last = elapsed
            end = r.offset + (elapsed * r.rate // 1000) * 2
            r.visible_work = r.gate is None or (elapsed != PREPARE_MS and not maintenance)
            if not convert_only and elapsed != PREPARE_MS:
                r.submitted_end = end // 2
                if r.gate is not None:
                    r.gate.asleep = maintenance
            r.pending = self._pool.submit(self._update, r, bytes(memoryview(r.pcm)[r.offset:end]), elapsed, convert_only)

    def _recording(self):
        if self._active is None:
            raise RuntimeError("No active recording")
        return self._active

    def _segment(self, pcm, rate, saved=None):
        result = self._runtime.finish(pcm, rate, saved)
        # The decoder stops at 512 tokens. Retry smaller windows instead of
        # silently treating an exhausted token budget as the end of speech.
        if len(result.tokens) >= 512 and len(pcm) >= rate * 4:
            middle = len(pcm) * 250 // rate
            cut = quiet_cut(pcm, rate, middle - 250, middle + 250)
            return joined([self._segment(pcm[:cut], rate)], self._segment(pcm[cut:], rate))
        return result

    def _complete(self, pcm, rate, saved=None, completed=()):
        # Whole-WAV fallback and a Stop racing rollover use the same boundaries.
        parts = list(completed)
        while len(pcm) >= WINDOW_SECONDS * rate * 2:
            cut = quiet_cut(pcm, rate, 75_000, 90_000)
            parts.append(self._segment(pcm[:cut], rate))
            pcm, saved = pcm[cut:], None
        return joined(parts, self._segment(pcm, rate, saved))

    def _update(self, r, pcm, elapsed, convert_only):
        if r.stopped():
            stage("preview_skipped", r.session)
            return
        start = perf_counter()
        stage("preview_started", r.session)
        try:
            if convert_only:
                r.saved = self._runtime.prepare(pcm, r.rate, r.saved)
                return
            # Bound model context even during very long dictation. Keep original
            # PCM for the exact prefix check against the authoritative Stop WAV.
            while len(pcm) >= WINDOW_SECONDS * r.rate * 2:
                cut = quiet_cut(pcm, r.rate, 75_000, 90_000)
                completed = self._segment(pcm[:cut], r.rate)
                pcm = pcm[cut:]
                elapsed = len(pcm) * 500 // r.rate
                with self._lock:
                    r.completed.append(completed)
                    r.offset += cut
                    r.saved = None
                    r.last = slot(elapsed)
                if r.stopped():
                    return
            new = self._runtime.update(pcm, r.rate, elapsed, r.saved, r.stopped)
            if new is not None:
                r.saved = new
                if r.show_draft and r.visible_work and not r.stopped():
                    try:
                        tail = self._runtime.draft(new)
                        text = " ".join([p.text for p in r.completed] + [tail]).strip()
                    except Exception:
                        # A cosmetic failure must never invalidate the final proposal.
                        text = ""
                    with self._lock:
                        if self._active is r:
                            r.draft = text
        except Interrupted:
            pass
        except Exception as exc:
            # Never publish possibly damaged state. The final WAV is always available.
            r.saved = None
            with self._lock:
                r.disabled = True
                r.draft = ""
            log.warning("Preview disabled for this recording (%s).", type(exc).__name__)
        finally:
            stage("preview_exited", r.session)
            if elapsed != PREPARE_MS and not convert_only:
                r.updates += 1
            r.earlier_ms += (perf_counter() - start) * 1000

    def submit_finish(self, pcm=None, rate=None):
        """Close input immediately. A supplied final waveform is authoritative."""
        start = perf_counter()
        with self._lock:
            r = self._recording()
            self._active = None
            r.request_stop()
            if pcm is None:
                pcm, rate = bytes(r.pcm), r.rate
            reuse = rate == r.rate and pcm.startswith(r.pcm)
            r.pcm.clear()
            return self._queue_final(r.session, self._finish, r, pcm, rate, reuse, start)

    def _finish(self, r, pcm, rate, reuse, start):
        pending = (perf_counter() - start) * 1000
        try:
            if reuse:
                result = self._complete(pcm[r.offset:], rate, r.saved, r.completed)
            else:
                result = self._complete(pcm, rate)
            result.stages_ms.update(pending=pending, earlier=r.earlier_ms, updates=r.updates)
            return result
        finally:
            r.saved = None

    def _queue_final(self, session, run, *args):
        def final():
            stage("final_started", session)
            try:
                result = run(*args)
            except Exception:
                stage("final_failed", session)
                raise
            stage("final_finished", session)
            return result

        stage("final_queued", session)
        return self._pool.submit(final)

    def submit_whole(self, pcm, rate, *, session=None):
        return self._queue_final(session, self._complete, pcm, rate)

    def finish(self):
        return self.submit_finish().result()

    def cancel(self):
        with self._lock:
            if self._active is not None:
                r, self._active = self._active, None
                r.request_stop()
                r.pcm.clear()
                self._pool.submit(setattr, r, "saved", None)

    def close(self):
        self.cancel()
        self._pool.shutdown()
