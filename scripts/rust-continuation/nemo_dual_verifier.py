"""Pilot-only mixed access to one native Nemotron scorer process."""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import struct
import sys
import time

from nemo_cached_verifier import CachedVerifier, MAX_ROWS, WIDTH
from nemo_native_verifier import NativeVerifier


HEADER = struct.Struct("<IIIIQ")
PCM_FORMAT = struct.Struct("<4sI4s4sIHHIIHH4sI")


def canonical_samples(wav):
    if not isinstance(wav, bytes) or len(wav) < PCM_FORMAT.size:
        return None
    riff, riff_size, wave, fmt, fmt_size, codec, channels, rate, byte_rate, align, bits, data, bytes_ = (
        PCM_FORMAT.unpack_from(wav)
    )
    if (riff, wave, fmt, fmt_size, codec, channels, rate, byte_rate, align, bits, data) != (
        b"RIFF", b"WAVE", b"fmt ", 16, 1, 1, 48000, 96000, 2, 16, b"data"
    ) or riff_size != len(wav) - 8 or bytes_ != len(wav) - PCM_FORMAT.size or bytes_ % 2 or not bytes_:
        return None
    return (bytes_ // 2 + 2) // 3


def select_mode(wav, sample_count, native_acoustic, hint, qualified_samples):
    if not hint:
        return None, "no_hint"
    samples = canonical_samples(wav)
    if samples is None or sample_count != samples:
        return None, "unsupported_pcm"
    if samples in qualified_samples:
        return ("nvr1", "certified_acoustic") if native_acoustic else (None, "certified_acoustic_unavailable")
    if not native_acoustic and 5 * 16000 <= samples <= 15 * 16000:
        return "nvr3", "canonical_offgrid"
    return None, "unsupported_geometry"


class TerminalView(NativeVerifier):
    """Run the incumbent terminal decode with the shared bounded pipe."""

    def __init__(self, transport):
        self.transport = transport
        self.admission = transport.admission
        self.native_recovery = False
        self.tokens = None

    def score_request(self, rows, heads, payload, *, prefix=0, draft_payload=b""):
        if prefix != 0 or draft_payload:
            raise ValueError("unexpected terminal payload layout")
        return self.transport.terminal_request(rows, heads, payload)

    def decode(self, model, embeddings, hint, limit):
        try:
            result = super().decode(model, embeddings, hint, limit)
        except (OSError, RuntimeError, TypeError, ValueError):
            print("[dual-verifier] fallback mode=nvr1 reason=worker_or_target_error", file=sys.stderr, flush=True)
            return None
        if result is not None:
            print("[dual-verifier] completed mode=nvr1", file=sys.stderr, flush=True)
        return result


class DualVerifier(CachedVerifier):
    def __init__(self, executable, weights, admission, qualified_samples):
        if not qualified_samples:
            raise ValueError("missing authenticated native acoustic shapes")
        self.qualified_samples = frozenset(qualified_samples)
        self.route = ContextVar("nemo_dual_final", default=None)
        self._generation = 0
        self._active = None
        self._started = False
        self._lease_deadline = None
        super().__init__(executable, weights, admission)
        self.terminal = TerminalView(self)
        print(f"[dual-verifier] ready worker_pid={self.child.pid} qualified_samples={len(self.qualified_samples)}",
              file=sys.stderr, flush=True)

    @classmethod
    def from_acoustic(cls, executable, weights, admission, acoustic):
        shapes = Path(acoustic.directory) / "shapes.tsv"
        samples = {int(line.split("\t", 1)[0]) for line in shapes.read_text().splitlines()}
        return cls(executable, weights, admission, samples)

    def command(self, executable, weights, _flag):
        return [executable, weights]

    def handshake(self, _greeting):
        return b"NDB1"

    @contextmanager
    def route_final(self, wav, audio, native_acoustic, hint):
        mode, reason = select_mode(wav, getattr(audio, "size", None), native_acoustic, hint, self.qualified_samples)
        if self.closed:
            mode, reason = None, "worker_closed"
        view = self.terminal if mode == "nvr1" else self if mode == "nvr3" else None
        token = self.route.set(view)
        print(f"[dual-verifier] selected mode={mode or 'mlx'} reason={reason}", file=sys.stderr, flush=True)
        try:
            yield
        finally:
            self.route.reset(token)

    def for_final(self):
        return self.route.get()

    def terminal_request(self, rows, heads, payload):
        payload = memoryview(payload)
        if not 1 <= heads <= rows <= MAX_ROWS or payload.nbytes != rows * WIDTH * 2 or not payload.c_contiguous:
            raise ValueError("invalid terminal score frame")
        if not self._wire.acquire(blocking=False):
            raise RuntimeError("mixed worker busy")
        try:
            if self.closed or self._active is not None:
                raise RuntimeError("mixed worker unavailable for terminal scoring")
            deadline = time.monotonic() + 3
            try:
                self._write(HEADER.pack(1, rows, heads, 0, 0), deadline)
                self._write(payload.cast("B"), deadline)
                return struct.unpack(f"<{heads}I", self._read(heads * 4, deadline))
            except BaseException:
                self.close()
                raise
        finally:
            self._wire.release()

    def request_header(self, rows, heads, prefix):
        starts = prefix == 0
        if self._active is None or (starts and self._started) or (not starts and not self._started):
            raise RuntimeError("invalid native continuation lease or frame sequence")
        self._started = True
        return HEADER.pack(2 if starts else 3, rows, heads, prefix, self._active)

    def _release(self, disposition):
        if not self._started:
            return True
        if self.closed:
            return False
        deadline = min(self._lease_deadline, time.monotonic() + .2)
        try:
            self._write(HEADER.pack(disposition, 0, 0, 0, self._active), deadline)
            if self._read(4, deadline) != b"DONE":
                raise RuntimeError("wrong mixed worker lease acknowledgement")
        except (OSError, RuntimeError):
            self.close()
            print("[dual-verifier] fallback mode=nvr3 reason=lease_release", file=sys.stderr, flush=True)
            return False
        return True

    def run_continuation(self, callback):
        if not self._wire.acquire(blocking=False):
            return None
        try:
            if self.closed or self._active is not None:
                return None
            self._generation += 1
            self._active = self._generation
            self._started = False
            self._lease_deadline = time.monotonic() + 3
            try:
                try:
                    result = callback()
                except BaseException:
                    self._release(6)
                    raise
                if not self._release(5 if result is None else 4):
                    return None
                if result is not None:
                    print("[dual-verifier] completed mode=nvr3", file=sys.stderr, flush=True)
                return result
            finally:
                self._active = None
                self._started = False
                self._lease_deadline = None
        finally:
            self._wire.release()
