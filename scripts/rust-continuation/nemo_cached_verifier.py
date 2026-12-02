"""Bounded NVR3 transport for the opt-in native target continuation."""

import atexit
import os
from select import select
import struct
import subprocess
from threading import RLock, Thread
import time


WIDTH = 2688
MAX_ROWS = 512
MAX_PASSES = 8


class ContinuationDeclined(ValueError):
    """The request exceeded a deliberate continuation bound."""


class CachedVerifier:
    continuation = True

    def __init__(self, executable, weights, admission, *, pinned_draft=False):
        self.admission = admission
        self.pinned_draft = pinned_draft
        self._wire = RLock()
        flag = "--cached" if pinned_draft else "--cached-hidden"
        greeting = b"NVR2" if pinned_draft else b"NVR3"
        self.child = subprocess.Popen(
            self.command(executable, weights, flag), bufsize=0,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        self.closed = False
        try:
            self.writer, self.reader = self.child.stdin.fileno(), self.child.stdout.fileno()
            os.set_blocking(self.writer, False)
            os.set_blocking(self.reader, False)
            if self._read(4, time.monotonic() + 30) != self.handshake(greeting):
                raise RuntimeError("wrong native continuation protocol")
        except BaseException:
            self.close()
            raise
        atexit.register(self.close, _at_exit=True)

    def command(self, executable, weights, flag):
        return [executable, weights, flag]

    def handshake(self, greeting):
        return greeting

    def request_header(self, rows, heads, prefix):
        return struct.pack("<III", rows, heads, prefix)

    def close(self, *, _at_exit=False):
        with self._wire:
            if self.closed:
                return
            self.closed = True
            if not _at_exit:
                atexit.unregister(self.close)
            self.child.stdin.close()
            self.child.stdout.close()
            try:
                self.child.wait(timeout=.25)
            except subprocess.TimeoutExpired:
                self.child.kill()
                try:
                    self.child.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    if not _at_exit:
                        Thread(target=self.child.wait, daemon=True).start()

    def _remaining(self, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("native continuation deadline")
        return remaining

    def _read(self, size, deadline):
        result = bytearray()
        while len(result) < size:
            if not select([self.reader], [], [], self._remaining(deadline))[0]:
                raise TimeoutError("native continuation read deadline")
            try:
                chunk = os.read(self.reader, size - len(result))
            except BlockingIOError:
                continue
            if not chunk:
                raise RuntimeError("native continuation ended before its reply")
            result.extend(chunk)
        return result

    def _write(self, payload, deadline):
        remaining = memoryview(payload)
        while remaining:
            if not select([], [self.writer], [], self._remaining(deadline))[1]:
                raise TimeoutError("native continuation write deadline")
            try:
                remaining = remaining[os.write(self.writer, remaining):]
            except BlockingIOError:
                continue

    def request(self, deadline, rows, heads, prefix, payload, vocabulary):
        payload = memoryview(payload)
        if (not 0 <= prefix < MAX_ROWS or not 1 <= heads <= rows
                or prefix + rows > MAX_ROWS or payload.nbytes != rows * WIDTH * 2):
            raise ContinuationDeclined("context_limit")
        if not payload.c_contiguous:
            raise ContinuationDeclined("input_layout")
        payload = payload.cast("B")
        header = self.request_header(rows, heads, prefix)
        if not self._wire.acquire(blocking=False):
            raise ContinuationDeclined("worker_busy")
        try:
            if self.closed:
                raise RuntimeError("native continuation worker closed")
            try:
                self._write(header, deadline)
                self._write(payload, deadline)
                ids = struct.unpack(f"<{heads}I", self._read(heads * 4, deadline))
                if any(token >= vocabulary for token in ids):
                    raise RuntimeError("invalid native continuation token")
                return ids, None if self.pinned_draft else self._read(rows * WIDTH * 2, deadline)
            except BaseException:
                # An interrupted frame can leave both the pipe and remote cache out of sync.
                self.close()
                raise
        finally:
            self._wire.release()


class CachedRequest:
    """One full start and at most seven rollback-and-score requests."""

    def __init__(self, verifier, vocab):
        self.verifier = verifier
        self.vocab = vocab
        self.deadline = time.monotonic() + 3
        self.scored = 0
        self.trace = []
        self.pinned_draft = verifier.pinned_draft
        self.last_score_ms = 0.0

    def score_hidden(self, inputs, heads, prefix):
        import mlx.core as mx
        import numpy as np

        if self.scored >= MAX_PASSES:
            raise ContinuationDeclined("pass_limit")
        if (prefix == 0) != (self.scored == 0):
            raise ContinuationDeclined("cache_order")
        batch, rows, width = inputs.shape
        if batch != 1 or width != WIDTH or inputs.dtype != mx.bfloat16:
            raise ContinuationDeclined("input_shape")
        started = time.perf_counter()
        payload = np.ascontiguousarray(inputs.view(mx.uint16)).data
        ids, state = self.verifier.request(self.deadline, rows, heads, prefix, payload, self.vocab)
        self.scored += 1
        hidden = (None if state is None
                  else mx.array(np.frombuffer(state, dtype="<u2").reshape(1, rows, width)).view(mx.bfloat16))
        self.last_score_ms = (time.perf_counter() - started) * 1000
        return ids, hidden

    def record_round(self, offered, accepted, eos):
        row = dict(offered=offered, accepted=accepted, eos=eos, native_score_ipc_ms=self.last_score_ms,
                   target_hidden_source="unused" if self.pinned_draft else "rust")
        self.trace.append(row)

    def record_pinned(self, started, rows):
        self.trace[-1].update(target_hidden_source="mlx", pinned_draft_rows=rows,
                              target_hidden_recompute_ms=(time.perf_counter() - started) * 1000)
