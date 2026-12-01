from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import textwrap
from threading import Event, RLock
import time
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nemo_cached_verifier import CachedVerifier, ContinuationDeclined, MAX_ROWS, WIDTH


WORKER = """
    import struct
    import sys

    assert sys.argv[1] == "weights"
    assert sys.argv[2] in ("--cached-hidden", "--cached")
    hidden = sys.argv[2] == "--cached-hidden"
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    out.write(b"N")
    out.flush()
    out.write(b"VR3" if hidden else b"VR2")
    out.flush()
    width = 2688
    for rows, heads, prefix in ((3, 2, 0), (2, 2, 2), (2, 1, 0)):
        assert inp.read(12) == struct.pack("<III", rows, heads, prefix)
        assert inp.read(rows * width * 2) == bytes([rows]) * (rows * width * 2)
        out.write(struct.pack(f"<{heads}I", *range(3, 3 + heads)))
        if hidden:
            out.write(bytes([heads]) * (rows * width * 2))
        out.flush()
"""

FAULT_WORKER = """
    import os
    import signal
    import struct
    import sys
    import time

    mode = sys.argv[1]
    inp = sys.stdin.buffer
    out = sys.stdout.buffer
    if mode == "closed_stdin":
        os.close(inp.fileno())
    out.write(b"NVR3")
    out.flush()
    if mode in ("blocked_write", "closed_stdin"):
        time.sleep(30)
        sys.exit()
    header = inp.read(12)
    if not header:
        sys.exit()
    rows, heads, prefix = struct.unpack("<III", header)
    assert prefix == 0
    remaining = rows * 2688 * 2
    while remaining:
        chunk = inp.read(min(remaining, 1021))
        if not chunk:
            sys.exit()
        assert chunk == b"Q" * len(chunk)
        remaining -= len(chunk)
    if mode == "killed":
        os.kill(os.getpid(), signal.SIGKILL)
    vocab = 131072
    if mode == "short_id":
        out.write(b"\\x00\\x00\\x00")
        sys.exit()
    if mode in ("invalid_id", "max_u32"):
        out.write(struct.pack("<I", vocab if mode == "invalid_id" else 2**32 - 1))
        out.flush()
        time.sleep(30)
        sys.exit()
    ids = (0, vocab - 1) if heads == 2 else (vocab - 1,)
    out.write(struct.pack(f"<{heads}I", *ids))
    out.flush()
    if mode == "blocked_read":
        time.sleep(30)
        sys.exit()
    size = rows * 2688 * 2 if mode != "short_hidden" else 23
    while size:
        chunk = min(size, 777)
        out.write(b"H" * chunk)
        size -= chunk
    out.flush()
"""


class CachedVerifierTests(unittest.TestCase):
    def fault_worker(self, mode):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        program = Path(directory.name) / "worker"
        program.write_text(f"#!{sys.executable}\n" + textwrap.dedent(FAULT_WORKER))
        program.chmod(0o700)
        verifier = CachedVerifier(program, mode, Mock())
        self.addCleanup(verifier.close)
        return verifier

    @staticmethod
    def score(verifier, rows=1, heads=1, timeout=2):
        return verifier.request(time.monotonic() + timeout, rows, heads, 0,
                                b"Q" * (rows * WIDTH * 2), 131072)

    def assert_reaped(self, verifier):
        self.assertTrue(verifier.closed)
        self.assertIsNotNone(verifier.child.returncode)
        self.assertTrue(verifier.child.stdin.closed)
        self.assertTrue(verifier.child.stdout.closed)
        with self.assertRaises(ProcessLookupError):
            os.kill(verifier.child.pid, 0)

    def test_pinned_draft_reads_no_hidden_response_between_native_rounds(self):
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "worker"
            program.write_text(f"#!{sys.executable}\n" + textwrap.dedent(WORKER))
            program.chmod(0o700)
            verifier = CachedVerifier(program, "weights", Mock(), pinned_draft=True)
            try:
                for rows, heads, prefix in ((3, 2, 0), (2, 2, 2), (2, 1, 0)):
                    ids, hidden = verifier.request(time.monotonic() + 2, rows, heads, prefix,
                                                   bytes([rows]) * (rows * WIDTH * 2), 100)
                    self.assertEqual(ids, tuple(range(3, 3 + heads)))
                    self.assertIsNone(hidden)
            finally:
                verifier.close()
            self.assertEqual(verifier.child.returncode, 0)

    def test_transport_keeps_committed_rollback_and_new_recording_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "worker"
            program.write_text(f"#!{sys.executable}\n" + textwrap.dedent(WORKER))
            program.chmod(0o700)
            verifier = CachedVerifier(program, "weights", Mock())
            try:
                for rows, heads, prefix in ((3, 2, 0), (2, 2, 2), (2, 1, 0)):
                    width = rows * WIDTH * 2
                    ids, hidden = verifier.request(time.monotonic() + 2, rows, heads, prefix,
                                                   bytes([rows]) * width, 100)
                    self.assertEqual(ids, tuple(range(3, 3 + heads)))
                    self.assertEqual(hidden, bytes([heads]) * width)
            finally:
                verifier.close()
                verifier.close()
            self.assertEqual(verifier.child.returncode, 0)

    def test_rejects_oversize_before_advancing_remote_state(self):
        verifier = CachedVerifier.__new__(CachedVerifier)
        verifier._write = Mock()
        for rows, heads, prefix in ((2, 3, 0), (2, 2, 511), (2, 2, -1), (0, 1, 0)):
            with self.subTest(rows=rows, heads=heads, prefix=prefix):
                with self.assertRaisesRegex(ContinuationDeclined, "context_limit"):
                    verifier.request(None, rows, heads, prefix, bytes(2 * WIDTH * 2), 100)
        verifier._write.assert_not_called()

    def test_short_reply_or_timeout_cannot_score_a_partial_response(self):
        verifier = CachedVerifier.__new__(CachedVerifier)
        verifier.reader, writer = os.pipe()
        os.set_blocking(verifier.reader, False)
        try:
            os.write(writer, b"N")
            with self.assertRaises(TimeoutError):
                verifier._read(4, time.monotonic() + .025)
        finally:
            os.close(writer)
        try:
            with self.assertRaisesRegex(RuntimeError, "before its reply"):
                verifier._read(4, time.monotonic() + 1)
        finally:
            os.close(verifier.reader)

    def test_out_of_vocabulary_reply_is_rejected_before_using_hidden(self):
        for mode in ("invalid_id", "max_u32"):
            with self.subTest(mode=mode):
                verifier = self.fault_worker(mode)
                with patch.object(verifier, "_read", wraps=verifier._read) as read:
                    with self.assertRaisesRegex(RuntimeError, "invalid native continuation token"):
                        self.score(verifier)
                self.assertEqual([record.args[0] for record in read.call_args_list], [4])
                self.assert_reaped(verifier)

    def test_strided_payload_leaves_worker_ready_for_valid_frame(self):
        verifier = self.fault_worker("complete")
        strided = memoryview(b"Q" * (WIDTH * 4))[::2]
        with self.assertRaisesRegex(ContinuationDeclined, "input_layout"):
            verifier.request(time.monotonic() + 2, 1, 1, 0, strided, 131072)
        self.assertEqual(self.score(verifier), ((131071,), b"H" * (WIDTH * 2)))

    def test_fragmented_maximum_frame_keeps_all_payload_and_boundary_ids(self):
        verifier = self.fault_worker("complete")
        ids, hidden = self.score(verifier, rows=MAX_ROWS, heads=2)
        self.assertEqual(ids, (0, 131071))
        self.assertEqual(hidden, b"H" * (MAX_ROWS * WIDTH * 2))
        verifier.close()
        self.assert_reaped(verifier)

    def test_truncated_worker_replies_retire_transport_and_fresh_worker_can_score(self):
        for mode in ("short_id", "short_hidden"):
            with self.subTest(mode=mode):
                verifier = self.fault_worker(mode)
                with self.assertRaisesRegex(RuntimeError, "ended before its reply"):
                    self.score(verifier)
                self.assert_reaped(verifier)
                with self.assertRaisesRegex(RuntimeError, "worker closed"):
                    self.score(verifier)
        fresh = self.fault_worker("complete")
        self.assertEqual(self.score(fresh), ((131071,), b"H" * (WIDTH * 2)))

    def test_stalled_io_deadlines_reap_child(self):
        for mode, rows, direction in (
            ("blocked_read", 1, "read"),
            ("blocked_write", MAX_ROWS, "write"),
        ):
            with self.subTest(mode=mode):
                verifier = self.fault_worker(mode)
                started = time.monotonic()
                with self.assertRaisesRegex(TimeoutError, direction + " deadline"):
                    self.score(verifier, rows=rows, timeout=.2)
                self.assertLess(time.monotonic() - started, 2)
                self.assert_reaped(verifier)

    def test_worker_closing_stdin_is_reaped_after_broken_pipe(self):
        verifier = self.fault_worker("closed_stdin")
        with self.assertRaises(BrokenPipeError):
            self.score(verifier)
        self.assert_reaped(verifier)

    def test_unexpected_child_death_retires_transport(self):
        verifier = self.fault_worker("killed")
        with self.assertRaisesRegex(RuntimeError, "ended before its reply"):
            self.score(verifier)
        self.assert_reaped(verifier)
        self.assertEqual(verifier.child.returncode, -signal.SIGKILL)

    def test_interrupt_at_payload_boundary_reaps_child(self):
        verifier = self.fault_worker("complete")
        actual_write = verifier._write

        def interrupt_payload(payload, deadline):
            if len(payload) > 12:
                raise KeyboardInterrupt
            return actual_write(payload, deadline)

        with patch.object(verifier, "_write", side_effect=interrupt_payload):
            with self.assertRaises(KeyboardInterrupt):
                self.score(verifier)
        self.assert_reaped(verifier)

    def test_concurrent_wire_request_is_declined_without_disturbing_first(self):
        verifier = self.fault_worker("complete")
        reading = Event()
        resume = Event()
        actual_read = verifier._read

        def pause_reader(size, deadline):
            reading.set()
            if not resume.wait(timeout=2):
                raise AssertionError("reader was never released")
            return actual_read(size, deadline)

        with patch.object(verifier, "_read", side_effect=pause_reader):
            with ThreadPoolExecutor(max_workers=1) as executor:
                first = executor.submit(self.score, verifier, timeout=3)
                try:
                    self.assertTrue(reading.wait(timeout=1))
                    with self.assertRaisesRegex(ContinuationDeclined, "worker_busy"):
                        self.score(verifier)
                finally:
                    resume.set()
                self.assertEqual(first.result(timeout=2), ((131071,), b"H" * (WIDTH * 2)))

    def test_close_hands_reaping_to_background_after_two_bounded_waits(self):
        verifier = CachedVerifier.__new__(CachedVerifier)
        verifier._wire = RLock()
        verifier.closed = False
        verifier.child = Mock()
        verifier.child.wait.side_effect = subprocess.TimeoutExpired("worker", .25)
        with patch("nemo_cached_verifier.Thread") as thread:
            verifier.close()
            verifier.close()
        self.assertEqual(verifier.child.wait.call_args_list, [call(timeout=.25), call(timeout=.25)])
        verifier.child.kill.assert_called_once_with()
        thread.assert_called_once_with(target=verifier.child.wait, daemon=True)
        thread.return_value.start.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
