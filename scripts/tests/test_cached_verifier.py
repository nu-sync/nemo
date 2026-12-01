import os
from pathlib import Path
import struct
import sys
import tempfile
import textwrap
import time
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nemo_cached_verifier import CachedVerifier, ContinuationDeclined, WIDTH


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


class CachedVerifierTests(unittest.TestCase):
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
        verifier = CachedVerifier.__new__(CachedVerifier)
        verifier._write = Mock()
        verifier._read = Mock(return_value=struct.pack("<I", 101))
        with self.assertRaisesRegex(RuntimeError, "invalid native continuation token"):
            verifier.request(None, 1, 1, 0, bytes(WIDTH * 2), 100)
        verifier._read.assert_called_once_with(4, None)


if __name__ == "__main__":
    unittest.main()
