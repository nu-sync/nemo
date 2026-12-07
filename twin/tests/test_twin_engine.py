"""Unit tests for the Nemo Twin binary UDS wire protocol."""

from pathlib import Path
import socket
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from twin_engine import protocol


class ProtocolTests(unittest.TestCase):
    def test_crc32_matches_rust_standard_vector(self):
        self.assertEqual(protocol.crc32_bytes(b"123456789"), 0xCBF43926)

    def test_uds_frame_roundtrip(self):
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            m = protocol.FinalMetrics(
                encode_ms=6.5,
                ctc_ms=0.0,
                score_ms=3.8,
                pending_ms=0.4,
                total_engine_ms=10.7,
                preview_work_ms=140.0,
                phys_footprint_mb=4820.5,
                pulse_updates=12,
                commit_updates=10,
                decision_code=int(protocol.Decision.SCORE),
                streamed=1,
                output_tokens=34,
                total_samples_16k=160000,
            )
            payload = protocol.encode_final_text("Move the review to Thursday at three.", m)
            protocol.write_frame(a, protocol.Op.FINAL_TEXT, protocol.FLAG_WANT_DRAFT, 42, payload)
            op, flags, sid, got = protocol.read_frame(b)
            self.assertEqual(op, protocol.Op.FINAL_TEXT)
            self.assertEqual(flags, protocol.FLAG_WANT_DRAFT)
            self.assertEqual(sid, 42)
            self.assertEqual(got, payload)
        finally:
            a.close()
            b.close()


if __name__ == "__main__":
    unittest.main()
