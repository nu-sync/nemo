"""Unit tests for the multi-client NTM2 Unix domain socket server."""

from __future__ import annotations

import os
from pathlib import Path
import socket
import stat
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nemo_engine import protocol, server


def _pack_audio_chunk(offset: int, samples: list[float]) -> bytes:
    return struct.pack("<Q", offset) + struct.pack(f"<{len(samples)}f", *samples)


def _pack_stop_tail(total_samples: int, crc: int, tail_samples: list[float]) -> bytes:
    return struct.pack("<QI", total_samples, crc) + struct.pack(
        f"<{len(tail_samples)}f", *tail_samples
    )


def _decode_final_text_payload(payload: memoryview) -> str:
    (text_len,) = struct.unpack_from("<I", payload, 0)
    return bytes(payload[4 : 4 + text_len]).decode("utf-8")


def _decode_draft_payload(payload: memoryview) -> tuple[int, str]:
    (rev,) = struct.unpack_from("<I", payload, 0)
    return rev, bytes(payload[4:]).decode("utf-8")


class FakeRuntime:
    """Thread-safe stub runtime that records active sessions and emits drafts/finals."""

    def __init__(self, *, finish_delay_s: float = 0.0) -> None:
        self.lock = threading.Lock()
        self.sessions: dict[int, bytearray] = {}
        self.canceled: list[int] = []
        self.cancel_all_calls = 0
        self.finish_delay_s = finish_delay_s
        self.concurrent_calls = 0
        self.max_concurrent_calls = 0

    def _enter_call(self) -> None:
        with self.lock:
            self.concurrent_calls += 1
            if self.concurrent_calls > self.max_concurrent_calls:
                self.max_concurrent_calls = self.concurrent_calls

    def _leave_call(self) -> None:
        with self.lock:
            self.concurrent_calls -= 1

    def push_audio(
        self,
        session_id: int,
        sample_offset: int,
        f32_bytes: memoryview,
        want_draft: bool,
        draft_cb,
        *,
        clean_mode: bool = False,
    ) -> None:
        self._enter_call()
        try:
            with self.lock:
                buf = self.sessions.setdefault(session_id, bytearray())
                buf.extend(f32_bytes)
                n_samples = len(buf) // 4
            if want_draft and draft_cb is not None:
                draft_cb(session_id, 1, f"draft:{n_samples}")
        finally:
            self._leave_call()

    def finish_tail(
        self,
        session_id: int,
        total_samples: int,
        expected_crc: int,
        tail_bytes: memoryview,
        *,
        clean_mode: bool = False,
    ) -> tuple[str | None, protocol.FinalMetrics | None]:
        self._enter_call()
        try:
            if self.finish_delay_s > 0:
                time.sleep(self.finish_delay_s)
            with self.lock:
                buf = self.sessions.get(session_id)
                if buf is None:
                    buf = bytearray()
                buf.extend(tail_bytes)
                if len(buf) // 4 != total_samples or protocol.crc32_bytes(buf) != expected_crc:
                    return None, None
                self.sessions.pop(session_id, None)
                text = f"final:{total_samples}:{'clean' if clean_mode else 'raw'}"
                metrics = protocol.FinalMetrics(total_samples_16k=total_samples)
                return text, metrics
        finally:
            self._leave_call()

    def finish_full(
        self,
        session_id: int,
        total_samples: int,
        expected_crc: int,
        full_bytes: memoryview,
        *,
        clean_mode: bool = False,
    ) -> tuple[str, protocol.FinalMetrics]:
        self._enter_call()
        try:
            if len(full_bytes) // 4 != total_samples or protocol.crc32_bytes(full_bytes) != expected_crc:
                raise ValueError("FullAudio CRC or length mismatch")
            with self.lock:
                self.sessions.pop(session_id, None)
            return (
                f"full:{total_samples}:{'clean' if clean_mode else 'raw'}",
                protocol.FinalMetrics(total_samples_16k=total_samples),
            )
        finally:
            self._leave_call()

    def cancel(self, session_id: int) -> None:
        self._enter_call()
        try:
            with self.lock:
                self.sessions.pop(session_id, None)
                self.canceled.append(session_id)
        finally:
            self._leave_call()

    def cancel_all(self) -> None:
        with self.lock:
            self.sessions.clear()
            self.cancel_all_calls += 1


class MultiClientServerTests(unittest.TestCase):
    def _start_server(
        self,
        runtime: FakeRuntime,
        owner_sock: Path,
        shared_sock: Path | None = None,
    ) -> tuple[threading.Thread, threading.Event]:
        ready = threading.Event()
        stop = threading.Event()
        thread = threading.Thread(
            target=server.serve_runtime,
            args=(runtime, owner_sock),
            kwargs={
                "shared_sock_path": shared_sock,
                "install_signals": False,
                "emit_ready": False,
                "ready_event": ready,
                "stop_event": stop,
            },
            daemon=True,
        )
        thread.start()
        self.assertTrue(ready.wait(timeout=3.0), "server did not become ready")
        return thread, stop

    def _connect(self, path: Path) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(3.0)
        sock.connect(str(path))
        return sock

    def test_concurrent_idle_owner_and_shared_client_session(self):
        with tempfile.TemporaryDirectory(prefix="nemo-srv-") as tmp:
            root = Path(tmp)
            owner_sock = root / "owner.sock"
            shared_sock = root / "shared" / "engine.sock"
            runtime = FakeRuntime()
            thread, stop = self._start_server(runtime, owner_sock, shared_sock)
            try:
                client_a = self._connect(owner_sock)
                client_b = self._connect(shared_sock)
                try:
                    # Client A connects and stays idle (like Nemo.app).
                    protocol.write_frame(client_a, protocol.Op.PING, 0, 0)
                    self.assertEqual(protocol.read_frame(client_a)[:3], (protocol.Op.ACK, 0, 0))

                    # Client B pings, streams audio with drafts, and finalizes while A stays connected.
                    protocol.write_frame(client_b, protocol.Op.PING, 0, 9)
                    self.assertEqual(protocol.read_frame(client_b)[:3], (protocol.Op.ACK, 0, 9))

                    chunk = [0.1, 0.2, 0.3, 0.4]
                    chunk_bytes = struct.pack("<4f", *chunk)
                    crc = protocol.crc32_bytes(chunk_bytes)

                    protocol.write_frame(
                        client_b,
                        protocol.Op.AUDIO_16K,
                        protocol.FLAG_WANT_DRAFT | protocol.FLAG_CLEAN_MODE,
                        1,
                        _pack_audio_chunk(0, chunk),
                    )
                    op, _flags, sid, payload = protocol.read_frame(client_b)
                    self.assertEqual(op, protocol.Op.DRAFT_EVENT)
                    self.assertEqual(sid, 1)
                    self.assertEqual(_decode_draft_payload(payload), (1, "draft:4"))

                    protocol.write_frame(
                        client_b,
                        protocol.Op.STOP_TAIL,
                        protocol.FLAG_CLEAN_MODE,
                        1,
                        _pack_stop_tail(4, crc, []),
                    )
                    op, _flags, sid, payload = protocol.read_frame(client_b)
                    self.assertEqual(op, protocol.Op.FINAL_TEXT)
                    self.assertEqual(sid, 1)
                    self.assertEqual(_decode_final_text_payload(payload), "final:4:clean")

                    # Client A is completely unblocked and can run its own session with sid=1.
                    protocol.write_frame(
                        client_a,
                        protocol.Op.AUDIO_16K,
                        protocol.FLAG_WANT_DRAFT,
                        1,
                        _pack_audio_chunk(0, chunk),
                    )
                    op, _flags, sid, payload = protocol.read_frame(client_a)
                    self.assertEqual(op, protocol.Op.DRAFT_EVENT)
                    self.assertEqual(sid, 1)

                    protocol.write_frame(
                        client_a,
                        protocol.Op.STOP_TAIL,
                        0,
                        1,
                        _pack_stop_tail(4, crc, []),
                    )
                    op, _flags, sid, payload = protocol.read_frame(client_a)
                    self.assertEqual(op, protocol.Op.FINAL_TEXT)
                    self.assertEqual(sid, 1)
                    self.assertEqual(_decode_final_text_payload(payload), "final:4:raw")
                finally:
                    client_a.close()
                    client_b.close()
            finally:
                stop.set()
                thread.join(timeout=3.0)

    def test_client_b_disconnect_cleanup_preserves_client_a(self):
        with tempfile.TemporaryDirectory(prefix="nemo-srv-") as tmp:
            root = Path(tmp)
            owner_sock = root / "owner.sock"
            shared_sock = root / "shared" / "engine.sock"
            runtime = FakeRuntime()
            thread, stop = self._start_server(runtime, owner_sock, shared_sock)
            try:
                client_a = self._connect(owner_sock)
                client_b = self._connect(shared_sock)
                try:
                    # Client B starts streaming then disconnects abruptly.
                    chunk = [0.25, -0.25]
                    chunk_bytes = struct.pack("<2f", *chunk)
                    crc = protocol.crc32_bytes(chunk_bytes)

                    protocol.write_frame(
                        client_b,
                        protocol.Op.AUDIO_16K,
                        protocol.FLAG_WANT_DRAFT,
                        1,
                        _pack_audio_chunk(0, chunk),
                    )
                    op, _flags, sid, _payload = protocol.read_frame(client_b)
                    self.assertEqual((op, sid), (protocol.Op.DRAFT_EVENT, 1))
                    client_b.close()

                    # Wait briefly for server worker thread to observe EOF and release B's session.
                    deadline = time.monotonic() + 2.0
                    while not runtime.canceled and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertEqual(len(runtime.canceled), 1)
                    self.assertEqual(runtime.cancel_all_calls, 0)

                    # Client A starts its own active session; a new idle client C connects & disconnects.
                    protocol.write_frame(
                        client_a,
                        protocol.Op.AUDIO_16K,
                        0,
                        1,
                        _pack_audio_chunk(0, chunk),
                    )
                    client_c = self._connect(shared_sock)
                    protocol.write_frame(client_c, protocol.Op.PING, 0, 7)
                    self.assertEqual(protocol.read_frame(client_c)[:3], (protocol.Op.ACK, 0, 7))
                    client_c.close()
                    time.sleep(0.05)

                    # Client A's active session must NOT have been canceled by C's disconnect.
                    protocol.write_frame(
                        client_a,
                        protocol.Op.STOP_TAIL,
                        0,
                        1,
                        _pack_stop_tail(2, crc, []),
                    )
                    op, _flags, sid, payload = protocol.read_frame(client_a)
                    self.assertEqual(op, protocol.Op.FINAL_TEXT)
                    self.assertEqual(sid, 1)
                    self.assertEqual(_decode_final_text_payload(payload), "final:2:raw")
                finally:
                    client_a.close()
                    client_b.close()
            finally:
                stop.set()
                thread.join(timeout=3.0)

    def test_concurrent_session_collision_returns_engine_busy_while_ping_succeeds(self):
        with tempfile.TemporaryDirectory(prefix="nemo-srv-") as tmp:
            root = Path(tmp)
            owner_sock = root / "owner.sock"
            shared_sock = root / "shared" / "engine.sock"
            runtime = FakeRuntime()
            thread, stop = self._start_server(runtime, owner_sock, shared_sock)
            try:
                client_a = self._connect(owner_sock)
                client_b = self._connect(shared_sock)
                try:
                    chunk = [0.5, 0.5]
                    chunk_bytes = struct.pack("<2f", *chunk)
                    crc = protocol.crc32_bytes(chunk_bytes)

                    # Client A starts active session sid=1.
                    protocol.write_frame(
                        client_a,
                        protocol.Op.AUDIO_16K,
                        protocol.FLAG_WANT_DRAFT,
                        1,
                        _pack_audio_chunk(0, chunk),
                    )
                    self.assertEqual(protocol.read_frame(client_a)[0], protocol.Op.DRAFT_EVENT)

                    # Client B's PING succeeds immediately.
                    protocol.write_frame(client_b, protocol.Op.PING, 0, 42)
                    self.assertEqual(protocol.read_frame(client_b)[:3], (protocol.Op.ACK, 0, 42))

                    # Client B's AUDIO_16K, STOP_TAIL, FULL_AUDIO all return clean Op.ERROR("engine_busy").
                    protocol.write_frame(
                        client_b,
                        protocol.Op.AUDIO_16K,
                        0,
                        1,
                        _pack_audio_chunk(0, chunk),
                    )
                    op, _flags, sid, payload = protocol.read_frame(client_b)
                    self.assertEqual((op, sid, bytes(payload)), (protocol.Op.ERROR, 1, b"engine_busy"))

                    protocol.write_frame(
                        client_b,
                        protocol.Op.STOP_TAIL,
                        0,
                        1,
                        _pack_stop_tail(2, crc, chunk),
                    )
                    op, _flags, sid, payload = protocol.read_frame(client_b)
                    self.assertEqual((op, sid, bytes(payload)), (protocol.Op.ERROR, 1, b"engine_busy"))

                    protocol.write_frame(
                        client_b,
                        protocol.Op.FULL_AUDIO,
                        0,
                        1,
                        _pack_stop_tail(2, crc, chunk),
                    )
                    op, _flags, sid, payload = protocol.read_frame(client_b)
                    self.assertEqual((op, sid, bytes(payload)), (protocol.Op.ERROR, 1, b"engine_busy"))

                    # Client B sending CANCEL for sid=1 must not cancel Client A's session.
                    protocol.write_frame(client_b, protocol.Op.CANCEL, 0, 1)
                    self.assertEqual(protocol.read_frame(client_b)[:3], (protocol.Op.ACK, 0, 1))
                    self.assertEqual(runtime.canceled, [])

                    # Client A finishes cleanly.
                    protocol.write_frame(
                        client_a,
                        protocol.Op.STOP_TAIL,
                        0,
                        1,
                        _pack_stop_tail(2, crc, []),
                    )
                    op, _flags, sid, payload = protocol.read_frame(client_a)
                    self.assertEqual(op, protocol.Op.FINAL_TEXT)
                    self.assertEqual(_decode_final_text_payload(payload), "final:2:raw")

                    # Now Client B can run its own session cleanly.
                    protocol.write_frame(
                        client_b,
                        protocol.Op.FULL_AUDIO,
                        protocol.FLAG_CLEAN_MODE,
                        1,
                        _pack_stop_tail(2, crc, chunk),
                    )
                    op, _flags, sid, payload = protocol.read_frame(client_b)
                    self.assertEqual(op, protocol.Op.FINAL_TEXT)
                    self.assertEqual(_decode_final_text_payload(payload), "full:2:clean")
                finally:
                    client_a.close()
                    client_b.close()
            finally:
                stop.set()
                thread.join(timeout=3.0)

    def test_unload_guard_and_stable_socket_permissions_and_cleanup(self):
        with tempfile.TemporaryDirectory(prefix="nemo-srv-") as tmp:
            root = Path(tmp)
            owner_sock = root / "owner.sock"
            shared_dir = root / "data"
            shared_dir.mkdir(mode=0o755)
            shared_sock = shared_dir / "engine.sock"

            # Pre-populate stale files at both socket paths to test stale cleanup.
            owner_sock.write_text("stale-owner", encoding="utf-8")
            shared_sock.write_text("stale-shared", encoding="utf-8")

            runtime = FakeRuntime()
            thread, _stop = self._start_server(runtime, owner_sock, shared_sock)
            try:
                self.assertEqual(stat.S_IMODE(owner_sock.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(shared_sock.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(shared_dir.stat().st_mode), 0o700)

                owner = self._connect(owner_sock)
                external = self._connect(shared_sock)
                try:
                    # External client cannot unload the engine.
                    protocol.write_frame(external, protocol.Op.UNLOAD, 0, 5)
                    op, _flags, sid, payload = protocol.read_frame(external)
                    self.assertEqual(
                        (op, sid, bytes(payload)), (protocol.Op.ERROR, 5, b"unload_forbidden")
                    )

                    # Server is still healthy for both clients.
                    protocol.write_frame(external, protocol.Op.PING, 0, 6)
                    self.assertEqual(protocol.read_frame(external)[:3], (protocol.Op.ACK, 0, 6))
                    protocol.write_frame(owner, protocol.Op.PING, 0, 7)
                    self.assertEqual(protocol.read_frame(owner)[:3], (protocol.Op.ACK, 0, 7))

                    # Owner client CAN unload the engine cleanly.
                    protocol.write_frame(owner, protocol.Op.UNLOAD, 0, 8)
                    self.assertEqual(protocol.read_frame(owner)[:3], (protocol.Op.ACK, 0, 8))
                finally:
                    owner.close()
                    external.close()
            finally:
                thread.join(timeout=3.0)

            self.assertFalse(thread.is_alive())
            self.assertFalse(owner_sock.exists())
            self.assertFalse(shared_sock.exists())

    def test_need_full_holds_session_until_full_audio(self):
        with tempfile.TemporaryDirectory(prefix="nemo-srv-") as tmp:
            root = Path(tmp)
            owner_sock = root / "owner.sock"
            shared_sock = root / "shared" / "engine.sock"
            runtime = FakeRuntime()
            thread, stop = self._start_server(runtime, owner_sock, shared_sock)
            try:
                client_a = self._connect(owner_sock)
                client_b = self._connect(shared_sock)
                try:
                    chunk = [0.2, 0.3]
                    chunk_bytes = struct.pack("<2f", *chunk)
                    crc = protocol.crc32_bytes(chunk_bytes)

                    protocol.write_frame(
                        client_a,
                        protocol.Op.AUDIO_16K,
                        0,
                        3,
                        _pack_audio_chunk(0, chunk),
                    )
                    # Wrong CRC triggers NEED_FULL.
                    protocol.write_frame(
                        client_a,
                        protocol.Op.STOP_TAIL,
                        0,
                        3,
                        _pack_stop_tail(2, crc ^ 0xFFFF, []),
                    )
                    self.assertEqual(protocol.read_frame(client_a)[:3], (protocol.Op.NEED_FULL, 0, 3))

                    # Client B sees engine_busy until Client A sends FULL_AUDIO.
                    protocol.write_frame(
                        client_b,
                        protocol.Op.AUDIO_16K,
                        0,
                        3,
                        _pack_audio_chunk(0, chunk),
                    )
                    op, _flags, sid, payload = protocol.read_frame(client_b)
                    self.assertEqual((op, sid, bytes(payload)), (protocol.Op.ERROR, 3, b"engine_busy"))

                    # Client A completes with FULL_AUDIO.
                    protocol.write_frame(
                        client_a,
                        protocol.Op.FULL_AUDIO,
                        0,
                        3,
                        _pack_stop_tail(2, crc, chunk),
                    )
                    op, _flags, sid, payload = protocol.read_frame(client_a)
                    self.assertEqual(op, protocol.Op.FINAL_TEXT)
                    self.assertEqual(_decode_final_text_payload(payload), "full:2:raw")
                finally:
                    client_a.close()
                    client_b.close()
            finally:
                stop.set()
                thread.join(timeout=3.0)

    def test_ping_succeeds_immediately_during_gpu_finalization(self):
        with tempfile.TemporaryDirectory(prefix="nemo-srv-") as tmp:
            root = Path(tmp)
            owner_sock = root / "owner.sock"
            shared_sock = root / "shared" / "engine.sock"
            runtime = FakeRuntime(finish_delay_s=0.25)
            thread, stop = self._start_server(runtime, owner_sock, shared_sock)
            try:
                client_a = self._connect(owner_sock)
                client_b = self._connect(shared_sock)
                try:
                    chunk = [0.1, 0.2]
                    chunk_bytes = struct.pack("<2f", *chunk)
                    crc = protocol.crc32_bytes(chunk_bytes)

                    # Start a slow STOP_TAIL on client A in a background thread.
                    final_res: list[tuple] = []

                    def finish_a():
                        protocol.write_frame(
                            client_a,
                            protocol.Op.STOP_TAIL,
                            0,
                            1,
                            _pack_stop_tail(2, crc, chunk),
                        )
                        final_res.append(protocol.read_frame(client_a))

                    t = threading.Thread(target=finish_a)
                    t.start()
                    time.sleep(0.03)

                    # PING on client B must return immediately (<0.15s) while A is inside finish_tail.
                    t0 = time.monotonic()
                    protocol.write_frame(client_b, protocol.Op.PING, 0, 99)
                    self.assertEqual(protocol.read_frame(client_b)[:3], (protocol.Op.ACK, 0, 99))
                    elapsed = time.monotonic() - t0
                    self.assertLess(elapsed, 0.15)

                    t.join(timeout=3.0)
                    self.assertEqual(len(final_res), 1)
                    self.assertEqual(final_res[0][0], protocol.Op.FINAL_TEXT)
                    self.assertEqual(runtime.max_concurrent_calls, 1)
                finally:
                    client_a.close()
                    client_b.close()
            finally:
                stop.set()
                thread.join(timeout=3.0)

    def test_default_shared_socket_path_respects_nemo_data_dir(self):
        with mock.patch.dict(os.environ, {"NEMO_DATA_DIR": "/tmp/custom-nemo-data"}, clear=False):
            self.assertEqual(
                server.default_shared_socket_path(),
                Path("/tmp/custom-nemo-data/engine.sock"),
            )
        with mock.patch.dict(os.environ, {"NEMO_DATA_DIR": ""}, clear=False):
            self.assertEqual(
                server.default_shared_socket_path(),
                Path.home() / "Library" / "Application Support" / "Nemo" / "engine.sock",
            )


if __name__ == "__main__":
    unittest.main()
