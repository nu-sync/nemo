"""Persistent `0600` multi-client Unix domain socket server with zero-poll readiness pipe."""

import argparse
import gc
import json
import os
from pathlib import Path
import selectors
import signal
import socket
import sys
import threading

UDS_SOCKET_BUF_BYTES = 262_144
UDS_LISTEN_BACKLOG = 16

from .protocol import (
    FLAG_CLEAN_MODE,
    FLAG_WANT_DRAFT,
    Op,
    decode_audio_chunk,
    decode_stop_tail,
    encode_draft_event,
    encode_final_text,
    read_frame,
    write_frame,
)

EXPECTED_MODEL_TYPE = "cohere_asr_v2"


class _EngineBusyError(Exception):
    """Raised when a second client tries to start a session while another client is active."""


def default_shared_socket_path() -> Path:
    """Return the well-known shared `NTM2` socket path (`$NEMO_DATA_DIR/engine.sock`)."""
    explicit = os.environ.get("NEMO_DATA_DIR", "").strip()
    if explicit:
        return Path(explicit) / "engine.sock"
    return Path.home() / "Library" / "Application Support" / "Nemo" / "engine.sock"


def _bind_unix_socket(sock_path: Path, *, ensure_parent_0700: bool = False) -> socket.socket:
    """Bind a `0600` Unix domain socket, cleaning up any stale socket at `sock_path`."""
    parent = sock_path.parent
    created_parent = not parent.exists()
    if created_parent:
        parent.mkdir(parents=True, exist_ok=True)
    if ensure_parent_0700 or created_parent:
        os.chmod(parent, 0o700)
    if sock_path.exists() or sock_path.is_symlink():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(str(sock_path))
        os.chmod(sock_path, 0o600)
        srv.listen(UDS_LISTEN_BACKLOG)
        srv.setblocking(False)
    except Exception:
        srv.close()
        if sock_path.exists() or sock_path.is_symlink():
            try:
                sock_path.unlink()
            except OSError:
                pass
        raise
    return srv


class _ServerState:
    """Thread-safe session isolation and GPU runtime serialization across UDS connections."""

    def __init__(self, runtime) -> None:
        self.runtime = runtime
        self.state_lock = threading.Lock()
        self.runtime_lock = threading.Lock()
        self.active_owner: tuple[int, int] | None = None
        self.active_runtime_sid: int | None = None
        self.next_runtime_sid = 1
        self.active_conns: dict[int, socket.socket] = {}

    def register_conn(self, conn_id: int, conn: socket.socket) -> None:
        with self.state_lock:
            self.active_conns[conn_id] = conn

    def unregister_conn(self, conn_id: int) -> None:
        with self.state_lock:
            self.active_conns.pop(conn_id, None)

    def close_all_conns(self) -> None:
        with self.state_lock:
            conns = list(self.active_conns.values())
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass

    def acquire_session(self, conn_id: int, wire_sid: int) -> tuple[int, int | None]:
        """Claim or reuse the single active recording session for `(conn_id, wire_sid)`.

        Returns `(runtime_sid, superseded_runtime_sid)`.
        Raises `_EngineBusyError` if a different connection currently holds the active session.
        """
        with self.state_lock:
            if self.active_owner is None:
                rsid = self.next_runtime_sid
                self.next_runtime_sid += 1
                self.active_owner = (conn_id, wire_sid)
                self.active_runtime_sid = rsid
                return rsid, None
            if self.active_owner == (conn_id, wire_sid):
                assert self.active_runtime_sid is not None
                return self.active_runtime_sid, None
            if self.active_owner[0] == conn_id:
                old_rsid = self.active_runtime_sid
                rsid = self.next_runtime_sid
                self.next_runtime_sid += 1
                self.active_owner = (conn_id, wire_sid)
                self.active_runtime_sid = rsid
                return rsid, old_rsid
            raise _EngineBusyError("engine_busy")

    def release_session(self, conn_id: int, wire_sid: int | None = None) -> int | None:
        """Release the active session only if owned by `conn_id` (and `wire_sid` if given)."""
        with self.state_lock:
            if self.active_owner is None or self.active_owner[0] != conn_id:
                return None
            if wire_sid is not None and self.active_owner[1] != wire_sid:
                return None
            rsid = self.active_runtime_sid
            self.active_owner = None
            self.active_runtime_sid = None
            return rsid


def detect_model_type(model_dir: Path) -> str:
    """Read `model_type` from `<model_dir>/config.json`, or return empty string."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return ""
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    model_type = data.get("model_type")
    return model_type if isinstance(model_type, str) else ""


def create_runtime(model_dir: Path):
    """Validate `<model_dir>/config.json` and instantiate `CohereRuntime`."""
    model_type = detect_model_type(model_dir)
    if model_type != EXPECTED_MODEL_TYPE:
        raise ValueError(
            f"Unsupported model directory {model_dir}: expected config.json "
            f"model_type={EXPECTED_MODEL_TYPE!r}, got {model_type!r}"
        )
    from .cohere_scheduler import CohereRuntime

    return CohereRuntime(model_dir)


def _handle_client(
    conn_id: int,
    conn: socket.socket,
    allow_unload: bool,
    state: _ServerState,
    stop_flag: threading.Event,
    request_stop,
) -> None:
    runtime = state.runtime
    send_lock = threading.Lock()

    def make_draft_cb(wire_sid: int):
        def push_draft(_runtime_sid: int, rev: int, text: str) -> None:
            with send_lock:
                try:
                    write_frame(conn, Op.DRAFT_EVENT, 0, wire_sid, encode_draft_event(rev, text))
                except OSError:
                    pass

        return push_draft

    try:
        with conn:
            while not stop_flag.is_set():
                try:
                    frame = read_frame(conn)
                except OSError:
                    break
                except Exception as exc:
                    if not stop_flag.is_set():
                        print(f"nemo UDS read error: {exc}", file=sys.stderr, flush=True)
                    break
                if frame is None:
                    break
                op, flags, sid, payload = frame
                clean_mode = bool(flags & FLAG_CLEAN_MODE)
                try:
                    if op == Op.PING:
                        with send_lock:
                            write_frame(conn, Op.ACK, 0, sid)
                    elif op == Op.AUDIO_16K:
                        offset, f32_view = decode_audio_chunk(payload)
                        rsid, old_rsid = state.acquire_session(conn_id, sid)
                        push_draft = make_draft_cb(sid)
                        with state.runtime_lock:
                            if old_rsid is not None:
                                runtime.cancel(old_rsid)
                            runtime.push_audio(
                                rsid,
                                offset,
                                f32_view,
                                bool(flags & FLAG_WANT_DRAFT),
                                push_draft,
                                clean_mode=clean_mode,
                            )
                    elif op == Op.STOP_TAIL:
                        total, crc, tail = decode_stop_tail(payload)
                        rsid, old_rsid = state.acquire_session(conn_id, sid)
                        keep_for_full = False
                        try:
                            with state.runtime_lock:
                                if old_rsid is not None:
                                    runtime.cancel(old_rsid)
                                text, metrics = runtime.finish_tail(
                                    rsid, total, crc, tail, clean_mode=clean_mode
                                )
                            with send_lock:
                                if text is None or metrics is None:
                                    keep_for_full = True
                                    write_frame(conn, Op.NEED_FULL, 0, sid)
                                else:
                                    write_frame(
                                        conn,
                                        Op.FINAL_TEXT,
                                        metrics.response_flags,
                                        sid,
                                        encode_final_text(text, metrics),
                                    )
                        finally:
                            if not keep_for_full:
                                state.release_session(conn_id, sid)
                    elif op == Op.FULL_AUDIO:
                        total, crc, full = decode_stop_tail(payload)
                        rsid, old_rsid = state.acquire_session(conn_id, sid)
                        try:
                            with state.runtime_lock:
                                if old_rsid is not None:
                                    runtime.cancel(old_rsid)
                                text, metrics = runtime.finish_full(
                                    rsid, total, crc, full, clean_mode=clean_mode
                                )
                            with send_lock:
                                write_frame(
                                    conn,
                                    Op.FINAL_TEXT,
                                    0,
                                    sid,
                                    encode_final_text(text, metrics),
                                )
                        finally:
                            state.release_session(conn_id, sid)
                    elif op == Op.CANCEL:
                        rsid = state.release_session(conn_id, sid)
                        if rsid is not None:
                            with state.runtime_lock:
                                runtime.cancel(rsid)
                        with send_lock:
                            write_frame(conn, Op.ACK, 0, sid)
                    elif op == Op.UNLOAD:
                        if not allow_unload:
                            with send_lock:
                                write_frame(conn, Op.ERROR, 0, sid, b"unload_forbidden")
                        else:
                            with send_lock:
                                write_frame(conn, Op.ACK, 0, sid)
                            request_stop()
                            break
                    else:
                        with send_lock:
                            write_frame(conn, Op.ERROR, 0, sid, f"unsupported op {op}".encode())
                except _EngineBusyError as exc:
                    with send_lock:
                        try:
                            write_frame(conn, Op.ERROR, 0, sid, str(exc).encode())
                        except OSError:
                            break
                except OSError:
                    break
                except Exception as exc:
                    with send_lock:
                        try:
                            write_frame(
                                conn, Op.ERROR, 0, sid, f"{type(exc).__name__}: {exc}".encode()
                            )
                        except OSError:
                            break
    finally:
        state.unregister_conn(conn_id)
        rsid = state.release_session(conn_id)
        if rsid is not None:
            with state.runtime_lock:
                runtime.cancel(rsid)


def serve_runtime(
    runtime,
    sock_path: Path,
    *,
    shared_sock_path: Path | None = None,
    install_signals: bool = True,
    emit_ready: bool = True,
    ready_event: threading.Event | None = None,
    stop_event: threading.Event | None = None,
) -> None:
    """Serve an already-initialized runtime over one or two `0600` Unix domain sockets.

    Connections arriving on `sock_path` are owner connections (`Op.UNLOAD` permitted).
    Connections arriving on `shared_sock_path` (if distinct from `sock_path`) are shared
    local client connections (`Op.UNLOAD` rejected with `Op.ERROR("unload_forbidden")`).
    """
    listeners: list[tuple[socket.socket, Path, bool]] = []
    selector = selectors.DefaultSelector()
    wake_r, wake_w = os.pipe()
    os.set_blocking(wake_r, False)
    os.set_blocking(wake_w, False)

    stop_flag = stop_event if stop_event is not None else threading.Event()
    state = _ServerState(runtime)
    worker_threads: list[threading.Thread] = []

    def request_stop() -> None:
        stop_flag.set()
        try:
            os.write(wake_w, b"\x01")
        except OSError:
            pass

    try:
        owner_srv = _bind_unix_socket(sock_path, ensure_parent_0700=False)
        listeners.append((owner_srv, sock_path, True))
        selector.register(owner_srv, selectors.EVENT_READ, data=True)

        if shared_sock_path is not None:
            try:
                same_path = os.path.abspath(shared_sock_path) == os.path.abspath(sock_path)
            except OSError:
                same_path = shared_sock_path == sock_path
            if not same_path:
                shared_srv = _bind_unix_socket(shared_sock_path, ensure_parent_0700=True)
                listeners.append((shared_srv, shared_sock_path, False))
                selector.register(shared_srv, selectors.EVENT_READ, data=False)

        selector.register(wake_r, selectors.EVENT_READ, data=None)

        if install_signals:
            def _on_signal(_signum, _frame):
                request_stop()

            signal.signal(signal.SIGTERM, _on_signal)
            signal.signal(signal.SIGINT, _on_signal)

        if ready_event is not None:
            ready_event.set()
        if emit_ready:
            # Zero-poll readiness signal to `nemo-replay` / `nemo-daemon` over inherited stdout pipe.
            sys.stdout.write("READY\n")
            sys.stdout.flush()

        # Warm remaining non-critical tile buckets lazily after READY; yields immediately on session.
        start_lazy_warm = getattr(runtime, "start_lazy_warm", None)
        if callable(start_lazy_warm):
            start_lazy_warm()

        next_conn_id = 1
        while not stop_flag.is_set():
            try:
                events = selector.select(timeout=0.5 if stop_event is not None else None)
            except (InterruptedError, OSError):
                if stop_flag.is_set():
                    break
                continue
            for key, _mask in events:
                if key.data is None:
                    # Wakeup pipe signaled shutdown.
                    try:
                        os.read(wake_r, 64)
                    except OSError:
                        pass
                    continue
                listener = key.fileobj
                allow_unload = bool(key.data)
                while not stop_flag.is_set():
                    try:
                        conn, _ = listener.accept()
                    except BlockingIOError:
                        break
                    except OSError:
                        break
                    conn.setblocking(True)
                    for opt in (socket.SO_RCVBUF, socket.SO_SNDBUF):
                        try:
                            conn.setsockopt(socket.SOL_SOCKET, opt, UDS_SOCKET_BUF_BYTES)
                        except OSError:
                            pass
                    conn_id = next_conn_id
                    next_conn_id += 1
                    state.register_conn(conn_id, conn)
                    t = threading.Thread(
                        target=_handle_client,
                        args=(conn_id, conn, allow_unload, state, stop_flag, request_stop),
                        name=f"nemo-uds-{conn_id}",
                        daemon=True,
                    )
                    t.start()
                    worker_threads.append(t)
            # Prune completed worker threads periodically so long-lived servers don't accumulate refs.
            if len(worker_threads) > 32:
                worker_threads = [t for t in worker_threads if t.is_alive()]
    finally:
        stop_flag.set()
        try:
            selector.close()
        except OSError:
            pass
        for srv, _path, _allow in listeners:
            try:
                srv.close()
            except OSError:
                pass
        state.close_all_conns()
        for t in worker_threads:
            if t.is_alive():
                t.join(timeout=0.2)
        cancel_all = getattr(runtime, "cancel_all", None)
        if callable(cancel_all):
            with state.runtime_lock:
                cancel_all()
        for _srv, path, _allow in listeners:
            if path.exists() or path.is_symlink():
                try:
                    path.unlink()
                except OSError:
                    pass
        for fd in (wake_r, wake_w):
            try:
                os.close(fd)
            except OSError:
                pass


def serve(model_dir: Path, sock_path: Path, shared_sock_path: Path | None = None) -> None:
    runtime = create_runtime(model_dir)
    runtime.warm()
    # Collect warmup temporaries and freeze permanent model/kernel objects out of Gen-2 GC
    # so cyclic collections cannot trigger stop-the-world p99 stalls during Stop finalization.
    gc.collect()
    gc.freeze()
    serve_runtime(runtime, sock_path, shared_sock_path=shared_sock_path)


def main():
    parser = argparse.ArgumentParser(description="Nemo Cohere Transcribe 2 UDS Engine")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument(
        "--shared-socket",
        type=Path,
        default=None,
        help="Optional stable well-known 0600 UDS path for external local NTM2 clients (Op.UNLOAD disabled)",
    )
    args = parser.parse_args()
    serve(args.model_dir.resolve(strict=True), args.socket, shared_sock_path=args.shared_socket)
