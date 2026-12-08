"""Persistent `0600` Unix domain socket server with zero-poll readiness pipe."""

import argparse
import gc
import json
import os
from pathlib import Path
import signal
import socket
import sys
import threading

UDS_SOCKET_BUF_BYTES = 262_144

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


def serve(model_dir: Path, sock_path: Path) -> None:
    runtime = create_runtime(model_dir)
    runtime.warm()
    # Collect warmup temporaries and freeze permanent model/kernel objects out of Gen-2 GC
    # so cyclic collections cannot trigger stop-the-world p99 stalls during Stop finalization.
    gc.collect()
    gc.freeze()

    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    srv.listen(4)

    stop_flag = threading.Event()

    def _on_signal(_signum, _frame):
        stop_flag.set()
        try:
            srv.close()
        except OSError:
            pass

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    # Zero-poll readiness signal to `nemo-replay` / `nemo-daemon` over inherited stdout pipe.
    sys.stdout.write("READY\n")
    sys.stdout.flush()

    # Warm remaining non-critical tile buckets lazily after READY; yields immediately on session.
    start_lazy_warm = getattr(runtime, "start_lazy_warm", None)
    if callable(start_lazy_warm):
        start_lazy_warm()

    try:
        while not stop_flag.is_set():
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            for opt in (socket.SO_RCVBUF, socket.SO_SNDBUF):
                try:
                    conn.setsockopt(socket.SOL_SOCKET, opt, UDS_SOCKET_BUF_BYTES)
                except OSError:
                    pass
            send_lock = threading.Lock()

            def push_draft(sid: int, rev: int, text: str):
                with send_lock:
                    try:
                        write_frame(conn, Op.DRAFT_EVENT, 0, sid, encode_draft_event(rev, text))
                    except OSError:
                        pass

            try:
                with conn:
                    while not stop_flag.is_set():
                        try:
                            frame = read_frame(conn)
                        except Exception as exc:
                            print(f"nemo UDS read error: {exc}", file=sys.stderr, flush=True)
                            break
                        if frame is None:
                            break
                        op, flags, sid, payload = frame
                        clean_mode = bool(flags & FLAG_CLEAN_MODE)
                        try:
                            if op == Op.AUDIO_16K:
                                offset, f32_view = decode_audio_chunk(payload)
                                runtime.push_audio(
                                    sid,
                                    offset,
                                    f32_view,
                                    bool(flags & FLAG_WANT_DRAFT),
                                    push_draft,
                                    clean_mode=clean_mode,
                                )
                            elif op == Op.STOP_TAIL:
                                total, crc, tail = decode_stop_tail(payload)
                                text, metrics = runtime.finish_tail(
                                    sid, total, crc, tail, clean_mode=clean_mode
                                )
                                with send_lock:
                                    if text is None or metrics is None:
                                        write_frame(conn, Op.NEED_FULL, 0, sid)
                                    else:
                                        write_frame(conn, Op.FINAL_TEXT, 0, sid, encode_final_text(text, metrics))
                            elif op == Op.FULL_AUDIO:
                                total, crc, full = decode_stop_tail(payload)
                                text, metrics = runtime.finish_full(
                                    sid, total, crc, full, clean_mode=clean_mode
                                )
                                with send_lock:
                                    write_frame(conn, Op.FINAL_TEXT, 0, sid, encode_final_text(text, metrics))
                            elif op == Op.CANCEL:
                                runtime.cancel(sid)
                                with send_lock:
                                    write_frame(conn, Op.ACK, 0, sid)
                            elif op == Op.PING:
                                with send_lock:
                                    write_frame(conn, Op.ACK, 0, sid)
                            elif op == Op.UNLOAD:
                                with send_lock:
                                    write_frame(conn, Op.ACK, 0, sid)
                                stop_flag.set()
                                break
                            else:
                                with send_lock:
                                    write_frame(conn, Op.ERROR, 0, sid, f"unsupported op {op}".encode())
                        except Exception as exc:
                            with send_lock:
                                write_frame(conn, Op.ERROR, 0, sid, f"{type(exc).__name__}: {exc}".encode())
            finally:
                cancel_all = getattr(runtime, "cancel_all", None)
                if callable(cancel_all):
                    cancel_all()
    finally:
        cancel_all = getattr(runtime, "cancel_all", None)
        if callable(cancel_all):
            cancel_all()
        try:
            srv.close()
        except OSError:
            pass
        if sock_path.exists():
            try:
                sock_path.unlink()
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description="Nemo Cohere Transcribe 2 UDS Engine")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    args = parser.parse_args()
    serve(args.model_dir.resolve(strict=True), args.socket)
