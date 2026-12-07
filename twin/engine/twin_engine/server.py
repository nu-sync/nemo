"""Persistent `0600` Unix domain socket server with zero-poll readiness pipe."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import sys
import threading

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
from .scheduler import TwinRuntime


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
    """Auto-dispatch runtime from `<model_dir>/config.json` `model_type`."""
    if detect_model_type(model_dir) == "cohere_asr_v2":
        from .cohere_scheduler import CohereTwinRuntime

        return CohereTwinRuntime(model_dir)
    use_fusions = os.environ.get("NEMO_TWIN_FUSIONS", "1") != "0"
    mtp_env = os.environ.get("NEMO_TWIN_MTP_K", "").strip()
    mtp_k = int(mtp_env) if mtp_env.isdigit() else None
    return TwinRuntime(model_dir, use_fusions=use_fusions, mtp_k=mtp_k)


def serve(model_dir: Path, sock_path: Path) -> None:
    runtime = create_runtime(model_dir)
    supports_clean_mode = bool(getattr(runtime, "supports_clean_mode", False))
    runtime.warm()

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

    # Zero-poll readiness signal to `twin-app` over inherited stdout pipe.
    sys.stdout.write("READY\n")
    sys.stdout.flush()

    try:
        while not stop_flag.is_set():
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            send_lock = threading.Lock()

            def push_draft(sid: int, rev: int, text: str):
                with send_lock:
                    try:
                        write_frame(conn, Op.DRAFT_EVENT, 0, sid, encode_draft_event(rev, text))
                    except OSError:
                        pass

            with conn:
                while not stop_flag.is_set():
                    try:
                        frame = read_frame(conn)
                    except Exception as exc:
                        print(f"twin UDS read error: {exc}", file=sys.stderr, flush=True)
                        break
                    if frame is None:
                        break
                    op, flags, sid, payload = frame
                    clean_mode = bool(flags & FLAG_CLEAN_MODE)
                    try:
                        if op == Op.AUDIO_16K:
                            offset, f32_view = decode_audio_chunk(payload)
                            if supports_clean_mode:
                                runtime.push_audio(
                                    sid,
                                    offset,
                                    f32_view,
                                    bool(flags & FLAG_WANT_DRAFT),
                                    push_draft,
                                    clean_mode=clean_mode,
                                )
                            else:
                                runtime.push_audio(
                                    sid,
                                    offset,
                                    f32_view,
                                    bool(flags & FLAG_WANT_DRAFT),
                                    push_draft,
                                )
                        elif op == Op.STOP_TAIL:
                            total, crc, tail = decode_stop_tail(payload)
                            if supports_clean_mode:
                                text, metrics = runtime.finish_tail(
                                    sid, total, crc, tail, clean_mode=clean_mode
                                )
                            else:
                                text, metrics = runtime.finish_tail(sid, total, crc, tail)
                            with send_lock:
                                if text is None or metrics is None:
                                    write_frame(conn, Op.NEED_FULL, 0, sid)
                                else:
                                    write_frame(conn, Op.FINAL_TEXT, 0, sid, encode_final_text(text, metrics))
                        elif op == Op.FULL_AUDIO:
                            total, crc, full = decode_stop_tail(payload)
                            if supports_clean_mode:
                                text, metrics = runtime.finish_full(
                                    sid, total, crc, full, clean_mode=clean_mode
                                )
                            else:
                                text, metrics = runtime.finish_full(sid, total, crc, full)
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
    parser = argparse.ArgumentParser(description="Nemo Twin Stage-1 UDS Engine")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    args = parser.parse_args()
    serve(args.model_dir.resolve(strict=True), args.socket)
