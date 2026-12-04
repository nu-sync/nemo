"""Authenticated loopback transport for the resident standalone dictation engine."""

import argparse
from email import policy
from email.parser import BytesParser
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import logging
from pathlib import Path
import re
from threading import Lock
import wave

from . import Engine
from .live import stages

CHUNK = "/v1/audio/chunk"
FINAL = "/v1/audio/transcriptions"
CANCEL = "/v1/audio/cancel"
MAX_BODY = 384 * 1024 * 1024


class Stale(Exception):
    pass


def number(value, *, positive=False):
    if not re.fullmatch(r"[0-9]{1,20}", value or ""):
        raise ValueError("Expected a decimal integer")
    n = int(value)
    if positive and not n:
        raise ValueError("Expected a positive session ID")
    return n


def waveform(body):
    with wave.open(BytesIO(body)) as wav:
        rate, frames = wav.getframerate(), wav.getnframes()
        if (wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE"
                or not 8000 <= rate <= 192000 or not frames):
            raise ValueError("Expected nonempty mono PCM16")
        pcm = wav.readframes(frames + 1)
        if len(pcm) != frames * 2:
            raise ValueError("Invalid WAV length")
        return rate, pcm


def multipart(content_type, body):
    if not content_type.lower().startswith("multipart/form-data;") or "\n" in content_type or "\r" in content_type:
        raise ValueError("Expected multipart form")
    message = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("ascii") + b"\r\n\r\n" + body)
    files = []
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name == "file":
            files.append(part.get_payload(decode=True))
        elif name == "response_format" and part.get_payload(decode=True) != b"json":
            raise ValueError("Expected JSON response format")
    if message.defects or len(files) != 1 or not files[0]:
        raise ValueError("Expected exactly one WAV file")
    return waveform(files[0])


class Sessions:
    """Serialize session transitions, leaving inference and final waits outside the lock."""

    def __init__(self, engine):
        self.engine = engine
        self.lock = Lock()
        self.latest = 0
        self.phase = "closed"
        self.rate = self.frames = 0

    def _select(self, sid):
        if sid < self.latest:
            raise Stale
        if sid > self.latest:
            if self.phase == "active":
                self.engine.cancel()
            self.latest = sid
            self.phase = "new"
            self.frames = 0
        if self.phase in ("finishing", "closed"):
            raise Stale

    def cancel(self, sid):
        with self.lock:
            if sid < self.latest:
                return
            if self.phase == "active":
                self.engine.cancel()
            self.latest, self.phase = sid, "closed"

    def chunk(self, sid, offset, rate, pcm, *, show_draft=False):
        with self.lock:
            self._select(sid)
            if self.phase == "whole":
                return
            if offset != self.frames or (self.phase == "active" and rate != self.rate):
                if self.phase == "active":
                    self.engine.cancel()
                self.phase = "whole"
                return
            if self.phase == "new":
                self.engine.start(rate, show_draft=show_draft, session=sid)
                self.phase, self.rate = "active", rate
            self.engine.push_audio(pcm)
            self.frames += len(pcm) // 2
            if show_draft:
                return self.engine.draft()

    def reject_chunk(self, sid):
        """Lost or malformed input makes this session whole-only until its final WAV."""
        with self.lock:
            if sid < self.latest or (sid == self.latest and self.phase in ("finishing", "closed")):
                return
            self._select(sid)
            if self.phase == "active":
                self.engine.cancel()
            self.phase = "whole"

    def finish(self, sid, rate, pcm):
        if sid is None:
            return self.engine.submit_whole(pcm, rate).result()
        with self.lock:
            self._select(sid)
            if self.phase == "active":
                future = self.engine.submit_finish(pcm, rate)
            else:
                future = self.engine.submit_whole(pcm, rate, session=sid)
            self.phase = "finishing"
        try:
            return future.result()
        finally:
            with self.lock:
                if sid != self.latest or self.phase != "finishing":
                    raise Stale
                self.phase = "closed"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 30

    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            # A caller can close a keep-alive socket between requests.
            self.close_connection = True

    def log_message(self, *args):
        # No request, key, path, audio or transcription logging.
        pass

    def reply(self, status, body, headers=None):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if status >= 400:
            self.close_connection = True
            self.send_header("Connection", "close")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/health":
            return self.reply(404, {})
        return self.reply(200, {"status": "ok"})

    def one(self, name):
        values = self.headers.get_all(name, [])
        if len(values) > 1:
            raise ValueError("Repeated header")
        return values[0] if values else None

    def do_POST(self):
        sid = None
        try:
            if not hmac.compare_digest((self.one("Authorization") or "").encode("latin1"), self.server.auth):
                return self.reply(401, {})
            if self.path not in (CHUNK, FINAL, CANCEL):
                return self.reply(404, {})
            value = self.one("X-Nemo-Session")
            sid = None if value is None and self.path == FINAL else number(value, positive=True)
            if self.one("Transfer-Encoding") is not None:
                raise ValueError("Expected fixed length")
            length = number(self.one("Content-Length") or ("0" if self.path == CANCEL else ""))
            if length > MAX_BODY:
                if self.path == CHUNK:
                    self.server.sessions.reject_chunk(sid)
                return self.reply(413, {})
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("Incomplete request")
            sessions = self.server.sessions
            if self.path == CHUNK:
                show = self.one("X-Nemo-Draft") == "1"
                state = sessions.chunk(sid, number(self.one("X-Nemo-Offset")), *waveform(body),
                                       show_draft=show)
                text, busy = state or ("", False)
                return self.reply(200, {"draft": text, "busy": busy} if show else {})
            elif self.path == CANCEL:
                if body:
                    raise ValueError("Expected an empty cancellation")
                sessions.cancel(sid)
            else:
                kind = self.one("Content-Type") or ""
                audio = (waveform(body) if kind.partition(";")[0].strip().lower() == "audio/wav"
                         else multipart(kind, body))
                result = sessions.finish(sid, *audio)
                headers = {"X-Nemo-Mode": result.mode, "X-Nemo-Decision": result.decision}
                for field in ("earlier", "pending", "updates"):
                    if field in result.stages_ms:
                        headers["X-Nemo-" + field.title()] = str(result.stages_ms[field])
                return self.reply(200, {"text": result.text}, headers)
            return self.reply(200, {})
        except Stale:
            return self.reply(409, {"error": "closed session"})
        except (ValueError, EOFError, wave.Error):
            if self.path == CHUNK and sid:
                self.server.sessions.reject_chunk(sid)
            return self.reply(400, {"error": "invalid request"})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            if self.path == CHUNK and sid:
                self.server.sessions.reject_chunk(sid)
            self.close_connection = True
        except Exception:
            if self.path == CHUNK and sid:
                self.server.sessions.reject_chunk(sid)
            return self.reply(500, {"error": "transcription failed"})


class Server(ThreadingHTTPServer):
    def __init__(self, address, key, engine):
        if address[0] != "127.0.0.1" or not key or not key.isascii() or not key.isprintable():
            raise ValueError("Expected loopback and a nonempty ASCII key")
        self.auth = ("Bearer " + key).encode("ascii")
        self.sessions = Sessions(engine)
        super().__init__(address, Handler)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    serve = cli.add_subparsers(required=True).add_parser("serve")
    serve.add_argument("--asr-model", type=Path, required=True)
    serve.add_argument("--host", choices=["127.0.0.1"], default="127.0.0.1")
    serve.add_argument("--port", type=int, required=True)
    serve.add_argument("--api-key", required=True)
    serve.add_argument("--quiet-previews", action="store_true")
    args = cli.parse_args()
    stages.addHandler(logging.StreamHandler())
    stages.setLevel(logging.INFO)
    stages.propagate = False
    engine = Engine.from_model_path(args.asr_model)
    engine.quiet_previews = args.quiet_previews
    try:
        engine.warm()
        with Server((args.host, args.port), args.api_key, engine) as server:
            server.serve_forever()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
