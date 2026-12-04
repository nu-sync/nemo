"""Resident standalone inference. Publications never leave the inference worker."""

from dataclasses import dataclass, replace
import json
import logging
import os
import sys
from time import perf_counter

from . import Transcript, acoustic, ending, projection, scoring
from .audio import CaptureAudio
from .scoring import Interrupted

log = logging.getLogger(__name__)


PREPARE_MS = 500


@dataclass
class Prepared:
    """Converted samples with the resampler boundary still open."""

    audio: CaptureAudio


@dataclass
class Publication(Prepared):
    prefix: scoring.Prefix
    offer: tuple
    stable: bool = False
    bridge: scoring.Bridge | None = None
    partial: bool = False
    # Conversion can run ahead of the last decoded word during a pause.
    decoded_frames: int | None = None


def extend(rate, pcm, previous):
    if previous is None:
        audio = CaptureAudio(rate, streaming=rate in (16000, 48000))
    else:
        audio = previous.audio.fork()
        if rate != audio.sample_rate or len(pcm) < audio.frames * 2:
            raise ValueError("Changed capture format or boundary")
    audio.push(pcm[audio.frames * 2:])
    return audio


class Runtime:
    def __init__(self, tr, timestamp_head):
        self.tr = tr
        self.projection_info = dict(event="fast_projection", helper_pid=os.getpid(),
                                    wired_limit=getattr(tr, "nemo_wired_limit", None))
        self.weights = None
        try:
            self.weights = ending.load_weights(timestamp_head)
        except Exception as exc:
            log.warning("Timestamp head unavailable (%s). Using speaker checks.", type(exc).__name__)
        try:
            self.instructions = scoring.instructions(tr)
            self.bank = projection.build(tr, self.projection_info)
        except Exception as exc:
            self.bank = None
            log.warning("Streaming unavailable (%s). Using complete recordings.", type(exc).__name__)

    def sync(self):
        import mlx.core as mx

        mx.synchronize(self.tr.gen_stream)
        mx.synchronize()

    def _use_native(self, reason, exc):
        self.bank = {}
        self.projection_info.update(selected="mlx", reason=reason, error=type(exc).__name__,
                                    packed_bytes=0)

    def _score(self, *args, **kwargs):
        # MLX specializes lazily. A shape first seen after warmup can still
        # fail. Each score forks the published state, so retry from that state.
        try:
            return scoring.score(self.tr, self.bank, *args, **kwargs)
        except Interrupted:
            raise
        except Exception as exc:
            if not self.bank:
                raise
            self._use_native("custom_score_failed", exc)
        import mlx.core as mx

        mx.clear_cache()
        print(json.dumps(self.projection_info), file=sys.stderr, flush=True)
        return scoring.score(self.tr, self.bank, *args, **kwargs)

    def prepare(self, pcm, rate, previous):
        audio = extend(rate, pcm, previous)
        if isinstance(previous, Publication):
            # Stop must still check for speech since the actual prediction.
            return replace(previous, audio=audio,
                           decoded_frames=previous.decoded_frames or previous.audio.frames)
        return Prepared(audio)

    def update(self, pcm, rate, elapsed, previous, stopped, *, interrupt_first=True):
        import mlx.core as mx

        if self.bank is None:
            return None

        def check(*pending):
            if pending:
                mx.eval(*pending)
            self.sync()
            if stopped():
                raise Interrupted

        tr = self.tr
        try:
            audio = extend(rate, pcm, previous)
            if elapsed == PREPARE_MS:
                return Prepared(audio)
            waveform = audio.fork().finish()
            if not isinstance(previous, Publication):
                fixed, offer, partial = scoring.initial(
                    tr, tr.encode(waveform), stopped=stopped if interrupt_first else None)
                if 0 < len(offer) < 512:
                    return Publication(audio, fixed, offer, partial=partial)
                return None
            refresh = elapsed >= 12000 and (elapsed - 12000) % 4000 == 0
            prefix = self.instructions if refresh else previous.prefix
            rows, _ = acoustic.encode(tr, waveform, prefix, final=False, check=check)
            ids = tr.prompt_ids()
            template = len(ids) - ids.index(tr.audio_token) - 1 if elapsed < 12000 else 0
            offer, fixed, bridge = self._score(rows, prefix, previous.offer, final=False,
                                               check=check, template=template)
            if 0 < len(offer) < 512:
                return Publication(audio, fixed, offer, offer == previous.offer, bridge)
            return None
        finally:
            self.sync()

    def draft(self, saved):
        if not isinstance(saved, Publication):
            return ""
        text = self.tr.tok.decode(saved.offer, skip_special_tokens=True)
        # A token may end partway through a UTF-8 character. Keep the entire draft.
        return " ".join(text.rstrip("\ufffd").split())

    def decision(self, saved, rows, features):
        if features is None or saved.partial:
            return None
        speech, pooled = features
        if saved.stable and ending.inactive(self.tr.model.perception.encoder, pooled, rows.shape[1],
                                             saved.decoded_frames or saved.audio.frames,
                                             saved.audio.sample_rate):
            return "speaker"
        if self.weights is not None:
            try:
                proposal = self.tr.tok.decode(saved.offer, skip_special_tokens=False)
                if ending.same_ending(proposal, ending.predict(speech, self.weights), 2):
                    return "words"
            except Exception as exc:
                self.weights = None
                log.warning("Disabling timestamp check (%s).", type(exc).__name__)
        return None

    def finish(self, pcm, rate, saved):
        start = perf_counter()
        if isinstance(saved, Publication):
            try:
                audio = extend(rate, pcm, saved)
                waveform = audio.finish()
                prepared = perf_counter()
                rows, features = acoustic.encode(self.tr, waveform, saved.prefix, final=True, check=None)
                encoded = perf_counter()
                decision = self.decision(saved, rows, features)
                if decision:
                    ids = saved.offer
                elif audio.frames < 3 * rate:
                    # A very early guess can bias the beginning of a short phrase.
                    # Recheck all speech against the draft, retaining only the
                    # fixed instructions and the text that actually agrees.
                    # A shorter fresh speech tensor means encode spliced in
                    # earlier rows. Otherwise the complete rows are already here.
                    if features is not None and features[0].shape[1] < rows.shape[1]:
                        rows = self.tr.encode(waveform)
                    ids, _, _ = self._score(rows, self.instructions, saved.offer, final=True, strict=True)
                else:
                    bridge = saved.bridge.ending(len(saved.offer)) if saved.bridge else None
                    ids, _, _ = self._score(rows, saved.prefix, saved.offer, final=True, bridge=bridge)
                text = self.tr.tok.decode(ids, skip_special_tokens=False).strip()
                self.sync()
                if text and 0 < len(ids) < 512:
                    return Transcript(text, tuple(map(int, ids)), {
                        "capture_drain": (prepared - start) * 1000,
                        "encode": (encoded - prepared) * 1000,
                        "decision_and_decode": (perf_counter() - encoded) * 1000,
                    }, "streamed", decision or "score")
            except Exception as exc:
                log.warning("Retrying complete recording (%s).", type(exc).__name__)
                self.sync()
        # Only reuse conversion alone when no model state was published.
        # A failed streamed finish must retry from the authoritative PCM.
        audio = extend(rate, pcm, None if isinstance(saved, Publication) else saved)
        waveform = audio.finish()
        prepared = perf_counter()
        try:
            result = self.tr.transcribe(waveform)
            self.sync()
            stages = {k: result[k + "_s"] * 1000 for k in ("encode", "prefill", "decode")}
            stages.update(capture_drain=(prepared - start) * 1000,
                          prepared_to_text=(perf_counter() - prepared) * 1000)
            return Transcript(result["text"], tuple(map(int, result["tokens"])), stages)
        finally:
            self.tr.spec.mcache = None

    def warm(self):
        """Prime the actual target and optional head using only synthetic input."""
        import mlx.core as mx

        self.finish(bytes(3 * 48000 * 2), 48000, None)
        while self.bank is not None:
            try:
                self._warm_updates()
                break
            except Exception as exc:
                if self.bank:
                    self._use_native("custom_warmup_failed", exc)
                else:
                    self.bank = None
                    self.projection_info.update(error=type(exc).__name__)
            mx.clear_cache()
        if self.bank is None:
            self.projection_info.update(selected="whole", reason="streaming_unavailable")
        mx.clear_cache()
        print(json.dumps(self.projection_info), file=sys.stderr, flush=True)

    def _warm_updates(self):
        import numpy as np

        pcm = bytes(3 * 48000 * 2)
        # Silence can return no text. Use an ordinary token to warm both score paths.
        rows = self.tr.encode(np.zeros(48000, dtype=np.float32))
        fixed, _, _ = scoring.initial(self.tr, rows)
        offer = tuple(self.tr.tok.encode("One two three four five six.", add_special_tokens=False))
        saved = Publication(extend(48000, pcm, None), fixed, offer)
        waveform = np.zeros(52000, dtype=np.float32)
        rows, features = acoustic.encode(self.tr, waveform, fixed, final=True, check=None)
        self.decision(saved, rows, features)
        scoring.score(self.tr, self.bank, rows, fixed, offer, final=True)
        self.sync()
