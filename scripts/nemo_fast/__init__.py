"""Warm, local transcription sessions backed by the pinned Divergent runtime."""

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import sys
from time import perf_counter

from .audio import CaptureAudio

@dataclass(frozen=True)
class Transcript:
    text: str
    tokens: tuple[int, ...]
    stages_ms: dict[str, float]
    mode: str = "whole"
    decision: str = "whole"


class Engine:
    """Accept a serial stream of mono PCM16 chunks for one recording at a time."""

    def __init__(self, backend, *, conversion="streaming"):
        if conversion not in ("oneshot", "streaming"):
            raise ValueError("Unknown audio conversion")
        self._backend = backend
        self._conversion = conversion
        self._audio = None
        self._capture_ms = 0.0

    @classmethod
    def from_model_path(cls, model, *, conversion=None, mode=None):
        """Use live updates by default. Preserve callers selecting a legacy conversion."""
        if mode is None:
            mode = "whole" if conversion is not None else "rolling"
        if mode == "rolling":
            if conversion not in (None, "streaming"):
                raise ValueError("Rolling mode needs streaming conversion")
            from .live import LiveEngine
            from .rolling import Runtime
            head = Path(model) / "ending" / "model-ctc-bf16.safetensors"
            return LiveEngine(lambda: Runtime(cls._load(model), head))
        if mode != "whole":
            raise ValueError("Expected rolling or whole mode")
        return cls(cls._load(model), conversion="streaming" if conversion is None else conversion)

    @staticmethod
    def _load(model):
        import mlx.core as mx

        if mx.default_device() != mx.Device(mx.gpu):
            raise RuntimeError("Expected the Apple GPU")
        path = Path(model).resolve(strict=True)
        sys.path.insert(0, str(path))
        try:
            pipeline = import_module("nemo_mlx.pipeline")
        finally:
            sys.path.pop(0)
        if not Path(pipeline.__file__).is_relative_to(path):
            raise RuntimeError("Restart the process to use a different Divergent runtime")
        backend = pipeline.Transcriber(model_path=path)
        from .selection import wired_limit
        backend.nemo_wired_limit = wired_limit(mx)
        if backend.spec is None or backend.spec.k != 1:
            raise RuntimeError("Expected verified depth-one MTP")
        return backend

    def with_conversion(self, conversion):
        """Create a session handler sharing this backend for serial comparisons."""
        return type(self)(self._backend, conversion=conversion)

    def start(self, sample_rate):
        if self._audio is not None:
            raise RuntimeError("A recording is already active")
        self._audio = CaptureAudio(sample_rate, streaming=self._conversion == "streaming")
        self._capture_ms = 0.0

    def push_audio(self, pcm16_le):
        if self._audio is None:
            raise RuntimeError("No active recording")
        start = perf_counter()
        self._audio.push(pcm16_le)
        self._capture_ms += (perf_counter() - start) * 1000

    def finish(self):
        if self._audio is None:
            raise RuntimeError("No active recording")
        audio, self._audio = self._audio, None
        start = perf_counter()
        waveform = audio.finish()
        prepared = perf_counter()
        try:
            result = self._backend.transcribe(waveform)
        finally:
            spec = getattr(self._backend, "spec", None)
            if spec is not None:
                # The pinned runtime keeps this utterance's MTP cache on the speculator.
                spec.mcache = None
        elapsed = (perf_counter() - prepared) * 1000
        stages = {phase: result[f"{phase}_s"] * 1000 for phase in ("encode", "prefill", "decode")}
        return Transcript(result["text"], tuple(map(int, result["tokens"])), {
            "capture_push": self._capture_ms,
            "capture_drain": (prepared - start) * 1000,
            **stages,
            "prepared_to_text": elapsed,
        })

    def cancel(self):
        self._audio = None
