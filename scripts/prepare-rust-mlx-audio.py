"""Prepare the opt-in Rust acoustic bank with the pinned MLX helper environment.

    uv run --no-project --python "$(uv python find --script scripts/mlx-serve.py)" \
      python scripts/prepare-rust-mlx-audio.py /path/to/new-bank --corpus /path/to/wavs
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import file_digest, sha256
from importlib.metadata import distribution
import json
import math
from pathlib import Path
import runpy
import shutil
import tempfile
from time import perf_counter
from unittest.mock import patch
import wave

HERE = Path(__file__).resolve().parent
MLX_VERSION = "0.32.4"
MLX_AUDIO_REVISION = "93cfb9ff82c10e610ce65570b1c2efc1f0f9411d"
INPUT_RATE = 48_000
OUTPUT_RATE = 16_000
MEL_CHANNELS = 128
HOP_LENGTH = 160
FACTOR = 8
ASR_WIDTH = 1280
EMBEDDING_WIDTH = 2688
PROMPT_PREFIX = 56
PROMPT_SUFFIX = 8
MAX_MEL_FRAMES = 4000


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def shape(samples):
    frames = samples // HOP_LENGTH
    audio_rows = (frames + FACTOR - 1) // FACTOR
    return frames, audio_rows, PROMPT_PREFIX + PROMPT_SUFFIX + audio_rows


def wav_samples(wav):
    with wave.open(str(wav), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (INPUT_RATE, 1, 2):
            raise ValueError(f"expected mono {INPUT_RATE} Hz PCM16: {wav}")
        return (stream.getnframes() + 2) // 3


def plan(args):
    paths = set(args.wav)
    for directory in args.corpus:
        if not directory.is_dir():
            raise ValueError(f"corpus directory does not exist: {directory}")
        paths.update(directory.glob("*.wav"))
    paths = {path.resolve(strict=True) for path in paths}
    waveforms = {str(path): wav_samples(path) for path in sorted(paths)}
    samples = sorted(set(waveforms.values()) | set(args.samples))
    if not samples:
        raise ValueError("supply --wav, --corpus, or --samples")
    for count in samples:
        if not 1 <= shape(count)[0] <= MAX_MEL_FRAMES:
            raise ValueError(f"{count} samples are outside the single acoustic window")
    return samples, waveforms


def prompt_parts(model, prompt):
    import mlx.core as mx

    turns = [
        "<|im_start|>system\n<|im_end|>\n",
        f"<|im_start|>user\n{prompt}<|im_end|>\n",
        "<|im_start|>assistant\n<think></think>",
    ]
    ids = [token for turn in turns for token in model._tokenizer.encode(turn, add_special_tokens=False)]
    placeholder = model._tokenizer.convert_tokens_to_ids(model.config.audio_locator_tag)
    (index,) = [i for i, token in enumerate(ids) if token == placeholder]
    embeddings = model.llm.backbone.embeddings
    prefix = embeddings(mx.array([ids[:index]]))
    suffix = embeddings(mx.array([ids[index + 1:]]))
    mx.eval(prefix, suffix)
    assert prefix.shape == (1, PROMPT_PREFIX, EMBEDDING_WIDTH)
    assert suffix.shape == (1, PROMPT_SUFFIX, EMBEDDING_WIDTH)
    assert prefix.dtype == suffix.dtype == mx.bfloat16
    return prefix, suffix


def functions(model, prefix, suffix):
    import mlx.core as mx
    from mlx_audio.stt.models.nemotron_transcribe.perception import normalize_features

    perception = model.perception
    encoder = perception.encoder.encoder

    def logmel(audio):
        # MLX 0.32.4 cannot serialize Contiguous. The caller materializes
        # the returned layout before using it in the two downstream graphs.
        with patch.object(mx, "contiguous", lambda values: values):
            return perception.preprocessor(audio)

    def asr(features):
        frames = features.shape[-1]
        normalized = normalize_features(features).astype(encoder.asr_norm.weight.dtype)
        states, length = encoder.asr_encoder.pre_encode(normalized, mx.array([frames]))
        return encoder.asr_encoder(states, length)

    def finish(features, encoded):
        count = encoded.shape[1]
        high = encoder.diarization_model(features, mx.array([count * FACTOR]))
        probabilities = high.astype(mx.float32).reshape(1, count, FACTOR, -1).mean(axis=2)
        audio_embeddings = perception.proj(encoder.fuse(encoded, probabilities))
        return mx.concatenate([prefix, audio_embeddings.astype(prefix.dtype), suffix], axis=1)[0]

    return {"logmel": logmel, "asr": asr, "finish": finish}


def taps_file(path, radius):
    import numpy as np

    offsets = np.arange(-radius, radius + 1)
    taps = np.sinc(offsets * (0.9475937167399596 / 3))
    taps *= np.kaiser(taps.size, 14.769656459379492)
    np.asarray(taps / taps.sum(), dtype="<f8").tofile(path)


def embedding_bytes(tensor):
    import mlx.core as mx
    import numpy as np

    assert tensor.dtype == mx.bfloat16
    return np.asarray(tensor.view(mx.uint16)).tobytes(order="C")


def with_gelu_table(stages):
    import mlx.core as mx
    from mlx import nn

    pinned_gelu = nn.gelu
    uses = Counter()
    # Verify every BF16 bit pattern, including signed zeros and NaN payloads,
    # against the primitive expression traced into the stock acoustic bank.
    count = 1 << 16
    patterns = mx.arange(count, dtype=mx.uint32).astype(mx.uint16)
    values = patterns.view(mx.bfloat16)
    helper = pinned_gelu(values)
    traced = values * (1 + mx.erf(values / math.sqrt(2))) / 2
    mx.eval(helper, traced)
    expected = embedding_bytes(helper)
    if expected != embedding_bytes(traced):
        raise ValueError("pinned helper and primitive GELU disagree on BF16 inputs")

    # Gather integer words to preserve all BF16 output bits.
    words = mx.contiguous(helper.view(mx.uint16))
    mx.eval(words)
    order = patterns[::-1].reshape(256, 256)
    mx.eval(order)
    fetched = mx.take(words, order, axis=0).view(mx.bfloat16)
    direct = pinned_gelu(order.view(mx.bfloat16))
    mx.eval(fetched, direct)
    if embedding_bytes(fetched) != embedding_bytes(direct):
        raise ValueError("GELU lookup differs with reordered two-dimensional BF16 input")

    def lookup(values):
        if values.dtype != mx.bfloat16:
            uses[str(values.dtype)] += 1
            return pinned_gelu(values)
        uses["bf16_lookup"] += 1
        return mx.take(words, values.view(mx.uint16), axis=0).view(mx.bfloat16)

    def with_lookup(stage):
        def run(*inputs):
            with patch.object(nn, "gelu", lookup):
                return stage(*inputs)

        return run

    evidence = {
        "exhaustive_inputs": count,
        "matched_primitive_and_helper_inputs": count,
        "matched_reordered_inputs": count,
        "table_sha256": sha256(expected).hexdigest(),
        "table_bytes": len(expected),
        "mlx": mx.__version__,
    }
    return {**stages, "asr": with_lookup(stages["asr"]), "finish": with_lookup(stages["finish"])}, evidence, uses


def prepare_reference(model, prompt, samples, waveforms, resample, controller_rerender):
    import mlx.core as mx
    import numpy as np

    def record(audio, count):
        if audio.shape != (count,):
            raise ValueError(f"expected {count} resampled samples")
        _, embeddings = model._prepare_inputs(audio, prompt, None, False)
        mx.eval(embeddings)
        if embeddings.shape != (shape(count)[2], EMBEDDING_WIDTH):
            raise ValueError(f"unexpected embedding shape for {count} samples")
        return {
            "samples": count,
            "audio": audio,
            "embeddings_sha256": sha256(embedding_bytes(embeddings)).hexdigest(),
        }

    references = {}
    for path, count in waveforms.items():
        wav = Path(path).read_bytes()
        if controller_rerender:
            from stop_workload import captured, read_pcm, wav_bytes

            wav = wav_bytes(captured(read_pcm(path, INPUT_RATE)))
        audio = resample(wav, OUTPUT_RATE)
        if not isinstance(audio, np.ndarray):
            raise ValueError(f"could not resample {path}")
        references[path] = {
            **record(audio, count),
            "rendered_sha256": sha256(wav).hexdigest(),
        }

    # A synthetic non-silent input verifies additional shapes without a WAV.
    for count in sorted(set(samples) - set(waveforms.values())):
        audio = np.sin(np.arange(count, dtype=np.float32) * np.float32(0.07)) * np.float32(0.25)
        references[f"samples:{count}"] = record(audio, count)
    return references


def export_graphs(output, stages, samples, metadata, reuse_control=None):
    import mlx.core as mx

    reused = ("logmel", "finish") if reuse_control else ()
    frames_admitted = set()
    with ExitStack() as stack:
        exporters = {
            name: stack.enter_context(mx.exporter(str(output / f"{name}.mlxfn"), function, metadata=metadata))
            for name, function in stages.items() if name not in reused
        }
        # Fixed signatures preserve each exact sample count. The exporter
        # deduplicates evaluated constants by identity across all shapes.
        for count in samples:
            frames, audio_rows, _ = shape(count)
            if "logmel" in exporters:
                exporters["logmel"](mx.zeros((count,), dtype=mx.float32))
            if frames not in frames_admitted:
                features = mx.zeros((1, MEL_CHANNELS, frames), dtype=mx.float32)
                encoded = mx.zeros((1, audio_rows, ASR_WIDTH), dtype=mx.bfloat16)
                exporters["asr"](features)
                if "finish" in exporters:
                    exporters["finish"](features, encoded)
                frames_admitted.add(frames)
    for name in reused:
        shutil.copyfile(reuse_control / f"{name}.mlxfn", output / f"{name}.mlxfn")
    return len(frames_admitted)


def check_graphs(output, references):
    import mlx.core as mx

    logmel, asr, finish = (mx.import_function(str(output / f"{name}.mlxfn")) for name in ("logmel", "asr", "finish"))
    for path, receipt in references.items():
        audio = mx.array(receipt.pop("audio"))
        features = mx.contiguous(logmel(audio)[0])
        encoded = asr(features)[0]
        mx.async_eval(encoded)
        embeddings = finish(features, encoded)[0]
        mx.eval(embeddings)
        got = sha256(embedding_bytes(embeddings)).hexdigest()
        if got != receipt["embeddings_sha256"]:
            raise ValueError(f"imported graph embeddings differ from pinned Python for {path}")
    return len(references)


def prepare(args, samples, waveforms, output):
    import mlx.core as mx
    from mlx_audio.stt import load
    from mlx_audio.stt.models.nemotron_transcribe.nemotron_transcribe import resolve_prompt
    from nemo_mtp import SingleWindowEncoder
    from nemo_prepare_prompt_banks import _model_identity, _profile_files

    revision = json.loads(distribution("mlx-audio").read_text("direct_url.json") or "{}")
    if mx.__version__ != MLX_VERSION or revision.get("vcs_info", {}).get("commit_id") != MLX_AUDIO_REVISION:
        raise ValueError("use the pinned mlx-serve.py Python environment")

    helper = runpy.run_path(str(HERE / "mlx-serve.py"))
    model_path = (args.model if args.model else helper["weights"](None)).resolve(strict=True)
    profile_files = _profile_files()
    model_identity = _model_identity(model_path, profile_files, verify=True)

    # Graph import picks the first stream registered on this device.
    mx.eval(mx.ones((1,)) + 1)
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_cache_limit(1_000_000_000)
    start = perf_counter()
    model = helper["load_local_model"](model_path, load)
    model.perception.encoder = SingleWindowEncoder(model.perception.encoder)
    encoder = model.perception.encoder.encoder
    features = model.config.processor_config
    max_frames = encoder._config.get("online_inference_length", 500) * FACTOR
    if (features.hop_length, features.feature_size, model.sample_rate, encoder._factor,
            model.config.asr_config.d_model, max_frames) != (
        HOP_LENGTH, MEL_CHANNELS, OUTPUT_RATE, FACTOR, ASR_WIDTH, MAX_MEL_FRAMES
    ):
        raise ValueError("unsupported acoustic model geometry")
    prompt = resolve_prompt("asr", None, None, None, model.config.audio_locator_tag)
    references = prepare_reference(
        model, prompt, samples, waveforms, helper["resample_capture"], args.controller_rerender
    )
    prefix, suffix = prompt_parts(model, prompt)
    # Sanitization transposes this Conv1D weight. MLX export stores evaluated
    # bytes without their strides, so materialize the row-major form first.
    convolution = encoder.diarization_model.sortformer_modules.subpixel_upsample
    convolution.weight = mx.contiguous(convolution.weight)
    mx.eval(convolution.weight)
    metadata = {
        "mlx": MLX_VERSION,
        "mlx_audio_revision": MLX_AUDIO_REVISION,
        "model_index_sha256": digest(model_path / "model.safetensors.index.json"),
        "model_profile_sha256": model_identity["profile_sha256"],
        "width": EMBEDDING_WIDTH,
        "format_version": 1,
    }
    stages = functions(model, prefix, suffix)
    gelu_table = args.gelu_table or args.asr_qk_fusion is not None
    if gelu_table:
        stages, gelu_evidence, gelu_uses = with_gelu_table(stages)
    if args.asr_qk_fusion is not None:
        from nemo_mlx_asr_qk import with_asr_qk_fusion
        from nemo_mlx_audio import verify_bank

        control_manifest = args.asr_qk_fusion / "manifest.json"
        control_manifest_sha256 = digest(control_manifest)
        control_files = json.loads(control_manifest.read_text())["files"]
        verify_bank(args.asr_qk_fusion, model_path)
        qk_uses = Counter()
        stages["asr"] = with_asr_qk_fusion(stages["asr"], qk_uses)
    exported_frames = export_graphs(output, stages, samples, json.dumps(metadata), args.asr_qk_fusion)
    exact_references = check_graphs(output, references)
    taps_file(output / "filter.f64", helper["FILTER_RADIUS"])
    (output / "shapes.tsv").write_text("".join(f"{count}\t{shape(count)[0]}\t{shape(count)[2]}\n" for count in samples))
    files = ("logmel.mlxfn", "asr.mlxfn", "finish.mlxfn", "shapes.tsv", "filter.f64")
    manifest = {
        **metadata,
        "model": str(model_path),
        "model_identity": model_identity,
        "files": {name: {"bytes": (output / name).stat().st_size, "sha256": digest(output / name)} for name in files},
        "shapes": len(samples),
        "unique_mel_frames": exported_frames,
        "exact_imported_graph_wavs": len(waveforms),
        "exact_imported_graph_inputs": exact_references,
        "wavs": {path: references[path] for path in waveforms},
        "checked_samples": {reference: receipt for reference, receipt in references.items() if reference not in waveforms},
        "maximum_mel_frames": max_frames,
        "export_ms": (perf_counter() - start) * 1000,
    }
    if gelu_table:
        if not gelu_uses["bf16_lookup"]:
            raise ValueError("no BF16 feed-forward graph was verified")
        manifest["gelu_table"] = {**gelu_evidence, "trace_dtype_counts": dict(gelu_uses)}
    if args.asr_qk_fusion is not None:
        if not qk_uses or any(count % 32 for count in qk_uses.values()):
            raise ValueError("Q/K fusion did not cover complete ASR layers")
        if (digest(control_manifest) != control_manifest_sha256
                or any(manifest["files"][name] != control_files[name]
                       for name in ("logmel.mlxfn", "finish.mlxfn"))):
            raise ValueError("reused control graphs changed during export")
        manifest["asr_qk_fusion"] = {
            "control_manifest_sha256": control_manifest_sha256,
            "layers_by_acoustic_rows": dict(qk_uses),
        }
    if _model_identity(model_path, profile_files) != model_identity:
        raise ValueError("checkpoint changed during bank preparation")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {len(samples)} waveform shapes; {exact_references} exact reference inputs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--corpus", type=Path, action="append", default=[], help="include a directory's WAV files")
    parser.add_argument("--wav", type=Path, action="append", default=[], help="include one 48 kHz mono PCM16 WAV")
    parser.add_argument("--samples", type=int, action="append", default=[], help="include a sample length at 16 kHz")
    parser.add_argument("--controller-rerender", action="store_true", help="verify the controller's rendered PCM instead of original WAV bytes")
    parser.add_argument("--gelu-table", action="store_true", help="export ASR and speaker graphs with an exact BF16 GELU lookup")
    parser.add_argument("--asr-qk-fusion", type=Path, metavar="CONTROL_BANK",
                        help="fuse ASR Q/K and reuse the control bank's log-mel and speaker graphs")
    parser.add_argument("--plan", action="store_true", help="list geometries without loading the model")
    args = parser.parse_args()
    try:
        samples, waveforms = plan(args)
    except (OSError, ValueError, wave.Error) as error:
        parser.error(str(error))

    if args.plan:
        print(json.dumps({"wavs": waveforms, "samples": samples}, indent=2))
        return

    output = args.output.resolve()
    if output.exists():
        parser.error("choose a new bank directory")
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "bank"
        stage.mkdir()
        prepare(args, samples, waveforms, stage)
        stage.rename(output)


if __name__ == "__main__":
    main()
