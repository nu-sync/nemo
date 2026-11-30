"""Replay captured NVR1 requests against resident Rust workers and optionally MLX."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import runpy
from statistics import median
import struct
from time import perf_counter

from nemo_native_verifier import NativeVerifier


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fixture(path):
    data = path.read_bytes()
    rows, heads = struct.unpack_from("<II", data)
    payload = memoryview(data)[8:]
    meta = json.loads(path.with_suffix(".json").read_text())
    if (not 1 <= heads <= rows <= 512 or len(payload) != rows * 2688 * 2
            or len(meta["mlx_ids"]) != heads or len(meta["proposal"]) != heads - 1):
        raise ValueError(f"Invalid NVR1 fixture: {path}")
    return path, meta, rows, heads, payload


def mlx_arm(model_dir):
    import mlx.core as mx
    from mlx_audio.stt import load
    import numpy as np
    import nemo_mtp as mtp

    helper = runpy.run_path(str(Path(__file__).with_name("mlx-serve.py")))
    mx.set_cache_limit(1_000_000_000)
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    model = helper["load_local_model"](model_dir, load)
    mtp.prepare_routed_kernels()
    mtp._prepare_registers()
    if not (mtp._routes_ready and mtp._registers_ready):
        raise RuntimeError("MLX helper's routed Metal kernels are unavailable")

    def prepare(rows, heads, payload):
        inputs = mx.array(np.frombuffer(payload, dtype="<u2").reshape(1, rows, 2688)).view(mx.bfloat16)
        mx.eval(inputs)
        lm = model.llm

        def score():
            with mx.stream(mtp.generation_stream):
                cache = lm.make_cache()
                for layer in cache:
                    if isinstance(layer, mtp.MambaCache):
                        layer.recording = True
                hidden = mtp.target_hidden(lm.backbone, inputs, cache, register_weights=True)
                return mx.argmax(lm.lm_head(hidden[:, -heads:])[0], axis=-1).tolist()
        return score

    return prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="append", type=Path, default=[])
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--mlx", type=Path, help="provisioned MLX profile for a matched full pass")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("captures", nargs="+", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if bool(args.worker) != bool(args.weights) or not (args.worker or args.mlx):
        parser.error("provide --worker with --weights, --mlx, or both")
    paths = [path.resolve() for path in args.worker]
    if len(set(paths)) != len(paths):
        parser.error("provide distinct worker paths")
    bank = args.weights.resolve() if args.weights else None
    captures = [fixture(path) for path in args.captures]
    result = {
        "workers": {str(path): digest(path) for path in paths},
        "weights": str(bank) if bank else None,
        "source": json.loads((bank / "source.json").read_text()) if bank else None,
        "mlx": str(args.mlx) if args.mlx is not None else None,
        "captures": {},
    }
    with ExitStack() as stack:
        workers = {}
        for path in paths:
            workers[str(path)] = NativeVerifier(path, bank)
            stack.callback(workers[str(path)].close)
        mlx = mlx_arm(args.mlx) if args.mlx is not None else None
        for path, meta, rows, heads, payload in captures:
            arms = {name: lambda worker=worker: worker.score_request(rows, heads, payload)
                    for name, worker in workers.items()}
            if mlx is not None:
                arms["mlx"] = mlx(rows, heads, payload)
            for score in arms.values():
                score()
            runs = []
            for repeat in range(args.repeats):
                order = list(arms)
                offset = repeat % len(order)
                for name in order[offset:] + order[:offset]:
                    start = perf_counter()
                    ids = list(arms[name]())
                    elapsed = (perf_counter() - start) * 1000
                    accepted = next((i for i, pair in enumerate(zip(meta["proposal"], ids))
                                     if pair[0] != pair[1]), len(meta["proposal"]))
                    mismatch = next((i for i, pair in enumerate(zip(meta["mlx_ids"], ids))
                                     if pair[0] != pair[1]), None)
                    runs.append(dict(arm=name, ms=elapsed, ids=ids, accepted=accepted,
                                     first_id_mismatch=mismatch))
            result["captures"][str(path)] = {
                "sha256": digest(path), "oracle": meta, "runs": runs,
                "median_ms": {name: median(run["ms"] for run in runs if run["arm"] == name)
                              for name in arms},
            }
            args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
