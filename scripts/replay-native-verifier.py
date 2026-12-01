"""Replay captured NVR1 requests against resident Rust workers and optionally MLX."""

import argparse
from contextlib import ExitStack
from itertools import groupby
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


def mlx_arm(model_dir, cached=False):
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

    lm = model.llm
    cache = None
    previous_rows = previous_prefix = 0

    def prepare(rows, heads, payload, prefix=0):
        inputs = mx.array(np.frombuffer(payload, dtype="<u2").reshape(1, rows, 2688)).view(mx.bfloat16)
        mx.eval(inputs)

        def score():
            nonlocal cache, previous_rows, previous_prefix
            with mx.stream(mtp.generation_stream):
                if prefix:
                    keep = prefix - previous_prefix
                    lm.finish_verification(cache, keep, previous_rows - keep)
                    mx.eval([layer.state for layer in cache])
                else:
                    cache = lm.make_cache()
                for layer in cache:
                    if isinstance(layer, mtp.MambaCache):
                        layer.recording = True
                hidden = mtp.target_hidden(lm.backbone, inputs, cache, register_weights=not (cached and prefix))
                previous_rows, previous_prefix = rows, prefix
                return mx.argmax(lm.lm_head(hidden[:, -heads:])[0], axis=-1).tolist()
        return score

    return prepare



def replay(captures, workers, mlx, repeats, chained):
    """Alternate resident arms without skipping a cache transition."""
    passes = {}
    previous = None
    expected_prefix = 0
    for path, meta, rows, heads, payload in captures:
        prefix = rows - meta["mlx_pass_rows"] if chained else 0
        width_bytes = 2688 * 2
        start = prefix * width_bytes
        if chained and (prefix != expected_prefix or heads > rows - prefix
                        or (prefix and payload[:start] != previous[:start])):
            raise ValueError(f"Missing or incompatible committed history: {path}")
        previous = payload
        expected_prefix = rows - heads + 1 + meta["accepted"]
        arms = {}
        for name, worker in workers.items():
            def score(worker=worker, rows=rows, heads=heads, payload=payload, prefix=prefix, start=start):
                if worker.cached:
                    return worker.score_request(rows - prefix, heads, payload[start:], prefix=prefix)
                return worker.score_request(rows, heads, payload)

            arms[name] = score
        if mlx is not None:
            arms["mlx"] = mlx(rows - prefix, heads, payload[start:], prefix)
        passes[str(path)] = (meta, arms, [], digest(path))
    for repeat in range(repeats + 1):
        for meta, arms, runs, _ in passes.values():
            order = list(arms)
            offset = repeat % len(order)
            for name in order[offset:] + order[:offset]:
                start = perf_counter()
                ids = list(arms[name]())
                elapsed = (perf_counter() - start) * 1000
                if repeat == 0:
                    continue
                accepted = next((i for i, pair in enumerate(zip(meta["proposal"], ids))
                                 if pair[0] != pair[1]), len(meta["proposal"]))
                mismatch = next((i for i, pair in enumerate(zip(meta["mlx_ids"], ids))
                                 if pair[0] != pair[1]), None)
                runs.append(dict(arm=name, ms=elapsed, ids=ids, accepted=accepted,
                                 first_id_mismatch=mismatch))
    return {path: {"sha256": sha256, "oracle": meta, "runs": runs,
                   "median_ms": {name: median(run["ms"] for run in runs if run["arm"] == name)
                                 for name in arms}}
            for path, (meta, arms, runs, sha256) in passes.items()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="append", type=Path, default=[])
    parser.add_argument("--cached-worker", action="append", type=Path, default=[])
    parser.add_argument("--chain", action="store_true", help="replay a complete sequence in each capture directory")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--mlx", type=Path, help="provisioned MLX profile for matched scoring")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("captures", nargs="+", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    paths = {path.resolve(): cached for files, cached in ((args.worker, False), (args.cached_worker, True))
             for path in files}
    if bool(paths) != bool(args.weights) or not (paths or args.mlx):
        parser.error("provide workers with --weights, --mlx, or both")
    if args.cached_worker and not args.chain:
        parser.error("--cached-worker requires --chain")
    if len(paths) != len(args.worker) + len(args.cached_worker):
        parser.error("provide distinct worker paths")
    bank = args.weights.resolve() if args.weights else None
    captures = [fixture(path) for path in args.captures]
    result = {
        "workers": {str(path): digest(path) for path in paths},
        "cached_workers": [str(path) for path, cached in paths.items() if cached],
        "weights": str(bank) if bank else None,
        "source": json.loads((bank / "source.json").read_text()) if bank else None,
        "mlx": str(args.mlx) if args.mlx is not None else None,
        "captures": {},
    }
    with ExitStack() as stack:
        workers = {}
        for path, cached in paths.items():
            workers[str(path)] = NativeVerifier(path, bank, cached=cached)
            stack.callback(workers[str(path)].close)
        mlx = mlx_arm(args.mlx, args.chain) if args.mlx is not None else None
        ordered = sorted(captures, key=lambda capture: capture[0]) if args.chain else captures
        groups = (
            (list(group) for _, group in groupby(ordered, lambda capture: capture[0].parent))
            if args.chain else ([capture] for capture in ordered)
        )
        for group in groups:
            result["captures"].update(replay(group, workers, mlx, args.repeats, args.chain))
            args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
