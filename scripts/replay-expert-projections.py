"""Replay the real FC1 and FC2 projections from one captured NVR1 request."""

import argparse
import hashlib
import json
from math import isfinite, prod
import os
from pathlib import Path
import runpy
from statistics import median
import struct
import subprocess


def summarize(path, layer, warmups, samples, weight_sets):
    markers = [json.loads(line) for line in path.read_text().splitlines()
               if line.startswith('{"event":"metal_expert_')]
    layouts = [item for item in markers if item["event"] == "metal_expert_layer"]
    geometries = [item for item in markers if item["event"] == "metal_expert_geometry"]
    timings = [item for item in markers if item["event"] == "metal_expert_projection"]
    projections = ("fc1", "fc2")
    arms = ("reused", "rotating")
    expected = {(projection, pair, arm) for projection in projections
                for pair in range(warmups + samples) for arm in arms}
    if (len(layouts) != 1 or len(geometries) != len(projections)
            or {item["projection"] for item in geometries} != set(projections)
            or any(item["weight_sets"] != weight_sets for item in geometries)
            or any(item["layer"] != layer or item["pid"] != layouts[0]["pid"] for item in markers)
            or len(timings) != len(expected)
            or {item["run"] for item in timings} != set(range(len(expected)))
            or {(item["projection"], item["pair"], item["arm"]) for item in timings} != expected
            or any(item["warmup"] is not (item["pair"] < warmups)
                   or item["bf16_exact"] is not True
                   or not isfinite(item["gpu_ms"]) or item["gpu_ms"] <= 0
                   or item["conditioning_dispatches"] != weight_sets - 1
                   or item["weight_set"] != item["pair"] % weight_sets
                   for item in timings)):
        raise ValueError("Missing or inconsistent expert replay diagnostics")
    layout = layouts[0]
    for geometry in geometries:
        groups = prod(n // width for n, width in zip(geometry["grid"], geometry["threadgroup"], strict=True))
        groups_per_row_tile = groups // len(layout["tile_live_rows"])
        row_flops = 2 * geometry["input_width"] * geometry["output_width"]
        geometry.update(
            live_threadgroups=layout["live_tiles"] * groups_per_row_tile,
            empty_threadgroups=layout["empty_tiles"] * groups_per_row_tile,
            logical_active_weight_bytes=geometry["bytes_per_weight_set"] * layout["active_experts"] // 128,
            useful_dot_flops=row_flops * layout["routed_rows"],
            issued_dot_flops_estimate=row_flops * (layout["routed_rows"] + layout["padded_rows"]),
        )
    retained = {(item["projection"], item["pair"], item["arm"]): item["gpu_ms"]
                for item in timings if not item["warmup"]}
    summaries = {}
    for projection in projections:
        values = {arm: [retained[(projection, pair, arm)] for pair in range(warmups, warmups + samples)]
                  for arm in arms}
        deltas = [b - a for a, b in zip(values["reused"], values["rotating"], strict=True)]
        summaries[projection] = {
            arm: {"median_gpu_ms": median(timing), "min_gpu_ms": min(timing), "max_gpu_ms": max(timing)}
            for arm, timing in values.items()
        }
        summaries[projection]["median_paired_rotating_minus_reused_gpu_ms"] = median(deltas)
    return layout, geometries, timings, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True, help="Worker settings receipt such as next-control.json")
    parser.add_argument("--layer", type=int, required=True, help="Zero-based decoder block index")
    parser.add_argument("--warmups", type=int, default=2, help="Warmup pairs per projection")
    parser.add_argument("--samples", type=int, default=8, help="Retained pairs per projection")
    parser.add_argument("--weight-sets", type=int, default=3, help="Bit-identical sets including the original")
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory")
    args = parser.parse_args()
    if args.layer < 0 or args.warmups < 0 or args.samples < 1 or args.weight_sets < 2:
        parser.error("expected a nonnegative layer and warmups, positive samples, and at least two weight sets")

    replay = runpy.run_path(str(Path(__file__).with_name("replay-native-verifier.py")))
    fixture, digest = replay["fixture"], replay["digest"]
    capture, oracle, rows, heads, embeddings = fixture(args.capture.resolve())
    request = struct.pack("<II", rows, heads) + embeddings
    receipt = args.receipt.resolve()
    settings = json.loads(receipt.read_text())["worker_settings"]
    weights = Path(settings["NEMO_RUST_VERIFIER_WEIGHTS"]).resolve()
    worker = args.worker.resolve()
    env = {name: value for name, value in os.environ.items() if not name.startswith("NEMO_RUST_VERIFIER")}
    env.update({name: value for name, value in settings.items() if name.startswith("NEMO_RUST_VERIFIER_")})
    command = [str(worker), str(weights), "--expert-replay", str(args.layer),
               str(args.warmups), str(args.samples), str(args.weight_sets)]
    args.output.mkdir()
    log = args.output / "worker.log"
    with log.open("wb") as stream:
        completed = subprocess.run(command, env=env, input=request, stdout=subprocess.PIPE, stderr=stream)
    if completed.returncode:
        raise SystemExit(f"Expert replay failed with exit {completed.returncode}. See {log}")
    actual = completed.stdout
    if not actual.startswith(b"NVR1") or len(actual) != 4 + heads * 4:
        raise ValueError("Unexpected NVR1 reply")
    ids = list(struct.unpack_from(f"<{heads}I", actual, 4))
    accepted = next((i for i, (offer, score) in enumerate(zip(oracle["proposal"], ids))
                     if offer != score), len(oracle["proposal"]))
    if ids != oracle["mlx_ids"] or accepted != oracle["accepted"]:
        raise ValueError("Greedy IDs or acceptance differ from the pinned MLX capture")
    layout, geometries, timings, summaries = summarize(log, args.layer, args.warmups, args.samples,
                                                       args.weight_sets)
    if (layout["original_rows"] != rows or layout["scored_rows"] != heads
            or (settings.get("NEMO_RUST_VERIFIER_REQUIRE_PREFIX") == "1" and not layout["prefix_admitted"])):
        raise ValueError("The worker did not use the requested NVR1 geometry and prefix admission")
    report = {
        "worker": str(worker), "worker_sha256": digest(worker),
        "receipt": str(receipt), "receipt_sha256": digest(receipt), "worker_settings": settings,
        "weights": str(weights), "weight_bank_source_sha256": digest(weights / "source.json"),
        "capture": str(capture), "capture_sha256": hashlib.sha256(request).hexdigest(),
        "oracle_sha256": digest(capture.with_suffix(".json")), "greedy_ids": ids,
        "accepted": accepted, "greedy_ids_and_acceptance_exact": True,
        "warmup_pairs": args.warmups, "retained_pairs": args.samples,
        "layout": layout, "geometries": geometries, "timings": timings, "summaries": summaries,
    }
    (args.output / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.output / "replay.json")


if __name__ == "__main__":
    main()
