"""Time the 23 real expert pairs on routes from frozen speech. Use the locked Fast interpreter."""

import argparse
import itertools
import json
import os
from pathlib import Path
import statistics
from time import perf_counter
from unittest.mock import patch

from frontier_budget import supervise_script
from nemo_fast import Engine, projection, scoring, selection
from speech_corpus import DEFAULT_CORPUS
import stop_workload


def capture(tr, bank, pcm, start, gap, final):
    """Save the actual inputs and routes of one score, outside all timers."""
    import mlx.core as mx
    from nemo_fast.audio import CaptureAudio

    def rows(seconds):
        audio = CaptureAudio(48000, streaming=True)
        audio.push(pcm[:round(seconds * 48000) * 2])
        return tr.encode(audio.finish())

    prefix, offer, _ = scoring.initial(tr, rows(start))
    inputs = []
    apply = projection.apply

    def record(layer, weights, x, routes):
        inputs.append((layer, weights, x, routes))
        return apply(layer, weights, x, routes)

    with patch.object(projection, "apply", record):
        scoring.score(tr, bank, rows(start + gap), prefix, offer, final=final)
    if len(inputs) != 23:
        raise ValueError("Expected one score across 23 expert layers")
    mx.synchronize(tr.gen_stream)
    return inputs


def evaluate(inputs, mode):
    import mlx.core as mx

    values = []
    for layer, packed, x, routes in inputs:
        if mode == "mlx":
            values.append(layer(x, routes))
        else:
            weights = packed if mode == "packed" else (None, None)
            values.append(projection.apply(layer, weights, x, routes))
    mx.eval(*values)
    return values


def check_projections(inputs):
    """Check both intermediates independently, including FC2 on identical activated inputs."""
    import mlx.core as mx

    matches = {"packed": [0, 0], "direct": [0, 0]}
    for layer, packed, x, routes in inputs:
        width = routes.shape[-1]
        order = mx.argsort(routes.flatten())
        ids = routes.flatten()[order]
        blocks = projection.tiles(ids, layer.fc1.weight.shape[0])
        gathered = x.reshape(-1, 1, x.shape[-1])[order // width]
        first = layer.fc1(gathered, ids, sorted_indices=True)
        activated = layer.activation(first)
        second = layer.fc2(activated, ids, sorted_indices=True)
        for mode, (up, down) in (("packed", packed), ("direct", (None, None))):
            y = projection.project(layer.fc1, up, x, order, ids, blocks, True, width)
            z = projection.project(layer.fc2, down, activated, order, ids, blocks, False, width)
            matches[mode][0] += int(mx.array_equal(y, first).item())
            matches[mode][1] += int(mx.array_equal(z, second).item())
    return matches


def measure(inputs):
    import mlx.core as mx

    modes = ("mlx", "direct", "packed")
    matched = check_projections(inputs)
    reference = evaluate(inputs, "mlx")
    outputs = {}
    for mode in modes[1:]:
        values = evaluate(inputs, mode)
        outputs[mode] = sum(mx.array_equal(a, b).item() for a, b in zip(reference, values, strict=True))
    routes = [r for _, _, _, r in inputs]
    density = [r.size / len(set(r.flatten().tolist())) for r in routes]
    result = dict(tokens=routes[0].shape[-2], width=routes[0].shape[-1],
                  median_routes_per_active_expert=statistics.median(density),
                  layers=len(inputs), matching_fc1_fc2=matched, matching_outputs=outputs)
    if any(matched[m] != [23, 23] or outputs[m] != 23 for m in modes[1:]):
        return result
    times = {mode: [] for mode in modes}
    for order in itertools.permutations(modes):
        for mode in order:
            start = perf_counter()
            values = evaluate(inputs, mode)
            times[mode].append((perf_counter() - start) * 1000)
            if not all(mx.array_equal(a, b).item() for a, b in zip(reference, values, strict=True)):
                raise ValueError("Changed expert output during timing")
    result.update(samples_ms=times, median_ms={m: statistics.median(times[m]) for m in modes})
    return result


def main():
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ["NEMO_FAST_PROJECTION"] = "packed"
    tr = Engine._load(args.model)
    info = {}
    bank = projection.build(tr, info)
    if info["selected"] != "packed":
        raise RuntimeError(f"Packed comparator unavailable: {info}")
    selection.verify_math("direct")
    workload, sources = stop_workload.load_workload()
    clips = stop_workload.prepare(DEFAULT_CORPUS, workload, sources, ["long"])
    pcm = max(clips, key=lambda c: c["seconds"])["pcm"]
    report = dict(device=mx.device_info(), selection=info, cases=[])
    with args.output.open("x") as out:
        for start, gap, final in itertools.product((1.5, 16), (.25, 5), (False, True)):
            result = measure(capture(tr, bank, pcm, start, gap, final))
            result.update(prefix_seconds=start, suffix_seconds=gap, final=final)
            report["cases"].append(result)
            out.seek(0)
            json.dump(report, out, indent=2)
            out.flush()
            print(result, flush=True)
    if {r["width"] for r in report["cases"]} != {3, 6} or any(
            "median_ms" not in r for r in report["cases"]):
        raise RuntimeError("Incomplete route coverage or numerical mismatch")


if __name__ == "__main__":
    supervise_script()
    main()
