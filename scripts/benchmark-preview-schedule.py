"""CPU-only scheduling cost for a busy 12-second recording with no GPU or I/O.

Simulate an available preview worker and a completed draft at each scheduled
tick. Compare the real scheduling methods from two local engine directories.
Timing includes the schedule decision, not audio ingestion or model work.
"""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from time import perf_counter_ns

from frontier_budget import supervise_script
from speech_corpus import distribution


def load_scheduler(root, tag):
    name = f"nemo_engine.{tag}_scheduler"
    spec = spec_from_file_location(name, root / "nemo_engine" / "cohere_scheduler.py")
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load scheduler in {root}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(cs, audio, frames):
    # Skip model construction. Unsettled drafts only need the scheduling method.
    session = cs.CohereSession(1)
    runtime = object.__new__(cs.CohereRuntime)
    deadlines = []
    elapsed_ns = 0
    callbacks = 0
    for start in range(0, 3 * len(audio), frames):
        end = min((start + frames) // 3, len(audio))
        session.append_f32_bytes(memoryview(audio[start // 3:end]).cast("B"))
        now = end * 1000 // cs.SAMPLE_RATE
        before = perf_counter_ns()
        due, _, _ = runtime._eval_preview_schedule(session, now)
        elapsed_ns += perf_counter_ns() - before
        callbacks += 1
        if due:
            deadlines.append(end)
            session.last_draft_sched_ms = now
            session.draft = cs.DraftState(0, end, (1,), "active", False, "en", 0.15, 0)
    return elapsed_ns / 1e6, deadlines, callbacks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-engine", type=Path, required=True)
    parser.add_argument("--candidate-engine", type=Path, default=Path("engine"))
    parser.add_argument("--pairs", type=int, default=20)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    import numpy as np

    sys.path.insert(0, str(args.candidate_engine.resolve()))
    modules = [load_scheduler(args.control_engine, "control"), load_scheduler(args.candidate_engine, "candidate")]
    audio = (0.15 * np.sin(np.arange(12 * 16_000) * 2 * np.pi * 440 / 16_000)).astype("<f4")
    for frames in (480, 512):
        expected, calls = run(modules[0], audio, frames)[1:]
        run(modules[1], audio, frames)
        timings = [[], []]
        for pair in range(args.pairs):
            for idx in (0, 1) if pair % 2 == 0 else (1, 0):
                ms, deadlines, count = run(modules[idx], audio, frames)
                if deadlines != expected or count != calls:
                    raise ValueError(f"Different scheduling decisions at {frames} frames")
                timings[idx].append(ms)
        print(json.dumps({
            "callback_frames": frames, "callbacks": calls, "drafts": len(expected),
            "control_ms": distribution(timings[0]), "candidate_ms": distribution(timings[1]),
        }))


if __name__ == "__main__":
    supervise_script()
    main()
