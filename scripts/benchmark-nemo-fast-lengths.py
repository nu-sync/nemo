"""Replay two sets of public clips near 15, 20, 30 and 45 seconds on packed Fast."""

import argparse
import json
from pathlib import Path
import tempfile

from fast_projection_replay import visit
from frontier_budget import supervise_script
from speech_corpus import DEFAULT_CORPUS
import stop_workload as stop


SETS = {
    "a": ("extended-01-river-restoration", "extended-06-field-report",
          "extended-18-river-restoration", "recipe-prefix"),
    "b": ("typical-24-design-review", "long-04-library-proposal",
          "extended-17-library-proposal", "design-review-suffix"),
}


def workload(group):
    standard, sources = stop.load_workload()
    longer, _ = stop.load_workload(path=DEFAULT_CORPUS / "long-stop-workload.json")
    clips = {c["id"]: c for c in standard["clips"] + longer["clips"]}

    # Extend two existing pause-bounded excerpts out to the recording edge.
    recipe = clips["long-02-recipe"]
    review = clips["typical-13-design-review"]
    recipe_text = (DEFAULT_CORPUS / sources[recipe["fixture"]]["text"]).read_text()
    review_text = (DEFAULT_CORPUS / sources[review["fixture"]]["text"]).read_text()
    clips["recipe-prefix"] = dict(
        fixture=recipe["fixture"], start_frame=0, end_frame=recipe["end_frame"],
        text=recipe_text[:recipe_text.index(" Put the remaining cheese")],
        capture_sha256="15f0f33d9a236becfbc89fc32d7a020b848da24385b0080cb0f376d90184bc8f",
    )
    clips["design-review-suffix"] = dict(
        fixture=review["fixture"], start_frame=review["start_frame"],
        end_frame=sources[review["fixture"]]["frames"],
        text=review_text[review_text.index("and understand which files"):],
        capture_sha256="c5a82a182d3e4dded4af5cd35e7a1ebaf507c52aff33535f2967114a5e8b1360",
    )

    anchor = "short-01-field-report"
    selected = [dict(clips[name], id=name, suite="anchor" if name == anchor else "duration")
                for name in (anchor, *SETS[group])]
    return {"clips": selected}, sources


def inputs(folder, group):
    selected, sources = workload(group)
    result = []
    for clip in stop.prepare(DEFAULT_CORPUS, selected, sources, ("anchor", "duration")):
        path = folder / (clip["id"] + ".wav")
        path.write_bytes(stop.wav_bytes(clip["pcm"]))
        result.append((path, clip["suite"], clip["text"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("group", choices=SETS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    binary = args.app.resolve(strict=True) / "Contents/MacOS/nemo"
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        report = visit(binary, args.models.resolve(strict=True), folder / "data", "packed",
                       inputs(folder, args.group))
        with args.output.open("x") as out:
            print(json.dumps(report, indent=2), file=out)


if __name__ == "__main__":
    supervise_script()
    main()
