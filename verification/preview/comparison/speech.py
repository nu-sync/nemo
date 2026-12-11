"""Generate the silent 22-second preview fixture using macOS say and ffmpeg."""

import argparse
import array
from pathlib import Path
import subprocess
import tempfile


RATE = 16_000
# Start and end frames on the same 60 fps timeline as examples/comparison.
PHRASES = [
    (18, 156, "Move the design review to Thursday at ten."),
    (204, 290, "I’ll send the latest sketches to Maya"),
    (291, 490, "and ask her to bring the color samples from yesterday’s meeting."),
    (519, 632, "Could you book the room with the tall windows?"),
    (659, 801, "I want to see how the colors look in daylight"),
    (802, 991, "before we pick the fabric for the new chairs."),
    (1128, 1215, "Let’s meet by the window."),
]


def convert(*args, data=None):
    command = [
        "ffmpeg", "-v", "error", *args, "-ar", str(RATE), "-ac", "1", "-f", "s16le", "pipe:1"
    ]
    pcm = subprocess.run(command, input=data, stdout=subprocess.PIPE, check=True)
    return array.array("h", pcm.stdout)


def render(folder):
    output = array.array("h", [0]) * (22 * RATE)
    for i, (first, last, words) in enumerate(PHRASES):
        path = folder / f"{i}.aiff"
        subprocess.run(["say", "-v", "Samantha", "-r", "205", "-o", path, words], check=True)
        speech = convert("-i", path)
        start, stop = [round(frame * RATE / 60) for frame in (first, last)]
        # Trim the voice's padding while retaining quiet consonants.
        left = next(j for j, x in enumerate(speech) if abs(x) > 90)
        right = len(speech) - next(j for j, x in enumerate(reversed(speech)) if abs(x) > 90)
        speech = speech[max(0, left - 120) : right + 120]
        tempo = len(speech) / (stop - start)
        aligned = convert(
            "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0",
            "-af", f"atempo={tempo:.6f},volume=0.26", data=speech.tobytes(),
        )[:stop - start]
        output[start : start + len(aligned)] = aligned
    return output.tobytes()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        args.output.write_bytes(render(Path(folder)))
