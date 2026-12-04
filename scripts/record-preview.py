#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10"]
# ///
"""Make an audio-synced MP4 from real, offscreen Nemo panels. No screen or mic capture."""

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "benchmarks/speech/audio/010s-garden.flac"
FPS = 30
SIZE = (1280, 720)


def background():
    ramp = Image.linear_gradient("L").resize(SIZE)
    image = ImageOps.colorize(ramp, "#f7faff", "#d5e2f3").convert("RGBA")
    draw = ImageDraw.Draw(image)
    font = "/System/Library/Fonts/HelveticaNeue.ttc"
    draw.text((64, 46), "Nemo", font=ImageFont.truetype(font, 36), fill="#172539")
    draw.text((178, 56), "Live dictation", font=ImageFont.truetype(font, 23), fill="#47607a")
    return image


def panel(canvas, path, bottom, width, scale):
    with Image.open(path) as source:
        size = (round(width * scale), max(1, round(source.height * width * scale / source.width)))
        image = source.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
    x, y = (canvas.width - image.width) // 2, bottom - image.height
    shadow = Image.new("L", canvas.size)
    shadow.paste(image.getchannel("A"), (x, y + 7))
    canvas.paste((36, 52, 74, 255), mask=shadow.filter(ImageFilter.GaussianBlur(12)).point(lambda v: v // 5))
    canvas.alpha_composite(image, (x, y))


def encode(folder, rows, duration, output):
    times = [float(row[0]) for row in rows]
    captions = {r[2] for r in rows} - {"-"}
    heights = []
    for name in [*captions, "final.png"]:
        with Image.open(folder / name) as image:
            heights.append(image.height * 1120 / image.width)
    scale = min(1., 394 / max(heights))
    base = background()
    stop = math.ceil(duration * FPS)
    command = ["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", "1280x720", "-framerate", str(FPS),
               "-i", "-", "-i", str(folder / "audio.wav"), "-map", "0:v", "-map", "1:a",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "160k", "-af", "apad", "-shortest",
               "-movflags", "+faststart", str(output)]
    shown = []
    last = None
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for i in range(stop + 2 * FPS):
                index = max(0, bisect_right(times, i / FPS) - 1) if i < stop else -1
                if index != last:
                    image = base.copy()
                    if index == -1:
                        panel(image, folder / "final.png", 360 + round(heights[-1] * scale / 2), 1120, scale)
                    else:
                        _, meter, draft, busy = rows[index]
                        shown.append((i / FPS, meter, draft, busy))
                        if draft != "-":
                            panel(image, folder / draft, 544, 1120, scale)
                        panel(image, folder / meter, 544 + round(104 * scale), 768, scale)
                    pixels = image.convert("RGB").tobytes()
                    last = index
                encoder.stdin.write(pixels)
        finally:
            encoder.stdin.close()
    if encoder.returncode:
        raise RuntimeError("Video encoding failed")
    return shown


def sheet_steps(frames, matched):
    """Select only native panels that actually appeared in the encoded movie."""
    steps = []
    drafts = [row for row in frames if row[2] != "-"]
    opening = [r for r in frames if r[0] < (drafts[0][0] if drafts else 0.5)]
    if opening:
        row = next((r for r in reversed(opening) if r[3] == "false"), opening[0])
        steps.append((row[0], "Recording starts", "The timer tracks the audio.", [row[1]]))
    if drafts:
        early, late = drafts[len(drafts) // 4], drafts[-1]
        steps.append((early[0], "Live draft", "These words can still change.", [early[2], early[1]]))
        if late[2] != early[2]:
            steps.append((late[0], "Later draft", "Nemo revises the text as you speak.", [late[2], late[1]]))
    result = "Exact match with the reference." if matched else "No reference supplied."
    steps.append((None, "Final transcript", result, ["final.png"]))
    return steps


def contact_sheet(folder, frames, duration, matched, output):
    steps = sheet_steps(frames, matched)
    fonts = Path("/System/Library/Fonts/Supplemental")

    def font(name, size):
        return ImageFont.truetype(str(fonts / (name + ".ttf")), size)

    ink, green = "#153d37", "#16745e"
    sheet = Image.new("RGB", (1520, 222 + 320 * len(steps)), "#f7f6f1")
    draw = ImageDraw.Draw(sheet)
    draw.text((60, 39), "NEMO    /    PACED REPLAY", font=font("Arial Bold", 22), fill=green)
    draw.text((58, 79), "From speech to a final transcript", font=font("Georgia", 62), fill=ink)
    draw.text((60, 168), f"One {duration:g}-second recording through Nemo Fast. "
              "The panels below come from the same run as the video.",
              font=font("Arial", 29), fill=ink)
    for i, (time, title, detail, names) in enumerate(steps):
        top = 222 + 320 * i
        draw.line((60, top, 1460, top), fill="#a4bcb1", width=2)
        stamp = "AFTER STOP" if time is None else f"VIDEO  {time:.2f} s"
        draw.text((60, top + 76), f"{i+1:02}   /   {stamp}", font=font("Arial Bold", 23), fill=green)
        draw.text((60, top + 122), title, font=font("Arial Bold", 36), fill=ink)
        draw.text((60, top + 181), detail, font=font("Arial", 25), fill=ink)
        panels = []
        for name in names:
            with Image.open(folder / name) as image:
                panels.append(image.convert("RGBA"))
        gap = 14 * (len(panels) - 1)
        # Keep the bar at the same scale with or without a draft above it.
        width = 940 if names[0] == "final.png" or len(panels) > 1 else 940 * 384 / 560
        scale = min(width / panels[0].width, (254 - gap) / sum(p.height for p in panels))
        y = top + (320 - gap - round(scale * sum(p.height for p in panels))) // 2
        for panel_image in panels:
            size = tuple(max(1, round(scale * v)) for v in panel_image.size)
            tile = panel_image.resize(size, Image.Resampling.LANCZOS)
            sheet.paste(tile, (990 - tile.width // 2, y), tile)
            y += tile.height + 14
    sheet.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="?", type=Path, default=SAMPLE)
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "artifacts/live-dictation.mp4")
    parser.add_argument("--reference", type=Path, help="Require exact final text from this UTF-8 file")
    parser.add_argument("--contact-sheet", action="store_true",
                        help="Also save a PNG beside the MP4 with native panels from the same replay")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new output path to preserve the existing video")
    sheet = output.with_suffix(".png")
    if args.contact_sheet and (sheet == output or sheet.exists()):
        parser.error("Choose a fresh movie and contact sheet name")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            parser.error(f"{tool} is required")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nemo-movie-", dir=output.parent) as temp:
        folder = Path(temp)
        wav = folder / "audio.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(args.audio.resolve()),
                        "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(wav)], check=True)
        with wave.open(str(wav)) as audio:
            duration = audio.getnframes() / audio.getframerate()
        if not 0.25 <= duration <= 300:
            parser.error("Use a clip between 0.25 and 300 seconds for the video demo")
        run = subprocess.run([ROOT / "scripts/try-live-preview.sh", "--wav", wav, "--frames", folder],
                             text=True, stdout=subprocess.PIPE, check=True)
        reference = args.reference
        if reference is None and args.audio.resolve() == SAMPLE:
            reference = ROOT / "benchmarks/speech/text/010s-garden.txt"
        if reference and reference.read_text().strip() != run.stdout.strip():
            raise RuntimeError("Final text differs from the supplied reference")
        rows = [line.split("\t") for line in (folder / "frames.tsv").read_text().splitlines()]
        if not rows or not run.stdout.strip() or float(rows[-1][0]) < duration - .25:
            raise RuntimeError("Incomplete replay or empty final transcript")
        drafts = {r[2] for r in rows} - {"-"}
        busy = sum(r[3] == "true" for r in rows)
        changes = sum(a[3] != b[3] for a, b in zip(rows, rows[1:]))
        if args.audio.resolve() == SAMPLE and (len(drafts) < 2 or not 0 < busy < len(rows)):
            raise RuntimeError("Sample did not exercise draft updates and both activity states")
        movie = folder / "demo.mp4"
        shown = encode(folder, rows, duration, movie)
        info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
            "stream=codec_type:format=duration", "-of", "json", movie]))
        if ({s["codec_type"] for s in info["streams"]} != {"audio", "video"}
                or abs(float(info["format"]["duration"]) - duration - 2) > .15):
            raise RuntimeError("Missing stream or unexpected video duration")
        if args.contact_sheet:
            png = folder / "sheet.png"
            contact_sheet(folder, shown, duration, reference is not None, png)
            png.chmod(0o600)
            sheet.hardlink_to(png)
            print(f"Contact sheet saved to {sheet}")
        movie.chmod(0o600)
        output.hardlink_to(movie)
        print(f"{output}  |  {len(drafts)} drafts, {busy} updating frames, "
              f"{len(rows)-busy} listening frames, activity changes: {changes}")
        if reference:
            print("Final text matched the reference.")


if __name__ == "__main__":
    main()
