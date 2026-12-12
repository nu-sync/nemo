# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3"]
# ///
"""Build a private, offline, sample-aligned listening comparison from mono clips."""

import argparse
import base64
import json
import math
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

MAX_SECONDS = 121  # Allow the final drain of a 120 s Nemo recording.
MAX_SAMPLES = 24_000_000  # Bound total embedded review audio, including variants.
FLOOR = 1e-16
BASELINE = "Original"


def decode(path):
    """Decode once to float. AAC reconstruction can exceed the PCM16 rails."""
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in {".m4a", ".wav", ".flac", ".mp3"}:
        raise ValueError("Supply local M4A, WAV, FLAC or MP3 files")
    # Restrict both demuxers and protocols. Do not follow playlist URLs.
    source = [
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,mp4,m4a,3gp,3g2,mj2,wav,flac,mp3",
        "-i",
        str(path),
    ]
    probe = subprocess.check_output(
        [
            "ffprobe",
            *source,
            "-select_streams",
            "a",
            "-show_entries",
            "stream=channels,sample_rate,codec_name",
            "-of",
            "json",
        ],
        timeout=15,
    )
    tracks = json.loads(probe)["streams"]
    if len(tracks) != 1 or tracks[0]["channels"] != 1:
        raise ValueError("Expected one mono track. Inspect and select channels explicitly first.")
    rate = int(tracks[0]["sample_rate"])
    if not 8000 <= rate <= 96000:
        raise ValueError("Use an 8–96 kHz mono source")
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            *source,
            "-map",
            "0:a:0",
            "-t",
            str(MAX_SECONDS + 1),
            "-f",
            "f32le",
            "-",
        ],
        timeout=30,
    )
    x = np.frombuffer(data, "<f4")
    if not rate // 10 <= x.size <= rate * MAX_SECONDS or not np.isfinite(x).all():
        raise ValueError(f"Use finite audio between 0.1 and {MAX_SECONDS} seconds")
    return x, rate, tracks[0]["codec_name"]


def marks_for(raw, length, rate):
    """Half-open times in seconds. Never use evaluation audio to fit the noise profile."""
    names = ("fit", "room", "voice", "event")
    if not isinstance(raw, dict) or set(raw) - set(names):
        raise ValueError("Expected an object with fit, room, voice or event intervals")
    marks = {k: [] for k in names}
    seen = []
    for k, pairs in raw.items():
        if not isinstance(pairs, list):
            raise TypeError(f"Expected a list of {k} intervals")
        for pair in pairs:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in pair)
            ):
                raise ValueError(f"Invalid {k} interval")
            a, b = (round(t * rate) for t in pair)
            if not (0 <= a < b <= length) or b - a < rate * 0.04:
                raise ValueError(f"Check {k} bounds and minimum duration of 40 ms")
            if any(a < end and start < b for start, end in seen):
                raise ValueError("Use nonoverlapping fit, room, voice and event regions")
            seen.append((a, b))
            marks[k].append((a, b))
    return marks


def db(power):
    return 10 * math.log10(max(float(power), FLOOR))


def power(x):
    return np.mean(np.square(x, dtype=np.float64))


def level(x, regions):
    if not regions:
        return None
    return db(sum(power(x[a:b]) * (b - a) for a, b in regions) / sum(b - a for a, b in regions))


def spectrum(x, rate):
    """20 ms, nonoverlapping Hann frames, mean-square energy in the listening band."""
    step = round(rate * 0.02)
    rows = x[: len(x) // step * step].reshape(-1, step)
    window = np.hanning(step).astype("f")
    hz = np.fft.rfftfreq(step, 1 / rate)
    bins = (hz >= 120) & (hz < 8000)
    values = []
    for block in range(0, len(rows), 256):
        z = np.fft.rfft(rows[block : block + 256] * window)
        values.append((np.abs(z[:, bins]) ** 2).sum(axis=1, dtype=np.float64))
    return np.concatenate(values) * (2 / (step * np.sum(window**2)))


def voice_frames(energies, rate, voice):
    step = round(rate * 0.02)
    start = np.arange(energies.size) * step
    if voice:
        selected = np.zeros(len(start), dtype=bool)
        for a, b in voice:
            selected |= (start >= a) & (start + step <= b)
    else:
        # A consistent audition level when unmarked. This is not a speech detector.
        low, high = np.percentile(energies, [60, 98])
        selected = (energies >= low) & (energies <= high)
    return selected & (energies > FLOOR)


def subtract_tone(x, rate, hz):
    """Subtract a local sinusoidal projection, leaving some energy at the target."""
    hop = round(rate * 0.04)
    width = 4 * hop
    pad = width - hop
    y = np.pad(x, (pad, pad + (-len(x)) % hop))
    frames = np.lib.stride_tricks.sliding_window_view(y, width)[::hop]
    phi = np.arange(width) * (2 * np.pi * hz / rate)
    window = np.hanning(width + 1)[:-1].astype("f")
    basis = np.array((np.sin(phi), np.cos(phi)), dtype="f") * window
    # Factor two from quadrature projection cancels the Hann overlap of two.
    coeff = np.einsum("ij,kj->ik", frames, basis) * (0.88 / window.sum())
    for i in range(4):
        block = basis[:, i * hop : (i + 1) * hop]
        y[i * hop : (i + len(frames)) * hop] -= np.einsum("ij,jk->ik", coeff, block).ravel()
    return y[pad : pad + len(x)].copy()


def plan(rate):
    hop = round(rate * 0.010)
    size = 4 * hop
    window = np.sqrt(np.hanning(size + 1)[:-1]).astype("f")
    hz = np.fft.rfftfreq(size, 1 / rate)
    # A smooth fixed bass shelf. Keep the rest of the spectrum at unity.
    shelf = np.power(10, -12 * np.clip((100 - hz) / 45, 0, 1) / 20).astype("f")
    return hop, window, shelf


def profile(x, rate, ranges, tone=None):
    if not ranges:
        return None
    hop, win, _ = plan(rate)
    blocks = []
    for a, b in ranges:
        if b - a >= len(win):
            # Project only the calibration samples. Adjacent speech and held-out
            # pauses must never enter this noncausal window.
            segment = subtract_tone(x[a:b], rate, tone) if tone else x[a:b]
            blocks.append(np.lib.stride_tricks.sliding_window_view(segment, len(win))[::hop])
    if sum(b - a for a, b in ranges) < rate * 0.2 or sum(map(len, blocks)) < 16:
        raise ValueError("Mark at least 0.2 s of representative room sound for fit")
    # A short room estimate, independent of voice, room checks and protected events.
    stride = math.ceil(sum(map(len, blocks)) / 400)
    rows = np.concatenate([block[::stride] for block in blocks])
    return np.median(np.abs(np.fft.rfft(rows * win)) ** 2, axis=0) / math.log(2)


def smooth(v, axis):
    pads = [(0, 0), (0, 0)]
    pads[axis] = (1, 1)
    a = np.pad(v, pads, mode="edge")
    if axis == 0:
        return (a[:-2] + 2 * v + a[2:]) * 0.25
    return (a[:, :-2] + 2 * v + a[:, 2:]) * 0.25


def filter_clip(x, rate, noise=None, depth=0, shelf=True):
    """Offline reference. Fourfold overlap and two neighboring frames on each side."""
    hop, win, bass = plan(rate)
    pad = 3 * hop
    padded = np.pad(x, (pad, pad + (-len(x)) % hop))
    frames = np.lib.stride_tricks.sliding_window_view(padded, len(win))[::hop]
    result = np.zeros_like(padded)
    if depth and noise is None:
        raise ValueError("Broadband reduction requires a room profile")
    if depth:
        quiet = smooth(noise[None, :], 1)
    # Keep FFT work space bounded. Include neighbors so blocks have no seam.
    for start in range(0, len(frames), 128):
        end = min(start + 128, len(frames))
        lo = max(0, start - 2)
        z = np.fft.rfft(frames[lo : end + 2] * win)
        if depth:
            observed = smooth(smooth(np.abs(z) ** 2, 0), 1)
            mask = np.minimum(1, quiet / (observed + 1e-12))
            z *= np.exp((-math.log(10) / 20 * depth) * smooth(smooth(mask, 1), 0))
        if shelf:
            z *= bass
        rebuilt = np.fft.irfft(z[start - lo : end - lo], n=len(win)) * win * 0.5
        for quarter in range(4):
            offset = (start + quarter) * hop
            result[offset : offset + (end - start) * hop] += rebuilt[
                :, quarter * hop : (quarter + 1) * hop
            ].ravel()
    return result[pad : pad + len(x)].copy()


def si_sdr(x, clean):
    if clean is None:
        return None
    ref = clean.astype(np.float64) - clean.mean(dtype=np.float64)
    test = x.astype(np.float64) - x.mean(dtype=np.float64)
    if power(ref) <= FLOOR or power(test) <= FLOOR:
        return None
    target = ref * np.sum(test * ref) / np.sum(ref * ref)
    target_power, error = power(target), power(test - target)
    if target_power <= FLOOR or error <= FLOOR:
        return None
    return db(target_power) - db(error)


def reference_gain(signal, clean):
    """Level of the known target in a marked interval after matching."""
    ref = clean.astype(np.float64) - clean.mean(dtype=np.float64)
    if power(ref) <= FLOOR:
        return None
    scale = float(np.sum(signal * ref) / np.sum(ref * ref))
    return db(scale**2) if scale > 0 else None


def same_timeline(x, rate, path):
    y, other_rate, _ = decode(path)
    if rate != other_rate or len(x) != len(y):
        raise ValueError("Candidate/reference must match input rate and frame count")
    # Check the strongest 1 s, at native resolution. Reject ambiguous comparisons.
    size = min(len(x), rate)
    blocks = np.arange(0, len(x) - size + 1, max(1, size // 2))
    starts = np.unique(np.append(blocks, len(x) - size))
    begin = max(starts, key=lambda i: np.var(x[i : i + size], dtype=np.float64))
    a = x[begin : begin + size].astype(np.float64)
    b = y[begin : begin + size].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    corr = np.fft.irfft(np.fft.rfft(a) * np.fft.rfft(b).conj(), n=size)
    scale = size * math.sqrt(power(a) * power(b))
    if scale <= FLOOR or np.argmax(np.abs(corr)) != 0 or corr[0] < 0.2 * scale:
        raise ValueError(
            "Ambiguous alignment, delay or polarity. Check the waveform before comparing."
        )
    return y


def band_share(x, rate, intervals):
    """Proportion of original energy per band. Window pairs cover even the edges."""
    if not intervals:
        return None
    hop = round(rate * 0.05)
    size = 2 * hop
    win = np.sqrt(np.hanning(size + 1)[:-1]).astype("f")
    bins = np.fft.rfftfreq(size, 1 / rate)
    bins[-1] = np.nextafter(rate / 2, 0.0)
    energy = np.zeros_like(bins)
    for start, end in intervals:
        pad = np.pad(x[start:end], (hop, hop + (start - end) % hop))
        rows = np.lib.stride_tricks.sliding_window_view(pad, size)[::hop]
        for offset in range(0, len(rows), 64):
            block = np.fft.rfft(rows[offset : offset + 64] * win)
            energy += np.sum(abs(block) ** 2, axis=0, dtype=np.float64)
    energy[[0, -1]] *= 0.5
    total = energy.sum()
    if total <= FLOOR:
        return None
    groups = np.searchsorted([100, 300, 2000, 8000], bins, side="right")
    shares = np.bincount(groups, weights=energy) / total
    return shares.tolist()


def sound_facts(x, rate, marks):
    peak = np.argmax(np.abs(x))
    speech = level(x, marks["voice"])
    pause = level(x, marks["room"])
    usable = speech is not None and pause is not None and min(speech, pause) > db(FLOOR)
    facts = {
        "voice_dbfs": speech,
        "room_dbfs": pause,
        "contrast_db": speech - pause if usable else None,
        "peak_dbfs": db(float(x[peak]) ** 2),
        "peak_s": peak / rate,
        "over_full_scale": int((np.abs(x) >= 1).sum()),
        "room_lines_hz": [],
        "band_share": {key: band_share(x, rate, marks[key]) for key in ("voice", "room", "event")},
    }
    for a, b in marks["room"]:
        if b - a < rate * 0.25 or power(x[a:b]) <= FLOOR:
            continue
        hz = np.fft.rfftfreq(b - a, 1 / rate)
        band = np.where((hz >= 20) & (hz < 100))[0]
        mag = np.abs(np.fft.rfft(np.hanning(b - a) * x[a:b]))
        facts["room_lines_hz"].append(round(float(hz[band[np.argmax(mag[band])]]), 2))
    return facts


def compare(x, y, rate, marks, energy, selected, clean=None):
    """Measure unchanged timestamps. Level match in the source's own speech windows."""
    trial = spectrum(y, rate)
    has_voice = bool(selected.any())
    delta = db(trial[selected].mean()) - db(energy[selected].mean()) if has_voice else None
    adjust = float(np.clip(-(delta or 0), -3, 3))
    matched = y * np.float32(10 ** (adjust / 20))
    diff = x - matched
    room, voice = marks["room"], marks["voice"]
    changes = 10 * np.log10((trial[selected] + FLOOR) / (energy[selected] + FLOOR)) + adjust
    stats = {
        "match_db": adjust,
        "raw_voice_band_change_db": delta,
        "match_limited": delta is not None and abs(delta) > 3,
        "voice_p95_abs_db": float(np.percentile(np.abs(changes), 95)) if has_voice else None,
        "room_change_db": level(matched, room) - level(x, room) if room else None,
        "signal_change_in_voice_db": level(diff, voice) - level(x, voice) if voice else None,
        "event_change_db": [level(matched, [r]) - level(x, [r]) for r in marks["event"]],
        "reference_event_gain_db": (
            [reference_gain(matched[a:b], clean[a:b]) for a, b in marks["event"]]
            if clean is not None
            else None
        ),
        "si_sdr_db": si_sdr(y, clean),
        "peak_dbfs": db(float(np.max(np.abs(y))) ** 2),
        "over_full_scale": int((np.abs(y) >= 1).sum()),
    }
    return matched, stats


def pack_pcm(x, gain):
    pcm = np.rint(x * (32768.0 * gain)).clip(-32768, 32767).astype("<i2")
    return base64.b64encode(pcm.tobytes()).decode("ascii")


def export_wavs(out, index, rate, samples):
    for number, encoded in enumerate(samples.values()):
        with wave.open(str(out / f"clip-{index}-v{number}.wav"), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", ""))
            wav.writeframes(base64.b64decode(encoded))


def render_clip(x, rate, codec, marks, depths, custom, clean, tone=None, learned=None):
    energy = spectrum(x, rate)
    selected = voice_frames(energy, rate, marks["voice"])
    signals = {BASELINE: x, "Bass shelf": filter_clip(x, rate)}
    base = x
    prefix = ""
    if tone:
        base = subtract_tone(x, rate, tone)
        signals[f"{tone:g} Hz cut"] = base
        prefix = f"{tone:g} Hz cut + "
    noise = learned if learned is not None else profile(x, rate, marks["fit"], tone)
    if noise is not None:
        for depth in depths:
            signals[f"{prefix}{depth:g} dB noise reduction cap"] = filter_clip(
                base, rate, noise, depth, shelf=False
            )
    if clean is not None:
        signals["Clean reference"] = clean
    for label, path in custom:
        if label in signals:
            raise ValueError("Candidate labels must be unique")
        signals[label] = same_timeline(x, rate, path)
    metrics = {}
    for label, y in signals.items():
        signals[label], metrics[label] = compare(x, y, rate, marks, energy, selected, clean)
    # Use one shared, downward-only playback gain. Include the difference in headroom.
    peak = max(max(abs(y).max(), abs(x - y).max()) for y in signals.values())
    headroom = min(1.0, 0.89 / max(float(peak), 1e-10))
    report = dict(
        rate=rate,
        frames=len(x),
        tone_hz=tone,
        depths_db=depths if noise is not None else [],
        codec=codec,
        seconds=len(x) / rate,
        match_source="marked voice" if marks["voice"] else "level estimate",
        voice_band_dbfs=db(energy[selected].mean()) if selected.any() else None,
        playback_gain_db=db(headroom**2),
        regions={k: [[a / rate, b / rate] for a, b in pairs] for k, pairs in marks.items()},
        stats=metrics,
        **sound_facts(x, rate, marks),
    )
    return report, signals


def audition(info, signals, across):
    """Apply identical headroom to each pair, optionally equalize speech across takes."""
    if across:
        if any(c["voice_band_dbfs"] is None or not c["regions"]["voice"] for c in info):
            raise ValueError("Mark speech in every recording to match across microphones")
        target = min(c["voice_band_dbfs"] + c["playback_gain_db"] for c in info)
        for c in info:
            c["playback_gain_db"] = target - c["voice_band_dbfs"]
    result = []
    for c, variants in zip(info, signals):
        c["matched_across"] = across
        gain = 10 ** (c["playback_gain_db"] / 20)
        result.append({k: pack_pcm(v, gain) for k, v in variants.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path, help="One or more local mono recordings")
    parser.add_argument("--out", type=Path, required=True, help="A new private directory")
    parser.add_argument("--marks", type=Path, help="JSON array with one region object per clip")
    parser.add_argument(
        "--match-across", action="store_true", help="Equalize marked speech between clips"
    )
    parser.add_argument("--labels", type=Path, help="Optional JSON array of short display labels")
    parser.add_argument("--tone-hz", type=float, help="Measured narrow low tone to test, 30–100 Hz")
    parser.add_argument("--wav", action="store_true", help="Also export level-matched PCM16 WAVs")
    parser.add_argument(
        "--depths",
        nargs="+",
        type=float,
        default=[4, 10],
        help="Broadband attenuation caps in dB, only with marked fit intervals",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        nargs=2,
        default=[],
        metavar=("LABEL", "FILE"),
        help="Add a time-aligned mono render of a single input",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Known clean source of one synthetic mixture, included in listening page",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be new")
    if len(args.audio) > 1 and (args.reference or args.candidate):
        parser.error("Use one input with external candidates or a clean reference")
    if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,37}", key) for key, _ in args.candidate):
        parser.error("Use short neutral names for external candidates")
    if args.tone_hz is not None and not 30 <= args.tone_hz <= 100:
        parser.error("Choose a measured low tone in the 30–100 Hz range")
    if len({f"{d:g}" for d in args.depths}) != len(args.depths) or any(
        not 0 < d <= 24 for d in args.depths
    ):
        parser.error("Use unique attenuation caps above 0 and up to 24 dB")
    if len(args.audio) > 64:
        parser.error("Use at most 64 inputs per review")
    names = (
        json.loads(args.labels.read_text())
        if args.labels
        else [f"Clip {i + 1}" for i in range(len(args.audio))]
    )
    if (
        not isinstance(names, list)
        or len(names) != len(args.audio)
        or not all(
            isinstance(n, str) and n.strip() and n.isprintable() and len(n) <= 35 for n in names
        )
    ):
        parser.error("Supply a JSON list of short labels, one per recording")
    labels = json.loads(args.marks.read_text()) if args.marks else [{} for _ in args.audio]
    if not isinstance(labels, list) or len(labels) != len(args.audio):
        parser.error("Supply one marks object per clip, in order")
    os.umask(0o077)
    info, signals = [], []
    total = 0
    profiles = {}
    for i, (path, mark) in enumerate(zip(args.audio, labels), 1):
        x, rate, codec = decode(path)
        if not isinstance(mark, dict):
            parser.error("Each entry in --marks must be an object")
        mark = mark.copy()
        source_id = mark.pop("fit_from", None)
        marks = marks_for(mark, x.size, rate)
        learned = None
        if source_id is not None:
            if (
                type(source_id) is not int
                or not 1 <= source_id <= len(labels)
                or marks["fit"]
                or i == source_id
            ):
                parser.error("fit_from must refer to another input, in place of fit")
            if source_id not in profiles:
                train, fs, _ = decode(args.audio[source_id - 1])
                ranges = marks_for(labels[source_id - 1], len(train), fs)["fit"]
                if not ranges:
                    parser.error("fit_from must name a clip with explicit fit regions")
                profiles[source_id] = fs, profile(train, fs, ranges, args.tone_hz)
            fs, learned = profiles[source_id]
            if fs != rate:
                parser.error("Use a room profile recorded at the same sample rate")
        total += len(x) * (
            2
            + bool(args.tone_hz)
            + (len(args.depths) if marks["fit"] or source_id else 0)
            + len(args.candidate)
            + bool(args.reference)
        )
        if total > MAX_SAMPLES:
            parser.error("Split this batch into smaller reviews")
        clean = same_timeline(x, rate, args.reference) if args.reference else None
        report, samples = render_clip(
            x, rate, codec, marks, args.depths, args.candidate, clean, args.tone_hz, learned
        )
        report["fit_from"] = source_id or (i if marks["fit"] else None)
        report["label"] = names[i - 1]
        info.append(report)
        signals.append(samples)
        print(f"Clip {i}   {rate} Hz   {len(x) / rate:.3f} s   {len(samples)} versions")
    media = audition(info, signals, args.match_across)
    template = Path(__file__).with_name("listen.html").read_text()
    before, after = template.split("/*AUDIO_DATA*/")
    args.out.mkdir(mode=0o700)
    (args.out / "metrics.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    with (args.out / "index.html").open("w") as page:
        page.write(before)
        encoder = json.JSONEncoder(allow_nan=False, separators=(",", ":"))
        for part in encoder.iterencode({"clips": info, "media": media}):
            page.write(part.replace("<", "\\u003c"))
        page.write(after)
    if args.wav:
        for i, (clip, samples) in enumerate(zip(info, media), 1):
            export_wavs(args.out, i, clip["rate"], samples)
    print("Private listening page and metrics written. The page contains audio.")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        subprocess.SubprocessError,
    ) as exc:
        sys.exit(str(exc))
