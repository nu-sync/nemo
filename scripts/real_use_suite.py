"""Public speech shaped like real dictation: its lengths, its endings and its room noise.

24 LibriSpeech utterances by 24 speakers. Clip lengths are quantiles of 565 real 5-15 s
dictations (December 8-15, 2026). 16 clips stop on the last word. 8 stop 0.4-1.5 s later,
because 27% of real recordings had shown no new text for at least 0.6 s at Stop. Each clip is
the utterance closest to its length by a speaker not used yet, from a quiet original. It
comes in three rooms. Noise is set against the speech, so every clip meets both levels:

- `clean`: noise 60 dB below the loudest 20 ms of speech, which is inaudible.
- `quiet-room`: 36 dB below. The engine's silence rule of December 15, 2026 still works.
- `noisy-room`: 24 dB below. That rule no longer sees any pause.

Speech is set to -26 dBFS in its loudest 20 ms, so the rooms measure -86, -62 and -50 dBFS.
That level is an assumption. Nemo does not record how loud real dictation is.

    scripts/benchmark-replay.py --suite real-use
"""

import hashlib
import json
from pathlib import Path
import subprocess
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "benchmarks/speech/real-use.json"
ROOMS = {"clean": -60, "quiet-room": -36, "noisy-room": -24}
SPEECH_DBFS = -26
RATE, CAPTURE_RATE = 16_000, 48_000
# The PCM16 magnitude that counts as speech at the end of a clip, as in the other paced suites.
LAST_SPEECH = 260


def load_clips():
    return json.loads(MANIFEST.read_text())["clips"]


def schedule(clips, limit=None, skip=0):
    """(clip, room) pairs. Any prefix of 9 or more has every room with both endings.

    Clips come in threes that end word, pause, word. The first pass plays each clip once and
    changes the room after each three, and later passes shift the rooms.
    """
    rooms = tuple(ROOMS)
    plays = [(clip, rooms[(index // 3 + shift) % len(rooms)])
             for shift in range(len(rooms)) for index, clip in enumerate(clips)]
    return plays[skip:][:limit]


def room_noise(samples, seed):
    """Steady pink noise above 60 Hz with a level of 1.0. The same seed always gives the same noise."""
    import numpy as np

    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(samples))
    hertz = np.fft.rfftfreq(samples, 1 / RATE)
    noise = np.fft.irfft(spectrum / np.sqrt(np.maximum(hertz, 60)), samples)
    return noise / np.sqrt(np.mean(noise**2))


def loudest_frame(samples):
    """RMS of the loudest 20 ms, the engine's own measure of speech level."""
    import numpy as np

    frame = RATE // 50
    frames = samples[:len(samples) // frame * frame].reshape(-1, frame)
    return float(np.sqrt(np.mean(frames**2, axis=1)).max())


def speech_end(pcm16):
    import numpy as np

    return int(np.flatnonzero(np.abs(pcm16.astype(np.int32)) >= LAST_SPEECH)[-1]) + 1


def render(pcm16, ending_ms, room, seed):
    """16 kHz speech, cut at its last sound, then `ending_ms` of the room alone. Returns 16 kHz floats."""
    import numpy as np

    speech = pcm16[:speech_end(pcm16)].astype(np.float64) / 32768
    speech *= 10 ** (SPEECH_DBFS / 20) / loudest_frame(speech)
    audio = np.concatenate([speech, np.zeros(ending_ms * RATE // 1000)])
    return audio + room_noise(len(audio), seed) * 10 ** ((SPEECH_DBFS + ROOMS[room]) / 20)


def decode_flac(data, folder):
    import numpy as np

    source, decoded = Path(folder) / "_decode.flac", Path(folder) / "_decode.wav"
    source.write_bytes(data)
    subprocess.run(["/usr/bin/afconvert", str(source), str(decoded), "-f", "WAVE", "-d", f"LEI16@{RATE}", "-c", "1"],
                   check=True, capture_output=True)
    with wave.open(str(decoded), "rb") as audio:
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    source.unlink()
    decoded.unlink()
    return samples


def utterances(source, wanted):
    import pyarrow.parquet as parquet

    for split in ("dev-clean", "dev-other"):
        path = Path(source) / f"{split}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name} in the LibriSpeech folder. See benchmarks/speech/README.md for the pinned download.")
        for batch in parquet.ParquetFile(path).iter_batches(64, columns=["id", "audio", "text"]):
            for row in batch.to_pylist():
                if row["id"] in wanted:
                    yield row


def make_clips(folder, source, limit=None, skip=0):
    """Write the scheduled WAVs. Returns one dict per play, in schedule order."""
    import numpy as np
    from scipy.signal import resample_poly

    plays = schedule(load_clips(), limit, skip)
    wanted = {clip["id"] for clip, _room in plays}
    speech, text = {}, {}
    for row in utterances(source, wanted):
        speech[row["id"]], text[row["id"]] = row["audio"]["bytes"], row["text"].strip()
    result = []
    for clip, room in plays:
        data = speech.get(clip["id"])
        if data is None or hashlib.sha256(data).hexdigest() != clip["flac_sha256"]:
            raise ValueError(f"{clip['id']} is missing or differs from the pinned LibriSpeech revision")
        audio = render(decode_flac(data, folder), clip["ending_ms"], room, clip["seed"])
        pcm = np.clip(np.rint(resample_poly(audio, CAPTURE_RATE // RATE, 1) * 32768), -32768, 32767).astype("<i2")
        path = Path(folder) / f"{clip['id']}-{room}.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, CAPTURE_RATE, 0, "NONE", ""))
            out.writeframes(pcm.tobytes())
        result.append({"path": path, "text": text[clip["id"]], "id": f"{clip['id']}-{room}",
                       "split": f"{room}, {clip['ending']}", "seconds": len(pcm) / CAPTURE_RATE,
                       "ending_ms": clip["ending_ms"]})
    return result
