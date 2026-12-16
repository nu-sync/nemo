#!/usr/bin/env python3
"""Paced streaming replay and A/B benchmark harness for `nemo-replay`.

Drives one (`candidate-only`) or two (`baseline-candidate`, `candidate-baseline`, `abba`
counterbalanced split, or `rotated` 2-round) `nemo-replay` binaries against the same read-only
Cohere Transcribe 2 (2B) model directory, replaying 48 kHz mono PCM16 WAV files at speaking pace
and reporting:
- paired Stop-to-text p50/p95/p99 + clip-clustered bootstrap 95% CIs,
- exact WER + paired bootstrap 95% CIs on word errors and WER,
- libIOReport SoC GPU + DRAM Joules, GPU frequency top-state share, and thermal pressure,
- true Apple Silicon physical memory footprint (`phys_footprint_mb` & lifetime peak GiB <= 38 GiB),
- privacy-safe hashed-only comparison for opted-in `--retained` private recordings,
- what the Mac was doing at each Stop, with quiet, busy and stalled Stops kept apart.

Paced suites start the replay and its engine from a background app, as Nemo does. Pass
`--launch shell` to reproduce results from before December 15, 2026.
"""

import argparse
from collections import Counter
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from frontier_budget import BUDGET_ENV, signal_group, stop_with_supervisor, supervise_script
import real_use_suite
import replay_conditions
from replay_host import AppLauncher, HostError, find_host
from speech_corpus import DEFAULT_CORPUS, distribution, load_corpus, sha256, word_errors, words

try:
    import gpu_state
except Exception:  # pragma: no cover - optional on non-macOS hosts
    gpu_state = None

RUSAGE_INFO_V4 = 4
# Darwin rusage_info_v4 layout: 16-byte uuid (2 uint64 slots), then uint64 fields.
PHYS_FOOTPRINT_SLOT = 2 + 7
LIFETIME_MAX_PHYS_FOOTPRINT_SLOT = 2 + 28
MEMORY_BUDGET_GIB = 38.0
LIBRISPEECH_150_EXPECTED_WORDS = 3539
LIBRISPEECH_LONG_EXPECTED_WORDS = 1582
# Fixed offsets from the last above-threshold sample. Both arms and both
# callback sizes use the same boundary, including sub-20 ms remainders.
PACED_ENDINGS_MS = (0, 50, 17, 33, 7, 41, 23, 2)
ENERGY_SCALE = {"mJ": 1e-3, "uJ": 1e-6, "nJ": 1e-9, "J": 1.0}


@dataclass(frozen=True)
class BenchCase:
    path: Path
    reference: str | None
    split: str | None = None
    utterance_id: str | None = None
    audio_sha256: str = ""
    audio_seconds: float = 0.0
    ending_offset_ms: int | None = None


def wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_rusage_footprint_bytes(pid: int) -> tuple[int, int] | None:
    """Return (current_phys_footprint_bytes, lifetime_max_phys_footprint_bytes) via proc_pid_rusage."""
    try:
        buf = (ctypes.c_uint64 * 64)()
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        if libc.proc_pid_rusage(int(pid), RUSAGE_INFO_V4, ctypes.byref(buf)) != 0:
            return None
        return int(buf[PHYS_FOOTPRINT_SLOT]), int(buf[LIFETIME_MAX_PHYS_FOOTPRINT_SLOT])
    except Exception:
        return None


def descendant_pids(root_pid: int) -> list[int]:
    """Return direct and indirect child PIDs of root_pid (never unrelated processes)."""
    found: list[int] = []
    queue = [int(root_pid)]
    seen = {int(root_pid)}
    while queue:
        parent = queue.pop(0)
        try:
            out = subprocess.run(
                ["/usr/bin/pgrep", "-P", str(parent)],
                capture_output=True,
                text=True,
                timeout=1,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        for token in out.split():
            try:
                child = int(token)
            except ValueError:
                continue
            if child not in seen:
                seen.add(child)
                found.append(child)
                queue.append(child)
    return found


class MemoryWatch(threading.Thread):
    """Sample helper phys_footprint and lifetime max twice per second without affecting timing."""

    def __init__(self, parent_pid: int, *, interval_s: float = 0.5):
        super().__init__(daemon=True)
        self.parent_pid = int(parent_pid)
        self.interval_s = interval_s
        self.done = threading.Event()
        self.helper_pid: int | None = None
        self.seen_pids: set[int] = {self.parent_pid}
        self.ready_bytes: int | None = None
        self.peak_current_bytes: int | None = None
        self.lifetime_max_bytes: int | None = None
        self.samples: int = 0

    def sample_once(self) -> None:
        candidates = descendant_pids(self.parent_pid)
        self.seen_pids.update(candidates)
        best_pid: int | None = None
        best_sample: tuple[int, int] | None = None
        for pid in candidates:
            sample = read_rusage_footprint_bytes(pid)
            if sample is None:
                continue
            if best_sample is None or sample[1] > best_sample[1]:
                best_sample = sample
                best_pid = pid
        if best_sample is None:
            return
        cur, peak = best_sample
        self.helper_pid = best_pid
        if self.ready_bytes is None:
            self.ready_bytes = cur
        self.peak_current_bytes = cur if self.peak_current_bytes is None else max(self.peak_current_bytes, cur)
        self.lifetime_max_bytes = peak if self.lifetime_max_bytes is None else max(self.lifetime_max_bytes, peak)
        self.samples += 1

    def run(self) -> None:
        while not self.done.wait(self.interval_s):
            self.sample_once()

    def stop(self) -> None:
        self.done.set()
        self.join(timeout=2.0)

    def owned_pids(self) -> tuple[int, ...]:
        pids = set(self.seen_pids)
        if self.helper_pid is not None:
            pids.add(self.helper_pid)
        return tuple(sorted(pids))

    def summary_mb(self) -> dict:
        to_mb = lambda b: round(b / (1024.0 * 1024.0), 2) if b is not None else None
        return {
            "helper_pid": self.helper_pid,
            "samples": self.samples,
            "ready_phys_footprint_mb": to_mb(self.ready_bytes),
            "peak_current_phys_footprint_mb": to_mb(self.peak_current_bytes),
            "lifetime_max_phys_footprint_mb": to_mb(self.lifetime_max_bytes),
        }


class SoCEnergyMeter:
    """Reuses scripts/gpu_state.Meter's libIOReport subscription to measure GPU, DRAM, and CPU Joules."""

    def __init__(self):
        if gpu_state is None:
            raise OSError("gpu_state module unavailable")
        self._meter = gpu_state.Meter()

    def read(self) -> dict:
        m = self._meter
        now = m._sample()
        change = m.report.IOReportCreateSamplesDelta(m.last, now, None)
        m.core.CFRelease(m.last)
        m.last = now
        rows = m.core.CFDictionaryGetValue(change, m.key)
        residency = []
        gpu_energy_j = None
        gpu_fallback_j = None
        dram_j = None
        cpu_j = None
        for index in range(m.core.CFArrayGetCount(rows) if rows else 0):
            row = m.core.CFArrayGetValueAtIndex(rows, index)
            group = m._string(m.report.IOReportChannelGetGroup(row))
            name = m._string(m.report.IOReportChannelGetChannelName(row))
            if (
                group == "GPU Stats"
                and name == "GPUPH"
                and m._string(m.report.IOReportChannelGetSubGroup(row)) == "GPU Performance States"
            ):
                residency = [
                    (
                        m._string(m.report.IOReportStateGetNameForIndex(row, state)),
                        m.report.IOReportStateGetResidency(row, state),
                    )
                    for state in range(m.report.IOReportStateGetCount(row))
                ]
            elif group == "Energy Model" and name in ("GPU Energy", "GPU", "DRAM", "CPU Energy"):
                unit = m._string(m.report.IOReportChannelGetUnitLabel(row)).strip()
                val = m.report.IOReportSimpleGetIntegerValue(row, 0) * ENERGY_SCALE.get(unit, 1.0)
                if name == "GPU Energy":
                    gpu_energy_j = val
                elif name == "GPU":
                    gpu_fallback_j = val
                elif name == "DRAM":
                    dram_j = val
                elif name == "CPU Energy":
                    cpu_j = val
        m.core.CFRelease(change)
        gpu_j = gpu_energy_j if gpu_energy_j is not None else gpu_fallback_j
        summary = gpu_state.summarize(residency, gpu_j, gpu_state.Meter.top)
        gpu_state.Meter.top = summary["fastest"]
        gpu_plus_dram = (gpu_j + dram_j) if (gpu_j is not None and dram_j is not None) else None
        return {
            **summary,
            "gpu_joules": gpu_j,
            "dram_joules": dram_j,
            "gpu_plus_dram_joules": gpu_plus_dram,
            "cpu_joules": cpu_j,
        }


def make_soc_meter() -> SoCEnergyMeter | None:
    try:
        return SoCEnergyMeter()
    except (OSError, AttributeError):
        return None


def make_warmup_5s(folder: Path) -> BenchCase:
    """Build the standard 5 s public speech fixture used as engine warmup."""
    by_len = {f["target_seconds"]: f for f in load_corpus(DEFAULT_CORPUS)["fixtures"]}
    item = by_len[5]
    path = folder / "_warmup_5s.wav"
    if not path.exists():
        subprocess.run(
            ["afconvert", str(DEFAULT_CORPUS / item["audio"]), str(path), "-f", "WAVE", "-d", "LEI16@48000", "-c", "1"],
            check=True,
        )
    ref = (DEFAULT_CORPUS / item["text"]).read_text().strip()
    return BenchCase(
        path=path,
        reference=ref,
        split="warmup",
        utterance_id="warmup-5s",
        audio_sha256=sha256(path),
        audio_seconds=wav_duration_seconds(path),
    )


def make_quick_suite(folder: Path, *, abrupt_trim_ms: int | None = None) -> list[BenchCase]:
    """Build the 5-clip suite (1s, 2.5s, 5s, 10s, 20s).

    If `abrupt_trim_ms` is set (e.g. 50 ms), trims trailing near-silence down to `abrupt_trim_ms`
    to reproduce real-world abrupt human stops (median 120 ms trailing pause in field telemetry).
    """
    by_len = {f["target_seconds"]: f for f in load_corpus(DEFAULT_CORPUS)["fixtures"]}
    cases = []
    for seconds in (1, 2.5, 5, 10, 20):
        item = by_len[1 if seconds == 2.5 else seconds]
        name = f"{seconds}s" + (f"-abrupt{abrupt_trim_ms}ms" if abrupt_trim_ms is not None else "")
        path = folder / f"{name}.wav"
        subprocess.run(
            ["afconvert", str(DEFAULT_CORPUS / item["audio"]), str(path), "-f", "WAVE", "-d", "LEI16@48000", "-c", "1"],
            check=True,
        )
        with wave.open(str(path), "rb") as w:
            params = w.getparams()
            pcm = w.readframes(params.nframes)
        if seconds == 2.5:
            pcm += bytes(72000 * 2)
        if abrupt_trim_ms is not None and seconds != 2.5:
            import array

            arr = array.array("h")
            arr.frombytes(pcm)
            last_speech = len(arr)
            for idx in range(len(arr) - 1, -1, -1):
                if abs(arr[idx]) >= 260:
                    last_speech = idx + 1
                    break
            keep = min(len(arr), last_speech + (48 * abrupt_trim_ms))
            if keep >= 48000 // 2:
                pcm = arr[:keep].tobytes()
        with wave.open(str(path), "wb") as w:
            w.setparams(params)
            w.writeframes(pcm)
        ref = (DEFAULT_CORPUS / item["text"]).read_text().strip()
        cases.append(
            BenchCase(
                path=path,
                reference=ref,
                split="quick",
                utterance_id=name,
                audio_sha256=sha256(path),
                audio_seconds=wav_duration_seconds(path),
            )
        )
    return cases


def select_workload_clips(clips, band=None, limit=None, clip_ids=()):
    """Retain manifest order across arms. Fail on typos or a mismatched band."""
    if band:
        clips = [c for c in clips if c["suite"] == band]
    if clip_ids:
        if limit is not None:
            raise ValueError("Use either specific clips or a limit")
        wanted = set(clip_ids)
        if len(wanted) != len(clip_ids):
            raise ValueError("Duplicate workload clip")
        clips = [c for c in clips if c["id"] in wanted]
        if missing := wanted.difference(c["id"] for c in clips):
            raise ValueError(f"Unknown workload clips in this band: {sorted(missing)}")
    if limit:
        step = max(1, len(clips) // limit)
        clips = clips[::step][:limit]
    return clips


def make_stop_workload_suite(
    folder: Path,
    *,
    band: str | None = None,
    clip_ids: tuple[str, ...] = (),
    limit: int | None = None,
    abrupt_trim_ms: int | None = None,
) -> list[BenchCase]:
    """Build clips from benchmarks/speech/stop-workload.json (24 typical 5-15 s + short + long)."""
    import array

    manifest = json.loads((REPO_ROOT / "benchmarks/speech/stop-workload.json").read_text())
    corpus = {f["id"]: f for f in load_corpus(DEFAULT_CORPUS)["fixtures"]}
    decoded_cache: dict[str, array.array] = {}
    cases = []

    clips = select_workload_clips(manifest["clips"], band, limit, clip_ids)
    for clip in clips:
        src_id = clip["fixture"]
        if src_id not in decoded_cache:
            tmp_wav = folder / f"_src_{src_id}.wav"
            subprocess.run(
                [
                    "afconvert",
                    str(DEFAULT_CORPUS / corpus[src_id]["audio"]),
                    str(tmp_wav),
                    "-f",
                    "WAVE",
                    "-d",
                    "LEI16@48000",
                    "-c",
                    "1",
                ],
                check=True,
            )
            with wave.open(str(tmp_wav), "rb") as w:
                arr = array.array("h")
                arr.frombytes(w.readframes(w.getnframes()))
            decoded_cache[src_id] = arr
            tmp_wav.unlink()

        arr = decoded_cache[src_id]
        s48 = clip["start_frame"] * 3
        e48 = clip["end_frame"] * 3
        sub = arr[s48:e48]
        if abrupt_trim_ms is not None:
            last_speech = len(sub)
            for idx in range(len(sub) - 1, -1, -1):
                if abs(sub[idx]) >= 260:
                    last_speech = idx + 1
                    break
            keep = min(len(sub), last_speech + (48 * abrupt_trim_ms))
            if keep >= 24_000:
                sub = sub[:keep]
        out_path = folder / f"{clip['id']}.wav"
        with wave.open(str(out_path), "wb") as w:
            w.setparams((1, 2, 48_000, 0, "NONE", ""))
            w.writeframes(sub.tobytes())
        cases.append(
            BenchCase(
                path=out_path,
                reference=clip["text"],
                split=clip["suite"],
                utterance_id=clip["id"],
                audio_sha256=sha256(out_path),
                audio_seconds=wav_duration_seconds(out_path),
            )
        )
    return cases


def _long_manifest_rows() -> list[dict]:
    return json.loads((REPO_ROOT / "docs/nemo-fast-long-cases.json").read_text())


def select_librispeech_150_rows(
    split_records: dict[str, list[dict]],
    excluded_ids: set[str],
    *,
    per_split: int = 75,
) -> list[dict]:
    """Exact 150-clip English LibriSpeech selection from benchmarks/speech/README.md.

    For each split in ('dev-clean', 'dev-other'):
      - Exclude utterances used in docs/nemo-fast-long-cases.json.
      - Keep utterances of 5.0 to 15.0 seconds.
      - Sort eligible utterances by ID.
      - Draw 75 with random.Random(f"nemo-{split}").sample(eligible, 75).
    Interleave clean/other so subsampling or ABBA blocks stay balanced.
    """
    picked_by_split: dict[str, list[dict]] = {}
    for split in ("dev-clean", "dev-other"):
        eligible = [
            rec
            for rec in split_records[split]
            if rec["id"] not in excluded_ids and 5.0 <= rec["seconds"] <= 15.0
        ]
        eligible.sort(key=lambda rec: rec["id"])
        if len(eligible) < per_split:
            raise ValueError(f"{split}: only {len(eligible)} eligible 5-15 s utterances, need {per_split}")
        rng = random.Random(f"nemo-{split}")
        picked = rng.sample(eligible, per_split)
        picked_by_split[split] = [{**rec, "split": split} for rec in picked]

    interleaved: list[dict] = []
    for clean_rec, other_rec in zip(picked_by_split["dev-clean"], picked_by_split["dev-other"], strict=True):
        interleaved.append(clean_rec)
        interleaved.append(other_rec)
    return interleaved


def select_paced_librispeech_rows(panel: list[dict]) -> list[dict]:
    """Take two shorter and two longer examples per split in seeded panel order."""
    rows = []
    for lo, hi in ((5.5, 10.0), (10.5, 14.95)):
        halves = [
            [row for row in panel if row["split"] == split and lo <= row["seconds"] < hi][:2]
            for split in ("dev-clean", "dev-other")
        ]
        if any(len(half) != 2 for half in halves):
            raise ValueError("Insufficient balanced LibriSpeech clips for paced panel")
        for pair in zip(*halves, strict=True):
            rows.extend(pair)
    return rows


def with_ending_offset(pcm: bytes, offset_ms: int) -> bytes:
    """Place Stop relative to the same PCM16 threshold used for abrupt replay."""
    samples = memoryview(pcm).cast("h")
    end = next((i + 1 for i in reversed(range(len(samples))) if abs(samples[i]) >= 260), None)
    if end is None:
        raise ValueError("Paced reference speech contains no above-threshold samples")
    target = (end + offset_ms * 48) * 2
    return pcm[:target].ljust(target, b"\0")


def make_librispeech_150_suite(
    folder: Path,
    source: Path,
    *,
    limit: int | None = None,
    paced_panel: bool = False,
) -> list[BenchCase]:
    """Build the reference 150-clip panel or its balanced, paced subset."""
    import miniaudio
    import numpy as np
    import pyarrow.parquet as pq
    from scipy.signal import resample_poly

    excluded = {uid for row in _long_manifest_rows() for uid in row["ids"]}
    split_records: dict[str, list[dict]] = {}

    for split in ("dev-clean", "dev-other"):
        parquet_path = source / f"{split}.parquet"
        if not parquet_path.is_file():
            raise FileNotFoundError(
                f"Missing {parquet_path}. Download pinned rev 71cacbfb7e2354c4226d01e70d77d5fca3d04ba1 "
                f"(see benchmarks/speech/README.md)."
            )
        pf = pq.ParquetFile(parquet_path)
        recs: list[dict] = []
        for batch in pf.iter_batches(64, columns=["id", "audio", "text"]):
            for row in batch.to_pylist():
                uid = row["id"]
                # Read FLAC headers here. Decoding all 5k+ utterances into
                # float64 arrays used several GiB even for a small subset.
                info = miniaudio.flac_get_info(row["audio"]["bytes"])
                dur = info.num_frames / info.sample_rate
                recs.append({"id": uid, "seconds": dur, "text": row["text"].strip()})
        split_records[split] = recs

    selected = select_librispeech_150_rows(split_records, excluded, per_split=75)
    total_words = sum(len(words(rec["text"])) for rec in selected)
    if total_words != LIBRISPEECH_150_EXPECTED_WORDS:
        raise ValueError(
            f"LibriSpeech-150 reference word count mismatch: got {total_words}, "
            f"expected {LIBRISPEECH_150_EXPECTED_WORDS} (benchmarks/speech/README.md)"
        )
    if paced_panel:
        selected = select_paced_librispeech_rows(selected)
    if limit is not None:
        selected = selected[:limit]

    # Keep only selected compressed audio and decode a single clip at a time.
    selected_audio: dict[str, bytes] = {}
    for split in split_records:
        wanted = {rec["id"] for rec in selected if rec["split"] == split}
        pf = pq.ParquetFile(source / f"{split}.parquet")
        for batch in pf.iter_batches(64, columns=["id", "audio"]):
            if not wanted:
                break
            for row in batch.to_pylist():
                if row["id"] in wanted:
                    selected_audio[row["id"]] = row["audio"]["bytes"]
                    wanted.remove(row["id"])

    cases: list[BenchCase] = []
    for index, rec in enumerate(selected):
        uid = rec["id"]
        split = rec["split"]
        dec = miniaudio.decode(selected_audio.pop(uid), nchannels=1, sample_rate=16000)
        samples = np.asarray(dec.samples, dtype=np.float64)
        pcm = np.clip(np.rint(resample_poly(samples, 3, 1)), -32768, 32767).astype("<i2").tobytes()
        offset = PACED_ENDINGS_MS[index] if paced_panel else None
        if offset is not None:
            pcm = with_ending_offset(pcm, offset)
            if not 5 * 96_000 <= len(pcm) <= 15 * 96_000:
                raise ValueError(f"{uid}: trimmed reference left the 5–15 s window")
        out_path = folder / f"{split}-{uid}.wav"
        with wave.open(str(out_path), "wb") as w:
            w.setparams((1, 2, 48_000, 0, "NONE", ""))
            w.writeframes(pcm)
        cases.append(
            BenchCase(
                path=out_path,
                reference=rec["text"],
                split=split,
                utterance_id=uid,
                audio_sha256=sha256(out_path),
                audio_seconds=len(pcm) / (2 * 48_000.0),
                ending_offset_ms=offset,
            )
        )
    return cases


def make_librispeech_long_suite(
    folder: Path,
    source: Path,
    *,
    limit: int | None = None,
) -> list[BenchCase]:
    """Build the exact 20-clip 22-36 s panel from docs/nemo-fast-long-cases.json, verifying pcm_sha256."""
    import miniaudio
    import numpy as np
    import pyarrow.parquet as pq
    from scipy.signal import resample_poly

    rows = _long_manifest_rows()
    parts: dict[str, tuple[np.ndarray, str]] = {}
    for split in sorted({row["split"] for row in rows}):
        parquet_path = source / f"{split}.parquet"
        if not parquet_path.is_file():
            raise FileNotFoundError(
                f"Missing {parquet_path}. Download pinned rev 71cacbfb7e2354c4226d01e70d77d5fca3d04ba1 "
                f"(see benchmarks/speech/README.md)."
            )
        wanted = {uid for row in rows if row["split"] == split for uid in row["ids"]}
        pf = pq.ParquetFile(parquet_path)
        for batch in pf.iter_batches(32, columns=["id", "audio", "text"]):
            for row in batch.to_pylist():
                if row["id"] in wanted:
                    dec = miniaudio.decode(row["audio"]["bytes"], nchannels=1, sample_rate=16000)
                    parts[row["id"]] = (np.asarray(dec.samples, dtype=np.float64), row["text"].strip())

    all_cases: list[BenchCase] = []
    for row in rows:
        joined = np.concatenate([parts[uid][0] for uid in row["ids"]])
        pcm = np.clip(np.rint(resample_poly(joined, 3, 1)), -32768, 32767).astype("<i2").tobytes()
        pcm_hash = hashlib.sha256(pcm).hexdigest()
        if pcm_hash != row["pcm_sha256"]:
            raise ValueError(f"Changed PCM input for {row['clip']}: {pcm_hash} != {row['pcm_sha256']}")
        out_path = folder / row["clip"]
        with wave.open(str(out_path), "wb") as w:
            w.setparams((1, 2, 48_000, 0, "NONE", ""))
            w.writeframes(pcm)
        ref = " ".join(parts[uid][1] for uid in row["ids"])
        all_cases.append(
            BenchCase(
                path=out_path,
                reference=ref,
                split=row["split"],
                utterance_id=row["clip"],
                audio_sha256=pcm_hash,
                audio_seconds=len(pcm) / (2 * 48_000.0),
            )
        )

    total_words = sum(len(words(c.reference or "")) for c in all_cases)
    if total_words != LIBRISPEECH_LONG_EXPECTED_WORDS:
        raise ValueError(
            f"LibriSpeech-long reference word count mismatch: got {total_words}, "
            f"expected {LIBRISPEECH_LONG_EXPECTED_WORDS}"
        )
    if limit is not None:
        return all_cases[:limit]
    return all_cases


def make_real_use_suite(
    folder: Path,
    source: Path,
    *,
    limit: int | None = None,
    skip: int = 0,
) -> list[BenchCase]:
    """Public speech with the lengths, endings and room noise of real dictation (real_use_suite.py)."""
    return [
        BenchCase(
            path=clip["path"],
            reference=clip["text"],
            split=clip["split"],
            utterance_id=clip["id"],
            audio_sha256=sha256(clip["path"]),
            audio_seconds=clip["seconds"],
            ending_offset_ms=clip["ending_ms"],
        )
        for clip in real_use_suite.make_clips(folder, source, limit, skip)
    ]


def make_retained_suite(
    folder: Path,
    retained_dir: Path,
    *,
    limit: int | None = None,
) -> list[BenchCase]:
    """Copy opted-in private WAVs to anonymized sequential filenames. Never exposes source paths or text."""
    files = sorted(retained_dir.glob("*.wav"))
    if not files:
        raise ValueError("No retained WAV files found in retained directory")
    if limit is not None:
        files = files[:limit]
    cases: list[BenchCase] = []
    for i, src in enumerate(files):
        dst = folder / f"retained-{i:02d}.wav"
        with wave.open(str(src), "rb") as w:
            fmt = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getcomptype())
        if fmt in ((1, 2, 48_000, "NONE"), (1, 2, 16_000, "NONE")):
            shutil.copyfile(src, dst)
        else:
            subprocess.run(
                ["afconvert", str(src), str(dst), "-f", "WAVE", "-d", "LEI16@48000", "-c", "1"],
                check=True,
                capture_output=True,
            )
        cases.append(
            BenchCase(
                path=dst,
                reference=None,
                split="retained",
                utterance_id=f"retained-{i:02d}",
                audio_sha256=sha256(dst),
                audio_seconds=wav_duration_seconds(dst),
            )
        )
    return cases


def split_abba_blocks(cases: list[BenchCase]) -> tuple[list[BenchCase], list[BenchCase]]:
    """Split cases into 2 balanced blocks preserving split proportions (clean/other) and duration spread."""
    by_split: dict[str | None, list[BenchCase]] = {}
    for c in cases:
        by_split.setdefault(c.split, []).append(c)

    block0_by_split: dict[str | None, list[BenchCase]] = {}
    block1_by_split: dict[str | None, list[BenchCase]] = {}
    for s_idx, (sp, group) in enumerate(by_split.items()):
        # Alternate starting block per split so odd split sizes (e.g. 75) balance to 38+37 vs 37+38.
        b0, b1 = [], []
        for i, item in enumerate(group):
            if (i + s_idx) % 2 == 0:
                b0.append(item)
            else:
                b1.append(item)
        block0_by_split[sp] = b0
        block1_by_split[sp] = b1

    def interleave(groups: dict[str | None, list[BenchCase]]) -> list[BenchCase]:
        keys = list(groups.keys())
        out: list[BenchCase] = []
        max_len = max((len(v) for v in groups.values()), default=0)
        for idx in range(max_len):
            for k in keys:
                if idx < len(groups[k]):
                    out.append(groups[k][idx])
        return out

    return interleave(block0_by_split), interleave(block1_by_split)


def _run_streaming_arm_process(
    label: str,
    cmd: list[str],
    *,
    cwd: Path | None,
    env: dict[str, str] | None,
    stderr_path: Path,
    expected_lines: int,
    timeout: int,
    privacy_hash_only: bool,
    progress_every: int = 25,
    launcher: AppLauncher | None = None,
    sample_clips: bool = False,
) -> tuple[list[dict], str, dict, dict]:
    """Run one arm process with deadline enforcement, MemoryWatch, and scored-window SoC energy metering.

    `launcher` starts it from a background app instead of from this process. With `sample_clips`
    each reply gets `around`: other programs' GPU share, the thermal state and the power source.
    """
    meter = make_soc_meter()
    if meter is not None:
        meter.read()  # Zero baseline right before spawn.

    deadline = time.monotonic() + timeout
    if BUDGET_ENV in os.environ:
        # Allow time to kill and reap both replay and its MLX child before
        # the supervisor retires this Python process at its two-second cutoff.
        deadline = min(deadline, float(os.environ[BUDGET_ENV]) - 3.0)
    replies: list[dict] = []
    warmup_energy = None
    scored_energy = None
    clients_before = None
    clients_after = None
    thermal_before = None
    thermal_after = None
    scored_t0 = None
    scored_wall_s = None

    sampler = (
        replay_conditions.ClipSampler(gpu_state, time.monotonic) if sample_clips and gpu_state is not None else None
    )

    with stderr_path.open("w", encoding="utf-8") as err_file:
        if launcher is not None:
            # The deadline variable also keeps the engine in the replay's process group, so one
            # signal reaches both.
            proc = launcher.start(
                cmd,
                env={BUDGET_ENV: str(deadline), **(os.environ if env is None else env)},
                stderr_path=stderr_path,
                deadline=deadline,
            )
        else:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=err_file,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        watch = MemoryWatch(proc.pid)
        watch.start()
        try:
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                ready, _, _ = select.select([fd], [], [], min(0.5, remaining))
                if not ready:
                    if proc.poll() is not None:
                        break
                    continue
                line = proc.stdout.readline()
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                replies.append(json.loads(stripped))
                count = len(replies)
                if sampler is not None:
                    replies[-1]["around"] = sampler.sample(watch.owned_pids())
                if count == 1:
                    # Warmup just completed; snapshot start of scored window.
                    watch.sample_once()
                    if meter is not None:
                        warmup_energy = meter.read()
                    if gpu_state is not None:
                        clients_before = gpu_state.clients()
                        thermal_before = gpu_state.thermal_level()
                    scored_t0 = time.monotonic()
                elif count == expected_lines:
                    # Final scored clip just completed; snapshot end of scored window before shutdown.
                    watch.sample_once()
                    scored_wall_s = time.monotonic() - scored_t0 if scored_t0 is not None else None
                    if meter is not None:
                        scored_energy = meter.read()
                    if gpu_state is not None:
                        clients_after = gpu_state.clients()
                        thermal_after = gpu_state.thermal_level()
                elif progress_every and expected_lines > 21 and (count - 1) % progress_every == 0:
                    print(f"[{label}] {count - 1}/{expected_lines - 1} scored clips done", file=sys.stderr, flush=True)

            rem = max(1.0, deadline - time.monotonic())
            rc = proc.wait(timeout=rem)
            if scored_energy is None and meter is not None:
                scored_energy = meter.read()
            if scored_wall_s is None and scored_t0 is not None:
                scored_wall_s = time.monotonic() - scored_t0
        finally:
            if proc.poll() is None:
                signal_group(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            # A worker can outlive the CLI after an interrupted read.
            signal_group(proc.pid, signal.SIGKILL)
            proc.wait(timeout=0.5 if launcher is None else 2)
            if launcher is not None:
                proc.close()
            watch.stop()

    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
    if rc != 0:
        if privacy_hash_only:
            raise RuntimeError(f"{label} failed (rc={rc}; stderr redacted in privacy mode)")
        raise RuntimeError(f"{label} failed (rc={rc}): {stderr_text[-1500:]}")

    other_clients = None
    if gpu_state is not None and clients_before is not None and clients_after is not None:
        other_clients = gpu_state.others(clients_before, clients_after, owned_pids=watch.owned_pids())

    energy = {
        "source": "libIOReport" if scored_energy is not None else None,
        "scored_wall_s": round(scored_wall_s, 3) if scored_wall_s is not None else None,
        "gpu_joules": round(scored_energy["gpu_joules"], 4)
        if scored_energy and scored_energy.get("gpu_joules") is not None
        else None,
        "dram_joules": round(scored_energy["dram_joules"], 4)
        if scored_energy and scored_energy.get("dram_joules") is not None
        else None,
        "gpu_plus_dram_joules": round(scored_energy["gpu_plus_dram_joules"], 4)
        if scored_energy and scored_energy.get("gpu_plus_dram_joules") is not None
        else None,
        "cpu_joules": round(scored_energy["cpu_joules"], 4)
        if scored_energy and scored_energy.get("cpu_joules") is not None
        else None,
        "gpu_top_share": round(scored_energy["top_share"], 4)
        if scored_energy and scored_energy.get("top_share") is not None
        else None,
        "gpu_states": {k: round(v, 4) for k, v in scored_energy["states"].items()}
        if scored_energy and scored_energy.get("states")
        else None,
        "load_and_warmup_gpu_joules": round(warmup_energy["gpu_joules"], 4)
        if warmup_energy and warmup_energy.get("gpu_joules") is not None
        else None,
        "load_and_warmup_dram_joules": round(warmup_energy["dram_joules"], 4)
        if warmup_energy and warmup_energy.get("dram_joules") is not None
        else None,
        "thermal_before": thermal_before,
        "thermal_after": thermal_after,
        "other_gpu_clients_ms": other_clients,
    }
    return replies, stderr_text, energy, watch.summary_mb()


def _format_row_text_fields(
    rep: dict,
    ref: str | None,
    *,
    privacy_hash_only: bool,
    omit_raw_text: bool,
) -> dict:
    raw_text = rep["text"]
    formatted = rep["formatted"]
    fields: dict = {
        "text_sha256": text_sha256(raw_text),
        "formatted_sha256": text_sha256(formatted),
    }
    if not privacy_hash_only and not omit_raw_text:
        fields["text"] = raw_text
        fields["formatted"] = formatted
    if ref is not None:
        fields["final_word_ok"] = words(ref)[-1:] == words(raw_text)[-1:]
        fields.update(word_errors(ref, raw_text))
    return fields


def replay_profiles(stderr: str) -> dict[int, dict]:
    """Recover structured diagnostics without copying paths, errors or transcripts."""
    numeric = (
        "covered_samples", "uncovered_samples", "active_samples", "trailing_quiet_samples",
        "draft_tokens", "matched_tokens", "rewound_tokens", "output_tokens",
        "pending_ms", "encode_ms", "score_ms", "total_engine_ms",
    )
    profiles = {}
    for line in stderr.splitlines():
        if "cohere_stop_profile" not in line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("event") != "cohere_stop_profile":
            continue
        if not isinstance(event.get("session_id"), int):
            continue
        profile = {k: event[k] for k in numeric if isinstance(event.get(k), (int, float))}
        if event.get("preview_at_stop") in ("none", "preempt", "adopt"):
            profile["preview_at_stop"] = event["preview_at_stop"]
        profiles[event["session_id"]] = profile
    return profiles


def run_replay_arm(
    arm_label: str,
    replay_bin: Path,
    model_rev_dir: Path,
    work_dir: Path,
    warmup: BenchCase,
    cases: list[BenchCase],
    timeout: int,
    *,
    engine_cmd: Path | None = None,
    verbatim: bool = False,
    unpaced: bool = False,
    capture_frames: int = 480,
    callback_jitter_ms: int = 0,
    drafts: bool = False,
    remove_trailing_period: bool = False,
    privacy_hash_only: bool = False,
    omit_raw_text: bool = False,
    run_tag: str = "candidate",
    launcher: AppLauncher | None = None,
) -> dict:
    visits = [warmup, *cases]
    cmd = [
        str(replay_bin.resolve()),
        "transcribe",
        "--json",
    ]
    if not unpaced:
        cmd.append("--replay-recording")
        if capture_frames != 480:
            cmd.extend(["--capture-frames", str(capture_frames)])
        if callback_jitter_ms:
            cmd.extend(["--callback-jitter-ms", str(callback_jitter_ms)])
        if drafts:
            cmd.append("--drafts")
    if not remove_trailing_period:
        cmd.append("--keep-period")
    cmd.extend(["--model-dir", str(model_rev_dir.resolve())])
    if engine_cmd is not None:
        cmd.extend(["--engine-cmd", str(engine_cmd.resolve())])
    if verbatim:
        cmd.append("--verbatim")
    cmd.extend(str(c.path) for c in visits)

    replies, stderr_text, energy, mem = _run_streaming_arm_process(
        run_tag,
        cmd,
        cwd=None,
        env=None,
        stderr_path=work_dir / f"{run_tag}_stderr.log",
        expected_lines=len(visits),
        timeout=timeout,
        privacy_hash_only=privacy_hash_only,
        launcher=launcher,
        sample_clips=not unpaced,
    )

    # Each nemo-replay process allocates sessions starting at 1, including
    # the warmup and silent files that have no engine diagnostic event.
    profiles = replay_profiles(stderr_text) if os.getenv("NEMO_COHERE_REPLAY_PROFILE") == "1" else {}
    rows = []
    for session_id, (case, rep) in enumerate(zip(visits, replies, strict=True), start=1):
        if Path(rep["file"]).name != case.path.name:
            raise ValueError(f"{arm_label} clip order mismatch: expected {case.path.name}, got {Path(rep['file']).name}")
        m = rep["metrics"]
        conditions = {**(rep.get("conditions") or {}), **(rep.get("around") or {})}
        mac, busy_with = replay_conditions.label(conditions)
        rows.append(
            {
                "clip": case.path.name,
                "split": case.split,
                "utterance_id": case.utterance_id,
                "audio_sha256": case.audio_sha256,
                "audio_seconds": case.audio_seconds,
                "ending_offset_ms": case.ending_offset_ms,
                "stop_to_text_ms": rep["stop_to_text_ms"],
                "rust_finalize_ms": rep["rust_finalize_ms"],
                "tail_samples_sent": rep.get("tail_samples_sent"),
                "encode_ms": m["encode_ms"],
                "ctc_ms": m["ctc_ms"],
                "score_ms": m["score_ms"],
                "pending_ms": m["pending_ms"],
                "mode": rep["mode"],
                "decision": rep["decision"],
                "pulse_updates": m["pulse_updates"],
                "commit_updates": m["commit_updates"],
                "preview_work_ms": m["preview_work_ms"],
                "phys_footprint_mb": m["phys_footprint_mb"],
                **({} if unpaced else {"conditions": conditions, "mac": mac, "busy_with": busy_with}),
                **({"stop_profile": profiles[session_id]} if session_id in profiles else {}),
                **_format_row_text_fields(
                    rep,
                    case.reference,
                    privacy_hash_only=privacy_hash_only,
                    omit_raw_text=omit_raw_text,
                ),
            }
        )
    scored = rows[1:]
    return summarize_arm(arm_label, rows[0], scored, energy=energy, memory=mem)


def _finalize_energy_rates(energy: dict | None, n_clips: int, total_audio_s: float) -> dict | None:
    if energy is None:
        return None
    out = dict(energy)
    out["scored_audio_s"] = round(total_audio_s, 3)
    gpu_j = out.get("gpu_joules")
    gpd_j = out.get("gpu_plus_dram_joules")
    if gpu_j is not None and n_clips:
        out["gpu_joules_per_clip"] = round(gpu_j / n_clips, 4)
    if gpd_j is not None and n_clips:
        out["gpu_plus_dram_joules_per_clip"] = round(gpd_j / n_clips, 4)
    if gpd_j is not None and total_audio_s > 0:
        out["gpu_plus_dram_joules_per_audio_s"] = round(gpd_j / total_audio_s, 4)
    return out


def summarize_arm(
    label: str,
    warmup: dict | None,
    scored: list[dict],
    *,
    energy: dict | None = None,
    memory: dict | None = None,
    blocks: list[dict] | None = None,
) -> dict:
    times = distribution([r["stop_to_text_ms"] for r in scored])
    has_refs = all("errors" in r and "reference_words" in r for r in scored) and bool(scored)
    total_err = sum(r["errors"] for r in scored) if has_refs else None
    total_words = sum(r["reference_words"] for r in scored) if has_refs else None
    wer = (total_err / total_words) if (has_refs and total_words) else None
    final_matches = sum(1 for r in scored if r.get("final_word_ok")) if has_refs else None
    preview_ms = [r["preview_work_ms"] for r in scored if r.get("preview_work_ms") is not None]
    row_footprints = [r["phys_footprint_mb"] for r in scored if r.get("phys_footprint_mb")]
    total_audio_s = sum(r.get("audio_seconds", 0.0) for r in scored)

    peak_candidates = list(row_footprints)
    if memory:
        for k in ("peak_current_phys_footprint_mb", "lifetime_max_phys_footprint_mb"):
            if memory.get(k):
                peak_candidates.append(memory[k])
    peak_fp_mb = round(max(peak_candidates), 2) if peak_candidates else None
    lifetime_max_mb = (
        memory.get("lifetime_max_phys_footprint_mb")
        if memory and memory.get("lifetime_max_phys_footprint_mb") is not None
        else peak_fp_mb
    )
    peak_gib = round(lifetime_max_mb / 1024.0, 3) if lifetime_max_mb is not None else None

    decisions = dict(Counter(str(r.get("decision") or "unknown") for r in scored))

    by_split: dict[str, dict] = {}
    splits = sorted({r["split"] for r in scored if r.get("split")})
    if len(splits) > 1:
        for sp in splits:
            grp = [r for r in scored if r.get("split") == sp]
            sp_entry: dict = {
                "clips": len(grp),
                "stop_to_text_ms": distribution([r["stop_to_text_ms"] for r in grp]),
                "decisions": dict(Counter(str(r.get("decision") or "unknown") for r in grp)),
                "instant_finishes": sum(map(replay_conditions.instant, grp)),
            }
            if has_refs:
                sp_err = sum(r["errors"] for r in grp)
                sp_w = sum(r["reference_words"] for r in grp)
                sp_entry["errors"] = sp_err
                sp_entry["reference_words"] = sp_w
                sp_entry["wer"] = sp_err / sp_w if sp_w else 0.0
            by_split[sp] = sp_entry

    result = {
        "arm": label,
        "warmup": warmup,
        "rows": scored,
        "requests": len(scored),
        "unique_clips": len({r["clip"] for r in scored}),
        "over_50_ms": sum(r["stop_to_text_ms"] > 50.0 for r in scored),
        "stop_to_text_ms": times,
        "errors": total_err,
        "reference_words": total_words,
        "wer": wer,
        "final_word_matches": final_matches,
        "total_preview_work_ms": sum(preview_ms) if preview_ms else None,
        "peak_phys_footprint_mb": peak_fp_mb,
        "lifetime_max_phys_footprint_mb": lifetime_max_mb,
        "peak_gib": peak_gib,
        "within_38gib_budget": (peak_gib <= MEMORY_BUDGET_GIB) if peak_gib is not None else None,
        "memory": memory,
        "energy": _finalize_energy_rates(energy, len(scored), total_audio_s),
        "decisions": decisions,
        "instant_finishes": sum(map(replay_conditions.instant, scored)),
    }
    if by_split:
        result["by_split"] = by_split
    # Keep the reference panel intact, while exposing clips whose duration
    # actually crossed a boundary after trimming (e.g. 5.23 s -> 4.95 s).
    if all(r.get("audio_seconds") is not None for r in scored):
        result["by_duration"] = {}
        for band, include in (
            ("under_5s", lambda seconds: seconds < 5),
            ("5_to_15s", lambda seconds: 5 <= seconds <= 15),
            ("5_to_under_10s", lambda seconds: 5 <= seconds < 10),
            ("10_to_15s", lambda seconds: 10 <= seconds <= 15),
            ("over_15s", lambda seconds: seconds > 15),
        ):
            group = [r for r in scored if include(r["audio_seconds"])]
            if group:
                result["by_duration"][band] = {
                    "unique_clips": len({r["clip"] for r in group}),
                    "stop_to_text_ms": distribution([r["stop_to_text_ms"] for r in group]),
                    "over_50_ms": sum(r["stop_to_text_ms"] > 50.0 for r in group),
                }
    if any("mac" in r for r in scored):
        result["conditions"] = replay_conditions.describe(scored)
    if blocks is not None:
        result["blocks"] = blocks
    return result


def pool_arm_blocks(label: str, block_arms: list[dict], canonical_clip_order: list[str]) -> dict:
    """Pool multiple counterbalanced blocks or rotated rounds into one unified arm report."""
    order_rank = {name: i for i, name in enumerate(canonical_clip_order)}
    pooled_rows: list[dict] = []
    for b_idx, arm in enumerate(block_arms):
        for r in arm["rows"]:
            pooled_rows.append({**r, "block": b_idx})
    repeated = _is_repeated_clip(pooled_rows)
    pooled_rows.sort(key=lambda r: (r["block"] if repeated else 0, order_rank[r["clip"]]))

    def _sum_opt(key: str) -> float | None:
        vals = [a["energy"][key] for a in block_arms if a.get("energy") and a["energy"].get(key) is not None]
        return round(sum(vals), 4) if len(vals) == len(block_arms) and vals else None

    top_shares = [
        (a["energy"]["gpu_top_share"], a["energy"].get("scored_wall_s") or 1.0)
        for a in block_arms
        if a.get("energy") and a["energy"].get("gpu_top_share") is not None
    ]
    weighted_top = (
        round(sum(s * w for s, w in top_shares) / sum(w for _, w in top_shares), 4) if top_shares else None
    )
    thermals_before = [
        a["energy"]["thermal_before"]
        for a in block_arms
        if a.get("energy") and a["energy"].get("thermal_before") is not None
    ]
    thermals_after = [
        a["energy"]["thermal_after"]
        for a in block_arms
        if a.get("energy") and a["energy"].get("thermal_after") is not None
    ]
    other_clients = [a["energy"].get("other_gpu_clients_ms") for a in block_arms if a.get("energy")]

    pooled_energy = {
        "source": "libIOReport" if any(a.get("energy") and a["energy"].get("source") for a in block_arms) else None,
        "scored_wall_s": _sum_opt("scored_wall_s"),
        "gpu_joules": _sum_opt("gpu_joules"),
        "dram_joules": _sum_opt("dram_joules"),
        "gpu_plus_dram_joules": _sum_opt("gpu_plus_dram_joules"),
        "cpu_joules": _sum_opt("cpu_joules"),
        "gpu_top_share": weighted_top,
        "load_and_warmup_gpu_joules": _sum_opt("load_and_warmup_gpu_joules"),
        "load_and_warmup_dram_joules": _sum_opt("load_and_warmup_dram_joules"),
        "thermal_before": max(thermals_before) if thermals_before else None,
        "thermal_after": max(thermals_after) if thermals_after else None,
        "other_gpu_clients_ms_by_block": other_clients,
    }

    ready_vals = [
        a["memory"]["ready_phys_footprint_mb"]
        for a in block_arms
        if a.get("memory") and a["memory"].get("ready_phys_footprint_mb") is not None
    ]
    peak_cur_vals = [
        a["memory"]["peak_current_phys_footprint_mb"]
        for a in block_arms
        if a.get("memory") and a["memory"].get("peak_current_phys_footprint_mb") is not None
    ]
    peak_life_vals = [
        a["memory"]["lifetime_max_phys_footprint_mb"]
        for a in block_arms
        if a.get("memory") and a["memory"].get("lifetime_max_phys_footprint_mb") is not None
    ]
    pooled_memory = {
        "ready_phys_footprint_mb": round(max(ready_vals), 2) if ready_vals else None,
        "peak_current_phys_footprint_mb": round(max(peak_cur_vals), 2) if peak_cur_vals else None,
        "lifetime_max_phys_footprint_mb": round(max(peak_life_vals), 2) if peak_life_vals else None,
        "blocks": len(block_arms),
    }

    block_summaries = [
        {
            "block": i,
            "clips": len(a["rows"]),
            "stop_to_text_ms": a["stop_to_text_ms"],
            "errors": a["errors"],
            "reference_words": a["reference_words"],
            "wer": a["wer"],
            "energy": a["energy"],
            "memory": a["memory"],
            "peak_gib": a["peak_gib"],
        }
        for i, a in enumerate(block_arms)
    ]
    return summarize_arm(
        label,
        block_arms[0]["warmup"],
        pooled_rows,
        energy=pooled_energy,
        memory=pooled_memory,
        blocks=block_summaries,
    )


def _is_repeated_clip(rows: list[dict]) -> bool:
    clips = [r["clip"] for r in rows]
    return len(clips) != len(set(clips))


def paired_bootstrap_ci(a_vals: list[float], b_vals: list[float], *, seed: int = 42, iters: int = 4000) -> list[float]:
    rng = random.Random(seed)
    n = len(a_vals)
    diffs = [b - a for a, b in zip(a_vals, b_vals, strict=True)]
    means = []
    for _ in range(iters):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    return [round(means[int(0.025 * iters)], 2), round(means[int(0.975 * iters) - 1], 2)]


def _ci_bounds(values: list[float], digits: int = 2) -> list[float]:
    s = sorted(values)
    lo = s[int(0.025 * len(s))]
    hi = s[int(0.975 * len(s)) - 1]
    return [round(lo, digits), round(hi, digits)]


def compute_paired_comparison(
    baseline_arm: dict,
    candidate_arm: dict,
    *,
    seed: int = 42,
    iters: int = 10_000,
) -> dict:
    """Compute paired comparison metrics (candidate - baseline) and clip-clustered bootstrap 95% CIs."""
    base_rows, cand_rows = baseline_arm["rows"], candidate_arm["rows"]
    if len(base_rows) != len(cand_rows):
        raise ValueError("Mismatched row counts between baseline and candidate")
    for a, b in zip(base_rows, cand_rows, strict=True):
        if a["clip"] != b["clip"] or a.get("audio_sha256") != b.get("audio_sha256"):
            raise ValueError(f"Unpaired clip alignment: {a['clip']} vs {b['clip']}")

    # Group pairs by unique clip for statistically valid cluster bootstrap across rotated rounds.
    clip_order: list[str] = []
    by_clip: dict[str, list[tuple[dict, dict]]] = {}
    for a, b in zip(base_rows, cand_rows, strict=True):
        key = a["clip"]
        if key not in by_clip:
            clip_order.append(key)
            by_clip[key] = []
        by_clip[key].append((a, b))
    clusters = [by_clip[k] for k in clip_order]
    n_clips = len(clusters)

    has_refs = baseline_arm["errors"] is not None and candidate_arm["errors"] is not None
    rng = random.Random(seed)

    mean_deltas: list[float] = []
    p50_deltas: list[float] = []
    p95_deltas: list[float] = []
    p99_deltas: list[float] = []
    base_p50s: list[float] = []
    base_p95s: list[float] = []
    base_p99s: list[float] = []
    cand_p50s: list[float] = []
    cand_p95s: list[float] = []
    cand_p99s: list[float] = []
    err_deltas: list[float] = []
    wer_deltas: list[float] = []
    base_wers: list[float] = []
    cand_wers: list[float] = []

    for _ in range(iters):
        chosen = [clusters[rng.randrange(n_clips)] for _ in range(n_clips)]
        draws = [pair for cluster in chosen for pair in cluster]
        a_ms = [a["stop_to_text_ms"] for a, _ in draws]
        b_ms = [b["stop_to_text_ms"] for _, b in draws]
        da = distribution(a_ms)
        db = distribution(b_ms)
        mean_deltas.append((sum(b_ms) - sum(a_ms)) / len(draws))
        p50_deltas.append(db["p50"] - da["p50"])
        p95_deltas.append(db["p95"] - da["p95"])
        p99_deltas.append(db["p99"] - da["p99"])
        base_p50s.append(da["p50"])
        base_p95s.append(da["p95"])
        base_p99s.append(da["p99"])
        cand_p50s.append(db["p50"])
        cand_p95s.append(db["p95"])
        cand_p99s.append(db["p99"])
        if has_refs:
            a_err = sum(a["errors"] for a, _ in draws)
            b_err = sum(b["errors"] for _, b in draws)
            ref_w = sum(a["reference_words"] for a, _ in draws)
            err_deltas.append(b_err - a_err)
            base_w = a_err / ref_w
            cand_w = b_err / ref_w
            base_wers.append(base_w)
            cand_wers.append(cand_w)
            wer_deltas.append(cand_w - base_w)

    t1, t2 = baseline_arm["stop_to_text_ms"], candidate_arm["stop_to_text_ms"]
    exact_text = sum(a["text_sha256"] == b["text_sha256"] for a, b in zip(base_rows, cand_rows, strict=True))
    exact_fmt = sum(a["formatted_sha256"] == b["formatted_sha256"] for a, b in zip(base_rows, cand_rows, strict=True))

    comp: dict = {
        "paired_observations": len(base_rows),
        "unique_clips": n_clips,
        "bootstrap_iters": iters,
        "exact_text_matches": exact_text,
        "exact_formatted_matches": exact_fmt,
        "mean_ms_delta": round(
            (sum(b["stop_to_text_ms"] for b in cand_rows) - sum(a["stop_to_text_ms"] for a in base_rows))
            / len(base_rows),
            2,
        ),
        "mean_ms_delta_ci95": _ci_bounds(mean_deltas, 2),
        "p50_ms_delta": round(t2["p50"] - t1["p50"], 2),
        "p50_ms_delta_ci95": _ci_bounds(p50_deltas, 2),
        "p95_ms_delta": round(t2["p95"] - t1["p95"], 2),
        "p95_ms_delta_ci95": _ci_bounds(p95_deltas, 2),
        "p99_ms_delta": round(t2["p99"] - t1["p99"], 2),
        "p99_ms_delta_ci95": _ci_bounds(p99_deltas, 2),
        "baseline_latency_ci95_ms": {
            "p50": _ci_bounds(base_p50s, 2),
            "p95": _ci_bounds(base_p95s, 2),
            "p99": _ci_bounds(base_p99s, 2),
        },
        "candidate_latency_ci95_ms": {
            "p50": _ci_bounds(cand_p50s, 2),
            "p95": _ci_bounds(cand_p95s, 2),
            "p99": _ci_bounds(cand_p99s, 2),
        },
    }

    if has_refs:
        improved = sum(1 for a, b in zip(base_rows, cand_rows, strict=True) if b["errors"] < a["errors"])
        regressed = sum(1 for a, b in zip(base_rows, cand_rows, strict=True) if b["errors"] > a["errors"])
        tied = len(base_rows) - improved - regressed
        comp.update(
            {
                "error_delta": candidate_arm["errors"] - baseline_arm["errors"],
                "error_delta_ci95": _ci_bounds(err_deltas, 2),
                "wer_delta": round(candidate_arm["wer"] - baseline_arm["wer"], 6),
                "wer_delta_ci95": _ci_bounds(wer_deltas, 6),
                "wer_delta_pp": round((candidate_arm["wer"] - baseline_arm["wer"]) * 100.0, 3),
                "wer_delta_pp_ci95": [round(x * 100.0, 3) for x in _ci_bounds(wer_deltas, 6)],
                "baseline_wer_ci95": _ci_bounds(base_wers, 6),
                "candidate_wer_ci95": _ci_bounds(cand_wers, 6),
                "clips_improved": improved,
                "clips_regressed": regressed,
                "clips_tied": tied,
            }
        )
    else:
        comp["error_delta"] = None

    if any("mac" in r for r in base_rows):
        comp["quiet_pairs"] = replay_conditions.quiet_pairs(base_rows, cand_rows)

    pw1, pw2 = baseline_arm.get("total_preview_work_ms"), candidate_arm.get("total_preview_work_ms")
    if pw1 and pw2 is not None:
        comp["preview_work_delta_pct"] = round(((pw2 - pw1) / pw1) * 100.0, 2)

    e1, e2 = baseline_arm.get("energy") or {}, candidate_arm.get("energy") or {}
    for field in ("gpu_joules", "dram_joules", "gpu_plus_dram_joules", "cpu_joules"):
        if e1.get(field) is not None and e2.get(field) is not None:
            delta = e2[field] - e1[field]
            pct = (delta / e1[field] * 100.0) if e1[field] else None
            comp[f"{field}_delta"] = round(delta, 4)
            if pct is not None:
                comp[f"{field}_delta_pct"] = round(pct, 2)

    return comp


def _signed_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.1f} ms"


def save_report_atomic(output_path: Path, report: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-bin",
        type=Path,
        default=None,
        help="Optional baseline `nemo-replay` binary for paired A/B comparisons",
    )
    parser.add_argument(
        "--baseline-engine",
        type=Path,
        default=None,
        help="Optional engine launcher override for the baseline arm",
    )
    parser.add_argument(
        "--candidate-bin",
        type=Path,
        default=REPO_ROOT / "target/release/nemo-replay",
        help="Candidate `nemo-replay` binary",
    )
    parser.add_argument(
        "--candidate-engine",
        type=Path,
        default=None,
        help="Optional engine launcher override for the candidate arm",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path.home() / "Library/Application Support/Nemo/models",
    )
    parser.add_argument(
        "--model-rev",
        default="48365bd792a8542f8a833ee468c261106a9dc80d",
    )
    parser.add_argument(
        "--suite",
        choices=("quick", "stop-workload", "librispeech-150", "librispeech-paced", "librispeech-long", "real-use", "retained"),
        default=None,
        help="Benchmark suite (defaults to 'retained' when --retained is given, else 'quick')",
    )
    parser.add_argument(
        "--librispeech-dir",
        type=Path,
        default=REPO_ROOT / "artifacts/librispeech",
        help="Directory containing dev-clean.parquet and dev-other.parquet",
    )
    parser.add_argument(
        "--retained",
        type=Path,
        default=None,
        help="Directory of opted-in private WAV recordings (hashed text only, never writes transcripts or source paths)",
    )
    parser.add_argument("--band", choices=("typical", "short", "long"), default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip", type=int, default=0,
                        help="Leave out the first N real-use plays, to split the suite over short GPU visits")
    parser.add_argument("--clip-id", action="append", default=[],
                        help="Replay a specific public stop-workload case by ID. Repeat for a fixed panel.")
    parser.add_argument("--abrupt-ms", type=int, default=None, help="Trim trailing silence to N ms (e.g. 50)")
    parser.add_argument(
        "--order",
        choices=("candidate-only", "baseline-candidate", "candidate-baseline", "abba", "rotated"),
        default=None,
        help="Arm schedule (defaults to 'abba' when --baseline-bin is provided, else 'candidate-only')",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verbatim", action="store_true")
    parser.add_argument("--remove-trailing-period", action="store_true",
                        help="Exercise Nemo’s default formatting instead of preserving periods for historical parity")
    parser.add_argument("--drafts", action="store_true", help="Request visible drafts during paced replay")
    parser.add_argument("--capture-frames", type=int, choices=(480, 512), default=480,
                        help="Frames per 48 kHz callback (default 480, 512 requires 48 kHz inputs)")
    parser.add_argument("--callback-jitter-ms", type=int, choices=range(5), default=0,
                        help="Bound on deterministic callback delay, without changing Stop time")
    parser.add_argument("--unpaced", action="store_true")
    parser.add_argument(
        "--launch",
        choices=("app", "shell"),
        default=None,
        help="What starts the replay and its engine: a background app, as in real use (default for paced "
        "suites), or this shell (default with --unpaced, and for comparison with older results)",
    )
    parser.add_argument("--bootstrap-iters", type=int, default=10_000)
    args = parser.parse_args()

    suite = args.suite or ("retained" if args.retained is not None else "quick")
    if suite == "retained" and args.retained is None:
        parser.error("--suite retained requires --retained DIRECTORY")
    if args.retained is not None and suite != "retained":
        parser.error("--retained cannot be combined with a different --suite")
    if args.unpaced and (args.callback_jitter_ms or args.capture_frames != 480 or args.drafts or suite in ("librispeech-paced", "real-use")):
        parser.error("callback options, drafts, librispeech-paced and real-use require paced replay")
    if args.abrupt_ms is not None and (suite not in ("quick", "stop-workload") or args.abrupt_ms < 0):
        parser.error("--abrupt-ms requires quick or stop-workload and a nonnegative offset")
    if args.clip_id and (suite != "stop-workload" or args.limit is not None):
        parser.error("--clip-id requires stop-workload without --limit")
    if args.skip and (suite != "real-use" or args.skip < 0):
        parser.error("--skip requires --suite real-use and a positive number")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    order = args.order or ("abba" if args.baseline_bin is not None else "candidate-only")
    if order != "candidate-only" and args.baseline_bin is None:
        parser.error(f"--order {order} requires --baseline-bin")

    launch = args.launch or ("shell" if args.unpaced else "app")

    privacy_hash_only = suite == "retained"
    omit_raw_text = suite in ("retained", "librispeech-long")
    model_rev_dir = args.models_dir / args.model_rev

    with tempfile.TemporaryDirectory(prefix="nemo-replay-bench-") as tmp:
        tmp_path = Path(tmp)
        if suite == "quick":
            cases = make_quick_suite(tmp_path, abrupt_trim_ms=args.abrupt_ms)
            warmup = next(c for c in cases if c.path.name.startswith("5s"))
        elif suite == "stop-workload":
            cases = make_stop_workload_suite(
                tmp_path, band=args.band, limit=args.limit, clip_ids=tuple(args.clip_id), abrupt_trim_ms=args.abrupt_ms
            )
            warmup = cases[0]
        elif suite in ("librispeech-150", "librispeech-paced"):
            cases = make_librispeech_150_suite(
                tmp_path, args.librispeech_dir, limit=args.limit, paced_panel=suite == "librispeech-paced"
            )
            warmup = make_warmup_5s(tmp_path)
        elif suite == "librispeech-long":
            cases = make_librispeech_long_suite(tmp_path, args.librispeech_dir, limit=args.limit)
            warmup = make_warmup_5s(tmp_path)
        elif suite == "real-use":
            cases = make_real_use_suite(tmp_path, args.librispeech_dir, limit=args.limit, skip=args.skip)
            if not cases:
                parser.error("--skip leaves no clips")
            warmup = make_warmup_5s(tmp_path)
        else:
            cases = make_retained_suite(tmp_path, args.retained, limit=args.limit)
            warmup = make_warmup_5s(tmp_path)

        launcher = None
        if launch == "app":
            launcher = AppLauncher(find_host([args.candidate_bin]))

        canonical_order = [c.path.name for c in cases]
        total_audio_s = sum(c.audio_seconds for c in cases)
        report: dict = {
            "suite": suite,
            "measurement": "whole_file_to_formatted" if args.unpaced else "stop_to_formatted",
            "profiled": os.getenv("NEMO_COHERE_REPLAY_PROFILE") == "1",
            "unpaced": args.unpaced,
            "launch": launch,
            "clean_transcript": not args.verbatim,
            "remove_trailing_period": args.remove_trailing_period,
            "drafts": args.drafts,
            "capture_frames_at_48khz": None if args.unpaced else args.capture_frames,
            "callback_jitter_ms": None if args.unpaced else args.callback_jitter_ms,
            "abrupt_ms": args.abrupt_ms,
            "band": args.band,
            **({"skipped": args.skip} if suite == "real-use" else {}),
            "order": order,
            "clips": len(cases),
            "total_audio_seconds": round(total_audio_s, 3),
            "model_rev": args.model_rev,
            "privacy_mode": "hashed_only" if privacy_hash_only else "public_corpus",
            "complete": False,
        }
        if privacy_hash_only:
            report["retained_dir_redacted"] = True
        save_report_atomic(args.output, report)

        def block_timeout(block_cases: list[BenchCase]) -> int:
            audio = sum(c.audio_seconds for c in block_cases) + warmup.audio_seconds
            return max(180, int(audio * 2.0 + 180))

        def run_one(arm_name: str, block_cases: list[BenchCase], tag: str) -> dict:
            t_out = block_timeout(block_cases)
            baseline = arm_name == "baseline"
            return run_replay_arm(
                arm_name,
                args.baseline_bin if baseline else args.candidate_bin,
                model_rev_dir,
                tmp_path,
                warmup,
                block_cases,
                t_out,
                engine_cmd=args.baseline_engine if baseline else args.candidate_engine,
                verbatim=args.verbatim,
                unpaced=args.unpaced,
                capture_frames=args.capture_frames,
                callback_jitter_ms=args.callback_jitter_ms,
                drafts=args.drafts,
                remove_trailing_period=args.remove_trailing_period,
                privacy_hash_only=privacy_hash_only,
                omit_raw_text=omit_raw_text,
                run_tag=tag,
                launcher=launcher,
            )

        if order == "candidate-only":
            report["candidate"] = run_one("candidate", cases, "candidate")
        elif order == "baseline-candidate":
            report["baseline"] = run_one("baseline", cases, "baseline")
            save_report_atomic(args.output, report)
            report["candidate"] = run_one("candidate", cases, "candidate")
        elif order == "candidate-baseline":
            report["candidate"] = run_one("candidate", cases, "candidate")
            save_report_atomic(args.output, report)
            report["baseline"] = run_one("baseline", cases, "baseline")
        elif order == "abba":
            if len(cases) < 2:
                b_schedule = [(cases, ("baseline", "candidate"))]
            else:
                b0, b1 = split_abba_blocks(cases)
                b_schedule = [(b0, ("baseline", "candidate")), (b1, ("candidate", "baseline"))]
            base_blocks: list[dict] = []
            cand_blocks: list[dict] = []
            report["schedule"] = [
                {"block": i, "clips": len(bc), "order": list(ord_pair)}
                for i, (bc, ord_pair) in enumerate(b_schedule)
            ]
            for b_idx, (block_cases, arm_seq) in enumerate(b_schedule):
                for arm_name in arm_seq:
                    res = run_one(arm_name, block_cases, f"b{b_idx}_{arm_name}")
                    if arm_name == "baseline":
                        base_blocks.append(res)
                    else:
                        cand_blocks.append(res)
                    report["completed_arms"] = len(base_blocks) + len(cand_blocks)
                    save_report_atomic(args.output, report)
            report["baseline"] = pool_arm_blocks("baseline", base_blocks, canonical_order)
            report["candidate"] = pool_arm_blocks("candidate", cand_blocks, canonical_order)
        else:  # rotated: 2 full rounds in opposite orders
            r_schedule = [(cases, ("baseline", "candidate")), (cases, ("candidate", "baseline"))]
            base_rounds: list[dict] = []
            cand_rounds: list[dict] = []
            report["schedule"] = [
                {"round": i, "clips": len(rc), "order": list(ord_pair)}
                for i, (rc, ord_pair) in enumerate(r_schedule)
            ]
            for r_idx, (round_cases, arm_seq) in enumerate(r_schedule):
                for arm_name in arm_seq:
                    res = run_one(arm_name, round_cases, f"r{r_idx}_{arm_name}")
                    if arm_name == "baseline":
                        base_rounds.append(res)
                    else:
                        cand_rounds.append(res)
                    report["completed_arms"] = len(base_rounds) + len(cand_rounds)
                    save_report_atomic(args.output, report)
            report["baseline"] = pool_arm_blocks("baseline", base_rounds, canonical_order)
            report["candidate"] = pool_arm_blocks("candidate", cand_rounds, canonical_order)

        if "baseline" in report and "candidate" in report:
            report["comparison"] = compute_paired_comparison(
                report["baseline"], report["candidate"], iters=args.bootstrap_iters
            )

        report["complete"] = True
        save_report_atomic(args.output, report)

        for k in ("baseline", "candidate"):
            if k in report:
                arm = report[k]
                t = arm["stop_to_text_ms"]
                fp = f", peak={arm['peak_gib']:.2f} GiB" if arm.get("peak_gib") is not None else ""
                pw = f", preview_gpu={arm['total_preview_work_ms']/1000:.2f}s" if arm.get("total_preview_work_ms") else ""
                en = arm.get("energy") or {}
                ej = (
                    f", soc_gpu+dram={en['gpu_plus_dram_joules']:.1f}J (gpu={en['gpu_joules']:.1f}J dram={en['dram_joules']:.1f}J)"
                    if en.get("gpu_plus_dram_joules") is not None
                    else ""
                )
                err_s = (
                    f"err={arm['errors']}/{arm['reference_words']} ({arm['wer']:.2%})"
                    if arm["errors"] is not None
                    else "err=n/a (hashed-only)"
                )
                print(
                    f"{k}: {report['measurement']} {arm['unique_clips']} clips, n={t['n']} requests "
                    f"| p50={t['p50']:.1f}ms p95={t['p95']:.1f}ms p99={t['p99']:.1f}ms "
                    f"| >50ms={arm['over_50_ms']} "
                    f"| {err_s} | decisions={arm['decisions']}{pw}{ej}{fp}"
                )
                if suite == "real-use":
                    for split, part in (arm.get("by_split") or {}).items():
                        print(f"{k}, {split}: {part['instant_finishes']} of {part['clips']} finished instantly, "
                              f"p50={part['stop_to_text_ms']['p50']:.1f}ms")
                if "conditions" in arm:
                    print("\n".join(replay_conditions.report_lines(k, arm["conditions"])))
        if "comparison" in report:
            c = report["comparison"]
            err_delta_s = (
                f"err {c['error_delta']:+d} (CI {c['error_delta_ci95']}), "
                f"wer {c['wer_delta_pp']:+.3f}pp (CI {c['wer_delta_pp_ci95']})"
                if c.get("error_delta") is not None
                else "hashed-only"
            )
            print(
                f"delta (candidate - baseline): mean {c['mean_ms_delta']:+.1f} ms (CI {c['mean_ms_delta_ci95']}), "
                f"p50 {c['p50_ms_delta']:+.1f} (CI {c['p50_ms_delta_ci95']}), "
                f"p95 {c['p95_ms_delta']:+.1f} (CI {c['p95_ms_delta_ci95']}), "
                f"p99 {c['p99_ms_delta']:+.1f} (CI {c['p99_ms_delta_ci95']}), "
                f"{err_delta_s}, exact={c['exact_formatted_matches']}/{c['paired_observations']}"
            )
            if quiet := c.get("quiet_pairs"):
                print(f"delta on {quiet['pairs']} pairs with a quiet Mac in both arms: "
                      f"median {_signed_ms(quiet['median_stop_ms_delta'])}")
    return 0


if __name__ == "__main__":
    supervise_script()
    stop_with_supervisor()
    try:
        sys.exit(main())
    except subprocess.TimeoutExpired:
        print("Replay exceeded its time budget", file=sys.stderr)
        sys.exit(124)
    except HostError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
