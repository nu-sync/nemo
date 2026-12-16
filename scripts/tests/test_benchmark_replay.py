"""CPU-only unit & mock-CLI tests for scripts/benchmark-replay.py (zero GPU inference)."""

import array
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import wave

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parent
REPO_ROOT = SCRIPTS_DIR.parent
BENCHMARK_SCRIPT = SCRIPTS_DIR / "benchmark-replay.py"


def load_benchmark_module():
    spec = importlib.util.spec_from_file_location("benchmark_replay", BENCHMARK_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_replay"] = mod
    spec.loader.exec_module(mod)
    return mod


br = load_benchmark_module()


def write_silent_wav(path: Path, *, sample_rate: int = 48_000, seconds: float = 0.25) -> None:
    nframes = int(sample_rate * seconds)
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, sample_rate, 0, "NONE", ""))
        w.writeframes(bytes(nframes * 2))


def make_mock_replay_bin(
    root: Path,
    name: str,
    transcript: str,
    *,
    stop_ms: float = 15.0,
    decision: str = "score",
    preview_work_ms: float = 650.0,
    phys_footprint_mb: float = 4800.0,
) -> Path:
    exe = root / name
    exe.write_text(
        f"""#!{sys.executable}
import json, sys, time

files = [a for a in sys.argv[1:] if a.endswith(".wav")]
for i, f in enumerate(files):
    time.sleep(0.02)
    sys.stdout.write(json.dumps({{
        "file": f,
        "text": {transcript!r},
        "formatted": {transcript!r},
        "stop_to_text_ms": {stop_ms!r} + i * 0.2,
        "rust_finalize_ms": 0.01,
        "mode": "streamed",
        "decision": {decision!r},
        "metrics": {{
            "encode_ms": 10.0,
            "ctc_ms": 0.0,
            "score_ms": 2.0,
            "pending_ms": 0.05,
            "pulse_updates": 12,
            "commit_updates": 4,
            "preview_work_ms": {preview_work_ms!r},
            "phys_footprint_mb": {phys_footprint_mb!r},
        }},
    }}) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


class TestBenchmarkReplay(unittest.TestCase):
    def test_expired_visit_retires_group_even_if_cli_exits_on_interrupt(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(br, "make_soc_meter", return_value=None),
            mock.patch.object(br, "MemoryWatch"),
            mock.patch.object(br.subprocess, "Popen") as launch,
            mock.patch.object(br, "signal_group") as signal_group,
        ):
            proc = launch.return_value
            proc.poll.return_value = None
            with self.assertRaises(subprocess.TimeoutExpired):
                br._run_streaming_arm_process(
                    "slow", ["fake"], cwd=None, env=None, stderr_path=Path(tmp) / "err",
                    expected_lines=1, timeout=0, privacy_hash_only=True,
                )
            self.assertTrue(launch.call_args.kwargs["start_new_session"])
            self.assertEqual(signal_group.call_args_list, [
                mock.call(proc.pid, br.signal.SIGINT), mock.call(proc.pid, br.signal.SIGKILL),
            ])

    def test_pacing_arguments_are_forwarded_and_default_periods_preserved(self):
        case = br.BenchCase(Path("clip.wav"), "example")
        for keep_period in (False, True):
            with mock.patch.object(br, "_run_streaming_arm_process", side_effect=TimeoutError) as run:
                with self.assertRaises(TimeoutError):
                    br.run_replay_arm(
                        "test", Path("replay"), Path("model"), Path("work"), case, [case], 1,
                        capture_frames=512, callback_jitter_ms=2, drafts=True, remove_trailing_period=not keep_period,
                    )
                argv = run.call_args.args[1]
                self.assertEqual("--keep-period" in argv, keep_period)
                self.assertIn("--drafts", argv)
                self.assertEqual(argv[argv.index("--capture-frames") + 1], "512")
                self.assertEqual(argv[argv.index("--callback-jitter-ms") + 1], "2")

    def test_duration_bands_use_audio_after_trimming_with_inclusive_boundaries(self):
        rows = [
            {"clip": str(i), "audio_seconds": seconds, "stop_to_text_ms": 49 + i}
            for i, seconds in enumerate((4.99999, 5, 10, 15, 15.00001))
        ]
        by_duration = br.summarize_arm("test", None, rows)["by_duration"]
        self.assertEqual(by_duration["5_to_15s"]["stop_to_text_ms"]["n"], 3)
        self.assertEqual(by_duration["5_to_15s"]["over_50_ms"], 2)
        self.assertEqual(by_duration["5_to_under_10s"]["unique_clips"], 1)
        self.assertEqual(by_duration["10_to_15s"]["unique_clips"], 2)

    def test_profile_fields_are_allowlisted_and_keep_the_session_id(self):
        event = {
            "event": "cohere_stop_profile", "session_id": 3, "preview_at_stop": "preempt",
            "active_samples": 8000, "text": "private", "path": "/private/recording.wav",
            "draft_tokens": "private",
        }
        stderr = "skip me\ncohere_stop_profile malformed\n" + json.dumps(event)
        self.assertEqual(br.replay_profiles(stderr), {3: {"preview_at_stop": "preempt", "active_samples": 8000}})

    def test_select_librispeech_150_synthetic_rules(self):
        split_records = {}
        for split in ("dev-clean", "dev-other"):
            recs = []
            # Unsorted order, plus out-of-range durations and excluded IDs.
            for idx in reversed(range(120)):
                recs.append(
                    {
                        "id": f"{split}-{idx:04d}",
                        "seconds": 4.9 if idx == 0 else (15.1 if idx == 1 else 8.0),
                        "text": f"word{idx} alpha beta",
                    }
                )
            split_records[split] = recs
        excluded = {"dev-clean-0002", "dev-other-0003"}
        picked = br.select_librispeech_150_rows(split_records, excluded, per_split=75)
        self.assertEqual(len(picked), 150)
        picked_ids = {r["id"] for r in picked}
        self.assertTrue(picked_ids.isdisjoint(excluded))
        self.assertNotIn("dev-clean-0000", picked_ids)
        self.assertNotIn("dev-clean-0001", picked_ids)
        self.assertEqual([r["split"] for r in picked[:4]], ["dev-clean", "dev-other", "dev-clean", "dev-other"])
        # Reproducibility check
        picked2 = br.select_librispeech_150_rows(split_records, excluded, per_split=75)
        self.assertEqual([r["id"] for r in picked], [r["id"] for r in picked2])

    def test_targeted_public_clips_preserve_order_and_fail_on_unknown_inputs(self):
        clips = [{"id": str(i), "suite": "typical" if i < 3 else "long"} for i in range(4)]
        self.assertEqual(br.select_workload_clips(clips, "typical", clip_ids=["2", "0"]),
                         [clips[0], clips[2]])
        for ids in (["missing"], ["2", "2"], ["3"]):
            with self.assertRaises(ValueError):
                br.select_workload_clips(clips, "typical", clip_ids=ids)
        with self.assertRaises(ValueError):
            br.select_workload_clips(clips, limit=2, clip_ids=["1"])

    def test_abba_split_balance(self):
        cases = []
        for i in range(75):
            cases.append(br.BenchCase(Path(f"clean-{i}.wav"), "ref", split="dev-clean"))
            cases.append(br.BenchCase(Path(f"other-{i}.wav"), "ref", split="dev-other"))
        b0, b1 = br.split_abba_blocks(cases)
        self.assertEqual(len(b0), 75)
        self.assertEqual(len(b1), 75)
        self.assertEqual(sum(c.split == "dev-clean" for c in b0), 38)
        self.assertEqual(sum(c.split == "dev-other" for c in b0), 37)
        self.assertEqual(sum(c.split == "dev-clean" for c in b1), 37)
        self.assertEqual(sum(c.split == "dev-other" for c in b1), 38)
        self.assertEqual({c.path.name for c in b0} | {c.path.name for c in b1}, {c.path.name for c in cases})
        self.assertTrue({c.path.name for c in b0}.isdisjoint({c.path.name for c in b1}))

    def test_paced_subset_repeats_same_balanced_clips_and_ending_offsets(self):
        rows = [
            {"id": f"{split}-{idx}", "split": split, "seconds": seconds}
            for split in ("dev-clean", "dev-other")
            for idx, seconds in enumerate((6, 8, 9, 10.6, 12, 13.5))
        ]
        subset = br.select_paced_librispeech_rows(rows)
        self.assertEqual(subset, br.select_paced_librispeech_rows(rows))
        self.assertEqual(len(subset), len(br.PACED_ENDINGS_MS))
        self.assertEqual([row["split"] for row in subset], ["dev-clean", "dev-other"] * 4)
        self.assertEqual(sum(row["seconds"] >= 10 for row in subset), 4)
        self.assertEqual((min(br.PACED_ENDINGS_MS), max(br.PACED_ENDINGS_MS)), (0, 50))
        pcm = array.array("h", [0, -260] + [0] * 57).tobytes()
        for offset in br.PACED_ENDINGS_MS:
            self.assertEqual(br.with_ending_offset(pcm, offset), pcm[:4] + bytes(96 * offset))

    def test_unpaced_conflicts_are_rejected_before_any_replay(self):
        for option in (["--suite", "librispeech-paced"], ["--suite", "real-use"], ["--capture-frames", "512"],
                       ["--callback-jitter-ms", "2"], ["--drafts"]):
            proc = subprocess.run(
                [sys.executable, "-B", str(BENCHMARK_SCRIPT), "--unpaced", *option, "--output", "unused.json"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("require paced replay", proc.stderr)

    def test_paired_bootstrap_ci_consistency(self):
        base_rows, cand_rows = [], []
        for i in range(20):
            base_rows.append(
                {
                    "clip": f"c{i}.wav",
                    "split": "dev-clean" if i % 2 == 0 else "dev-other",
                    "audio_sha256": f"sha-{i}",
                    "audio_seconds": 8.0,
                    "stop_to_text_ms": 20.0 + i,
                    "preview_work_ms": 1000.0,
                    "text_sha256": br.text_sha256(f"t{i}"),
                    "formatted_sha256": br.text_sha256(f"t{i}"),
                    "errors": 2 if i < 5 else 0,
                    "reference_words": 20,
                    "final_word_ok": True,
                    "decision": "score",
                }
            )
            cand_rows.append(
                {
                    "clip": f"c{i}.wav",
                    "split": "dev-clean" if i % 2 == 0 else "dev-other",
                    "audio_sha256": f"sha-{i}",
                    "audio_seconds": 8.0,
                    "stop_to_text_ms": 12.0 + i * 0.5,
                    "preview_work_ms": 650.0,
                    "text_sha256": br.text_sha256(f"t{i}"),
                    "formatted_sha256": br.text_sha256(f"t{i}"),
                    "errors": 1 if i < 5 else 0,
                    "reference_words": 20,
                    "final_word_ok": True,
                    "decision": "speaker",
                }
            )
        arm1 = br.summarize_arm(
            "baseline",
            None,
            base_rows,
            energy={"source": "libIOReport", "gpu_joules": 100.0, "dram_joules": 40.0, "gpu_plus_dram_joules": 140.0},
        )
        arm2 = br.summarize_arm(
            "candidate",
            None,
            cand_rows,
            energy={"source": "libIOReport", "gpu_joules": 70.0, "dram_joules": 30.0, "gpu_plus_dram_joules": 100.0},
        )
        comp = br.compute_paired_comparison(arm1, arm2, seed=42, iters=2000)
        self.assertEqual(comp["error_delta"], -5)
        self.assertLessEqual(comp["error_delta_ci95"][0], -5)
        self.assertGreaterEqual(comp["error_delta_ci95"][1], -5)
        self.assertLessEqual(comp["p50_ms_delta_ci95"][0], comp["p50_ms_delta"])
        self.assertGreaterEqual(comp["p50_ms_delta_ci95"][1], comp["p50_ms_delta"])
        self.assertEqual(comp["clips_improved"], 5)
        self.assertEqual(comp["clips_regressed"], 0)
        self.assertEqual(comp["clips_tied"], 15)
        self.assertEqual(comp["gpu_plus_dram_joules_delta"], -40.0)
        self.assertAlmostEqual(comp["preview_work_delta_pct"], -35.0, places=2)

    def test_retained_cli_privacy_and_rotated_order(self):
        with tempfile.TemporaryDirectory(prefix="test-retained-privacy-") as tmp:
            root = Path(tmp)
            secret_dir = root / "SUPER_SECRET_USER_PATH"
            secret_dir.mkdir()
            write_silent_wav(secret_dir / "private_meeting_secret_name_1.wav")
            write_silent_wav(secret_dir / "private_meeting_secret_name_2.wav")

            models_dir = root / "models"
            (models_dir / "48365bd").mkdir(parents=True)
            secret_text = "MY_PRIVATE_SECRET_TRANSCRIPT_XYZ"
            mock_base = make_mock_replay_bin(root, "mock-baseline", secret_text, stop_ms=26.0)
            mock_cand = make_mock_replay_bin(root, "mock-candidate", secret_text, stop_ms=14.0)
            out_json = root / "report.json"

            env = {k: v for k, v in os.environ.items() if k != "NEMO_FRONTIER_DEADLINE"}
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(BENCHMARK_SCRIPT),
                    "--baseline-bin",
                    str(mock_base),
                    "--candidate-bin",
                    str(mock_cand),
                    "--models-dir",
                    str(models_dir),
                    "--model-rev",
                    "48365bd",
                    "--retained",
                    str(secret_dir),
                    "--launch",
                    "shell",
                    "--order",
                    "rotated",
                    "--bootstrap-iters",
                    "500",
                    "--output",
                    str(out_json),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )

            raw_json = out_json.read_text(encoding="utf-8")
            combined_output = raw_json + "\n" + proc.stdout + "\n" + proc.stderr
            for forbidden in (
                "SUPER_SECRET_USER_PATH",
                "private_meeting_secret_name",
                "MY_PRIVATE_SECRET_TRANSCRIPT_XYZ",
            ):
                self.assertNotIn(forbidden, combined_output)

            data = json.loads(raw_json)
            self.assertTrue(data["complete"])
            self.assertEqual(data["suite"], "retained")
            self.assertEqual(data["privacy_mode"], "hashed_only")
            self.assertTrue(data["retained_dir_redacted"])
            self.assertEqual(data["comparison"]["paired_observations"], 4)
            self.assertEqual(data["comparison"]["unique_clips"], 2)
            self.assertEqual(data["baseline"]["requests"], 4)
            self.assertEqual(data["baseline"]["unique_clips"], 2)
            self.assertEqual(data["baseline"]["over_50_ms"], 0)
            self.assertEqual(data["comparison"]["exact_text_matches"], 4)
            self.assertEqual(data["comparison"]["exact_formatted_matches"], 4)
            self.assertIsNone(data["baseline"]["errors"])
            self.assertIsNone(data["candidate"]["errors"])
            for arm_key in ("baseline", "candidate"):
                self.assertNotIn("text", data[arm_key]["warmup"])
                self.assertNotIn("formatted", data[arm_key]["warmup"])
                for row in data[arm_key]["rows"]:
                    self.assertNotIn("text", row)
                    self.assertNotIn("formatted", row)
                    self.assertEqual(row["text_sha256"], br.text_sha256(secret_text))
                self.assertTrue(data[arm_key]["within_38gib_budget"])

    def test_quick_abba_and_candidate_only_cli_mock(self):
        with tempfile.TemporaryDirectory(prefix="test-abba-cli-") as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            (models_dir / "48365bd").mkdir(parents=True)
            mock_base = make_mock_replay_bin(root, "mock-baseline", "hello world.", stop_ms=22.0)
            mock_cand = make_mock_replay_bin(root, "mock-candidate", "hello world.", stop_ms=13.0)
            out_json = root / "abba.json"

            env = {k: v for k, v in os.environ.items() if k != "NEMO_FRONTIER_DEADLINE"}
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(BENCHMARK_SCRIPT),
                    "--baseline-bin",
                    str(mock_base),
                    "--candidate-bin",
                    str(mock_cand),
                    "--models-dir",
                    str(models_dir),
                    "--model-rev",
                    "48365bd",
                    "--suite",
                    "quick",
                    "--launch",
                    "shell",
                    "--capture-frames",
                    "512",
                    "--callback-jitter-ms",
                    "2",
                    "--drafts",
                    "--order",
                    "abba",
                    "--bootstrap-iters",
                    "500",
                    "--output",
                    str(out_json),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(data["complete"])
            self.assertEqual(data["capture_frames_at_48khz"], 512)
            self.assertEqual(data["callback_jitter_ms"], 2)
            self.assertTrue(data["drafts"])
            self.assertEqual(data["measurement"], "stop_to_formatted")
            self.assertEqual(len(data["baseline"]["rows"]), 5)
            self.assertEqual(len(data["candidate"]["rows"]), 5)
            self.assertEqual(len(data["schedule"]), 2)
            self.assertEqual(data["schedule"][0]["order"], ["baseline", "candidate"])
            self.assertEqual(data["schedule"][1]["order"], ["candidate", "baseline"])
            self.assertEqual(data["comparison"]["exact_text_matches"], 5)
            # A virtual Mac, such as a GitHub runner, has no energy counters to read.
            meter = br.make_soc_meter()
            if meter is not None and meter.read().get("gpu_plus_dram_joules") is not None:
                self.assertIsNotNone(data["baseline"]["energy"]["gpu_plus_dram_joules"])
                self.assertIsNotNone(data["candidate"]["energy"]["gpu_plus_dram_joules"])
            self.assertIsNotNone(data["candidate"]["peak_gib"])
            self.assertTrue(data["candidate"]["within_38gib_budget"])

            solo_json = root / "solo.json"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(BENCHMARK_SCRIPT),
                    "--candidate-bin",
                    str(mock_cand),
                    "--models-dir",
                    str(models_dir),
                    "--model-rev",
                    "48365bd",
                    "--suite",
                    "quick",
                    "--launch",
                    "shell",
                    "--output",
                    str(solo_json),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            solo = json.loads(solo_json.read_text(encoding="utf-8"))
            self.assertTrue(solo["complete"])
            self.assertEqual(solo["order"], "candidate-only")
            self.assertNotIn("baseline", solo)
            self.assertEqual(len(solo["candidate"]["rows"]), 5)

    def test_librispeech_parquet_builders_if_cached(self):
        src = REPO_ROOT / "artifacts/librispeech"
        if not ((src / "dev-clean.parquet").is_file() and (src / "dev-other.parquet").is_file()):
            self.skipTest("LibriSpeech parquets not present")
        try:
            import miniaudio  # noqa: F401
            import numpy  # noqa: F401
            import pyarrow  # noqa: F401
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("Optional LibriSpeech dependencies not installed in plain interpreter")

        with tempfile.TemporaryDirectory(prefix="test-ls-") as tmp:
            folder = Path(tmp)
            c150 = br.make_librispeech_150_suite(folder, src, limit=2)
            self.assertEqual(len(c150), 2)
            self.assertEqual([c.split for c in c150], ["dev-clean", "dev-other"])
            for c in c150:
                self.assertTrue(5.0 <= c.audio_seconds <= 15.0)
            paced = br.make_librispeech_150_suite(folder, src, paced_panel=True)
            self.assertEqual(tuple(c.ending_offset_ms for c in paced), br.PACED_ENDINGS_MS)
            self.assertTrue(all(5 <= c.audio_seconds <= 15 for c in paced))
            self.assertEqual(sum(c.audio_seconds >= 10 for c in paced), 4)
            clong = br.make_librispeech_long_suite(folder, src, limit=2)
            self.assertEqual(len(clong), 2)
            self.assertEqual([c.split for c in clong], ["dev-clean", "dev-other"])


if __name__ == "__main__":
    unittest.main()
