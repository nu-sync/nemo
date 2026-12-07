"""CPU-only unit & mock-CLI tests for twin/bench/compare-twins.py (zero GPU inference)."""

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
import wave

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
COMPARE_SCRIPT = BENCH_DIR / "compare-twins.py"


def load_compare_module():
    spec = importlib.util.spec_from_file_location("compare_twins", COMPARE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["compare_twins"] = mod
    spec.loader.exec_module(mod)
    return mod


ct = load_compare_module()


def write_silent_wav(path: Path, *, sample_rate: int = 48_000, seconds: float = 0.25) -> None:
    nframes = int(sample_rate * seconds)
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, sample_rate, 0, "NONE", ""))
        w.writeframes(bytes(nframes * 2))


def make_mock_v1_app(root: Path, transcript: str, stop_ms: float = 25.0) -> Path:
    app = root / "MockNemo.app"
    exe = app / "Contents/MacOS/nemo"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text(
        f"""#!{sys.executable}
import json, os, sys, time
from pathlib import Path

files = [a for a in sys.argv[1:] if a.endswith(".wav")]
data_dir = Path(os.environ["NEMO_DATA_DIR"])
(data_dir / "inference.log").write_text(
    json.dumps({{"event": "fast_projection", "helper_pid": os.getpid(), "selected": "direct"}}) + "\\n"
)
for i, f in enumerate(files):
    time.sleep(0.02)
    sys.stderr.write(json.dumps({{
        "event": "transcription",
        "success": True,
        "runtime_profile": "cohere-transcribe-2",
        "reused_model": True,
        "nemo_fast_mode": "streamed",
        "nemo_fast_decision": "words",
        "pending_ms": 0.2,
        "preview_updates": 10,
        "preview_work_ms": 1000.0,
    }}) + "\\n")
    sys.stderr.flush()
    sys.stdout.write(json.dumps({{
        "file": f,
        "text": {transcript!r},
        "formatted": {transcript!r},
        "stop_to_text_ms": {stop_ms!r} + i * 0.5,
    }}) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return app


def make_mock_v2_bin(root: Path, transcript: str, stop_ms: float = 15.0) -> Path:
    exe = root / "mock-nemo-twin"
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
        "decision": "ctc_span",
        "metrics": {{
            "encode_ms": 10.0,
            "ctc_ms": 2.0,
            "score_ms": 0.0,
            "pending_ms": 0.05,
            "pulse_updates": 12,
            "commit_updates": 4,
            "preview_work_ms": 650.0,
            "phys_footprint_mb": 19200.0,
        }},
    }}) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


class TestCompareTwins(unittest.TestCase):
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
        picked = ct.select_librispeech_150_rows(split_records, excluded, per_split=75)
        self.assertEqual(len(picked), 150)
        picked_ids = {r["id"] for r in picked}
        self.assertTrue(picked_ids.isdisjoint(excluded))
        self.assertNotIn("dev-clean-0000", picked_ids)
        self.assertNotIn("dev-clean-0001", picked_ids)
        self.assertEqual([r["split"] for r in picked[:4]], ["dev-clean", "dev-other", "dev-clean", "dev-other"])
        # Reproducibility check
        picked2 = ct.select_librispeech_150_rows(split_records, excluded, per_split=75)
        self.assertEqual([r["id"] for r in picked], [r["id"] for r in picked2])

    def test_abba_split_balance(self):
        cases = []
        for i in range(75):
            cases.append(ct.BenchCase(Path(f"clean-{i}.wav"), "ref", split="dev-clean"))
            cases.append(ct.BenchCase(Path(f"other-{i}.wav"), "ref", split="dev-other"))
        b0, b1 = ct.split_abba_blocks(cases)
        self.assertEqual(len(b0), 75)
        self.assertEqual(len(b1), 75)
        self.assertEqual(sum(c.split == "dev-clean" for c in b0), 38)
        self.assertEqual(sum(c.split == "dev-other" for c in b0), 37)
        self.assertEqual(sum(c.split == "dev-clean" for c in b1), 37)
        self.assertEqual(sum(c.split == "dev-other" for c in b1), 38)
        self.assertEqual({c.path.name for c in b0} | {c.path.name for c in b1}, {c.path.name for c in cases})
        self.assertTrue({c.path.name for c in b0}.isdisjoint({c.path.name for c in b1}))

    def test_paired_bootstrap_ci_consistency(self):
        v1_rows, v2_rows = [], []
        for i in range(20):
            v1_rows.append(
                {
                    "clip": f"c{i}.wav",
                    "split": "dev-clean" if i % 2 == 0 else "dev-other",
                    "audio_sha256": f"sha-{i}",
                    "audio_seconds": 8.0,
                    "stop_to_text_ms": 20.0 + i,
                    "preview_work_ms": 1000.0,
                    "text_sha256": ct.text_sha256(f"t{i}"),
                    "formatted_sha256": ct.text_sha256(f"t{i}"),
                    "errors": 2 if i < 5 else 0,
                    "reference_words": 20,
                    "final_word_ok": True,
                    "decision": "words",
                }
            )
            v2_rows.append(
                {
                    "clip": f"c{i}.wav",
                    "split": "dev-clean" if i % 2 == 0 else "dev-other",
                    "audio_sha256": f"sha-{i}",
                    "audio_seconds": 8.0,
                    "stop_to_text_ms": 12.0 + i * 0.5,
                    "preview_work_ms": 650.0,
                    "text_sha256": ct.text_sha256(f"t{i}"),
                    "formatted_sha256": ct.text_sha256(f"t{i}"),
                    "errors": 1 if i < 5 else 0,
                    "reference_words": 20,
                    "final_word_ok": True,
                    "decision": "ctc_span",
                }
            )
        arm1 = ct.summarize_arm(
            "v1",
            None,
            v1_rows,
            energy={"source": "libIOReport", "gpu_joules": 100.0, "dram_joules": 40.0, "gpu_plus_dram_joules": 140.0},
        )
        arm2 = ct.summarize_arm(
            "v2",
            None,
            v2_rows,
            energy={"source": "libIOReport", "gpu_joules": 70.0, "dram_joules": 30.0, "gpu_plus_dram_joules": 100.0},
        )
        comp = ct.compute_paired_comparison(arm1, arm2, seed=42, iters=2000)
        self.assertEqual(comp["error_delta_v2_minus_v1"], -5)
        self.assertLessEqual(comp["error_delta_ci95"][0], -5)
        self.assertGreaterEqual(comp["error_delta_ci95"][1], -5)
        self.assertLessEqual(comp["p50_ms_delta_ci95"][0], comp["p50_ms_delta_v2_minus_v1"])
        self.assertGreaterEqual(comp["p50_ms_delta_ci95"][1], comp["p50_ms_delta_v2_minus_v1"])
        self.assertEqual(comp["clips_improved"], 5)
        self.assertEqual(comp["clips_regressed"], 0)
        self.assertEqual(comp["clips_tied"], 15)
        self.assertEqual(comp["gpu_plus_dram_joules_delta_v2_minus_v1"], -40.0)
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
            mock_v1 = make_mock_v1_app(root, secret_text, stop_ms=26.0)
            mock_v2 = make_mock_v2_bin(root, secret_text, stop_ms=14.0)
            out_json = root / "report.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(COMPARE_SCRIPT),
                    "--v1-app",
                    str(mock_v1),
                    "--v2-bin",
                    str(mock_v2),
                    "--models-dir",
                    str(models_dir),
                    "--model-rev",
                    "48365bd",
                    "--retained",
                    str(secret_dir),
                    "--order",
                    "rotated",
                    "--bootstrap-iters",
                    "500",
                    "--output",
                    str(out_json),
                ],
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
            self.assertEqual(data["comparison"]["exact_text_matches"], 4)
            self.assertEqual(data["comparison"]["exact_formatted_matches"], 4)
            self.assertIsNone(data["v1"]["errors"])
            self.assertIsNone(data["v2"]["errors"])
            for arm_key in ("v1", "v2"):
                self.assertNotIn("text", data[arm_key]["warmup"])
                self.assertNotIn("formatted", data[arm_key]["warmup"])
                for row in data[arm_key]["rows"]:
                    self.assertNotIn("text", row)
                    self.assertNotIn("formatted", row)
                    self.assertEqual(row["text_sha256"], ct.text_sha256(secret_text))
                self.assertTrue(data[arm_key]["within_38gib_budget"])

    def test_quick_abba_cli_mock(self):
        with tempfile.TemporaryDirectory(prefix="test-abba-cli-") as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            (models_dir / "48365bd").mkdir(parents=True)
            mock_v1 = make_mock_v1_app(root, "hello world.", stop_ms=22.0)
            mock_v2 = make_mock_v2_bin(root, "hello world.", stop_ms=13.0)
            out_json = root / "abba.json"

            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(COMPARE_SCRIPT),
                    "--v1-app",
                    str(mock_v1),
                    "--v2-bin",
                    str(mock_v2),
                    "--models-dir",
                    str(models_dir),
                    "--model-rev",
                    "48365bd",
                    "--suite",
                    "quick",
                    "--order",
                    "abba",
                    "--bootstrap-iters",
                    "500",
                    "--output",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(data["complete"])
            self.assertEqual(len(data["v1"]["rows"]), 5)
            self.assertEqual(len(data["v2"]["rows"]), 5)
            self.assertEqual(len(data["schedule"]), 2)
            self.assertEqual(data["schedule"][0]["order"], ["v1", "v2"])
            self.assertEqual(data["schedule"][1]["order"], ["v2", "v1"])
            self.assertEqual(data["comparison"]["exact_text_matches"], 5)
            self.assertIsNotNone(data["v1"]["energy"]["gpu_plus_dram_joules"])
            self.assertIsNotNone(data["v2"]["energy"]["gpu_plus_dram_joules"])
            self.assertIsNotNone(data["v2"]["peak_gib"])
            self.assertTrue(data["v2"]["within_38gib_budget"])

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
            c150 = ct.make_librispeech_150_suite(folder, src, limit=2)
            self.assertEqual(len(c150), 2)
            self.assertEqual([c.split for c in c150], ["dev-clean", "dev-other"])
            for c in c150:
                self.assertTrue(5.0 <= c.audio_seconds <= 15.0)
            clong = ct.make_librispeech_long_suite(folder, src, limit=2)
            self.assertEqual(len(clong), 2)
            self.assertEqual([c.split for c in clong], ["dev-clean", "dev-other"])


if __name__ == "__main__":
    unittest.main()
