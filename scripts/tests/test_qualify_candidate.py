"""CPU-only unit and CLI tests for scripts/qualify-candidate.py (zero GPU inference)."""

from __future__ import annotations

import copy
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

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parent
REPO_ROOT = SCRIPTS_DIR.parent
QUALIFY_SCRIPT = SCRIPTS_DIR / "qualify-candidate.py"


def load_qualify_module():
    spec = importlib.util.spec_from_file_location("qualify_candidate", QUALIFY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qualify_candidate"] = mod
    spec.loader.exec_module(mod)
    return mod


qc = load_qualify_module()


def make_suite(
    suite_id: str,
    *,
    n: int = 24,
    ref_words: int = 400,
    base_errors: int = 4,
    cand_errors: int = 4,
    base_p50: float = 24.0,
    cand_p50: float = 18.0,
    p50_ci: list[float] | None = None,
    base_p95: float = 36.0,
    cand_p95: float = 30.0,
    p95_ci: list[float] | None = None,
    base_p99: float = 42.0,
    cand_p99: float = 36.0,
    p99_ci: list[float] | None = None,
    mean_delta: float | None = None,
    mean_ci: list[float] | None = None,
    raw_diffs: int = 0,
    fmt_diffs: int = 0,
    base_ram_mb: float = 4800.0,
    cand_ram_mb: float = 4805.0,
    base_joules: float = 100.0,
    cand_joules: float = 98.0,
    base_gpu_top: float = 0.95,
    cand_gpu_top: float = 0.94,
    thermal_after: int = 0,
    other_gpu_ms: float = 15.0,
    scored_wall_s: float = 120.0,
    abrupt_ms: int | None = None,
    complete: bool = True,
) -> dict:
    p50_d = round(cand_p50 - base_p50, 2)
    p95_d = round(cand_p95 - base_p95, 2)
    p99_d = round(cand_p99 - base_p99, 2)
    m_d = p50_d if mean_delta is None else mean_delta
    err_d = cand_errors - base_errors
    b_wer = base_errors / ref_words
    c_wer = cand_errors / ref_words
    wer_pp = round((c_wer - b_wer) * 100.0, 3)
    j_d = round(cand_joules - base_joules, 4)
    j_pct = round((j_d / base_joules) * 100.0, 2) if base_joules else None

    return {
        "suite": suite_id,
        "abrupt_ms": abrupt_ms,
        "order": "abba",
        "clips": n,
        "complete": complete,
        "baseline": {
            "arm": "baseline",
            "stop_to_text_ms": {"n": n, "p50": base_p50, "p95": base_p95, "p99": base_p99},
            "errors": base_errors,
            "reference_words": ref_words,
            "wer": b_wer,
            "peak_phys_footprint_mb": base_ram_mb,
            "lifetime_max_phys_footprint_mb": base_ram_mb,
            "peak_gib": round(base_ram_mb / 1024.0, 3),
            "within_38gib_budget": True,
            "energy": {
                "source": "libIOReport",
                "scored_wall_s": scored_wall_s,
                "gpu_joules": round(base_joules * 0.7, 3),
                "dram_joules": round(base_joules * 0.3, 3),
                "gpu_plus_dram_joules": base_joules,
                "gpu_top_share": base_gpu_top,
                "thermal_before": 0,
                "thermal_after": 0,
                "other_gpu_clients_ms": [["WindowServer[418]", other_gpu_ms]],
            },
        },
        "candidate": {
            "arm": "candidate",
            "stop_to_text_ms": {"n": n, "p50": cand_p50, "p95": cand_p95, "p99": cand_p99},
            "errors": cand_errors,
            "reference_words": ref_words,
            "wer": c_wer,
            "peak_phys_footprint_mb": cand_ram_mb,
            "lifetime_max_phys_footprint_mb": cand_ram_mb,
            "peak_gib": round(cand_ram_mb / 1024.0, 3),
            "within_38gib_budget": True,
            "energy": {
                "source": "libIOReport",
                "scored_wall_s": scored_wall_s,
                "gpu_joules": round(cand_joules * 0.7, 3),
                "dram_joules": round(cand_joules * 0.3, 3),
                "gpu_plus_dram_joules": cand_joules,
                "gpu_top_share": cand_gpu_top,
                "thermal_before": 0,
                "thermal_after": thermal_after,
                "other_gpu_clients_ms": [["WindowServer[418]", other_gpu_ms]],
            },
        },
        "comparison": {
            "paired_observations": n,
            "unique_clips": n,
            "exact_text_matches": n - raw_diffs,
            "exact_formatted_matches": n - fmt_diffs,
            "mean_ms_delta": m_d,
            "mean_ms_delta_ci95": mean_ci if mean_ci is not None else [round(m_d - 1.2, 2), round(m_d + 1.2, 2)],
            "p50_ms_delta": p50_d,
            "p50_ms_delta_ci95": p50_ci if p50_ci is not None else [round(p50_d - 1.5, 2), round(p50_d + 1.5, 2)],
            "p95_ms_delta": p95_d,
            "p95_ms_delta_ci95": p95_ci if p95_ci is not None else [round(p95_d - 1.8, 2), round(p95_d + 1.8, 2)],
            "p99_ms_delta": p99_d,
            "p99_ms_delta_ci95": p99_ci if p99_ci is not None else [round(p99_d - 2.0, 2), round(p99_d + 2.0, 2)],
            "error_delta": err_d,
            "wer_delta": round(c_wer - b_wer, 6),
            "wer_delta_pp": wer_pp,
            "gpu_plus_dram_joules_delta": j_d,
            "gpu_plus_dram_joules_delta_pct": j_pct,
        },
    }


def make_clean_full_evidence() -> dict:
    """Return a clean full-mode evidence payload that should judge PASS_EXACT."""
    return {
        "schema_version": 1,
        "mode": "full",
        "control_label": "main@907c129",
        "candidate_label": "perf/window-opt@abc1234",
        "hardware": "Apple M5 Max (128 GB)",
        "model_rev": "48365bd792a8542f8a833ee468c261106a9dc80d",
        "declared_default_change": False,
        "host": {
            "ac_power": True,
            "power_source": "AC Power",
            "thermal_level": 0,
            "gpu_probe_seconds": 0.75,
            "gpu_probe_attempts": 1,
            "gpu_other_clients": [["WindowServer[418]", 18.0]],
            "gpu_other_ms": 18.0,
            "gpu_other_share": 0.024,
            "gpu_external_client_share": 0.024,
            "gpu_top_share": 0.0,
            "idle_guard_interrupted": False,
            "idle_guard_exit_code": 0,
        },
        "tests": {
            "engine_tests": {
                "passed": True,
                "exit_code": 0,
                "tests_run": 64,
                "summary": "Ran 64 tests in 3.2s | OK",
            }
        },
        "suites": {
            "stop_workload_typical": make_suite(
                "stop-workload",
                n=24,
                ref_words=480,
                base_errors=3,
                cand_errors=3,
                base_p50=24.0,
                cand_p50=18.0,
                p50_ci=[-7.5, -4.5],
                base_p95=36.0,
                cand_p95=29.0,
                p95_ci=[-9.0, -5.0],
                base_p99=42.0,
                cand_p99=35.0,
                p99_ci=[-9.5, -4.5],
            ),
            "stop_workload_abrupt50": make_suite(
                "stop-workload",
                n=24,
                ref_words=480,
                base_errors=5,
                cand_errors=5,
                base_p50=52.0,
                cand_p50=44.0,
                p50_ci=[-10.0, -6.0],
                base_p95=55.0,
                cand_p95=47.0,
                p95_ci=[-11.0, -5.0],
                base_p99=58.0,
                cand_p99=49.0,
                p99_ci=[-12.0, -6.0],
                abrupt_ms=50,
            ),
            "librispeech_150": make_suite(
                "librispeech-150",
                n=150,
                ref_words=3539,
                base_errors=85,
                cand_errors=85,
                base_p50=23.0,
                cand_p50=18.0,
                p50_ci=[-6.0, -4.0],
                base_p95=35.0,
                cand_p95=29.0,
                p95_ci=[-7.5, -4.5],
                base_p99=41.0,
                cand_p99=34.0,
                p99_ci=[-8.5, -5.5],
                base_joules=420.0,
                cand_joules=412.0,
            ),
        },
    }


def make_mock_replay_bin(root: Path, name: str, transcript: str, *, stop_ms: float) -> Path:
    exe = root / name
    exe.write_text(
        f"""#!{sys.executable}
import json, sys, time

files = [a for a in sys.argv[1:] if a.endswith(".wav")]
for i, f in enumerate(files):
    time.sleep(0.01)
    sys.stdout.write(json.dumps({{
        "file": f,
        "text": {transcript!r},
        "formatted": {transcript!r},
        "stop_to_text_ms": {stop_ms!r} + i * 0.1,
        "rust_finalize_ms": 0.01,
        "mode": "streamed",
        "decision": "score",
        "metrics": {{
            "encode_ms": 8.0,
            "ctc_ms": 0.0,
            "score_ms": 2.0,
            "pending_ms": 0.05,
            "pulse_updates": 10,
            "commit_updates": 3,
            "preview_work_ms": 500.0,
            "phys_footprint_mb": 4800.0,
        }},
    }}) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


class VerdictEngineTests(unittest.TestCase):
    def test_pass_exact_full_mode(self):
        ev = make_clean_full_evidence()
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_PASS_EXACT)
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["host_issues"], [])
        self.assertEqual(res["review_reasons"], [])
        self.assertEqual(res["reject_reasons"], [])
        self.assertTrue(res["gates"]["exact_transcript_parity"])
        self.assertTrue(res["gates"]["significant_improvement"])
        self.assertEqual(res["metrics"]["total_raw_transcript_diffs"], 0)
        self.assertEqual(res["metrics"]["total_formatted_transcript_diffs"], 0)

    def test_pass_needs_review_single_raw_transcript_diff_on_stop_workload(self):
        ev = make_clean_full_evidence()
        ev["suites"]["stop_workload_typical"]["comparison"]["exact_text_matches"] = 23
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_PASS_NEEDS_REVIEW)
        self.assertEqual(res["exit_code"], 0)
        self.assertFalse(res["gates"]["exact_transcript_parity"])
        self.assertTrue(any("transcript_diff" in r for r in res["review_reasons"]))

    def test_pass_needs_review_single_formatted_diff_on_librispeech_with_identical_wer(self):
        ev = make_clean_full_evidence()
        ls = ev["suites"]["librispeech_150"]
        ls["comparison"]["exact_formatted_matches"] = 149
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_PASS_NEEDS_REVIEW)
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["metrics"]["total_formatted_transcript_diffs"], 1)

    def test_even_one_extra_librispeech_word_error_rejects(self):
        ev = make_clean_full_evidence()
        ev["suites"]["librispeech_150"] = make_suite(
            "librispeech-150", n=150, ref_words=3539, base_errors=85, cand_errors=86, fmt_diffs=1
        )
        self.assertEqual(qc.judge_qualification(ev)["verdict"], qc.VERDICT_REJECT)

    def test_pass_needs_review_declared_default_change(self):
        ev = make_clean_full_evidence()
        res = qc.judge_qualification(
            ev,
            qc.QualificationPolicy(mode="full", declared_default_change=True),
        )
        self.assertEqual(res["verdict"], qc.VERDICT_PASS_NEEDS_REVIEW)
        self.assertEqual(res["exit_code"], 0)
        self.assertTrue(res["gates"]["declared_default_change"])
        self.assertTrue(any("declared_default_change" in r for r in res["review_reasons"]))

    def test_pass_needs_review_ram_increase_above_32_mib(self):
        ev = make_clean_full_evidence()
        # Exact 32.0 MiB boundary stays PASS_EXACT
        ev["suites"]["stop_workload_typical"]["candidate"]["lifetime_max_phys_footprint_mb"] = 4832.0
        ev["suites"]["stop_workload_typical"]["candidate"]["peak_phys_footprint_mb"] = 4832.0
        res_ok = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res_ok["verdict"], qc.VERDICT_PASS_EXACT)

        # +32.5 MiB triggers PASS_NEEDS_REVIEW
        ev["suites"]["stop_workload_typical"]["candidate"]["lifetime_max_phys_footprint_mb"] = 4832.5
        ev["suites"]["stop_workload_typical"]["candidate"]["peak_phys_footprint_mb"] = 4832.5
        res_rev = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res_rev["verdict"], qc.VERDICT_PASS_NEEDS_REVIEW)
        self.assertEqual(res_rev["exit_code"], 0)
        self.assertFalse(res_rev["gates"]["ram_within_review_threshold"])
        self.assertTrue(any("ram_increase" in r for r in res_rev["review_reasons"]))

    def test_higher_joules_stays_pass_exact_by_default_and_reports_delta(self):
        ev = make_clean_full_evidence()
        # Higher energy (+10.0%) stays PASS_EXACT by default while still recording delta%
        ev["suites"]["librispeech_150"]["candidate"]["energy"]["gpu_plus_dram_joules"] = 462.0
        ev["suites"]["librispeech_150"]["comparison"]["gpu_plus_dram_joules_delta"] = 42.0
        ev["suites"]["librispeech_150"]["comparison"]["gpu_plus_dram_joules_delta_pct"] = 10.0
        res_default = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res_default["verdict"], qc.VERDICT_PASS_EXACT)
        self.assertEqual(res_default["exit_code"], 0)
        self.assertTrue(res_default["gates"]["joules_within_review_threshold"])
        self.assertEqual(res_default["metrics"]["max_joules_increase_pct"], 10.0)
        self.assertIn("+42.0 J (+10.00%)", res_default["pr_markdown"])

        # Explicit review_joules_increase_pct cap still downgrades to PASS_NEEDS_REVIEW
        res_cap = qc.judge_qualification(
            ev,
            qc.QualificationPolicy(mode="full", review_joules_increase_pct=3.0),
        )
        self.assertEqual(res_cap["verdict"], qc.VERDICT_PASS_NEEDS_REVIEW)
        self.assertEqual(res_cap["exit_code"], 0)
        self.assertFalse(res_cap["gates"]["joules_within_review_threshold"])
        self.assertTrue(any("joules_increase" in r for r in res_cap["review_reasons"]))

    def test_reject_on_test_failure(self):
        ev = make_clean_full_evidence()
        ev["tests"]["engine_tests"] = {"passed": False, "exit_code": 1, "tests_run": 64, "summary": "FAILED (failures=1)"}
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_REJECT)
        self.assertEqual(res["exit_code"], 1)
        self.assertFalse(res["gates"]["tests_passed"])
        self.assertTrue(any("test_failure" in r for r in res["reasons"]))

    def test_reject_on_librispeech_wer_regression_pp_and_word_errors(self):
        # > +0.05 pp WER regression
        ev = make_clean_full_evidence()
        ls = ev["suites"]["librispeech_150"]
        ls["candidate"]["errors"] = 87
        ls["candidate"]["wer"] = 87 / 3539
        ls["comparison"]["error_delta"] = 2
        ls["comparison"]["wer_delta_pp"] = 0.057  # > +0.05 pp
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_REJECT)
        self.assertEqual(res["exit_code"], 1)
        self.assertTrue(any("wer_regression" in r for r in res["reasons"]))

        # > +2 word errors even if pp were hypothetically <= 0.05
        ev2 = make_clean_full_evidence()
        ls2 = ev2["suites"]["librispeech_150"]
        ls2["comparison"]["error_delta"] = 3
        ls2["comparison"]["wer_delta_pp"] = 0.04
        res2 = qc.judge_qualification(ev2, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res2["verdict"], qc.VERDICT_REJECT)
        self.assertEqual(res2["exit_code"], 1)

    def test_reject_on_stop_workload_any_wer_regression(self):
        ev = make_clean_full_evidence()
        sw = ev["suites"]["stop_workload_typical"]
        sw["candidate"]["errors"] = 4
        sw["candidate"]["wer"] = 4 / 480
        sw["comparison"]["error_delta"] = 1
        sw["comparison"]["wer_delta_pp"] = 0.208
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_REJECT)
        self.assertEqual(res["exit_code"], 1)
        self.assertTrue(any("wer_regression" in r for r in res["reasons"]))

    def test_reject_on_p95_and_p99_regression(self):
        # p95 regresses > +1.0 ms
        ev = make_clean_full_evidence()
        ev["suites"]["stop_workload_typical"]["comparison"]["p95_ms_delta"] = 1.4
        ev["suites"]["stop_workload_typical"]["comparison"]["p95_ms_delta_ci95"] = [-0.2, 3.0]
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_REJECT)
        self.assertEqual(res["exit_code"], 1)
        self.assertTrue(any("p95" in r and "latency_regression" in r for r in res["reasons"]))

        # p99 regresses with 95% CI strictly > 0 even below +1.0 ms
        ev2 = make_clean_full_evidence()
        ev2["suites"]["stop_workload_abrupt50"]["comparison"]["p99_ms_delta"] = 0.7
        ev2["suites"]["stop_workload_abrupt50"]["comparison"]["p99_ms_delta_ci95"] = [0.1, 1.3]
        res2 = qc.judge_qualification(ev2, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res2["verdict"], qc.VERDICT_REJECT)
        self.assertEqual(res2["exit_code"], 1)
        self.assertTrue(any("p99" in r and "latency_regression" in r for r in res2["reasons"]))

    def test_reject_on_50ms_budget_breach_normal_pauses(self):
        ev = make_clean_full_evidence()
        # Even though candidate improved from 58 ms -> 50.8 ms, normal pauses > 50 ms must REJECT.
        sw = ev["suites"]["stop_workload_typical"]
        sw["baseline"]["stop_to_text_ms"]["p99"] = 58.0
        sw["candidate"]["stop_to_text_ms"]["p99"] = 50.8
        sw["comparison"]["p99_ms_delta"] = -7.2
        sw["comparison"]["p99_ms_delta_ci95"] = [-9.0, -5.0]
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_REJECT)
        self.assertEqual(res["exit_code"], 1)
        self.assertTrue(any("stop_budget_breach" in r for r in res["reasons"]))

    def test_absolute_budget_applies_to_abrupt_even_with_significant_improvement(self):
        ev = make_clean_full_evidence()
        ev["suites"]["stop_workload_abrupt50"] = make_suite(
            "stop-workload", abrupt_ms=50, base_p50=52, cand_p50=44,
            base_p95=70, cand_p95=62, base_p99=78, cand_p99=69,
        )
        result = qc.judge_qualification(ev)
        self.assertEqual(result["verdict"], qc.VERDICT_REJECT)
        self.assertEqual(sum("stop_budget_breach" in r for r in result["reasons"]), 2)
        budget = result["metrics"]["suites"]["stop_workload_abrupt50"]["stop_budget"]
        self.assertFalse(budget["candidate"]["within_budget"])
        self.assertIsNone(budget["candidate"]["over_budget"])
        self.assertEqual(budget["candidate"]["requests"], 24)

    def test_paced_budget_counts_actual_requests_including_repeats(self):
        rows = [{"stop_to_text_ms": x} for x in (40, 45, 50, 50.001)]
        budget = qc.paced_budget({"rows": rows}, 50)
        self.assertEqual(budget["over_budget"], 1)
        self.assertEqual(budget["p99"], 50.001)
        self.assertTrue(budget["tail_sample_warning"])
        self.assertTrue(qc.paced_budget({"rows": rows[:3]}, 50)["within_budget"])

    def test_unpaced_reference_cannot_establish_paced_speedup_or_regression(self):
        ev = make_clean_full_evidence()
        for key in qc.STOP_WORKLOAD_SUITES:
            ev["suites"][key] = make_suite("stop-workload", cand_p50=24, cand_p95=36, cand_p99=42)
        self.assertEqual(qc.judge_qualification(ev)["verdict"], qc.VERDICT_INCONCLUSIVE)
        ev = make_clean_full_evidence()
        ev["suites"]["librispeech_150"] = make_suite("librispeech-150", n=150, cand_p99=200)
        result = qc.judge_qualification(ev)
        self.assertEqual(result["verdict"], qc.VERDICT_PASS_EXACT)
        self.assertNotIn("stop_budget", result["metrics"]["suites"]["librispeech_150"])
        self.assertNotIn("200.0 ms", result["pr_markdown"])
        self.assertIn("Unpaced LibriSpeech-150", result["pr_markdown"])

    def test_missing_or_invalid_pairs_cannot_pass(self):
        for case in ("missing", "unpaced", "parity", "order", "incomplete"):
            with self.subTest(case=case):
                ev = make_clean_full_evidence()
                abrupt = ev["suites"]["stop_workload_abrupt50"]
                if case == "missing":
                    del ev["suites"]["stop_workload_abrupt50"]
                elif case == "unpaced":
                    abrupt["unpaced"] = True
                elif case == "parity":
                    del abrupt["comparison"]["exact_formatted_matches"]
                elif case == "order":
                    abrupt["baseline"]["rows"] = [{"clip": "a", "audio_sha256": "a"}]
                    abrupt["candidate"]["rows"] = [{"clip": "a", "audio_sha256": "b"}]
                else:
                    abrupt["complete"] = False
                self.assertEqual(qc.judge_qualification(ev)["verdict"], qc.VERDICT_INCONCLUSIVE)

    def test_abrupt_p95_target_does_not_accept_only_normal_win(self):
        ev = make_clean_full_evidence()
        ev["suites"]["stop_workload_abrupt50"]["comparison"]["p95_ms_delta_ci95"] = [-10.0, 0.1]
        policy = qc.QualificationPolicy(target_metric="abrupt_p95")
        self.assertEqual(qc.judge_qualification(ev, policy)["verdict"], qc.VERDICT_INCONCLUSIVE)

    def test_mislabeled_pacing_partial_or_profiled_evidence_cannot_pass(self):
        for case in ("mislabeled", "too_few", "profiled"):
            with self.subTest(case=case):
                ev = make_clean_full_evidence()
                ev.update(schema_version=2, paced_human=True)
                for key, frames in qc.PACED_HUMAN_SUITES.items():
                    ev["suites"][key] = dict(make_suite("librispeech-paced", n=8), capture_frames_at_48khz=frames)
                panel = ev["suites"]["librispeech_paced_512"]
                if case == "mislabeled":
                    panel["capture_frames_at_48khz"] = 480
                elif case == "too_few":
                    panel["comparison"]["unique_clips"] = 4
                else:
                    panel["profiled"] = True
                self.assertEqual(qc.judge_qualification(ev)["verdict"], qc.VERDICT_INCONCLUSIVE)

    def test_battery_allowed_by_default_and_require_ac_power(self):
        ev = make_clean_full_evidence()
        ev["host"]["ac_power"] = False
        ev["host"]["power_source"] = "Battery Power"
        res_default = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res_default["verdict"], qc.VERDICT_PASS_EXACT)
        self.assertEqual(res_default["exit_code"], 0)

        res_strict = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full", allow_battery=False))
        self.assertEqual(res_strict["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res_strict["exit_code"], 2)
        self.assertTrue(any("host_on_battery" in h for h in res_strict["host_issues"]))

    def test_inconclusive_on_thermal_pressure(self):
        ev = make_clean_full_evidence()
        ev["host"]["thermal_level"] = 1
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res["exit_code"], 2)
        self.assertTrue(any("thermal_pressure" in h for h in res["host_issues"]))

        # Also catches mid-run thermal pressure inside an arm
        ev2 = make_clean_full_evidence()
        ev2["suites"]["stop_workload_typical"]["candidate"]["energy"]["thermal_after"] = 2
        res2 = qc.judge_qualification(ev2, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res2["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res2["exit_code"], 2)

    def test_inconclusive_on_gpu_contention_and_imbalance_and_override(self):
        # Pre-flight gpu_top_share > 0.15
        ev = make_clean_full_evidence()
        ev["host"]["gpu_top_share"] = 0.24
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res["exit_code"], 2)
        self.assertTrue(any("gpu_contention" in h for h in res["host_issues"]))

        # Arm GPU P-state imbalance > 0.15
        ev2 = make_clean_full_evidence()
        ev2["suites"]["stop_workload_typical"]["baseline"]["energy"]["gpu_top_share"] = 0.96
        ev2["suites"]["stop_workload_typical"]["candidate"]["energy"]["gpu_top_share"] = 0.72
        res2 = qc.judge_qualification(ev2, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res2["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res2["exit_code"], 2)
        self.assertTrue(any("gpu_imbalance" in h for h in res2["host_issues"]))

        # Pre-flight gpu_external_client_share > 0.25 -> INCONCLUSIVE
        ev_ext = make_clean_full_evidence()
        ev_ext["host"]["gpu_top_share"] = 0.0
        ev_ext["host"]["gpu_external_client_share"] = 0.32
        ev_ext["host"]["gpu_other_share"] = 0.35
        res_ext = qc.judge_qualification(ev_ext, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res_ext["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res_ext["exit_code"], 2)
        self.assertTrue(any("gpu_external_client_share" in h for h in res_ext["host_issues"]))

        # Per-arm external GPU contention > 0.15 still -> INCONCLUSIVE
        ev_arm = make_clean_full_evidence()
        ev_arm["suites"]["stop_workload_typical"]["candidate"]["energy"]["other_gpu_clients_ms"] = [
            ["OtherApp[999]", 24000.0]
        ]
        res_arm = qc.judge_qualification(ev_arm, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res_arm["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res_arm["exit_code"], 2)
        self.assertTrue(any("gpu_contention" in h and "candidate" in h for h in res_arm["host_issues"]))

        # Overridden with allow_gpu_contention=True
        res2_override = qc.judge_qualification(
            ev2,
            qc.QualificationPolicy(mode="full", allow_gpu_contention=True),
        )
        self.assertEqual(res2_override["verdict"], qc.VERDICT_PASS_EXACT)

    def test_inconclusive_on_idle_guard_exit_75(self):
        ev = make_clean_full_evidence()
        ev["suites"]["stop_workload_abrupt50"]["exit_code"] = 75
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res["exit_code"], 2)
        self.assertTrue(any("idle_guard_interrupted" in r for r in res["reasons"]))

    def test_inconclusive_when_ci_crosses_zero_on_all_target_metrics(self):
        ev = make_clean_full_evidence()
        for sdata in ev["suites"].values():
            c = sdata["comparison"]
            c["mean_ms_delta"] = -0.3
            c["mean_ms_delta_ci95"] = [-1.5, 0.9]
            c["p50_ms_delta"] = -0.4
            c["p50_ms_delta_ci95"] = [-1.8, 1.0]
            c["p95_ms_delta"] = -0.2
            c["p95_ms_delta_ci95"] = [-2.0, 1.6]
            c["p99_ms_delta"] = -0.1
            c["p99_ms_delta_ci95"] = [-2.2, 2.0]
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res["exit_code"], 2)
        self.assertFalse(res["gates"]["significant_improvement"])
        self.assertTrue(any("no_significant_improvement" in r for r in res["reasons"]))

    def test_target_metric_filtering(self):
        ev = make_clean_full_evidence()
        # Make only stop_p50 significantly faster; p95/p99 cross zero.
        for sdata in ev["suites"].values():
            c = sdata["comparison"]
            c["p50_ms_delta"] = -4.0
            c["p50_ms_delta_ci95"] = [-5.5, -2.5]
            c["p95_ms_delta"] = -0.3
            c["p95_ms_delta_ci95"] = [-1.5, 0.9]
            c["p99_ms_delta"] = -0.2
            c["p99_ms_delta_ci95"] = [-1.8, 1.4]
        res_p50 = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full", target_metric="stop_p50"))
        self.assertEqual(res_p50["verdict"], qc.VERDICT_PASS_EXACT)

        res_p99 = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full", target_metric="stop_p99"))
        self.assertEqual(res_p99["verdict"], qc.VERDICT_INCONCLUSIVE)

    def test_missing_librispeech_in_full_mode_vs_skip(self):
        ev = make_clean_full_evidence()
        ev["suites"]["librispeech_150"] = {
            "status": "missing",
            "suite": "librispeech-150",
            "complete": False,
            "reason": "parquets not found",
        }
        res_missing = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full", skip_librispeech=False))
        self.assertEqual(res_missing["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res_missing["exit_code"], 2)

        res_skip = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full", skip_librispeech=True))
        self.assertEqual(res_skip["verdict"], qc.VERDICT_PASS_EXACT)


class BootstrapAndMarkdownTests(unittest.TestCase):
    def test_paired_bootstrap_ci_determinism_and_direction(self):
        ctrl = [25.0 + (i % 5) for i in range(24)]
        cand_fast = [v - 5.0 for v in ctrl]
        d1, ci1 = qc.paired_bootstrap_ci(ctrl, cand_fast, stat="p50", iters=1000, seed=42)
        d2, ci2 = qc.paired_bootstrap_ci(ctrl, cand_fast, stat="p50", iters=1000, seed=42)
        self.assertEqual(d1, d2)
        self.assertEqual(ci1, ci2)
        self.assertAlmostEqual(d1, -5.0, places=2)
        self.assertLess(ci1[1], 0.0)

        # Symmetric +/- noise around 0 should cross zero
        cand_noise = [v + (1.0 if i % 2 == 0 else -1.0) for i, v in enumerate(ctrl)]
        _dn, cin = qc.paired_bootstrap_ci(ctrl, cand_noise, stat="mean", iters=1000, seed=42)
        self.assertLessEqual(cin[0], 0.0)
        self.assertGreaterEqual(cin[1], 0.0)

    def test_compute_suite_comparison_from_raw_rows(self):
        base_rows = []
        cand_rows = []
        for i in range(20):
            base_rows.append(
                {
                    "clip": f"clip-{i}.wav",
                    "stop_to_text_ms": 28.0 + (i % 4),
                    "text": f"hello world {i}",
                    "formatted": f"Hello world {i}",
                    "errors": 0,
                    "reference_words": 10,
                    "phys_footprint_mb": 4800.0,
                }
            )
            cand_rows.append(
                {
                    "clip": f"clip-{i}.wav",
                    "stop_to_text_ms": 20.0 + (i % 4),
                    "text": f"hello world {i}",
                    "formatted": f"Hello world {i}",
                    "errors": 0,
                    "reference_words": 10,
                    "phys_footprint_mb": 4802.0,
                }
            )
        suite = {
            "suite": "stop-workload",
            "complete": True,
            "baseline": {
                "stop_to_text_ms": {"n": 20, "p50": 29.0, "p95": 31.0, "p99": 31.0},
                "errors": 0,
                "reference_words": 200,
                "wer": 0.0,
                "rows": base_rows,
            },
            "candidate": {
                "stop_to_text_ms": {"n": 20, "p50": 21.0, "p95": 23.0, "p99": 23.0},
                "errors": 0,
                "reference_words": 200,
                "wer": 0.0,
                "rows": cand_rows,
            },
        }
        comp = qc.compute_suite_comparison(suite, iters=500, seed=7)
        self.assertEqual(comp["paired_observations"], 20)
        self.assertEqual(comp["exact_text_matches"], 20)
        self.assertEqual(comp["exact_formatted_matches"], 20)
        self.assertAlmostEqual(comp["p50_ms_delta"], -8.0, places=2)
        self.assertLess(comp["p50_ms_delta_ci95"][1], 0.0)
        self.assertAlmostEqual(comp["peak_phys_footprint_mb_delta"], 2.0, places=2)

    def test_markdown_table_format_and_zero_local_paths(self):
        ev = make_clean_full_evidence()
        # Inject local paths into labels and summaries to verify sanitization.
        ev["control_label"] = "/Users/alice/Software/nemo-control"
        ev["candidate_label"] = "/tmp/nemo-candidate-worktree"
        ev["tests"]["engine_tests"]["summary"] = "Ran 64 tests from /private/tmp/run-1 — OK"
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        md = res["pr_markdown"]

        self.assertIn("## Benchmarks", md)
        self.assertIn("| Workload and sample size | Metric | Before | After | Delta |", md)
        self.assertIn("Stop to formatted text p50", md)
        self.assertIn("95% CI", md)
        self.assertIn("Exact raw / formatted match", md)
        self.assertIn("WER", md)
        self.assertIn("Peak physical RAM", md)
        self.assertIn("SoC GPU+DRAM energy", md)
        self.assertIn("PASS_EXACT", md)

        for forbidden in ("/Users/", "/tmp/", "/private/tmp/", "/var/folders/"):
            self.assertNotIn(forbidden, md)

    def test_parse_pmset_batt(self):
        ac_out = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged; 0:00 remaining\n"
        self.assertEqual(qc.parse_pmset_batt(ac_out), (True, "AC Power"))
        batt_out = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t85%; discharging; 5:12 remaining\n"
        self.assertEqual(qc.parse_pmset_batt(batt_out), (False, "Battery Power"))


class ConditionsLineTests(unittest.TestCase):
    @staticmethod
    def line(control, candidate):
        def arm(**by_mac):
            stops = sum(by_mac.values())
            return {"conditions": {"by_mac": {name: {"stops": count} for name, count in by_mac.items()},
                                   "stalls": {"stops": stops, "count": 1}}}

        return qc._conditions_lines({"paced": {"baseline": arm(**control), "candidate": arm(**candidate)}})[0]

    def test_unrecorded_stops_are_not_counted_as_busy(self):
        line = self.line({"unknown": 8}, {"quiet": 7, "busy": 1})
        self.assertIn("7 of 8 recorded Stops on a quiet Mac, 8 control Stops not recorded.", line)
        self.assertIn("Stops over 90 ms: 1 control, 1 candidate", line)

    def test_recorded_arms_say_nothing_about_missing_records(self):
        self.assertIn("12 of 16 recorded Stops on a quiet Mac. ", self.line({"quiet": 8}, {"quiet": 4, "busy": 4}))

    def test_two_old_binaries_report_no_quiet_share(self):
        line = self.line({"unknown": 8}, {"unknown": 8})
        self.assertIn("8 control Stops not recorded, 8 candidate Stops not recorded", line)
        self.assertNotIn("quiet Mac", line)


class PreflightGpuProbeTests(unittest.TestCase):
    def _mock_pmset_ac(self):
        return subprocess.CompletedProcess(
            args=["/usr/bin/pmset", "-g", "batt"],
            returncode=0,
            stdout="Now drawing from 'AC Power'\n",
            stderr="",
        )

    def test_transient_burst_recovers_on_second_probe_and_separates_metrics(self):
        # Attempt 1: transient 315 ms non-compositor Chrome burst over 750 ms (0.42 > 0.25)
        # Attempt 2: quiet desktop (Chrome 30 ms + WindowServer 15 ms = 45 ms / 750 ms = 0.06 <= 0.25)
        # Meter stays in low P-states (P1..P4) -> gpu_top_share == 0.0 (separated from ioreg client time).
        client_snapshots = [
            {"Google Chrome He[6443]": 0, "WindowServer[418]": 0},
            {"Google Chrome He[6443]": 315_000_000, "WindowServer[418]": 5_000_000},
            {"Google Chrome He[6443]": 315_000_000, "WindowServer[418]": 5_000_000},
            {"Google Chrome He[6443]": 345_000_000, "WindowServer[418]": 20_000_000},
        ]
        meter_readings = [
            {"top_share": 0.60, "fastest": 4, "states": {"OFF": 0.30, "P1": 0.25, "P4": 0.45}, "joules": 0.8},
            {"top_share": 0.85, "fastest": 1, "states": {"OFF": 0.45, "P1": 0.47, "P2": 0.08}, "joules": 0.4},
        ]
        fake_meter = mock.Mock()
        fake_meter.read.side_effect = meter_readings

        sleep_calls: list[float] = []
        with (
            mock.patch.object(qc.subprocess, "run", return_value=self._mock_pmset_ac()),
            mock.patch.object(qc.time, "sleep", side_effect=lambda s: sleep_calls.append(s)),
            mock.patch.object(qc.gpu_state, "thermal_level", return_value=0),
            mock.patch.object(qc.gpu_state, "meter", return_value=fake_meter),
            mock.patch.object(qc.gpu_state, "clients", side_effect=client_snapshots),
        ):
            host = qc.collect_host_state(probe_seconds=0.75, settle_seconds=0.4, max_attempts=3)

        self.assertEqual(sleep_calls, [0.4, 0.75, 0.75])
        self.assertEqual(host["gpu_probe_attempts"], 2)
        self.assertEqual(host["gpu_top_share"], 0.0)
        self.assertAlmostEqual(host["gpu_external_client_share"], 0.04, places=4)
        self.assertAlmostEqual(host["gpu_other_share"], 0.06, places=4)

        ev = make_clean_full_evidence()
        ev["host"] = host
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_PASS_EXACT)
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["host_issues"], [])

    def test_ui_compositor_low_p_state_passes_preflight_and_per_arm_preserving_raw_telemetry(self):
        # Live Antigravity IDE spinner + WindowServer hold ~0.48 in ioreg at low P1-P7 states,
        # while high-P-state gpu_top_share (P8+) is 0.08 <= 0.15 and P9-P13 == 0.0.
        client_snapshots = [
            {"Antigravity Help[35802]": 0, "WindowServer[418]": 0},
            {"Antigravity Help[35802]": 345_000_000, "WindowServer[418]": 22_500_000},
        ]
        meter_readings = [
            {
                "top_share": 0.40,
                "fastest": 8,
                "states": {"OFF": 0.30, "P1": 0.32, "P4": 0.20, "P7": 0.10, "P8": 0.08},
                "joules": 0.6,
            }
        ]
        fake_meter = mock.Mock()
        fake_meter.read.side_effect = meter_readings

        with (
            mock.patch.object(qc.subprocess, "run", return_value=self._mock_pmset_ac()),
            mock.patch.object(qc.time, "sleep"),
            mock.patch.object(qc.gpu_state, "thermal_level", return_value=0),
            mock.patch.object(qc.gpu_state, "meter", return_value=fake_meter),
            mock.patch.object(qc.gpu_state, "clients", side_effect=client_snapshots),
        ):
            host = qc.collect_host_state(probe_seconds=0.75, settle_seconds=0.4, max_attempts=3)

        # Passes on attempt 1 while preserving raw ioreg client telemetry for transparency.
        self.assertEqual(host["gpu_probe_attempts"], 1)
        self.assertAlmostEqual(host["gpu_top_share"], 0.08, places=4)
        self.assertAlmostEqual(host["gpu_external_client_share"], 0.46, places=4)
        self.assertAlmostEqual(host["gpu_other_share"], 0.49, places=4)
        self.assertEqual(host["gpu_non_ui_external_client_share"], 0.0)
        self.assertEqual(host["gpu_non_ui_other_share"], 0.0)
        self.assertEqual(host["gpu_other_clients"], [["Antigravity Help[35802]", 345.0], ["WindowServer[418]", 22.5]])

        ev = make_clean_full_evidence()
        ev["host"] = host
        # Also populate per-arm direct and ABBA by-block compositor GPU time (~0.45 of wall time)
        # while ABBA gpu_top_share stays balanced (0.95 vs 0.94).
        ev["suites"]["stop_workload_typical"]["baseline"]["energy"]["other_gpu_clients_ms"] = [
            ["Antigravity Help[35802]", 52000.0],
            ["WindowServer[418]", 3000.0],
        ]
        ev["suites"]["stop_workload_typical"]["candidate"]["energy"]["other_gpu_clients_ms"] = [
            ["Antigravity Help[35802]", 51000.0],
            ["Code Helper (GP[1234]", 2000.0],
        ]
        ev["suites"]["stop_workload_abrupt50"]["candidate"]["energy"].pop("other_gpu_clients_ms")
        ev["suites"]["stop_workload_abrupt50"]["candidate"]["energy"]["other_gpu_clients_ms_by_block"] = [
            [["Antigravity Help[35802]", 26000.0], ["Cursor Helper[222]", 1500.0]],
            [["Antigravity[35798]", 24000.0], ["Electron[333]", 1500.0]],
        ]

        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_PASS_EXACT)
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["host_issues"], [])

        # Per-arm ABBA imbalance STILL fails even when only UI compositors are present.
        ev_imb = copy.deepcopy(ev)
        ev_imb["suites"]["stop_workload_typical"]["baseline"]["energy"]["gpu_top_share"] = 0.95
        ev_imb["suites"]["stop_workload_typical"]["candidate"]["energy"]["gpu_top_share"] = 0.75
        res_imb = qc.judge_qualification(ev_imb, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res_imb["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res_imb["exit_code"], 2)
        self.assertTrue(any("gpu_imbalance" in h for h in res_imb["host_issues"]))

    def test_non_compositor_python3_at_040_still_triggers_inconclusive_preflight_and_per_arm(self):
        # Non-compositor python3 GPU client at 300 ms / 750 ms = 0.40 must still fail pre-flight
        # even when high-P-state gpu_top_share is 0.08 <= 0.15 and Antigravity Help is also active.
        client_snapshots = [
            {"Antigravity Help[35802]": 0, "python3[9001]": 0},
            {"Antigravity Help[35802]": 330_000_000, "python3[9001]": 300_000_000},
            {"Antigravity Help[35802]": 330_000_000, "python3[9001]": 300_000_000},
            {"Antigravity Help[35802]": 660_000_000, "python3[9001]": 600_000_000},
            {"Antigravity Help[35802]": 660_000_000, "python3[9001]": 600_000_000},
            {"Antigravity Help[35802]": 990_000_000, "python3[9001]": 900_000_000},
        ]
        meter_readings = [
            {"top_share": 0.40, "fastest": 8, "states": {"OFF": 0.50, "P1": 0.42, "P8": 0.08}, "joules": 0.5},
            {"top_share": 0.40, "fastest": 8, "states": {"OFF": 0.50, "P1": 0.42, "P8": 0.08}, "joules": 0.5},
            {"top_share": 0.40, "fastest": 8, "states": {"OFF": 0.50, "P1": 0.42, "P8": 0.08}, "joules": 0.5},
        ]
        fake_meter = mock.Mock()
        fake_meter.read.side_effect = meter_readings

        with (
            mock.patch.object(qc.subprocess, "run", return_value=self._mock_pmset_ac()),
            mock.patch.object(qc.time, "sleep"),
            mock.patch.object(qc.gpu_state, "thermal_level", return_value=0),
            mock.patch.object(qc.gpu_state, "meter", return_value=fake_meter),
            mock.patch.object(qc.gpu_state, "clients", side_effect=client_snapshots),
        ):
            host = qc.collect_host_state(probe_seconds=0.75, settle_seconds=0.4, max_attempts=3)

        self.assertEqual(host["gpu_probe_attempts"], 3)
        self.assertAlmostEqual(host["gpu_non_ui_external_client_share"], 0.4, places=4)

        ev = make_clean_full_evidence()
        ev["host"] = host
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res["exit_code"], 2)
        self.assertTrue(any("gpu_external_client_share" in h for h in res["host_issues"]))

        # Per-arm python3 at 0.40 (48 s / 120 s) alongside Antigravity Help STILL triggers INCONCLUSIVE.
        ev_arm = make_clean_full_evidence()
        ev_arm["host"]["gpu_top_share"] = 0.08
        ev_arm["suites"]["stop_workload_typical"]["candidate"]["energy"]["other_gpu_clients_ms"] = [
            ["Antigravity Help[35802]", 50000.0],
            ["python3[9001]", 48000.0],
        ]
        res_arm = qc.judge_qualification(ev_arm, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res_arm["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res_arm["exit_code"], 2)
        self.assertTrue(any("gpu_contention" in h and "candidate" in h for h in res_arm["host_issues"]))

    def test_high_gpu_top_share_from_antigravity_help_still_triggers_inconclusive(self):
        # Even when Antigravity Help is the ONLY GPU client, high-P-state gpu_top_share = 0.25 > 0.15
        # MUST still trigger INCONCLUSIVE in pre-flight and judge_qualification.
        client_snapshots = [
            {"Antigravity Help[35802]": 0},
            {"Antigravity Help[35802]": 330_000_000},
            {"Antigravity Help[35802]": 330_000_000},
            {"Antigravity Help[35802]": 660_000_000},
            {"Antigravity Help[35802]": 660_000_000},
            {"Antigravity Help[35802]": 990_000_000},
        ]
        meter_readings = [
            {"top_share": 0.60, "fastest": 12, "states": {"OFF": 0.50, "P1": 0.25, "P12": 0.25}, "joules": 2.1},
            {"top_share": 0.60, "fastest": 12, "states": {"OFF": 0.50, "P1": 0.25, "P12": 0.25}, "joules": 2.1},
            {"top_share": 0.60, "fastest": 12, "states": {"OFF": 0.50, "P1": 0.25, "P12": 0.25}, "joules": 2.1},
        ]
        fake_meter = mock.Mock()
        fake_meter.read.side_effect = meter_readings

        with (
            mock.patch.object(qc.subprocess, "run", return_value=self._mock_pmset_ac()),
            mock.patch.object(qc.time, "sleep"),
            mock.patch.object(qc.gpu_state, "thermal_level", return_value=0),
            mock.patch.object(qc.gpu_state, "meter", return_value=fake_meter),
            mock.patch.object(qc.gpu_state, "clients", side_effect=client_snapshots),
        ):
            host = qc.collect_host_state(probe_seconds=0.75, settle_seconds=0.4, max_attempts=3)

        self.assertEqual(host["gpu_probe_attempts"], 3)
        self.assertAlmostEqual(host["gpu_top_share"], 0.25, places=4)

        ev = make_clean_full_evidence()
        ev["host"] = host
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res["exit_code"], 2)
        self.assertTrue(any("gpu_top_share" in h for h in res["host_issues"]))

    def test_sustained_external_gpu_contention_returns_inconclusive(self):
        # All 3 probes see sustained external GPU client usage: 300 ms / 750 ms = 0.40 > 0.25.
        client_snapshots = [
            {"Blender[777]": 0},
            {"Blender[777]": 300_000_000},
            {"Blender[777]": 300_000_000},
            {"Blender[777]": 600_000_000},
            {"Blender[777]": 600_000_000},
            {"Blender[777]": 900_000_000},
        ]
        meter_readings = [
            {"top_share": 0.90, "fastest": 1, "states": {"OFF": 0.50, "P1": 0.50}, "joules": 0.5},
            {"top_share": 0.90, "fastest": 1, "states": {"OFF": 0.50, "P1": 0.50}, "joules": 0.5},
            {"top_share": 0.90, "fastest": 1, "states": {"OFF": 0.50, "P1": 0.50}, "joules": 0.5},
        ]
        fake_meter = mock.Mock()
        fake_meter.read.side_effect = meter_readings

        with (
            mock.patch.object(qc.subprocess, "run", return_value=self._mock_pmset_ac()),
            mock.patch.object(qc.time, "sleep"),
            mock.patch.object(qc.gpu_state, "thermal_level", return_value=0),
            mock.patch.object(qc.gpu_state, "meter", return_value=fake_meter),
            mock.patch.object(qc.gpu_state, "clients", side_effect=client_snapshots),
        ):
            host = qc.collect_host_state(probe_seconds=0.75, settle_seconds=0.4, max_attempts=3)

        self.assertEqual(host["gpu_probe_attempts"], 3)
        self.assertEqual(host["gpu_top_share"], 0.0)
        self.assertAlmostEqual(host["gpu_external_client_share"], 0.4, places=4)

        ev = make_clean_full_evidence()
        ev["host"] = host
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res["exit_code"], 2)
        self.assertTrue(any("gpu_external_client_share" in h for h in res["host_issues"]))

    def test_sustained_high_p_state_residency_returns_inconclusive(self):
        # External ioreg client time looks low, but Meter reports sustained P13 residency (0.45 > 0.15).
        client_snapshots = [
            {"WindowServer[418]": 0},
            {"WindowServer[418]": 20_000_000},
            {"WindowServer[418]": 20_000_000},
            {"WindowServer[418]": 40_000_000},
            {"WindowServer[418]": 40_000_000},
            {"WindowServer[418]": 60_000_000},
        ]
        meter_readings = [
            {"top_share": 0.75, "fastest": 13, "states": {"OFF": 0.40, "P1": 0.15, "P13": 0.45}, "joules": 4.2},
            {"top_share": 0.75, "fastest": 13, "states": {"OFF": 0.40, "P1": 0.15, "P13": 0.45}, "joules": 4.2},
            {"top_share": 0.75, "fastest": 13, "states": {"OFF": 0.40, "P1": 0.15, "P13": 0.45}, "joules": 4.2},
        ]
        fake_meter = mock.Mock()
        fake_meter.read.side_effect = meter_readings

        with (
            mock.patch.object(qc.subprocess, "run", return_value=self._mock_pmset_ac()),
            mock.patch.object(qc.time, "sleep"),
            mock.patch.object(qc.gpu_state, "thermal_level", return_value=0),
            mock.patch.object(qc.gpu_state, "meter", return_value=fake_meter),
            mock.patch.object(qc.gpu_state, "clients", side_effect=client_snapshots),
        ):
            host = qc.collect_host_state(probe_seconds=0.75, settle_seconds=0.4, max_attempts=3)

        self.assertEqual(host["gpu_probe_attempts"], 3)
        self.assertAlmostEqual(host["gpu_top_share"], 0.45, places=4)
        self.assertLess(host["gpu_external_client_share"], 0.05)

        ev = make_clean_full_evidence()
        ev["host"] = host
        res = qc.judge_qualification(ev, qc.QualificationPolicy(mode="full"))
        self.assertEqual(res["verdict"], qc.VERDICT_INCONCLUSIVE)
        self.assertEqual(res["exit_code"], 2)
        self.assertTrue(any("gpu_top_share" in h for h in res["host_issues"]))


class CLIDryRunAndLiveTests(unittest.TestCase):
    def _run_dry_cli(self, evidence: dict, extra_args: list[str] | None = None) -> tuple[subprocess.CompletedProcess, dict, str | None]:
        with tempfile.TemporaryDirectory(prefix="test-qualify-cli-") as tmp:
            root = Path(tmp)
            ev_path = root / "evidence.json"
            out_path = root / "verdict.json"
            md_path = root / "pr.md"
            ev_path.write_text(json.dumps(evidence), encoding="utf-8")
            cmd = [
                sys.executable,
                "-B",
                str(QUALIFY_SCRIPT),
                "--dry-run-from",
                str(ev_path),
                "--output",
                str(out_path),
                "--markdown-out",
                str(md_path),
                *(extra_args or []),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            verdict_data = json.loads(out_path.read_text(encoding="utf-8"))
            md_text = md_path.read_text(encoding="utf-8") if md_path.is_file() else None
            return proc, verdict_data, md_text

    def test_cli_help(self):
        proc = subprocess.run(
            [sys.executable, "-B", str(QUALIFY_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--dry-run-from", proc.stdout)
        self.assertIn("PASS_EXACT", proc.stdout)

    def test_cli_dry_run_exit_codes_0_1_2(self):
        # Exit 0: PASS_EXACT
        ev_pass = make_clean_full_evidence()
        proc, data, md = self._run_dry_cli(ev_pass)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(data["verdict"], "PASS_EXACT")
        assert md is not None
        self.assertIn("## Benchmarks", md)
        self.assertNotIn("/Users/", md)
        self.assertNotIn("/tmp/", md)
        proc_roundtrip, roundtrip, _ = self._run_dry_cli(data)
        self.assertEqual(proc_roundtrip.returncode, 0)
        self.assertEqual(roundtrip["metrics"], data["metrics"])

        # Exit 0: PASS_NEEDS_REVIEW via --declared-default-change
        proc_rev, data_rev, _ = self._run_dry_cli(ev_pass, ["--declared-default-change"])
        self.assertEqual(proc_rev.returncode, 0, proc_rev.stderr)
        self.assertEqual(data_rev["verdict"], "PASS_NEEDS_REVIEW")

        # Exit 1: REJECT
        ev_rej = copy.deepcopy(ev_pass)
        ev_rej["tests"]["engine_tests"]["passed"] = False
        ev_rej["tests"]["engine_tests"]["exit_code"] = 1
        proc_rej, data_rej, _ = self._run_dry_cli(ev_rej)
        self.assertEqual(proc_rej.returncode, 1, proc_rej.stderr)
        self.assertEqual(data_rej["verdict"], "REJECT")

        # Exit 0 on battery by default (and with explicit --allow-battery)
        ev_batt = copy.deepcopy(ev_pass)
        ev_batt["host"]["ac_power"] = False
        ev_batt["host"]["power_source"] = "Battery Power"
        proc_batt, data_batt, _ = self._run_dry_cli(ev_batt)
        self.assertEqual(proc_batt.returncode, 0, proc_batt.stderr)
        self.assertEqual(data_batt["verdict"], "PASS_EXACT")

        proc_ov, data_ov, _ = self._run_dry_cli(ev_batt, ["--allow-battery"])
        self.assertEqual(proc_ov.returncode, 0, proc_ov.stderr)
        self.assertEqual(data_ov["verdict"], "PASS_EXACT")

        # Exit 2: INCONCLUSIVE when --require-ac-power is passed on battery
        proc_inc, data_inc, _ = self._run_dry_cli(ev_batt, ["--require-ac-power"])
        self.assertEqual(proc_inc.returncode, 2, proc_inc.stderr)
        self.assertEqual(data_inc["verdict"], "INCONCLUSIVE")
        self.assertTrue(data_inc["host_issues"])

    def test_live_screen_mode_with_mock_binaries(self):
        with tempfile.TemporaryDirectory(prefix="test-qualify-live-") as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            (models_dir / "48365bd").mkdir(parents=True)
            mock_ctrl = make_mock_replay_bin(root, "mock-ctrl", "hello world.", stop_ms=26.0)
            mock_cand = make_mock_replay_bin(root, "mock-cand", "hello world.", stop_ms=14.0)
            out_json = root / "screen-verdict.json"
            out_md = root / "screen.md"

            fake_host = {
                "ac_power": True,
                "power_source": "AC Power",
                "thermal_level": 0,
                "gpu_probe_seconds": 0.0,
                "gpu_other_clients": [],
                "gpu_other_ms": 0.0,
                "gpu_other_share": 0.0,
                "gpu_top_share": 0.0,
                "idle_guard_interrupted": False,
                "idle_guard_exit_code": 0,
            }
            run_suite = qc.run_replay_suite

            def run_mock_screen(**kwargs):
                # Run the real CLI against fake recognizers. The subprocess reads
                # host sensors independently. Use the same simulated conditions
                # for these arms as for preflight, even on a busy or hot host.
                panel = run_suite(**kwargs)
                for name in ("baseline", "candidate"):
                    panel[name]["energy"] = {
                        "thermal_before": 0, "thermal_after": 0,
                        "gpu_plus_dram_joules": 1.0, "gpu_top_share": 0.0,
                    }
                return panel

            with (
                mock.patch.object(qc, "collect_host_state", return_value=fake_host),
                mock.patch.object(qc, "run_replay_suite", side_effect=run_mock_screen),
            ):
                rc = qc.main(
                    [
                        "--control-bin",
                        str(mock_ctrl),
                        "--candidate-bin",
                        str(mock_cand),
                        "--models-dir",
                        str(models_dir),
                        "--model-rev",
                        "48365bd",
                        "--mode",
                        "screen",
                        "--allow-gpu-contention",
                        "--launch",
                        "shell",
                        "--bootstrap-iters",
                        "400",
                        "--output",
                        str(out_json),
                        "--markdown-out",
                        str(out_md),
                    ]
                )
            self.assertEqual(rc, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn(data["verdict"], ("PASS_EXACT", "PASS_NEEDS_REVIEW"))
            self.assertTrue(data["gates"]["exact_transcript_parity"])
            self.assertTrue(data["gates"]["significant_improvement"])
            self.assertTrue(data["gates"]["quality_and_latency_ok"])
            self.assertEqual(data["evidence"]["suites"]["screen"]["order"], "abba")
            self.assertEqual(data["evidence"]["suites"]["screen"]["abrupt_ms"], 50)
            self.assertEqual(data["evidence"]["suites"]["screen"]["clips"], 4)
            # 4 short abrupt-50ms clips: 1-arm ~10.5 s, 2-arm + 4x ABBA warmup ~25.5 s (< 45 s / 60 s cap).
            one_arm_s = data["evidence"]["suites"]["screen"]["total_audio_seconds"]
            first_clip_s = data["evidence"]["suites"]["screen"]["baseline"]["rows"][0]["audio_seconds"]
            total_abba_paced_s = 2.0 * one_arm_s + 4.0 * first_clip_s
            self.assertLess(total_abba_paced_s, 35.0)
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("## Benchmarks", md)
            self.assertNotIn("/Users/", md)
            self.assertNotIn("/tmp/", md)

    def test_screen_mode_abrupt50_config_and_skip_tests_flag(self):
        with tempfile.TemporaryDirectory(prefix="test-qualify-screen-args-") as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            (models_dir / "48365bd").mkdir(parents=True)
            ctrl_dir = root / "ctrl"
            cand_dir = root / "cand"
            for d in (ctrl_dir, cand_dir):
                (d / "target/release").mkdir(parents=True)
                make_mock_replay_bin(d / "target/release", "nemo-replay", "hello world.", stop_ms=20.0)
            out_json = root / "screen-skip-tests.json"

            fake_host = {
                "ac_power": True,
                "power_source": "AC Power",
                "thermal_level": 0,
                "gpu_probe_seconds": 0.75,
                "gpu_other_clients": [["Antigravity Help[35802]", 330.0]],
                "gpu_other_ms": 330.0,
                "gpu_other_share": 0.44,
                "gpu_external_client_share": 0.44,
                "gpu_non_ui_other_ms": 0.0,
                "gpu_non_ui_other_share": 0.0,
                "gpu_non_ui_external_client_share": 0.0,
                "gpu_top_share": 0.08,
                "idle_guard_interrupted": False,
                "idle_guard_exit_code": 0,
            }
            captured_kwargs: dict = {}

            def fake_run_replay(**kwargs):
                captured_kwargs.update(kwargs)
                return make_suite(
                    "stop-workload",
                    n=4,
                    ref_words=40,
                    base_errors=0,
                    cand_errors=0,
                    base_p50=24.0,
                    cand_p50=19.0,
                    p50_ci=[-6.0, -4.0],
                    abrupt_ms=kwargs.get("abrupt_ms"),
                )

            with (
                mock.patch.object(qc, "collect_host_state", return_value=fake_host),
                mock.patch.object(qc, "run_candidate_engine_tests") as mock_tests,
                mock.patch.object(qc, "run_replay_suite", side_effect=fake_run_replay),
            ):
                rc = qc.main(
                    [
                        "--control-dir",
                        str(ctrl_dir),
                        "--candidate-dir",
                        str(cand_dir),
                        "--models-dir",
                        str(models_dir),
                        "--model-rev",
                        "48365bd",
                        "--mode",
                        "screen",
                        "--skip-tests",
                        "--output",
                        str(out_json),
                    ]
                )

            self.assertEqual(rc, 0)
            mock_tests.assert_not_called()
            self.assertEqual(captured_kwargs["suite"], "stop-workload")
            self.assertEqual(captured_kwargs["band"], "short")
            self.assertEqual(captured_kwargs["limit"], 4)
            self.assertEqual(captured_kwargs["abrupt_ms"], 50)
            self.assertEqual(captured_kwargs["launch"], "app")
            self.assertLessEqual(captured_kwargs["budget_seconds"], 55)

    def test_full_mode_suite_budgets_cover_two_arm_paced_replay(self):
        with tempfile.TemporaryDirectory(prefix="test-qualify-full-budgets-") as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            (models_dir / "48365bd").mkdir(parents=True)
            ls_dir = root / "librispeech"
            ls_dir.mkdir()
            (ls_dir / "dev-clean.parquet").write_bytes(b"")
            (ls_dir / "dev-other.parquet").write_bytes(b"")
            ctrl_dir = root / "ctrl"
            cand_dir = root / "cand"
            for d in (ctrl_dir, cand_dir):
                (d / "target/release").mkdir(parents=True)
                make_mock_replay_bin(d / "target/release", "nemo-replay", "hello world.", stop_ms=20.0)
            out_json = root / "full-budgets.json"

            fake_host = {
                "ac_power": True,
                "power_source": "AC Power",
                "thermal_level": 0,
                "gpu_probe_seconds": 0.75,
                "gpu_other_clients": [],
                "gpu_other_ms": 0.0,
                "gpu_other_share": 0.0,
                "gpu_external_client_share": 0.0,
                "gpu_top_share": 0.0,
                "idle_guard_interrupted": False,
                "idle_guard_exit_code": 0,
            }
            calls: list[dict] = []

            def fake_run_replay(**kwargs):
                calls.append(dict(kwargs))
                if kwargs["suite"] == "librispeech-paced":
                    return dict(make_suite("librispeech-paced", n=8), capture_frames_at_48khz=kwargs["capture_frames"])
                if kwargs["suite"] == "librispeech-150":
                    return make_suite(
                        "librispeech-150",
                        n=150,
                        ref_words=3539,
                        base_errors=85,
                        cand_errors=85,
                        base_p50=23.0,
                        cand_p50=18.0,
                        p50_ci=[-6.0, -4.0],
                    )
                return make_suite(
                    "stop-workload",
                    n=24,
                    ref_words=480,
                    base_errors=3,
                    cand_errors=3,
                    base_p50=24.0,
                    cand_p50=18.0,
                    p50_ci=[-7.5, -4.5],
                    abrupt_ms=kwargs.get("abrupt_ms"),
                )

            with (
                mock.patch.object(qc, "collect_host_state", return_value=fake_host),
                mock.patch.object(qc, "run_replay_suite", side_effect=fake_run_replay),
            ):
                rc = qc.main(
                    [
                        "--control-dir",
                        str(ctrl_dir),
                        "--candidate-dir",
                        str(cand_dir),
                        "--models-dir",
                        str(models_dir),
                        "--model-rev",
                        "48365bd",
                        "--librispeech-dir",
                        str(ls_dir),
                        "--mode",
                        "full",
                        "--skip-tests",
                        "--output",
                        str(out_json),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 5)
            typical_call, abrupt_call, ls_call, *human = calls
            self.assertEqual(typical_call["suite"], "stop-workload")
            self.assertIsNone(typical_call.get("abrupt_ms"))
            self.assertGreaterEqual(typical_call["budget_seconds"], 540)
            self.assertEqual(abrupt_call["suite"], "stop-workload")
            self.assertEqual(abrupt_call["abrupt_ms"], 50)
            self.assertGreaterEqual(abrupt_call["budget_seconds"], 540)
            self.assertEqual(ls_call["suite"], "librispeech-150")
            self.assertGreaterEqual(ls_call["budget_seconds"], 360)
            self.assertEqual([p["suite"] for p in human], ["librispeech-paced"] * 2)
            self.assertEqual([p["capture_frames"] for p in human], [480, 512])
            self.assertEqual([p["callback_jitter_ms"] for p in human], [2, 2])


if __name__ == "__main__":
    unittest.main()
