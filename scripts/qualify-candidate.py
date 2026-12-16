#!/usr/bin/env python3
"""Deterministic qualification judge for Nemo's continuous hill-climbing harness.

Evaluates a control vs candidate pair (from live worktrees/binaries or saved evidence JSON)
and emits a deterministic qualification verdict, structured JSON report, and reviewer-ready
Markdown PR benchmark table.

Exit codes:
  0  PASS_EXACT or PASS_NEEDS_REVIEW
  1  REJECT (test failure, WER regression, tail latency regression, or >50 ms budget breach)
  2  INCONCLUSIVE (host guardrails failed, thermal/GPU contention, idle guard exit 75,
     missing required evidence, or paired 95% CI crosses zero on all target metrics)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import gpu_state
except Exception:  # pragma: no cover - optional on non-macOS hosts
    gpu_state = None

BENCHMARK_REPLAY_SCRIPT = SCRIPTS_DIR / "benchmark-replay.py"
FRONTIER_BUDGET_SCRIPT = SCRIPTS_DIR / "frontier_budget.py"

DEFAULT_MODELS_DIR = Path.home() / "Library/Application Support/Nemo/models"
DEFAULT_MODEL_REV = "48365bd792a8542f8a833ee468c261106a9dc80d"

VERDICT_PASS_EXACT = "PASS_EXACT"
VERDICT_PASS_NEEDS_REVIEW = "PASS_NEEDS_REVIEW"
VERDICT_REJECT = "REJECT"
VERDICT_INCONCLUSIVE = "INCONCLUSIVE"

EXIT_PASS = 0
EXIT_REJECT = 1
EXIT_INCONCLUSIVE = 2
EXIT_IDLE_GUARD = 75

TARGET_METRICS = (
    "abrupt_p95",
    "stop_p50",
    "stop_p95",
    "stop_p99",
    "load_ms",
    "warm_ms",
    "joules",
    "peak_mb",
    "any",
)

VERDICT_EXIT_CODES = {
    VERDICT_PASS_EXACT: EXIT_PASS,
    VERDICT_PASS_NEEDS_REVIEW: EXIT_PASS,
    VERDICT_REJECT: EXIT_REJECT,
    VERDICT_INCONCLUSIVE: EXIT_INCONCLUSIVE,
}

# These names are also present in archived pre-schema-2 evidence.
STOP_WORKLOAD_SUITES = ("stop_workload_typical", "stop_workload_abrupt50")
PACED_HUMAN_SUITES = {"librispeech_paced_480": 480, "librispeech_paced_512": 512}

SUITE_DISPLAY_NAMES = {
    "screen": "Warm screen replay (short abrupt 50 ms subset, ABBA)",
    "stop_workload_typical": "Paced replay, 5–15 s normal pauses (ABBA)",
    "stop_workload_abrupt50": "Paced replay, typical clips trimmed to 50 ms pauses (ABBA)",
    "librispeech_150": "Unpaced LibriSpeech-150, quality only (ABBA)",
    **{key: f"Paced human speech, 0–50 ms offsets, {frames} frames (ABBA)"
       for key, frames in PACED_HUMAN_SUITES.items()},
}

SCREEN_SUITE = "stop-workload"
SCREEN_BAND = "short"
SCREEN_LIMIT = 4
PANEL_SIZES = {
    "screen": SCREEN_LIMIT,
    "librispeech_150": 150,
    **dict.fromkeys(STOP_WORKLOAD_SUITES, 24),
    **dict.fromkeys(PACED_HUMAN_SUITES, 8),
}
SCREEN_ABRUPT_MS = 50
SCREEN_BUDGET_SECONDS = 55
FULL_STOP_WORKLOAD_BUDGET_SECONDS = 600
FULL_LIBRISPEECH_BUDGET_SECONDS = 900
PACED_HUMAN_BUDGET_SECONDS = 300

# Desktop / IDE UI compositors whose low-P-state ioreg `accumulatedGPUTime`
# (e.g. IDE tool spinners or window compositing at P1-P7) does not indicate
# high-P-state GPU contention on its own when `gpu_top_share` (P8+) <= 0.15
# and per-arm ABBA GPU frequency balance holds.
UI_COMPOSITOR_GPU_CLIENTS: tuple[str, ...] = (
    "WindowServer",
    "Antigravity",
    "Antigravity Help",
    "Code Helper",
    "Cursor Helper",
    "Electron",
)

_LOCAL_PATH_RE = re.compile(
    r"(?:/Users/[^\s`\"')>]+|/private/(?:tmp|var)/[^\s`\"')>]+|/tmp/[^\s`\"')>]+|/var/folders/[^\s`\"')>]+)"
)


DEFAULT_PREFLIGHT_SETTLE_SECONDS = 0.4
DEFAULT_PREFLIGHT_PROBE_SECONDS = 0.75
DEFAULT_PREFLIGHT_MAX_ATTEMPTS = 3
DEFAULT_HIGH_P_STATE_MIN = 8


@dataclass(frozen=True)
class QualificationPolicy:
    mode: str = "full"
    target_metric: str = "any"
    declared_default_change: bool = False
    allow_battery: bool = True
    allow_gpu_contention: bool = False
    allow_thermal: bool = False
    skip_librispeech: bool = False
    stop_budget_ms: float = 50.0
    max_tail_regression_ms: float = 0.0
    max_ls150_wer_regression_pp: float = 0.0
    max_ls150_error_regression: int = 0
    max_stop_workload_wer_regression_pp: float = 0.0
    review_ram_increase_mib: float = 32.0
    review_joules_increase_pct: float | None = None
    max_gpu_contention_share: float = 0.15
    max_preflight_external_gpu_share: float = 0.25
    max_gpu_top_share_imbalance: float = 0.15
    max_thermal_level: int = 0
    memory_budget_gib: float = 38.0
    bootstrap_iters: int = 4000
    bootstrap_seed: int = 42


def verdict_exit_code(verdict: str) -> int:
    return VERDICT_EXIT_CODES.get(verdict, EXIT_INCONCLUSIVE)


def _nearest_rank_percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty sequence")
    idx = max(0, min(len(sorted_values) - 1, math.ceil(fraction * len(sorted_values)) - 1))
    return float(sorted_values[idx])


def paired_bootstrap_ci(
    control_values: Sequence[float],
    candidate_values: Sequence[float],
    *,
    stat: str = "mean",
    iters: int = 4000,
    seed: int = 42,
    digits: int = 2,
) -> tuple[float, list[float]]:
    """Deterministic paired bootstrap 95% CI for (candidate - control).

    Supported stats: "mean", "p50", "p95", "p99".
    Returns (point_delta, [ci_low, ci_high]).
    """
    if len(control_values) != len(candidate_values):
        raise ValueError("Paired bootstrap requires equal-length sequences")
    n = len(control_values)
    if n == 0:
        raise ValueError("Paired bootstrap requires at least one observation")
    if stat not in ("mean", "p50", "p95", "p99"):
        raise ValueError(f"Unsupported statistic: {stat}")

    ctrl = [float(x) for x in control_values]
    cand = [float(x) for x in candidate_values]
    quantiles = {"p50": 0.50, "p95": 0.95, "p99": 0.99}

    if stat == "mean":
        diffs = [b - a for a, b in zip(ctrl, cand, strict=True)]
        point = sum(diffs) / n
    else:
        q = quantiles[stat]
        point = _nearest_rank_percentile(sorted(cand), q) - _nearest_rank_percentile(sorted(ctrl), q)

    rng = random.Random(seed)
    draws: list[float] = []
    if stat == "mean":
        diffs = [b - a for a, b in zip(ctrl, cand, strict=True)]
        for _ in range(iters):
            total = 0.0
            for _ in range(n):
                total += diffs[rng.randrange(n)]
            draws.append(total / n)
    else:
        q = quantiles[stat]
        for _ in range(iters):
            idxs = [rng.randrange(n) for _ in range(n)]
            a_sample = sorted(ctrl[i] for i in idxs)
            b_sample = sorted(cand[i] for i in idxs)
            draws.append(_nearest_rank_percentile(b_sample, q) - _nearest_rank_percentile(a_sample, q))

    draws.sort()
    lo = draws[int(0.025 * len(draws))]
    hi = draws[max(0, int(0.975 * len(draws)) - 1)]
    return round(point, digits), [round(lo, digits), round(hi, digits)]


def _text_digest(row: dict[str, Any], hash_key: str, text_key: str) -> str | None:
    if row.get(hash_key) is not None:
        return str(row[hash_key])
    if row.get(text_key) is not None:
        return hashlib.sha256(str(row[text_key]).encode("utf-8")).hexdigest()
    return None


def _arm_peak_mb(arm: dict[str, Any] | None) -> float | None:
    if not isinstance(arm, dict):
        return None
    for key in ("lifetime_max_phys_footprint_mb", "peak_phys_footprint_mb"):
        val = arm.get(key)
        if val is not None:
            return float(val)
    mem = arm.get("memory")
    if isinstance(mem, dict):
        for key in ("lifetime_max_phys_footprint_mb", "peak_current_phys_footprint_mb"):
            val = mem.get(key)
            if val is not None:
                return float(val)
    if arm.get("peak_gib") is not None:
        return round(float(arm["peak_gib"]) * 1024.0, 2)
    rows = arm.get("rows") or []
    fps = [float(r["phys_footprint_mb"]) for r in rows if r.get("phys_footprint_mb") is not None]
    return round(max(fps), 2) if fps else None


def _arm_joules(arm: dict[str, Any] | None) -> float | None:
    if not isinstance(arm, dict):
        return None
    en = arm.get("energy")
    if isinstance(en, dict) and en.get("gpu_plus_dram_joules") is not None:
        return float(en["gpu_plus_dram_joules"])
    if arm.get("gpu_plus_dram_joules") is not None:
        return float(arm["gpu_plus_dram_joules"])
    return None


def compute_suite_comparison(
    suite_data: dict[str, Any],
    *,
    iters: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Return a normalized paired comparison dict for a suite, computing CIs if missing."""
    base = suite_data.get("baseline") or {}
    cand = suite_data.get("candidate") or {}
    comp = dict(suite_data.get("comparison") or {})

    base_rows = base.get("rows") or []
    cand_rows = cand.get("rows") or []
    has_paired_rows = bool(base_rows) and len(base_rows) == len(cand_rows)

    if has_paired_rows:
        for a, b in zip(base_rows, cand_rows, strict=True):
            if any(a.get(k) != b.get(k) for k in ("clip", "audio_sha256", "ending_offset_ms", "reference_words")):
                raise ValueError("paired rows have different clip, audio, Stop boundary or reference")
        a_ms = [float(r["stop_to_text_ms"]) for r in base_rows if r.get("stop_to_text_ms") is not None]
        b_ms = [float(r["stop_to_text_ms"]) for r in cand_rows if r.get("stop_to_text_ms") is not None]
        if len(a_ms) == len(base_rows) and len(b_ms) == len(cand_rows):
            if "mean_ms_delta" not in comp or "mean_ms_delta_ci95" not in comp:
                d, ci = paired_bootstrap_ci(a_ms, b_ms, stat="mean", iters=iters, seed=seed)
                comp.setdefault("mean_ms_delta", d)
                comp.setdefault("mean_ms_delta_ci95", ci)
            for stat_name in ("p50", "p95", "p99"):
                d_key = f"{stat_name}_ms_delta"
                ci_key = f"{stat_name}_ms_delta_ci95"
                if d_key not in comp or ci_key not in comp:
                    d, ci = paired_bootstrap_ci(a_ms, b_ms, stat=stat_name, iters=iters, seed=seed)
                    comp.setdefault(d_key, d)
                    comp.setdefault(ci_key, ci)

        comp["paired_observations"] = len(base_rows)
        comp["unique_clips"] = len({r.get("clip", i) for i, r in enumerate(base_rows)})
        for field in ("text", "formatted"):
            pairs = [
                (_text_digest(a, f"{field}_sha256", field), _text_digest(b, f"{field}_sha256", field))
                for a, b in zip(base_rows, cand_rows, strict=True)
            ]
            if all(a is not None and b is not None for a, b in pairs):
                comp[f"exact_{field}_matches"] = sum(a == b for a, b in pairs)

        if "error_delta" not in comp and all(
            "errors" in a and "errors" in b and "reference_words" in a for a, b in zip(base_rows, cand_rows, strict=True)
        ):
            a_err = sum(int(a["errors"]) for a in base_rows)
            b_err = sum(int(b["errors"]) for b in cand_rows)
            ref_w = sum(int(a["reference_words"]) for a in base_rows)
            comp["error_delta"] = b_err - a_err
            if ref_w > 0:
                comp.setdefault("wer_delta", round((b_err - a_err) / ref_w, 6))
                comp.setdefault("wer_delta_pp", round(((b_err - a_err) / ref_w) * 100.0, 3))

    elif base_rows or cand_rows:
        raise ValueError("different numbers of control and candidate rows")

    # Fill latency deltas from summary distributions if rows weren't included.
    bt = base.get("stop_to_text_ms") or {}
    ct = cand.get("stop_to_text_ms") or {}
    for stat_name in ("p50", "p95", "p99"):
        if f"{stat_name}_ms_delta" not in comp and stat_name in bt and stat_name in ct:
            comp[f"{stat_name}_ms_delta"] = round(float(ct[stat_name]) - float(bt[stat_name]), 2)

    # Fill WER deltas from arm summaries if missing.
    if comp.get("error_delta") is None and base.get("errors") is not None and cand.get("errors") is not None:
        comp["error_delta"] = int(cand["errors"]) - int(base["errors"])
    if comp.get("wer_delta_pp") is None and base.get("wer") is not None and cand.get("wer") is not None:
        wer_delta = float(cand["wer"]) - float(base["wer"])
        comp.setdefault("wer_delta", round(wer_delta, 6))
        comp["wer_delta_pp"] = round(wer_delta * 100.0, 3)

    # Fill paired_observations from stop_to_text_ms.n or clips if missing.
    if "paired_observations" not in comp:
        n_obs = ct.get("n") or bt.get("n") or suite_data.get("clips")
        if n_obs is not None:
            comp["paired_observations"] = int(n_obs)

    # Fill RAM deltas.
    b_mb = _arm_peak_mb(base)
    c_mb = _arm_peak_mb(cand)
    if b_mb is not None and c_mb is not None:
        comp.setdefault("peak_phys_footprint_mb_before", round(b_mb, 2))
        comp.setdefault("peak_phys_footprint_mb_after", round(c_mb, 2))
        comp.setdefault("peak_phys_footprint_mb_delta", round(c_mb - b_mb, 2))

    # Fill SoC gpu+dram Joules deltas.
    b_j = _arm_joules(base)
    c_j = _arm_joules(cand)
    if b_j is not None and c_j is not None:
        comp.setdefault("gpu_plus_dram_joules_before", round(b_j, 4))
        comp.setdefault("gpu_plus_dram_joules_after", round(c_j, 4))
        comp.setdefault("gpu_plus_dram_joules_delta", round(c_j - b_j, 4))
        if b_j > 0:
            comp.setdefault("gpu_plus_dram_joules_delta_pct", round(((c_j - b_j) / b_j) * 100.0, 2))

    return comp


def paced_budget(arm: dict[str, Any], limit_ms: float) -> dict[str, Any]:
    """A summary percentile alone cannot recover the number of missed deadlines."""
    rows = arm.get("rows") or []
    summary = arm.get("stop_to_text_ms") or {}
    n = summary.get("n")
    if rows:
        values = sorted(float(row["stop_to_text_ms"]) for row in rows)
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("invalid Stop duration")
        if n is not None and n != len(values):
            raise ValueError("Stop sample count disagrees with rows")
        n = len(values)
        misses = sum(v > limit_ms for v in values)
        percentiles = {f"p{k}": _nearest_rank_percentile(values, k / 100) for k in (50, 95, 99)}
    else:
        misses = arm.get("over_50_ms") if limit_ms == 50 else None
        percentiles = {key: summary.get(key) for key in ("p50", "p95", "p99")}
    if not n or any(v is None or not math.isfinite(v) or v < 0 for v in percentiles.values()):
        raise ValueError("missing or invalid paced distribution")
    return {
        "requests": n,
        "over_budget": misses,
        "tail_sample_warning": n < 100,
        "within_budget": all(v <= limit_ms for v in percentiles.values()),
        **percentiles,
    }


def parse_pmset_batt(output: str) -> tuple[bool | None, str | None]:
    """Parse `pmset -g batt` stdout into (ac_power, power_source)."""
    text = output.strip()
    if not text:
        return None, None
    match = re.search(r"Now drawing from '([^']+)'", text)
    if match:
        source = match.group(1).strip()
        if "AC Power" in source:
            return True, source
        if "Battery" in source or "UPS" in source:
            return False, source
        return None, source
    if "AC Power" in text:
        return True, "AC Power"
    if "Battery Power" in text:
        return False, "Battery Power"
    return None, None


def _high_p_state_share(
    states: dict[str, Any] | None,
    *,
    min_p_state: int = DEFAULT_HIGH_P_STATE_MIN,
) -> float | None:
    """Return wall-time share spent in high GPU P-states (P{min_p_state}+) from Meter states."""
    if not isinstance(states, dict) or not states:
        return None
    total = 0.0
    for name, share in states.items():
        if isinstance(name, str) and name.startswith("P") and name[1:].isdigit():
            if int(name[1:]) >= min_p_state:
                total += float(share)
    return round(total, 4)


def _gpu_client_base_name(client_label: str) -> str:
    """Strip trailing '[pid]' from an ioreg client label such as 'Antigravity Help[35802]'."""
    return re.sub(r"\[\d+\]$", "", str(client_label)).strip()


def _is_ui_compositor_client(client_label: str) -> bool:
    """True when an ioreg GPU client matches the desktop/IDE UI compositor allowlist."""
    base = _gpu_client_base_name(client_label)
    for prefix in UI_COMPOSITOR_GPU_CLIENTS:
        if base == prefix or base.startswith(prefix + " ") or base.startswith(prefix + "("):
            return True
    return False


def _gpu_probe_is_quiet(
    *,
    gpu_top_share: float | None,
    gpu_external_client_share: float | None,
    gpu_other_share: float | None,
    max_top_share: float,
    max_external_share: float,
    gpu_non_ui_external_client_share: float | None = None,
    gpu_non_ui_other_share: float | None = None,
) -> bool:
    if gpu_top_share is not None and gpu_top_share > max_top_share:
        return False
    use_non_ui = (
        gpu_top_share is not None
        and gpu_top_share <= max_top_share
        and (gpu_non_ui_external_client_share is not None or gpu_non_ui_other_share is not None)
    )
    ext_share = gpu_non_ui_external_client_share if use_non_ui else gpu_external_client_share
    other_share = gpu_non_ui_other_share if use_non_ui else gpu_other_share
    if ext_share is not None and ext_share > max_external_share:
        return False
    if other_share is not None and other_share > max_external_share:
        return False
    return True


def collect_host_state(
    *,
    probe_seconds: float = DEFAULT_PREFLIGHT_PROBE_SECONDS,
    settle_seconds: float = DEFAULT_PREFLIGHT_SETTLE_SECONDS,
    max_attempts: int = DEFAULT_PREFLIGHT_MAX_ATTEMPTS,
    max_top_share: float = QualificationPolicy.max_gpu_contention_share,
    max_external_share: float = QualificationPolicy.max_preflight_external_gpu_share,
) -> dict[str, Any]:
    """Snapshot host AC power, thermal pressure, and external GPU contention.

    Waits a short initial settle period and retries up to `max_attempts` probe windows,
    returning as soon as a quiet sample is observed so transient UI paints or low-P-state
    desktop/IDE compositors do not trigger false-positive pre-flight failures while
    sustained non-UI external GPU load or high-P-state residency still fails pre-flight.
    """
    ac_power: bool | None = None
    power_source: str | None = None
    try:
        res = subprocess.run(
            ["/usr/bin/pmset", "-g", "batt"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            ac_power, power_source = parse_pmset_batt(res.stdout)
    except (OSError, subprocess.SubprocessError):
        pass

    thermal: int | None = None
    gpu_other_clients: list[list[Any]] = []
    gpu_other_ms: float | None = None
    gpu_other_share: float | None = None
    gpu_external_client_share: float | None = None
    gpu_non_ui_other_ms: float | None = None
    gpu_non_ui_other_share: float | None = None
    gpu_non_ui_external_client_share: float | None = None
    gpu_top_share: float | None = None
    gpu_states: dict[str, float] | None = None
    attempts_limit = max(1, int(max_attempts))
    attempts_used = 0

    if gpu_state is not None:
        thermal = gpu_state.thermal_level()
        if settle_seconds > 0:
            time.sleep(settle_seconds)
        meter_fn = getattr(gpu_state, "meter", None)
        meter = meter_fn() if callable(meter_fn) else None

        for attempt in range(1, attempts_limit + 1):
            attempts_used = attempt
            before = gpu_state.clients()
            if probe_seconds > 0:
                time.sleep(probe_seconds)
            after = gpu_state.clients()
            reading = meter.read() if meter is not None else None

            gpu_other_clients = []
            gpu_other_ms = None
            gpu_other_share = None
            gpu_external_client_share = None
            gpu_non_ui_other_ms = None
            gpu_non_ui_other_share = None
            gpu_non_ui_external_client_share = None
            if before or after:
                others = gpu_state.others(before, after, owned_pids=(os.getpid(),))
                gpu_other_clients = [[name, ms] for name, ms in others]
                total_ms = sum(ms for _, ms in others)
                top_ms = others[0][1] if others else 0.0
                non_ui_others = [(name, ms) for name, ms in others if not _is_ui_compositor_client(name)]
                non_ui_total_ms = sum(ms for _, ms in non_ui_others)
                non_ui_top_ms = non_ui_others[0][1] if non_ui_others else 0.0
                window_ms = max(1.0, probe_seconds * 1000.0)
                gpu_other_ms = round(total_ms, 2)
                gpu_other_share = round(total_ms / window_ms, 4)
                gpu_external_client_share = round(top_ms / window_ms, 4)
                gpu_non_ui_other_ms = round(non_ui_total_ms, 2)
                gpu_non_ui_other_share = round(non_ui_total_ms / window_ms, 4)
                gpu_non_ui_external_client_share = round(non_ui_top_ms / window_ms, 4)

            gpu_top_share = None
            gpu_states = None
            if isinstance(reading, dict):
                states = reading.get("states")
                if isinstance(states, dict) and states:
                    gpu_states = {str(k): round(float(v), 4) for k, v in states.items()}
                    gpu_top_share = _high_p_state_share(states)

            if _gpu_probe_is_quiet(
                gpu_top_share=gpu_top_share,
                gpu_external_client_share=gpu_external_client_share,
                gpu_other_share=gpu_other_share,
                max_top_share=max_top_share,
                max_external_share=max_external_share,
                gpu_non_ui_external_client_share=gpu_non_ui_external_client_share,
                gpu_non_ui_other_share=gpu_non_ui_other_share,
            ):
                break

    return {
        "ac_power": ac_power,
        "power_source": power_source,
        "thermal_level": thermal,
        "gpu_probe_seconds": probe_seconds,
        "gpu_probe_settle_seconds": settle_seconds,
        "gpu_probe_attempts": attempts_used,
        "gpu_probe_max_attempts": attempts_limit,
        "gpu_other_clients": gpu_other_clients,
        "gpu_other_ms": gpu_other_ms,
        "gpu_other_share": gpu_other_share,
        "gpu_external_client_share": gpu_external_client_share,
        "gpu_non_ui_other_ms": gpu_non_ui_other_ms,
        "gpu_non_ui_other_share": gpu_non_ui_other_share,
        "gpu_non_ui_external_client_share": gpu_non_ui_external_client_share,
        "gpu_top_share": gpu_top_share,
        "gpu_states": gpu_states,
        "idle_guard_interrupted": False,
        "idle_guard_exit_code": 0,
    }


def _effective_preflight_external_shares(
    host: dict[str, Any],
    *,
    low_p_state_confirmed: bool,
) -> tuple[float | None, float | None]:
    """Return (effective_ext_share, effective_other_share) for pre-flight GPU gating.

    When high-P-state residency (`gpu_top_share`) is confirmed <= max_gpu_contention_share,
    allowlisted desktop/IDE UI compositors in `gpu_other_clients` are discounted so low-P-state
    IDE/WindowServer compositing does not falsely fail pre-flight, while non-UI GPU clients and
    any unexplained external share still trigger INCONCLUSIVE.
    """
    raw_ext = host.get("gpu_external_client_share")
    raw_other = host.get("gpu_other_share")
    ext_val = float(raw_ext) if raw_ext is not None else None
    other_val = float(raw_other) if raw_other is not None else None

    if not low_p_state_confirmed:
        return ext_val, other_val

    clients = host.get("gpu_other_clients")
    probe_s = host.get("gpu_probe_seconds")
    if isinstance(clients, list) and probe_s is not None and float(probe_s) > 0:
        window_ms = max(1.0, float(probe_s) * 1000.0)
        parsed = [
            (str(item[0]), float(item[1]))
            for item in clients
            if isinstance(item, (list, tuple)) and len(item) >= 2
        ]
        all_top_share = max((ms for _, ms in parsed), default=0.0) / window_ms
        all_total_share = sum(ms for _, ms in parsed) / window_ms
        ui_top_share = max((ms for name, ms in parsed if _is_ui_compositor_client(name)), default=0.0) / window_ms
        ui_total_share = sum(ms for name, ms in parsed if _is_ui_compositor_client(name)) / window_ms
        non_ui_top_share = (
            max((ms for name, ms in parsed if not _is_ui_compositor_client(name)), default=0.0) / window_ms
        )
        non_ui_total_share = sum(ms for name, ms in parsed if not _is_ui_compositor_client(name)) / window_ms

        eff_ext: float | None = None
        if ext_val is not None:
            if parsed and ext_val <= all_top_share + 0.01:
                eff_ext = round(non_ui_top_share, 4)
            else:
                eff_ext = round(max(non_ui_top_share, ext_val - ui_top_share), 4)

        eff_other: float | None = None
        if other_val is not None:
            if parsed and other_val <= all_total_share + 0.01:
                eff_other = round(non_ui_total_share, 4)
            else:
                eff_other = round(max(non_ui_total_share, other_val - ui_total_share), 4)

        return eff_ext, eff_other

    non_ui_ext = host.get("gpu_non_ui_external_client_share")
    non_ui_other = host.get("gpu_non_ui_other_share")
    if non_ui_ext is not None or non_ui_other is not None:
        return (
            float(non_ui_ext) if non_ui_ext is not None else ext_val,
            float(non_ui_other) if non_ui_other is not None else other_val,
        )

    return ext_val, other_val


def _extract_other_gpu_ms(
    energy: dict[str, Any],
    *,
    exclude_ui_compositors: bool = False,
) -> float | None:
    if not isinstance(energy, dict):
        return None

    def _sum_clients(items: list[Any]) -> float:
        total = 0.0
        for item in items:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                if exclude_ui_compositors and _is_ui_compositor_client(str(item[0])):
                    continue
                total += float(item[1])
        return total

    direct = energy.get("other_gpu_clients_ms")
    if isinstance(direct, list):
        return _sum_clients(direct)
    by_block = energy.get("other_gpu_clients_ms_by_block")
    if isinstance(by_block, list):
        total = 0.0
        found = False
        for blk in by_block:
            if isinstance(blk, list):
                found = True
                total += _sum_clients(blk)
        return total if found else None
    return None


def evaluate_host_guardrails(
    host: dict[str, Any] | None,
    policy: QualificationPolicy,
    *,
    suites: dict[str, Any] | None = None,
) -> list[str]:
    """Return a list of host/environmental guardrail violations."""
    issues: list[str] = []
    h = host or {}

    if h.get("idle_guard_interrupted") or h.get("idle_guard_exit_code") == EXIT_IDLE_GUARD:
        issues.append("idle_guard_interrupted: Live dictation idle guard invalidated the run (exit 75)")

    if not policy.allow_battery:
        if h.get("ac_power") is False:
            source = h.get("power_source") or "Battery Power"
            issues.append(f"host_on_battery: Host is on {source} (AC power required; pass --allow-battery to override)")

    if not policy.allow_thermal:
        thermal = h.get("thermal_level")
        if thermal is not None and int(thermal) > policy.max_thermal_level:
            issues.append(
                f"thermal_pressure: Pre-flight macOS thermal pressure level is {thermal} (must be <= {policy.max_thermal_level})"
            )

    top_share = h.get("gpu_top_share")
    if not policy.allow_gpu_contention:
        if top_share is not None and float(top_share) > policy.max_gpu_contention_share:
            issues.append(
                f"gpu_contention: Pre-flight gpu_top_share={float(top_share):.3f} exceeds {policy.max_gpu_contention_share:.2f}"
            )
        low_p_state_confirmed = top_share is not None and float(top_share) <= policy.max_gpu_contention_share
        ext_share, other_share = _effective_preflight_external_shares(
            h, low_p_state_confirmed=low_p_state_confirmed
        )
        if ext_share is not None and float(ext_share) > policy.max_preflight_external_gpu_share:
            issues.append(
                f"gpu_contention: Pre-flight gpu_external_client_share={float(ext_share):.3f} "
                f"exceeds {policy.max_preflight_external_gpu_share:.2f}"
            )
        if other_share is not None and float(other_share) > policy.max_preflight_external_gpu_share:
            if ext_share is None or float(ext_share) <= policy.max_preflight_external_gpu_share:
                issues.append(
                    f"gpu_contention: Pre-flight external GPU share={float(other_share):.3f} "
                    f"exceeds {policy.max_preflight_external_gpu_share:.2f}"
                )

    for suite_name, sdata in (suites or {}).items():
        if not isinstance(sdata, dict):
            continue
        base_en = (sdata.get("baseline") or {}).get("energy") or {}
        cand_en = (sdata.get("candidate") or {}).get("energy") or {}

        if not policy.allow_thermal:
            for arm_label, en in (("control", base_en), ("candidate", cand_en)):
                for tkey in ("thermal_before", "thermal_after"):
                    val = en.get(tkey)
                    if val is not None and int(val) > policy.max_thermal_level:
                        issues.append(
                            f"thermal_pressure: {suite_name} ({arm_label}) {tkey}={val} (must be <= {policy.max_thermal_level})"
                        )

        if not policy.allow_gpu_contention:
            bt = base_en.get("gpu_top_share")
            ct = cand_en.get("gpu_top_share")
            arms_balanced = True
            if bt is not None and ct is not None:
                diff = abs(float(ct) - float(bt))
                if diff > policy.max_gpu_top_share_imbalance:
                    arms_balanced = False
                    issues.append(
                        f"gpu_imbalance: {suite_name} GPU frequency top_share imbalanced "
                        f"(control={float(bt):.3f}, candidate={float(ct):.3f}, diff={diff:.3f} > {policy.max_gpu_top_share_imbalance:.2f})"
                    )
            preflight_high_p_ok = top_share is None or float(top_share) <= policy.max_gpu_contention_share
            exclude_ui = preflight_high_p_ok and arms_balanced
            for arm_label, en in (("control", base_en), ("candidate", cand_en)):
                other_ms = _extract_other_gpu_ms(en, exclude_ui_compositors=exclude_ui)
                wall_s = en.get("scored_wall_s")
                if other_ms is not None and wall_s and float(wall_s) > 0:
                    share = other_ms / (float(wall_s) * 1000.0)
                    if share > policy.max_gpu_contention_share:
                        issues.append(
                            f"gpu_contention: {suite_name} ({arm_label}) external GPU clients used "
                            f"{other_ms:.1f} ms / {float(wall_s):.1f} s ({share:.3f} > {policy.max_gpu_contention_share:.2f})"
                        )

    return issues


def _ci_is_significant_improvement(ci: Sequence[float] | None) -> bool:
    """True when a 95% CI [low, high] strictly excludes zero in the improvement direction (< 0)."""
    if ci is None or len(ci) != 2:
        return False
    return float(ci[0]) < 0.0 and float(ci[1]) < 0.0


def _ci_is_significant_regression(ci: Sequence[float] | None) -> bool:
    """True when a 95% CI [low, high] strictly excludes zero in the regression direction (> 0)."""
    if ci is None or len(ci) != 2:
        return False
    return float(ci[0]) > 0.0 and float(ci[1]) > 0.0


def _sanitize_markdown_text(text: str) -> str:
    """Strip any accidental local filesystem paths from shareable PR Markdown."""
    return _LOCAL_PATH_RE.sub("<local-path>", text)


def _format_ci_ms(ci: Sequence[float] | None) -> str:
    if ci is None or len(ci) != 2:
        return ""
    return f" (95% CI [{float(ci[0]):+.1f}, {float(ci[1]):+.1f}])"


def _conditions_lines(suites: dict[str, Any]) -> list[str]:
    """How quiet the Mac was and how many Stops stalled, over all paced suites. Not part of the verdict."""
    stops = quiet = 0
    stalls = {"baseline": 0, "candidate": 0}
    unrecorded = {"baseline": 0, "candidate": 0}  # by a nemo-replay older than the recording of conditions
    for suite in suites.values():
        for arm in stalls:
            described = ((suite or {}).get(arm) or {}).get("conditions")
            if described:
                unknown = described["by_mac"].get("unknown", {}).get("stops", 0)
                unrecorded[arm] += unknown
                stops += described["stalls"]["stops"] - unknown
                quiet += described["by_mac"].get("quiet", {}).get("stops", 0)
                stalls[arm] += described["stalls"]["count"]
    if not stops and not any(unrecorded.values()):
        return []
    seen = [f"{quiet} of {stops} recorded Stops on a quiet Mac"] if stops else []
    seen += [f"{count} {name} Stops not recorded"
             for name, count in (("control", unrecorded["baseline"]), ("candidate", unrecorded["candidate"])) if count]
    return [f"- **Mac during paced replay:** {', '.join(seen)}. "
            f"Stops over 90 ms: {stalls['baseline']} control, {stalls['candidate']} candidate"]


def render_pr_markdown(
    evidence: dict[str, Any],
    verdict_info: dict[str, Any],
    policy: QualificationPolicy,
) -> str:
    """Render a reviewer-ready PR Markdown Benchmarks table following references/benchmarks.md.

    Guarantees Delta = After - Before and strips all local filesystem paths.
    """
    control_label = _sanitize_markdown_text(str(evidence.get("control_label") or "control"))
    candidate_label = _sanitize_markdown_text(str(evidence.get("candidate_label") or "candidate"))
    hardware = _sanitize_markdown_text(str(evidence.get("hardware") or "Apple Silicon"))
    model_rev = str(evidence.get("model_rev") or DEFAULT_MODEL_REV)[:12]
    mode = str(policy.mode)
    verdict = verdict_info["verdict"]
    metrics = verdict_info["metrics"]

    lines: list[str] = [
        "## Benchmarks",
        "",
        f"- **Verdict:** `{verdict}` (mode: `{mode}`, target metric: `{policy.target_metric}`)",
        f"- **Control vs Candidate:** `{control_label}` -> `{candidate_label}`",
        "- Paced measurements end at formatted text. Paste dispatch and insertion are unmeasured.",
        "- Deltas show candidate minus control. With fewer than 100 requests, p99 is the maximum.",
        f"- **Hardware & model:** {hardware}, Cohere Transcribe 2 (`{model_rev}`)",
    ]
    if mode == "screen":
        lines.append("- **Status:** Provisional screen result; run `--mode full` before promotion.")

    host = evidence.get("host") or {}
    host_bits = []
    if host.get("power_source"):
        host_bits.append(str(host["power_source"]))
    elif host.get("ac_power") is not None:
        host_bits.append("AC Power" if host["ac_power"] else "Battery Power")
    if host.get("thermal_level") is not None:
        host_bits.append(f"thermal={host['thermal_level']}")
    if host.get("gpu_top_share") is not None:
        host_bits.append(f"pre-flight gpu_top_share={float(host['gpu_top_share']):.3f}")
    if host.get("gpu_external_client_share") is not None:
        host_bits.append(f"gpu_external_client_share={float(host['gpu_external_client_share']):.3f}")
    if host_bits:
        lines.append(f"- **Host conditions:** {', '.join(host_bits)}")

    if evidence.get("launch"):
        lines.append("- **Engines started by:** " + ("a background app, as in real use" if evidence["launch"] == "app" else "a shell"))
    lines.extend(_conditions_lines(evidence.get("suites") or {}))

    tests = evidence.get("tests") or {}
    if tests:
        t_parts = []
        for tname, tinfo in tests.items():
            if isinstance(tinfo, dict):
                status = "PASS" if tinfo.get("passed") else "FAIL"
                n_run = tinfo.get("tests_run")
                t_parts.append(f"`{tname}` {status}" + (f" ({n_run} tests)" if n_run is not None else ""))
        if t_parts:
            lines.append(f"- **Tests:** {', '.join(t_parts)}")

    lines.extend(
        [
            "",
            "| Workload and sample size | Metric | Before | After | Delta |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )

    suites = evidence.get("suites") or {}
    suite_metrics = metrics.get("suites") or {}
    row_count = 0

    for suite_name, sm in suite_metrics.items():
        sdata = suites.get(suite_name) or {}
        if sdata.get("status") == "missing":
            label = SUITE_DISPLAY_NAMES.get(suite_name, suite_name)
            lines.append(f"| {label} | Availability | required | missing | INCONCLUSIVE |")
            row_count += 1
            continue

        base = sdata.get("baseline") or {}
        cand = sdata.get("candidate") or {}
        comp = sm.get("comparison") or {}
        n_obs = comp.get("paired_observations") or sdata.get("clips") or 0
        ref_words = base.get("reference_words")
        base_label = SUITE_DISPLAY_NAMES.get(suite_name, suite_name)
        unique_clips = comp.get("unique_clips", sdata.get("clips"))
        workload_cell = f"{base_label}, n={n_obs} requests/arm"
        if unique_clips is not None:
            workload_cell += f", {unique_clips} distinct clips"
        if not sm.get("quality_only") and base.get("by_duration"):
            typical = base["by_duration"].get("5_to_15s", {}).get("stop_to_text_ms", {}).get("n", 0)
            workload_cell += f", {typical} within 5–15 s"
        if ref_words:
            workload_cell += f" ({ref_words:,} words)"

        budget = sm.get("stop_budget") or {}
        bt = budget.get("baseline") or {}
        ct = budget.get("candidate") or {}
        first_row = True

        for stat_key, stat_label in (
            ("p50", "Stop to formatted text p50"),
            ("p95", "p95"),
            ("p99", "p99"),
        ):
            if stat_key in bt and stat_key in ct:
                b_val = float(bt[stat_key])
                c_val = float(ct[stat_key])
                delta = comp.get(f"{stat_key}_ms_delta", round(c_val - b_val, 2))
                ci_str = _format_ci_ms(comp.get(f"{stat_key}_ms_delta_ci95"))
                wc = workload_cell if first_row else "Same"
                first_row = False
                lines.append(f"| {wc} | {stat_label} | {b_val:.1f} ms | {c_val:.1f} ms | {float(delta):+.1f} ms{ci_str} |")
                row_count += 1

        if budget:
            before, after = bt.get("over_budget"), ct.get("over_budget")
            misses = [
                f"{count}/{n_obs}" if count is not None else "unknown" for count in (before, after)
            ]
            change = f"{after - before:+d}" if None not in (before, after) else "unknown"
            lines.append(f"| Same | Over {policy.stop_budget_ms:g} ms | {misses[0]} | {misses[1]} | {change} |")
            row_count += 1

        if base.get("wer") is not None and cand.get("wer") is not None:
            b_wer = float(base["wer"]) * 100.0
            c_wer = float(cand["wer"]) * 100.0
            b_err = base.get("errors")
            c_err = cand.get("errors")
            wer_pp = comp.get("wer_delta_pp", round(c_wer - b_wer, 3))
            err_d = comp.get("error_delta")
            b_str = f"{b_wer:.2f}%" + (f" ({b_err} err)" if b_err is not None else "")
            c_str = f"{c_wer:.2f}%" + (f" ({c_err} err)" if c_err is not None else "")
            d_str = f"{float(wer_pp):+.3f} pp" + (f" ({int(err_d):+d} err)" if err_d is not None else "")
            wc = workload_cell if first_row else "Same"
            first_row = False
            wer_ci = comp.get("wer_delta_pp_ci95")
            if wer_ci is not None:
                d_str += f" (95% CI [{wer_ci[0]:+.3f}, {wer_ci[1]:+.3f}] pp)"
            lines.append(f"| {wc} | WER | {b_str} | {c_str} | {d_str} |")
            row_count += 1

        if comp.get("exact_text_matches") is not None and comp.get("exact_formatted_matches") is not None and n_obs:
            raw_ok = int(comp["exact_text_matches"])
            fmt_ok = int(comp["exact_formatted_matches"])
            raw_diff = int(n_obs) - raw_ok
            fmt_diff = int(n_obs) - fmt_ok
            wc = workload_cell if first_row else "Same"
            first_row = False
            lines.append(
                f"| {wc} | Exact raw / formatted match | {n_obs}/{n_obs} | {raw_ok}/{n_obs} raw, {fmt_ok}/{n_obs} fmt | "
                f"{raw_diff} raw diff, {fmt_diff} fmt diff |"
            )
            row_count += 1

        b_mb = comp.get("peak_phys_footprint_mb_before")
        c_mb = comp.get("peak_phys_footprint_mb_after")
        d_mb = comp.get("peak_phys_footprint_mb_delta")
        if b_mb is not None and c_mb is not None and d_mb is not None:
            wc = workload_cell if first_row else "Same"
            first_row = False
            lines.append(f"| {wc} | Peak physical RAM | {float(b_mb):.1f} MiB | {float(c_mb):.1f} MiB | {float(d_mb):+.1f} MiB |")
            row_count += 1

        b_j = comp.get("gpu_plus_dram_joules_before")
        c_j = comp.get("gpu_plus_dram_joules_after")
        d_j = comp.get("gpu_plus_dram_joules_delta")
        d_pct = comp.get("gpu_plus_dram_joules_delta_pct")
        if b_j is not None and c_j is not None and d_j is not None:
            pct_s = f" ({float(d_pct):+.2f}%)" if d_pct is not None else ""
            wc = workload_cell if first_row else "Same"
            first_row = False
            lines.append(f"| {wc} | SoC GPU+DRAM energy | {float(b_j):.1f} J | {float(c_j):.1f} J | {float(d_j):+.1f} J{pct_s} |")
            row_count += 1

    extra = evidence.get("extra_metrics") or {}
    for mkey, mlabel, unit in (
        ("load_ms", "Model load latency", "ms"),
        ("warm_ms", "Warm request latency", "ms"),
        ("joules", "SoC GPU+DRAM energy (extra)", "J"),
        ("peak_mb", "Peak physical RAM (extra)", "MiB"),
    ):
        entry = extra.get(mkey)
        if isinstance(entry, dict) and entry.get("before") is not None and entry.get("after") is not None:
            b_val = float(entry["before"])
            c_val = float(entry["after"])
            delta = float(entry.get("delta", c_val - b_val))
            ci = entry.get("ci95")
            ci_str = f" (95% CI [{float(ci[0]):+.1f}, {float(ci[1]):+.1f}])" if isinstance(ci, list) and len(ci) == 2 else ""
            lines.append(f"| Additional metric | {mlabel} | {b_val:.1f} {unit} | {c_val:.1f} {unit} | {delta:+.1f} {unit}{ci_str} |")
            row_count += 1

    if row_count == 0:
        lines.append("| Pre-flight / qualification check | Benchmark rows | — | — | None collected |")

    reasons = verdict_info.get("reasons") or []
    if reasons:
        lines.extend(["", "### Qualification Notes", ""])
        for r in reasons:
            lines.append(f"- {_sanitize_markdown_text(str(r))}")

    flags = []
    for name in ("verbatim", "drafts", "remove_trailing_period", "declared_default_change"):
        if evidence.get(name):
            flags.append("--" + name.replace("_", "-"))
    if evidence.get("launch") == "shell":
        flags.append("--launch shell")
    if policy.skip_librispeech:
        flags.append("--skip-librispeech")
    elif mode == "full" and not evidence.get("paced_human"):
        flags.append("--skip-paced-human")
    options = "".join(f"{flag} " for flag in flags)
    lines.extend(
        [
            "",
            "### Reproduction",
            "",
            "```sh",
            f"uv run --no-project scripts/qualify-candidate.py --control-dir <control-worktree> "
            f"--candidate-dir <candidate-worktree> --mode {mode} --target-metric {policy.target_metric} "
            f"{options}--output artifacts/performance/qualify-{mode}.json",
            "```",
        ]
    )

    return _sanitize_markdown_text("\n".join(lines) + "\n")


def judge_qualification(
    evidence: dict[str, Any],
    policy: QualificationPolicy | None = None,
) -> dict[str, Any]:
    """Pure, deterministic qualification verdict engine.

    Returns a structured dict with keys:
      verdict, exit_code, reasons, host_issues, gates, metrics, pr_markdown
    """
    pol = policy or QualificationPolicy(
        mode=str(evidence.get("mode") or "full"),
        declared_default_change=bool(evidence.get("declared_default_change", False)),
    )
    effective_default_change = bool(pol.declared_default_change or evidence.get("declared_default_change", False))

    reject_reasons: list[str] = []
    inconclusive_reasons: list[str] = []
    review_reasons: list[str] = []
    pass_reasons: list[str] = []

    tests = evidence.get("tests") or {}
    suites = evidence.get("suites") or {}
    extra = evidence.get("extra_metrics") or {}
    host = evidence.get("host") or {}

    # 1. Check interruption / idle guard (exit 75).
    interrupted = bool(evidence.get("interrupted")) or evidence.get("idle_guard_exit_code") == EXIT_IDLE_GUARD
    for tname, tinfo in tests.items():
        if isinstance(tinfo, dict) and tinfo.get("exit_code") == EXIT_IDLE_GUARD:
            interrupted = True
            inconclusive_reasons.append(f"idle_guard_interrupted: test suite '{tname}' invalidated by idle guard (exit 75)")
    for sname, sdata in suites.items():
        if isinstance(sdata, dict):
            if sdata.get("interrupted") or sdata.get("exit_code") == EXIT_IDLE_GUARD:
                interrupted = True
                inconclusive_reasons.append(f"idle_guard_interrupted: suite '{sname}' interrupted or exited 75")
            elif sdata.get("exit_code") in (124, 130):
                interrupted = True
                inconclusive_reasons.append(f"suite_timeout: suite '{sname}' timed out or interrupted (exit {sdata.get('exit_code')})")

    # 2. Check test failures (deterministic REJECT, unless interrupted by idle guard).
    tests_passed = True
    for tname, tinfo in tests.items():
        if not isinstance(tinfo, dict):
            continue
        ec = tinfo.get("exit_code")
        if ec == EXIT_IDLE_GUARD:
            continue
        if tinfo.get("passed") is False or (ec is not None and int(ec) != 0):
            tests_passed = False
            detail = tinfo.get("summary") or f"exit_code={ec}"
            reject_reasons.append(f"test_failure: '{tname}' failed ({detail})")

    # 3. Check host guardrails (battery, thermal pressure, GPU contention/imbalance).
    host_issues = evaluate_host_guardrails(host, pol, suites=suites)
    inconclusive_reasons.extend(host_issues)

    # 4. Check required suites completeness.
    required = list(STOP_WORKLOAD_SUITES) if pol.mode == "full" else ["screen"]
    if pol.mode == "full" and evidence.get("paced_human"):
        required.extend(PACED_HUMAN_SUITES)
    for name in required:
        data = suites.get(name)
        if not isinstance(data, dict) or data.get("status") == "missing":
            inconclusive_reasons.append(f"missing_suite: {name}")
    if pol.mode == "full" and not pol.skip_librispeech:
        ls = suites.get("librispeech_150")
        if not isinstance(ls, dict) or ls.get("status") == "missing":
            reason = (ls.get("reason") if isinstance(ls, dict) else None) or "LibriSpeech-150 suite missing"
            inconclusive_reasons.append(f"missing_librispeech_150: {reason}")

    # 5. Evaluate every suite's paired metrics, quality, tail latencies, 50 ms budget, RAM, Joules.
    suite_summaries: dict[str, Any] = {}
    metric_signals: dict[str, list[dict[str, Any]]] = {
        "stop_p50": [],
        "stop_p95": [],
        "stop_p99": [],
        "load_ms": [],
        "warm_ms": [],
        "joules": [],
        "peak_mb": [],
    }

    total_raw_diffs = 0
    total_fmt_diffs = 0
    max_ram_increase_mib: float | None = None
    max_joules_increase_pct: float | None = None
    parity_known = all(isinstance(suites.get(name), dict) for name in required)
    human_panel = None

    for sname, sdata in suites.items():
        if not isinstance(sdata, dict):
            continue
        if sdata.get("status") == "missing":
            parity_known = False
            suite_summaries[sname] = {"status": "missing"}
            continue
        if sdata.get("profiled"):
            inconclusive_reasons.append(f"profiled: {sname} must run without diagnostics to qualify")
        if sdata.get("complete") is False:
            parity_known = False
            inconclusive_reasons.append(f"incomplete_suite: '{sname}' did not complete")
            suite_summaries[sname] = {"status": "incomplete"}
            continue
        if sdata.get("exit_code") not in (None, 0, EXIT_IDLE_GUARD, 124, 130):
            parity_known = False
            reject_reasons.append(f"suite_error: '{sname}' failed with exit_code={sdata.get('exit_code')}")
            suite_summaries[sname] = {"status": "error", "exit_code": sdata.get("exit_code")}
            continue

        base = sdata.get("baseline") or {}
        cand = sdata.get("candidate") or {}
        is_ls150 = sname == "librispeech_150" or sdata.get("suite") == "librispeech-150"
        quality_only = is_ls150 or sdata.get("unpaced", False)
        try:
            if quality_only and sname in required:
                raise ValueError("required paced suite ran unpaced")
            comp = compute_suite_comparison(sdata, iters=pol.bootstrap_iters, seed=pol.bootstrap_seed)
            if evidence.get("schema_version", 1) >= 2 and sname in PANEL_SIZES:
                if comp.get("unique_clips", sdata.get("clips")) != PANEL_SIZES[sname]:
                    raise ValueError(f"expected {PANEL_SIZES[sname]} distinct clips")
                if sname in PACED_HUMAN_SUITES:
                    if sdata.get("capture_frames_at_48khz") != PACED_HUMAN_SUITES[sname]:
                        raise ValueError("unexpected human speech callback size")
                    inputs = [(row["clip"], row["audio_sha256"]) for row in base.get("rows", [])]
                    if human_panel is not None and inputs != human_panel:
                        raise ValueError("different human speech inputs across capture schedules")
                    human_panel = inputs
            summary = {"comparison": comp, "quality_only": quality_only}
            if not quality_only:
                before = paced_budget(base, pol.stop_budget_ms)
                after = paced_budget(cand, pol.stop_budget_ms)
                if before["requests"] != after["requests"] or before["requests"] != comp.get("paired_observations"):
                    raise ValueError("unpaired Stop timing sample counts")
                enforce_budget = sname in STOP_WORKLOAD_SUITES or sname in PACED_HUMAN_SUITES
                summary["stop_budget"] = {
                    "limit_ms": pol.stop_budget_ms, "enforced": enforce_budget,
                    "baseline": before, "candidate": after,
                }
                for stat in ("p50", "p95", "p99"):
                    if enforce_budget and after[stat] > pol.stop_budget_ms:
                        reject_reasons.append(
                            f"stop_budget_breach: {sname} candidate stop_to_text_ms {stat}={after[stat]:.2f} ms "
                            f"exceeds {pol.stop_budget_ms:.1f} ms budget"
                        )
            suite_summaries[sname] = summary
        except (KeyError, TypeError, ValueError) as error:
            inconclusive_reasons.append(f"invalid_suite: {sname} {error}")
            suite_summaries[sname] = {"status": "invalid"}
            parity_known = False
            continue

        # Unpaced batch timings cannot establish a streaming speedup or regression.
        paced_stats = () if quality_only else ("p50", "p95", "p99")
        if not quality_only:
            signal_fields = {
                **{f"stop_{stat}": f"{stat}_ms_delta" for stat in paced_stats},
                "warm_ms": "mean_ms_delta",
                "joules": "gpu_plus_dram_joules_delta",
                "peak_mb": "peak_phys_footprint_mb_delta",
            }
            for metric, key in signal_fields.items():
                delta, ci = comp.get(key), comp.get(f"{key}_ci95")
                if delta is not None or ci is not None:
                    metric_signals[metric].append({
                        "source": sname,
                        "delta": delta,
                        "ci95": ci,
                        "significant_win": _ci_is_significant_improvement(ci),
                        "significant_regression": _ci_is_significant_regression(ci),
                    })

        # Gate: WER regression.
        wer_pp = comp.get("wer_delta_pp")
        err_delta = comp.get("error_delta")
        if err_delta is None and wer_pp is None:
            inconclusive_reasons.append(f"missing_wer: {sname} has no word-error evidence")
        if is_ls150:
            if wer_pp is not None and float(wer_pp) > pol.max_ls150_wer_regression_pp + 1e-9:
                reject_reasons.append(
                    f"wer_regression: {sname} WER regressed by {float(wer_pp):+.3f} pp "
                    f"(limit <= +{pol.max_ls150_wer_regression_pp:.2f} pp)"
                )
            if err_delta is not None and int(err_delta) > pol.max_ls150_error_regression:
                reject_reasons.append(
                    f"wer_regression: {sname} word errors increased by {int(err_delta):+d} "
                    f"(limit <= +{pol.max_ls150_error_regression})"
                )
        else:
            # Stop-workload / screen: zero WER regression allowed.
            if (err_delta is not None and int(err_delta) > 0) or (
                wer_pp is not None and float(wer_pp) > pol.max_stop_workload_wer_regression_pp + 1e-9
            ):
                reject_reasons.append(
                    f"wer_regression: {sname} regressed WER ({wer_pp:+.3f} pp, {err_delta:+d} word errors; zero regression allowed)"
                    if wer_pp is not None and err_delta is not None
                    else f"wer_regression: {sname} regressed WER (zero regression allowed)"
                )

        # Gate: Latency regression on p50 / p95 / p99.
        for stat_key in paced_stats:
            delta = comp.get(f"{stat_key}_ms_delta")
            ci = comp.get(f"{stat_key}_ms_delta_ci95")
            if _ci_is_significant_regression(ci):
                reject_reasons.append(
                    f"latency_regression: {sname} {stat_key} regressed by {float(delta):+.2f} ms "
                    f"(95% CI [{float(ci[0]):+.2f}, {float(ci[1]):+.2f}] > 0)"
                    if delta is not None
                    else f"latency_regression: {sname} {stat_key} 95% CI strictly > 0"
                )
            elif delta is not None and float(delta) > pol.max_tail_regression_ms:
                reject_reasons.append(
                    f"latency_regression: {sname} {stat_key} regressed by {float(delta):+.2f} ms "
                    f"(exceeds +{pol.max_tail_regression_ms:.1f} ms tolerance)"
                )

        # Gate: 38 GiB memory hard cap.
        if cand.get("within_38gib_budget") is False or (
            cand.get("peak_gib") is not None and float(cand["peak_gib"]) > pol.memory_budget_gib
        ):
            reject_reasons.append(
                f"memory_budget_breach: {sname} candidate peak RAM {cand.get('peak_gib')} GiB exceeds {pol.memory_budget_gib} GiB"
            )

        # Review trigger: Exact raw & formatted transcript parity.
        n_obs = comp.get("paired_observations")
        exact_raw = comp.get("exact_text_matches")
        exact_fmt = comp.get("exact_formatted_matches")
        if not n_obs or any(n is None or not 0 <= n <= n_obs for n in (exact_raw, exact_fmt)):
            parity_known = False
            inconclusive_reasons.append(f"missing_transcript_parity: {sname} lacks valid raw and formatted counts")
        else:
            raw_diff = int(n_obs) - int(exact_raw)
            fmt_diff = int(n_obs) - int(exact_fmt)
            total_raw_diffs += max(0, raw_diff)
            total_fmt_diffs += max(0, fmt_diff)
            if raw_diff > 0 or fmt_diff > 0:
                review_reasons.append(
                    f"transcript_diff: {sname} has {raw_diff} raw and {fmt_diff} formatted transcript "
                    f"difference(s) across {n_obs} requests"
                )

        # Review trigger: Peak RAM increase > +32 MiB.
        ram_delta = comp.get("peak_phys_footprint_mb_delta")
        if ram_delta is not None:
            ram_d = float(ram_delta)
            max_ram_increase_mib = ram_d if max_ram_increase_mib is None else max(max_ram_increase_mib, ram_d)
            if ram_d > pol.review_ram_increase_mib:
                review_reasons.append(
                    f"ram_increase: {sname} peak physical RAM increased by {ram_d:+.1f} MiB "
                    f"(exceeds +{pol.review_ram_increase_mib:.1f} MiB threshold)"
                )

        # Track SoC GPU+DRAM Joules delta% (reported in tables; does not downgrade PASS_EXACT
        # unless an explicit review_joules_increase_pct cap is configured).
        j_pct = comp.get("gpu_plus_dram_joules_delta_pct")
        if j_pct is not None:
            jp = float(j_pct)
            max_joules_increase_pct = jp if max_joules_increase_pct is None else max(max_joules_increase_pct, jp)
            if pol.review_joules_increase_pct is not None and jp > pol.review_joules_increase_pct:
                review_reasons.append(
                    f"joules_increase: {sname} SoC gpu+dram Joules increased by {jp:+.2f}% "
                    f"(exceeds +{pol.review_joules_increase_pct:.1f}% threshold)"
                )

    # 6. Process extra_metrics (load_ms, warm_ms, joules, peak_mb).
    for mkey in ("load_ms", "warm_ms", "joules", "peak_mb"):
        entry = extra.get(mkey)
        if not isinstance(entry, dict):
            continue
        delta = entry.get("delta")
        if delta is None and entry.get("before") is not None and entry.get("after") is not None:
            delta = round(float(entry["after"]) - float(entry["before"]), 4)
        ci = entry.get("ci95")
        metric_signals[mkey].append(
            {
                "source": "extra_metrics",
                "delta": delta,
                "ci95": ci,
                "significant_win": _ci_is_significant_improvement(ci),
                "significant_regression": _ci_is_significant_regression(ci),
            }
        )
        if mkey == "peak_mb" and delta is not None and float(delta) > pol.review_ram_increase_mib:
            review_reasons.append(
                f"ram_increase: peak_mb increased by {float(delta):+.1f} MiB "
                f"(exceeds +{pol.review_ram_increase_mib:.1f} MiB threshold)"
            )
        if mkey == "joules":
            pct = entry.get("delta_pct")
            if pct is None and entry.get("before") and delta is not None:
                pct = (float(delta) / float(entry["before"])) * 100.0
            if pct is not None:
                jp_extra = float(pct)
                max_joules_increase_pct = (
                    jp_extra if max_joules_increase_pct is None else max(max_joules_increase_pct, jp_extra)
                )
                if pol.review_joules_increase_pct is not None and jp_extra > pol.review_joules_increase_pct:
                    review_reasons.append(
                        f"joules_increase: SoC gpu+dram Joules increased by {jp_extra:+.2f}% "
                        f"(exceeds +{pol.review_joules_increase_pct:.1f}% threshold)"
                    )

    # Review trigger: declared default change.
    if effective_default_change:
        review_reasons.append("declared_default_change: Candidate changes a default behavior or setting")

    # 7. Check statistically significant improvement on target metric(s).
    checked_metrics = list(metric_signals.keys()) if pol.target_metric == "any" else [pol.target_metric]
    if pol.target_metric == "abrupt_p95":
        checked_metrics = ["stop_p95"]
    significant_wins: list[str] = []
    for mkey in checked_metrics:
        for sig in metric_signals.get(mkey, []):
            if pol.target_metric == "abrupt_p95" and sig["source"] not in ("stop_workload_abrupt50", "screen"):
                continue
            if sig["significant_win"]:
                significant_wins.append(
                    f"{mkey} ({sig['source']}: delta={sig['delta']}, 95% CI={sig['ci95']})"
                )

    has_significant_win = bool(significant_wins)
    if not has_significant_win:
        inconclusive_reasons.append(
            f"no_significant_improvement: Paired 95% CI crosses zero (or is unavailable) on target metric '{pol.target_metric}'"
        )

    # 8. Final deterministic verdict selection.
    # Precedence:
    #   1. Deterministic code/test failures -> REJECT
    #   2. Host/interruption/missing-suite validity failures -> INCONCLUSIVE
    #   3. Quality/tail-latency/50ms-budget regressions -> REJECT
    #   4. Lack of statistically significant improvement -> INCONCLUSIVE
    #   5. Review triggers (transcript diff / default change / +RAM / +Joules) -> PASS_NEEDS_REVIEW
    #   6. Otherwise -> PASS_EXACT
    test_rejects = [r for r in reject_reasons if r.startswith("test_failure:")]
    validity_inconclusives = [r for r in inconclusive_reasons if not r.startswith("no_significant_improvement:")]

    if test_rejects:
        verdict = VERDICT_REJECT
        reasons = reject_reasons
    elif validity_inconclusives or interrupted:
        verdict = VERDICT_INCONCLUSIVE
        reasons = validity_inconclusives or ["interrupted: Qualification run was interrupted"]
    elif reject_reasons:
        verdict = VERDICT_REJECT
        reasons = reject_reasons
    elif not has_significant_win:
        verdict = VERDICT_INCONCLUSIVE
        reasons = [r for r in inconclusive_reasons if r.startswith("no_significant_improvement:")]
    elif review_reasons:
        verdict = VERDICT_PASS_NEEDS_REVIEW
        pass_reasons.append(f"significant_win: {', '.join(significant_wins)}")
        reasons = review_reasons + pass_reasons
    else:
        verdict = VERDICT_PASS_EXACT
        pass_reasons.append(f"significant_win: {', '.join(significant_wins)}")
        pass_reasons.append("exact_parity: 0 raw and 0 formatted transcript differences across all suites")
        reasons = pass_reasons

    gates = {
        "tests_passed": tests_passed,
        "host_valid": len(host_issues) == 0 and not interrupted,
        "quality_and_latency_ok": len(reject_reasons) == 0,
        "significant_improvement": has_significant_win,
        "exact_transcript_parity": parity_known and bool(suite_summaries) and total_raw_diffs == 0 and total_fmt_diffs == 0,
        "declared_default_change": effective_default_change,
        "ram_within_review_threshold": max_ram_increase_mib is None or max_ram_increase_mib <= pol.review_ram_increase_mib,
        "joules_within_review_threshold": pol.review_joules_increase_pct is None
        or max_joules_increase_pct is None
        or max_joules_increase_pct <= pol.review_joules_increase_pct,
    }

    metrics_out = {
        "suites": suite_summaries,
        "target_metric": pol.target_metric,
        "signals": metric_signals,
        "significant_wins": significant_wins,
        "total_raw_transcript_diffs": total_raw_diffs,
        "total_formatted_transcript_diffs": total_fmt_diffs,
        "max_ram_increase_mib": max_ram_increase_mib,
        "max_joules_increase_pct": max_joules_increase_pct,
    }

    result: dict[str, Any] = {
        "verdict": verdict,
        "exit_code": verdict_exit_code(verdict),
        "reasons": reasons,
        "host_issues": host_issues,
        "review_reasons": review_reasons,
        "reject_reasons": reject_reasons,
        "gates": gates,
        "metrics": metrics_out,
        "policy": asdict(pol),
    }
    result["pr_markdown"] = render_pr_markdown(evidence, result, pol)
    return result


# ---------------------------------------------------------------------------
# Live qualification runner helpers
# ---------------------------------------------------------------------------


def _git_short_identity(directory: Path | None, fallback: str) -> str:
    if directory is None or not directory.is_dir():
        return fallback
    try:
        sha = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        if sha and branch and branch != "HEAD":
            return f"{branch}@{sha}"
        if sha:
            return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return fallback


def _detect_hardware_label() -> str:
    try:
        brand = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        mem_bytes = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        if brand and mem_bytes.isdigit():
            gb = int(mem_bytes) // (1024**3)
            return f"{brand} ({gb} GB)"
        if brand:
            return brand
    except (OSError, subprocess.SubprocessError):
        pass
    return "macOS Apple Silicon"


def _resolve_primary_worktree() -> Path:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        for line in out.splitlines():
            if line.startswith("worktree "):
                return Path(line.split(" ", 1)[1].strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return REPO_ROOT


def resolve_librispeech_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    local = REPO_ROOT / "artifacts/librispeech"
    if (local / "dev-clean.parquet").is_file() and (local / "dev-other.parquet").is_file():
        return local
    primary = _resolve_primary_worktree() / "artifacts/librispeech"
    if (primary / "dev-clean.parquet").is_file() and (primary / "dev-other.parquet").is_file():
        return primary
    return local


def resolve_replay_binary(explicit_bin: Path | None, worktree_dir: Path | None, role: str) -> Path:
    if explicit_bin is not None:
        if not explicit_bin.is_file():
            raise FileNotFoundError(f"Missing {role} nemo-replay binary: {explicit_bin}")
        return explicit_bin.resolve()
    if worktree_dir is not None:
        for rel in ("target/release/nemo-replay", "target/debug/nemo-replay"):
            candidate = worktree_dir / rel
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(
            f"Could not find nemo-replay binary in {role} directory (checked target/release and target/debug); "
            f"build it or pass --{role}-bin"
        )
    raise ValueError(f"Provide --{role}-dir or --{role}-bin")


def resolve_engine_launcher(explicit_engine: Path | None, worktree_dir: Path | None) -> Path | None:
    if explicit_engine is not None:
        return explicit_engine.resolve()
    if worktree_dir is not None:
        launcher = worktree_dir / "engine/run-engine.sh"
        if launcher.is_file():
            return launcher.resolve()
    return None


def run_candidate_engine_tests(candidate_dir: Path) -> dict[str, Any]:
    """Run locked MLX `engine/tests` in candidate_dir."""
    tests_dir = candidate_dir / "engine/tests"
    if not tests_dir.is_dir():
        return {"passed": False, "exit_code": 1, "tests_run": 0, "summary": "engine/tests directory missing"}

    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    engine_script = candidate_dir / "engine/nemo-engine.py"
    engine_lock = candidate_dir / "engine/nemo-engine.py.lock"
    py_cmd: list[str]
    if engine_script.is_file() and engine_lock.is_file():
        sync = subprocess.run(
            ["uv", "sync", "--quiet", "--offline", "--locked", "--script", str(engine_script)],
            cwd=candidate_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if sync.returncode != 0:
            return {
                "passed": False,
                "exit_code": sync.returncode,
                "tests_run": 0,
                "summary": f"uv sync failed: {(sync.stderr or sync.stdout).strip()[-300:]}",
            }
        find = subprocess.run(
            ["uv", "python", "find", "--offline", "--script", str(engine_script)],
            cwd=candidate_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if find.returncode != 0 or not find.stdout.strip():
            return {
                "passed": False,
                "exit_code": find.returncode or 1,
                "tests_run": 0,
                "summary": "uv python find failed for locked engine/nemo-engine.py",
            }
        py_cmd = [find.stdout.strip(), "-B", "-m", "unittest", "discover", "-s", "engine/tests"]
    else:
        py_cmd = [
            "uv",
            "run",
            "--no-project",
            "--python",
            ">=3.11",
            "python",
            "-B",
            "-m",
            "unittest",
            "discover",
            "-s",
            "engine/tests",
        ]

    proc = subprocess.run(
        py_cmd,
        cwd=candidate_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
    ran_match = re.search(r"Ran (\d+) tests?", combined)
    tests_run = int(ran_match.group(1)) if ran_match else None
    tail = [line.strip() for line in combined.splitlines() if line.strip()][-3:]
    summary = " | ".join(tail) if tail else f"exit_code={proc.returncode}"
    return {
        "passed": proc.returncode == 0,
        "exit_code": proc.returncode,
        "tests_run": tests_run,
        "summary": _sanitize_markdown_text(summary),
    }


def run_replay_suite(
    *,
    suite: str,
    control_bin: Path,
    candidate_bin: Path,
    control_engine: Path | None,
    candidate_engine: Path | None,
    models_dir: Path,
    model_rev: str,
    output_json: Path,
    budget_seconds: int,
    mode: str,
    band: str | None = None,
    limit: int | None = None,
    abrupt_ms: int | None = None,
    capture_frames: int = 480,
    callback_jitter_ms: int = 0,
    drafts: bool = False,
    remove_trailing_period: bool = False,
    librispeech_dir: Path | None = None,
    verbatim: bool = False,
    bootstrap_iters: int = 4000,
    launch: str = "app",
) -> dict[str, Any]:
    """Invoke scripts/benchmark-replay.py with ABBA ordering and return its parsed report.

    Paced suites start both arms as `launch` says: from a background app, as people's engines
    start, or from this shell.
    """
    if suite in ("librispeech-150", "librispeech-paced"):
        base_cmd = [
            "uv",
            "run",
            "--offline",
            "--no-project",
            "--with",
            "pyarrow",
            "--with",
            "scipy",
            "--with",
            "miniaudio",
            "--with",
            "numpy",
            "python",
            "-B",
            str(BENCHMARK_REPLAY_SCRIPT),
        ]
    else:
        base_cmd = [sys.executable, "-B", str(BENCHMARK_REPLAY_SCRIPT)]

    base_cmd.extend(
        [
            "--baseline-bin",
            str(control_bin),
            "--candidate-bin",
            str(candidate_bin),
            "--models-dir",
            str(models_dir),
            "--model-rev",
            model_rev,
            "--suite",
            suite,
            "--order",
            "abba",
            "--bootstrap-iters",
            str(bootstrap_iters),
            "--output",
            str(output_json),
        ]
    )
    if control_engine is not None:
        base_cmd.extend(["--baseline-engine", str(control_engine)])
    if candidate_engine is not None:
        base_cmd.extend(["--candidate-engine", str(candidate_engine)])
    if band is not None:
        base_cmd.extend(["--band", band])
    if limit is not None:
        base_cmd.extend(["--limit", str(limit)])
    if abrupt_ms is not None:
        base_cmd.extend(["--abrupt-ms", str(abrupt_ms)])
    if librispeech_dir is not None:
        base_cmd.extend(["--librispeech-dir", str(librispeech_dir)])
    if suite == "librispeech-150":
        base_cmd.append("--unpaced")
    else:
        base_cmd.extend(["--launch", launch])
        if drafts:
            base_cmd.append("--drafts")
    if remove_trailing_period:
        base_cmd.append("--remove-trailing-period")
    if capture_frames != 480:
        base_cmd.extend(["--capture-frames", str(capture_frames)])
    if callback_jitter_ms:
        base_cmd.extend(["--callback-jitter-ms", str(callback_jitter_ms)])
    if verbatim:
        base_cmd.append("--verbatim")

    # Respect an active outer deadline supervisor (e.g. while_idle.py), or supervise with
    # an explicit qualification checkpoint so --mode full isn't capped at 60 s.
    env = os.environ.copy()
    if "NEMO_FRONTIER_DEADLINE" in env:
        cmd = base_cmd
        # Bound the visit inside the outer lease and let replay reap its
        # process group before the outer supervisor reaches its cutoff.
        env["NEMO_FRONTIER_DEADLINE"] = str(min(
            float(env["NEMO_FRONTIER_DEADLINE"]), time.monotonic() + budget_seconds
        ))
    elif mode == "screen" and budget_seconds <= 60:
        cmd = [
            sys.executable,
            str(FRONTIER_BUDGET_SCRIPT),
            "screen",
            "--seconds",
            str(budget_seconds),
            "--",
            *base_cmd,
        ]
    else:
        cmd = [
            sys.executable,
            str(FRONTIER_BUDGET_SCRIPT),
            "checkpoint",
            "--reason",
            "qualification",
            "--seconds",
            str(budget_seconds),
            "--",
            *base_cmd,
        ]

    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=budget_seconds + 30,
        )
    except subprocess.TimeoutExpired:
        return {"suite": suite, "complete": False, "interrupted": True, "exit_code": 124}
    report: dict[str, Any] = {}
    if output_json.is_file():
        try:
            report = json.loads(output_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}
    report["exit_code"] = proc.returncode
    if proc.returncode in (EXIT_IDLE_GUARD, 124, 130):
        report["interrupted"] = True
    if proc.returncode != 0 and not report.get("complete"):
        report.setdefault("complete", False)
        err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
        if err_tail:
            report["error_summary"] = _sanitize_markdown_text(err_tail)
    return report


def save_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    save_text_atomic(path, json.dumps(payload, indent=2) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--control-dir", type=Path, default=None, help="Control checkout/worktree directory")
    parser.add_argument("--candidate-dir", type=Path, default=None, help="Candidate checkout/worktree directory")
    parser.add_argument("--control-bin", type=Path, default=None, help="Prebuilt control nemo-replay binary")
    parser.add_argument("--candidate-bin", type=Path, default=None, help="Prebuilt candidate nemo-replay binary")
    parser.add_argument("--control-engine", type=Path, default=None, help="Optional control engine launcher override")
    parser.add_argument("--candidate-engine", type=Path, default=None, help="Optional candidate engine launcher override")
    parser.add_argument("--mode", choices=("screen", "full"), default="full", help="Qualification mode (screen or full)")
    parser.add_argument("--output", type=Path, required=True, help="Output path for structured verdict JSON")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Optional output path for PR Markdown table")
    parser.add_argument(
        "--target-metric",
        choices=TARGET_METRICS,
        default="any",
        help="Target metric required to show a statistically significant win (default: any)",
    )
    parser.add_argument(
        "--declared-default-change",
        action="store_true",
        help="Mark that this candidate intentionally changes a default setting/behavior (forces PASS_NEEDS_REVIEW)",
    )
    parser.add_argument(
        "--allow-battery",
        action="store_true",
        default=True,
        help="Allow running benchmarks on battery power (default: enabled)",
    )
    parser.add_argument(
        "--require-ac-power",
        action="store_false",
        dest="allow_battery",
        help="Require AC power and return INCONCLUSIVE when running on battery",
    )
    parser.add_argument(
        "--allow-gpu-contention",
        action="store_true",
        help="Allow GPU contention/imbalance instead of returning INCONCLUSIVE",
    )
    parser.add_argument(
        "--skip-librispeech",
        action="store_true",
        help="Skip both LibriSpeech-150 and the paced human subset in --mode full",
    )
    parser.add_argument(
        "--skip-paced-human",
        action="store_true",
        help="Omit 480/512-frame paced human speech for older replay binaries",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip running locked engine/tests before replay (use when xtask check already ran them)",
    )
    parser.add_argument(
        "--librispeech-dir",
        type=Path,
        default=None,
        help="Directory containing dev-clean.parquet and dev-other.parquet",
    )
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--model-rev", default=DEFAULT_MODEL_REV)
    parser.add_argument("--verbatim", action="store_true", help="Pass --verbatim to benchmark-replay.py")
    parser.add_argument("--drafts", action="store_true", help="Request drafts during all paced suites")
    parser.add_argument("--remove-trailing-period", action="store_true",
                        help="Use Nemo’s default trailing-period removal in both arms")
    parser.add_argument("--launch", choices=("app", "shell"), default="app",
                        help="What starts the engines in paced suites: a background app, as in real use "
                             "(default), or this shell, as before December 15, 2026")
    parser.add_argument("--bootstrap-iters", type=int, default=4000, help="Bootstrap resamples for 95%% CIs")
    parser.add_argument(
        "--dry-run-from",
        type=Path,
        default=None,
        help="Deterministically judge saved evidence JSON without running host probes or benchmarks",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    policy = QualificationPolicy(
        mode=args.mode,
        target_metric=args.target_metric,
        declared_default_change=args.declared_default_change,
        allow_battery=args.allow_battery,
        allow_gpu_contention=args.allow_gpu_contention,
        skip_librispeech=args.skip_librispeech,
        bootstrap_iters=args.bootstrap_iters,
    )

    if args.dry_run_from is not None:
        saved = json.loads(args.dry_run_from.read_text(encoding="utf-8"))
        evidence = saved.get("evidence", saved)
        # If mode was not explicitly overridden and exists in evidence, keep CLI args.mode
        # when user explicitly passed --mode; otherwise honor evidence["mode"] if present.
        if "--mode" not in (argv if argv is not None else sys.argv[1:]) and evidence.get("mode") in ("screen", "full"):
            policy = QualificationPolicy(
                **{**asdict(policy), "mode": str(evidence["mode"])},
            )
        verdict = judge_qualification(evidence, policy)
        payload = {**verdict, "evidence": evidence}
        save_json_atomic(args.output, payload)
        if args.markdown_out is not None:
            save_text_atomic(args.markdown_out, verdict["pr_markdown"])
        print(f"verdict={verdict['verdict']} exit_code={verdict['exit_code']}")
        for reason in verdict["reasons"]:
            print(f"  - {reason}")
        return int(verdict["exit_code"])

    # Live execution mode requires control and candidate inputs.
    if args.control_dir is None and args.control_bin is None:
        parser.error("live mode requires --control-dir or --control-bin (or use --dry-run-from)")
    if args.candidate_dir is None and args.candidate_bin is None:
        parser.error("live mode requires --candidate-dir or --candidate-bin (or use --dry-run-from)")

    host_state = collect_host_state(
        probe_seconds=DEFAULT_PREFLIGHT_PROBE_SECONDS,
        settle_seconds=0.0 if policy.allow_gpu_contention else DEFAULT_PREFLIGHT_SETTLE_SECONDS,
        max_attempts=1 if policy.allow_gpu_contention else DEFAULT_PREFLIGHT_MAX_ATTEMPTS,
        max_top_share=policy.max_gpu_contention_share,
        max_external_share=policy.max_preflight_external_gpu_share,
    )
    evidence: dict[str, Any] = {
        "schema_version": 2,
        "paced_human": args.mode == "full" and not (args.skip_librispeech or args.skip_paced_human),
        "drafts": args.drafts,
        "remove_trailing_period": args.remove_trailing_period,
        "verbatim": args.verbatim,
        "launch": args.launch,
        "mode": args.mode,
        "control_label": _git_short_identity(args.control_dir, "control"),
        "candidate_label": _git_short_identity(args.candidate_dir, "candidate"),
        "hardware": _detect_hardware_label(),
        "model_rev": args.model_rev,
        "declared_default_change": args.declared_default_change,
        "host": host_state,
        "tests": {},
        "suites": {},
    }

    pre_host_issues = evaluate_host_guardrails(host_state, policy)
    if pre_host_issues:
        verdict = judge_qualification(evidence, policy)
        payload = {**verdict, "evidence": evidence}
        save_json_atomic(args.output, payload)
        if args.markdown_out is not None:
            save_text_atomic(args.markdown_out, verdict["pr_markdown"])
        print(f"verdict={verdict['verdict']} exit_code={verdict['exit_code']}")
        for issue in verdict["host_issues"]:
            print(f"  - {issue}")
        return int(verdict["exit_code"])

    control_bin = resolve_replay_binary(args.control_bin, args.control_dir, "control")
    candidate_bin = resolve_replay_binary(args.candidate_bin, args.candidate_dir, "candidate")
    control_engine = resolve_engine_launcher(args.control_engine, args.control_dir)
    candidate_engine = resolve_engine_launcher(args.candidate_engine, args.candidate_dir)

    # 1. Run locked MLX engine/tests in candidate dir if available (unless --skip-tests).
    if args.candidate_dir is not None and not args.skip_tests:
        engine_test_res = run_candidate_engine_tests(args.candidate_dir)
        evidence["tests"]["engine_tests"] = engine_test_res
        if not engine_test_res.get("passed"):
            verdict = judge_qualification(evidence, policy)
            payload = {**verdict, "evidence": evidence}
            save_json_atomic(args.output, payload)
            if args.markdown_out is not None:
                save_text_atomic(args.markdown_out, verdict["pr_markdown"])
            print(f"verdict={verdict['verdict']} exit_code={verdict['exit_code']}")
            for reason in verdict["reasons"]:
                print(f"  - {reason}")
            return int(verdict["exit_code"])

    # 2. Run paired ABBA replay suites.
    with tempfile.TemporaryDirectory(prefix="nemo-qualify-") as tmp:
        tmp_dir = Path(tmp)
        def run_panel(name: str, suite: str, budget: int, **kwargs: Any) -> bool:
            panel = run_replay_suite(
                suite=suite,
                control_bin=control_bin,
                candidate_bin=candidate_bin,
                control_engine=control_engine,
                candidate_engine=candidate_engine,
                models_dir=args.models_dir,
                model_rev=args.model_rev,
                output_json=tmp_dir / f"{name}.json",
                budget_seconds=budget,
                mode=args.mode,
                verbatim=args.verbatim,
                drafts=args.drafts,
                remove_trailing_period=args.remove_trailing_period,
                launch=args.launch,
                bootstrap_iters=args.bootstrap_iters,
                **kwargs,
            )
            evidence["suites"][name] = panel
            # Leave usable partial evidence if the outer deadline expires later.
            save_json_atomic(args.output, {"evidence": evidence, "verdict": VERDICT_INCONCLUSIVE, "exit_code": 2})
            return not panel.get("interrupted")

        if args.mode == "screen":
            run_panel("screen", SCREEN_SUITE, SCREEN_BUDGET_SECONDS,
                      band=SCREEN_BAND, limit=SCREEN_LIMIT, abrupt_ms=SCREEN_ABRUPT_MS)
        else:
            proceed = run_panel("stop_workload_typical", "stop-workload",
                                FULL_STOP_WORKLOAD_BUDGET_SECONDS, band="typical")
            if proceed:
                proceed = run_panel("stop_workload_abrupt50", "stop-workload",
                                    FULL_STOP_WORKLOAD_BUDGET_SECONDS, band="typical", abrupt_ms=50)
            if proceed and not args.skip_librispeech:
                ls_dir = resolve_librispeech_dir(args.librispeech_dir)
                if (ls_dir / "dev-clean.parquet").is_file() and (ls_dir / "dev-other.parquet").is_file():
                    proceed = run_panel("librispeech_150", "librispeech-150",
                                        FULL_LIBRISPEECH_BUDGET_SECONDS, librispeech_dir=ls_dir)
                    if proceed and evidence["paced_human"]:
                        for key, frames in PACED_HUMAN_SUITES.items():
                            if not run_panel(key, "librispeech-paced", PACED_HUMAN_BUDGET_SECONDS,
                                             capture_frames=frames, callback_jitter_ms=2, librispeech_dir=ls_dir):
                                break
                else:
                    evidence["suites"]["librispeech_150"] = {
                        "status": "missing",
                        "suite": "librispeech-150",
                        "complete": False,
                        "reason": "LibriSpeech-150 parquets (dev-clean.parquet, dev-other.parquet) not found locally",
                    }

    verdict = judge_qualification(evidence, policy)
    payload = {**verdict, "evidence": evidence}
    save_json_atomic(args.output, payload)
    if args.markdown_out is not None:
        save_text_atomic(args.markdown_out, verdict["pr_markdown"])
    print(f"verdict={verdict['verdict']} exit_code={verdict['exit_code']}")
    for reason in verdict["reasons"]:
        print(f"  - {reason}")
    return int(verdict["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
