"""Say what the Mac was doing at each Stop, and keep quiet, busy and stalled Stops apart.

`nemo-replay` reports the engine's clock, core type and kernel time and the cores other
programs kept busy. `ClipSampler` adds other programs' GPU time, the thermal state and the
power source.
"""

from statistics import median
import subprocess

from speech_corpus import distribution

# A clip is quiet when other programs kept fewer than half of the Performance cores busy (6 of
# 12 on an M5 Max), used less than 15% of the GPU and macOS reported no thermal pressure. The
# core limit is where the cost of an app start was visible and repeatable. Above it the whole
# cluster runs fast for everyone and the two ways of starting an engine look alike. The fastest
# cores do not count: an engine started by an app hardly uses them. The report prints both loads.
QUIET_CORE_SHARE = 0.5
QUIET_GPU_SHARE = 0.15
# Far past the 50 ms goal and past anything length or clock explains.
STALL_MS = 90.0
MEDIANS = {
    "encode_ms": ("encode_ms",),
    "score_ms": ("score_ms",),
    "stop_engine_ghz": ("conditions", "stop", "ghz"),
    "stop_kernel_ms": ("conditions", "stop", "kernel_ms"),
    "recording_engine_ghz": ("conditions", "recording", "ghz"),
    "recording_fastest_core_share": ("conditions", "recording", "fastest_core_share"),
    "fastest_busy_cores": ("conditions", "other_load", "fastest_busy"),
    "other_busy_cores": ("conditions", "other_load", "other_busy"),
    "other_gpu_share": ("conditions", "other_gpu_share"),
}


def field(row, path):
    for key in path:
        row = row.get(key) if isinstance(row, dict) else None
    return row


def power_source():
    """"ac", "battery" or None when macOS does not say."""
    try:
        answer = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return "ac" if "'AC Power'" in answer else "battery" if "'Battery Power'" in answer else None


class ClipSampler:
    """Other programs' GPU time, the thermal state and the power source between one reply and the next."""

    def __init__(self, gpu_state, clock, power=power_source):
        self.gpu, self.clock, self.power = gpu_state, clock, power
        self.last = None

    def sample(self, owned_pids):
        """Since the previous call. The first call has nothing to compare with and returns None."""
        now, clients, thermal = self.clock(), self.gpu.clients(), self.gpu.thermal_level()
        previous, self.last = self.last, (now, clients)
        if previous is None:
            return None
        reading = {"thermal_level": thermal, "power_source": self.power(), "other_gpu_share": None}
        if clients and previous[1] and now > previous[0]:
            used = sum(ms for _name, ms in self.gpu.others(previous[1], clients, owned_pids=owned_pids))
            reading["other_gpu_share"] = round(used / 1000 / (now - previous[0]), 4)
        return reading


def label(conditions):
    """("quiet" | "busy" | "unknown", the reasons it was busy)."""
    load = field(conditions, ("other_load",))
    if not load:
        return "unknown", []
    reasons = []
    cores = load["other_cores"] or load["fastest_cores"]
    busy = load["other_busy"] if load["other_cores"] else load["fastest_busy"]
    if busy >= QUIET_CORE_SHARE * cores:
        reasons.append("cores")
    if (conditions.get("other_gpu_share") or 0) >= QUIET_GPU_SHARE:
        reasons.append("gpu")
    if (conditions.get("thermal_level") or 0) > 0:
        reasons.append("thermal")
    return ("busy" if reasons else "quiet"), reasons


def instant(row):
    """Stop found the text already finished, so it ran no model step."""
    return row.get("decision") == "speaker" and not row.get("encode_ms") and not row.get("score_ms")


def summary(rows):
    result = {
        "stops": len(rows),
        "stop_to_text_ms": distribution([row["stop_to_text_ms"] for row in rows]),
        "instant_finishes": sum(map(instant, rows)),
        "stalls": sum(row["stop_to_text_ms"] > STALL_MS for row in rows),
    }
    for name, path in MEDIANS.items():
        values = [value for row in rows if (value := field(row, path)) is not None]
        result[f"median_{name}"] = round(median(values), 3) if values else None
    return result


def describe(rows):
    """Quiet and busy Stops side by side, and every stall with what surrounded it."""
    groups = {}
    for row in rows:
        groups.setdefault(row.get("mac", "unknown"), []).append(row)
    usual = [row for row in rows if row["stop_to_text_ms"] <= STALL_MS]
    reasons = {}
    for row in rows:
        for reason in row.get("busy_with", ()):
            reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "quiet_run": set(groups) == {"quiet"},
        "busy_with": reasons,
        "on_battery": sum(field(row, ("conditions", "power_source")) == "battery" for row in rows),
        "by_mac": {name: summary(group) for name, group in sorted(groups.items())},
        "stalls": {
            "over_ms": STALL_MS,
            "count": len(rows) - len(usual),
            "stops": len(rows),
            "without_stalls_ms": distribution([row["stop_to_text_ms"] for row in usual]),
            "rows": [{key: row.get(key) for key in (
                "clip", "split", "audio_seconds", "stop_to_text_ms", "encode_ms", "score_ms", "pending_ms",
                "decision", "mac", "busy_with", "conditions")}
                for row in sorted(rows, key=lambda row: -row["stop_to_text_ms"])
                if row["stop_to_text_ms"] > STALL_MS],
        },
    }


def quiet_pairs(baseline_rows, candidate_rows):
    """The change on the pairs where the Mac was quiet for both arms."""
    changes = [after["stop_to_text_ms"] - before["stop_to_text_ms"]
               for before, after in zip(baseline_rows, candidate_rows, strict=True)
               if before.get("mac") == after.get("mac") == "quiet"]
    return {"pairs": len(changes), "median_stop_ms_delta": round(median(changes), 2) if changes else None}


def _ms(value):
    return "n/a" if value is None else f"{value:.1f} ms"


def report_lines(name, described):
    """What a person must know before quoting the percentiles of this arm."""
    total = described["stalls"]["stops"]
    busy = described["by_mac"].get("busy", {}).get("stops", 0)
    unknown = described["by_mac"].get("unknown", {}).get("stops", 0)
    lines = []
    if unknown == total:
        lines.append(f"!!! {name}: CONDITIONS NOT RECORDED. This nemo-replay is older than the recording of conditions.")
    elif unknown:
        lines.append(f"!!! {name}: CONDITIONS NOT RECORDED for {unknown} of {total} Stops.")
    if busy:
        why = ", ".join(f"{reason} {count}" for reason, count in sorted(described["busy_with"].items()))
        lines.append(f"!!! {name}: NOT A QUIET RUN. {busy} of {total} Stops had other work beside them"
                     f"{f' ({why})' if why else ''}. Compare quiet Stops only.")
    if described["on_battery"]:
        lines.append(f"!!! {name}: ON BATTERY for {described['on_battery']} of {total} Stops.")
    for group, values in described["by_mac"].items():
        if group == "unknown" and unknown == total:
            continue
        stop = values["stop_to_text_ms"]
        share = values["median_recording_fastest_core_share"]
        lines.append(
            f"{name}, {group} Mac: n={values['stops']} p50={stop['p50']:.1f} p95={stop['p95']:.1f} ms, "
            f"encode {_ms(values['median_encode_ms'])}, engine {values['median_stop_engine_ghz'] or 0:.1f} GHz at Stop, "
            f"{(share or 0):.0%} on the fastest cores, kernel {_ms(values['median_stop_kernel_ms'])}, "
            f"other programs on {values['median_fastest_busy_cores'] or 0:.1f} fastest "
            f"and {values['median_other_busy_cores'] or 0:.1f} other cores")
    instants = sum(values["instant_finishes"] for values in described["by_mac"].values())
    lines.append(f"{name}: {instants} of {total} Stops finished instantly")
    stalls = described["stalls"]
    if stalls["count"]:
        usual = stalls["without_stalls_ms"]
        lines.append(f"{name}: {stalls['count']} of {total} Stops STALLED over {stalls['over_ms']:.0f} ms ("
                     + ", ".join(f"{row['stop_to_text_ms']:.0f} ms {row['mac']}" for row in stalls["rows"])
                     + (f"); without them p95={usual['p95']:.1f} ms" if usual else ")"))
    else:
        lines.append(f"{name}: no Stop over {stalls['over_ms']:.0f} ms")
    return lines
