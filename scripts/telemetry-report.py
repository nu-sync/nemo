#!/usr/bin/env python3
"""Join daemon.log events by dictation ID and summarize outcomes, failures and timings.

Reads only stamped events (those with `ts`); older lines are counted and skipped.
Events carry no audio or transcript text, but `error` can name a microphone or a path.
A dictation is cold when a model load belongs to it. `seconds_past_preview` is recorded on rows
whose build logs `preview_seconds`, and derived from that build's preview schedule on older rows.
Use --by profile to group by configured speech profile. Older events have an unknown profile.
"""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from speech_corpus import distribution

DELIVERY_BOUNDARIES = (
    "stop_to_worker_return_ms", "stop_to_worker_publish_ms", "stop_to_callback_entry_ms",
    "stop_to_transcript_accept_ms", "stop_to_delivery_start_ms", "stop_to_formatted_text_ms",
    "stop_to_cue_start_ms", "stop_to_cue_return_ms", "stop_to_cue_callback_exit_ms",
    "stop_to_cue_request_ms", "stop_to_cue_request_return_ms",
)
DELIVERY_INTERVALS = {
    "handoff_ms": ("stop_to_worker_return_ms", "stop_to_delivery_start_ms"),
    "worker_to_publish_ms": ("stop_to_worker_return_ms", "stop_to_worker_publish_ms"),
    "publish_to_callback_ms": ("stop_to_worker_publish_ms", "stop_to_callback_entry_ms"),
    "callback_to_accept_ms": ("stop_to_callback_entry_ms", "stop_to_transcript_accept_ms"),
    "delivery_start_ms": ("stop_to_transcript_accept_ms", "stop_to_delivery_start_ms"),
    "stop_cue_ms": ("stop_to_cue_start_ms", "stop_to_cue_return_ms"),
    "stop_cue_enqueue_ms": ("stop_to_cue_request_ms", "stop_to_cue_request_return_ms"),
}
DELIVERY_TIMINGS = (*DELIVERY_BOUNDARIES, *DELIVERY_INTERVALS, "handoff_cue_overlap_ms")
CAPTURE_TIMINGS = ("start_enqueue_ms", "input_discovery_ms", "input_config_ms", "input_capability_ms",
                   "input_format_ms", "stream_build_ms",
                   "stream_play_ms", "open_to_first_input_ms", "start_to_first_input_ms",
                   "start_to_listening_ms", "start_to_cue_request_ms", "start_to_cue_play_ms", "cue_play_call_ms")
STREAM_TIMINGS = ("stop_enqueue_ms", "audio_finalize_ms", "audio_to_engine_queue_ms", "ipc_and_engine_ms",
                  "total_engine_ms", "ipc_overhead_ms", "pending_ms", "encode_ms", "score_ms",
                  "clipboard_ms", "paste_ms", "confirmation_ms", "stop_to_close_ms", "stop_to_idle_ms")
SOUND_LEVELS = ("voice_dbfs", "room_dbfs")
# Step event -> the fields a dictation row takes from it.
STEP_FIELDS = {
    "dictation_requested": ("start_enqueue_ms", "origin"),
    "capture_start": ("microphone_start_ms", "input_discovery_ms", "input_config_ms", "stream_build_ms",
                      "input_capability_ms", "input_format_ms", "input_fast_path", "capture_backend",
                      "stream_play_ms", "input_cache_hit", "input_refreshed"),
    "finalization_failure": ("initial_failure", "retry_count", "finalization_stage", "recovery_outcome",
                             "finalization_elapsed_ms"),
    "native_input_ready": ("requested_frames", "prepared", "first_drain_frames", "first_drain_nonzero"),
    "capture_first_input": ("open_to_first_input_ms", "start_to_first_input_ms"),
    "ready_cue": ("start_to_cue_play_ms", "cue_play_call_ms"),
    "capture_ready": ("start_to_listening_ms", "start_to_cue_request_ms"),
    "stop_requested": ("stop_enqueue_ms", "stop_monotonic_ms", "queued_during_open"),
    "stream_closed": ("stop_to_close_ms",),
    "audio_silence": ("audio_seconds", "audio_finalize_ms", "dropped_frames"),
    "audio_finalized": ("finalization_ms", "trailing_quiet_ms"),
    "inference_started": ("stop_to_inference_ms",),
    "transcription": ("audio_seconds", "request_ms", "reused_model", "engine", "preview_tokens", "runtime_profile",
                      "nemo_fast_mode", "nemo_fast_decision", "pending_ms"),
    "backend_demoted": ("failed_profile", "fallback_profile"),
    "delivery": ("delivery_target", "audio_seconds", "reused_model", "decision", "stop_monotonic_ms",
                 "preview_work_ms", "pulse_updates", "commit_updates", "need_full_fallback", "dropped_frames",
                 "tail_samples_16k", "auto_submit", "auto_submitted", "submit_outcome", "draft_reuse",
                 "preview_trial", "preview_at_stop", "verification_path", "rewound_tokens_band",
                 "output_tokens", "phys_footprint_mb", "gap_since_last_draft_ms", "gap_since_last_chunk_ms",
                 "sound_over_limit_db", "quiet_before_stop_ms", *SOUND_LEVELS, *STREAM_TIMINGS),
}
TIMINGS = ("microphone_start_ms", "finalization_ms", "stop_to_inference_ms", "load_wait_ms", "request_ms",
           "stop_to_dispatch_ms", "stop_to_formatted_text_ms", "duration_ms", "trailing_quiet_ms", "quiet_before_stop_ms",
           *CAPTURE_TIMINGS, *STREAM_TIMINGS)
# Recording lengths at which older builds asked for a preview (PREVIEW_SECONDS in src/audio.rs then).
# Those builds did not record which preview hinted a recording. The log tells the two apart only by
# whether the build logged preview_tokens: the schedule changed in the commit that added the field.
SCHEDULE_WITHOUT_TOKENS = (3, 6, 12, 24)
SCHEDULE_WITH_TOKENS = (2, 4, 8, 12, 18, 24)
# Recording length bands. No build previews a recording past the last edge.
LENGTH_SECONDS = (2, 4, 8, 12, 18, 24)
GAP_SECONDS = (0, 1, 2, 3, 4)
# A recording that ends this long after the preview its gap is measured from holds more audio than
# its hint covers. Where the gap is derived from a schedule, it has also outlived the GPU residency
# that preview left (about 2 s, docs/performance.md).
LATE_SECONDS = 2
# A pause this long before Stop gives the engine time to finish a draft that covers the last word.
PAUSE_MS = 400
# A Stop that starts later than this waited for a running draft. Without one it starts in well under 1 ms.
WAITED_MS = 5
SCOPE = ("stop_to_dispatch_ms ends at delivery completion. A successful frontmost_app delivery confirms "
         "paste dispatch. Visible insertion requires observation. Timings cover delivered dictations only; "
         "ts is UTC; a cold dictation is one a model load belongs to, and it waited_for_load when that load ended "
         "after Stop; load_wait_ms measures waiting after finalization where known; trailing_quiet_ms is how long the "
         "recording was quiet before Stop, on builds that record it; instant_finishes counts Stops that reused a "
         "draft without waiting for it, waited_for_draft counts those that reused one that was still running, and "
         "not_instant_because is unknown on builds that do not log draft_reuse")
PREVIEW_GAP = ("seconds_past_preview runs from a recording's last preview to its end, and gap_source says where each "
               "row's value comes from. On `recorded` rows the build logged preview_seconds, the audio covered by the "
               "preview behind the hint: the gap is audio_seconds minus preview_seconds, and there is none when "
               "preview_seconds is null, which means no hint. On the other rows it is derived, not logged: "
               "audio_seconds minus the last preview point the recording reached on the schedule its build used, "
               "2/4/8/12/18/24 s for rows that log preview_tokens and 3/6/12/24 s for rows that do not. A derived "
               "gap is too long for a build that previews every second without logging preview_seconds; "
               "preview_tokens counts hint tokens offered at Stop, not tokens the engine kept")
TAIL_STEPS = ("finalization_ms", "load_wait_ms", "request_ms", "handoff_ms", "delivery_ms")
TAIL_FIELDS = ("dictation", "ts", "build", "audio_seconds", "stop_to_dispatch_ms", *TAIL_STEPS, "cold",
               "preview_tokens", "seconds_past_preview", "gap_source", "runtime_profile", "nemo_fast_decision",
               "delivery_target", *DELIVERY_TIMINGS)
COMPARISON_SCOPE = ("Delivered recordings of 5–15 seconds inclusive, by engine and model readiness. "
                    "Only automatic_paste counts successful frontmost dispatches. Timings are in milliseconds. "
                    "A cold dictation has an associated model load. "
                    "Load wait uses the recorded overlap of model loading and finalized audio, or the legacy inference start. Missing timings are unknown.")


def stamped_events(lines):
    """Parsed events that have a timestamp, and how many JSON events lacked one."""
    events, unstamped = [], 0
    for line in lines:
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            continue
        if not isinstance(event, dict) or "event" not in event:
            continue
        if isinstance(event.get("ts"), str):
            events.append(event)
        else:
            unstamped += 1
    return events, unstamped


def load_outcome(event):
    """`canceled` is a load its dictation's cancel stopped; only `failed` is a load that went wrong."""
    if event.get("success", True):
        return "succeeded"
    return "canceled" if event.get("error") == "Canceled" else "failed"


def event_dictation_id(event):
    """Return the dictation or session identifier on an event, or None."""
    identifier = event.get("dictation")
    return event.get("session_id") if identifier is None else identifier


def row_key(event, identifier):
    """Composite join key preventing sequential per-PID session IDs from colliding across builds/restarts."""
    return (event.get("build"), event.get("process_pid"), identifier)


def load_dictation(event, rows):
    """The dictation a model_load belongs to: the one it names, else the one it began in.

    Discarding a recording closes the dictation before the load notices the cancel, so that
    load's event has no ID. It still began (`ts` minus `load_ms`) inside the dictation, whose
    ID is its start in Unix milliseconds. `ts` is cut to the millisecond, so the start can read
    up to 1 ms early.
    """
    named = event_dictation_id(event)
    if named is not None:
        return named
    try:
        began = datetime.fromisoformat(event["ts"].replace("Z", "+00:00")).timestamp() * 1000 - event["load_ms"]
    except (KeyError, TypeError, ValueError):
        return None
    ev_build = event.get("build")
    ev_pid = event.get("process_pid")
    return next((row["dictation"] for row in rows
                 if row.get("build") == ev_build and row.get("process_pid") == ev_pid
                 and row["dictation"] - 1 <= began <= row["dictation"] + (row.get("duration_ms") or 0)), None)


def preview_schedule(row):
    """The schedule a row's preview gap is derived from; None when its build recorded which preview hinted it."""
    if "preview_seconds" in row or "decision" in row or "total_engine_ms" in row:
        return None
    return SCHEDULE_WITH_TOKENS if "preview_tokens" in row else SCHEDULE_WITHOUT_TOKENS


def gap_source(row):
    schedule = preview_schedule(row)
    if schedule is None and "preview_seconds" not in row:
        return "unknown"
    return "recorded" if schedule is None else f"derived from {'/'.join(map(str, schedule))} s"


def seconds_past_preview(row):
    """Seconds from the preview behind a recording's hint to its end; None when there was no such preview.

    A build that logs preview_seconds names the preview, or says with null that there was no hint.
    For an older build, the last point the recording reached on that build's schedule stands in.
    """
    schedule = preview_schedule(row)
    if schedule is None:
        covered = row.get("preview_seconds")
    else:
        covered = max((point for point in schedule if point <= row["audio_seconds"]), default=None)
    return None if covered is None else round(row["audio_seconds"] - covered, 3)


def add_delivery_timings(row, event):
    # Derive only from timestamps carried together by this delivery.
    boundaries = {}
    for field in (*DELIVERY_BOUNDARIES, "delivery_ms", "stop_to_dispatch_ms"):
        ms = event.get(field)
        if type(ms) in (int, float) and 0 <= ms <= sys.float_info.max:
            boundaries[field] = ms
    row.update(boundaries)
    for field, (start, end) in DELIVERY_INTERVALS.items():
        if start in boundaries and end in boundaries and boundaries[end] >= boundaries[start]:
            row[field] = round(boundaries[end] - boundaries[start], 3)
    worker = boundaries.get("stop_to_worker_return_ms")
    callback = boundaries.get("stop_to_callback_entry_ms")
    cue_start = boundaries.get("stop_to_cue_start_ms")
    cue_end = boundaries.get("stop_to_cue_return_ms")
    if None not in (worker, callback, cue_start, cue_end) and worker <= callback and cue_start <= cue_end:
        row["handoff_cue_overlap_ms"] = round(max(0, min(callback, cue_end) - max(worker, cue_start)), 3)


def dictation_rows(events):
    """One row per `(build, process_pid, dictation/session_id)`, in log order. `outcome` is None until closing."""
    rows = {}
    for event in events:
        kind = event["event"]
        identifier = load_dictation(event, rows.values()) if kind == "model_load" else event_dictation_id(event)
        if identifier is None:
            continue
        key = row_key(event, identifier)
        row = rows.setdefault(key, {
            "dictation": identifier, "ts": event["ts"], "build": event.get("build"),
            "version": event.get("version"), "outcome": None, "phase": None, "error": None,
            "failed_steps": [], "cold": False})
        if (pid := event.get("process_pid")) is not None:
            row.setdefault("process_pid", pid)
        if kind_tag := event.get("session_kind"):
            row["session_kind"] = kind_tag
        if profile := event.get("speech_profile"):
            row.setdefault("speech_profile", profile)
        if kind == "dictation":
            row.update({key: event.get(key) for key in ("outcome", "phase", "error", "duration_ms")})
            if event.get("result") is not None:
                row["result"] = event["result"]
            if event.get("stop_to_idle_ms") is not None:
                row["stop_to_idle_ms"] = event["stop_to_idle_ms"]
        elif kind == "model_load":
            if event.get("monotonic_ms") is not None:
                row["load_end_ms"] = event["monotonic_ms"]
            # A load logged after the audio was final kept the dictation waiting after Stop.
            row.update(cold=True, load_ms=event.get("load_ms"), load_outcome=load_outcome(event),
                       waited_for_load="finalization_ms" in row)
            if runtime_profile := event.get("runtime_profile"):
                row["model_load_profile"] = runtime_profile
        elif kind in STEP_FIELDS:
            row.update({key: event[key] for key in STEP_FIELDS[kind] if event.get(key) is not None})
            if kind == "delivery":
                row["delivery_success"] = event.get("success")
                row["delivery_outcome"] = event.get("outcome")
                add_delivery_timings(row, event)
            if kind == "audio_silence" and row["outcome"] is None and "session_kind" not in row:
                row.update(outcome="empty", phase="capture")
            if kind == "audio_finalized" and "preview_seconds" in event:
                # Kept when null too: that is a build saying no preview hinted the recording.
                row["preview_seconds"] = event["preview_seconds"]
        if event.get("success") is False:
            row["failed_steps"].append(f"{kind}: {event.get('error')}")
    for row in rows.values():
        if "decision" in row or "total_engine_ms" in row:
            row.setdefault("engine", row.get("speech_profile", "unknown"))
            if row.get("delivery_outcome") == "empty" and row["outcome"] == "delivered":
                row["outcome"] = "empty"
            if "audio_finalize_ms" in row:
                row.setdefault("finalization_ms", row["audio_finalize_ms"])
            if "ipc_and_engine_ms" in row:
                row.setdefault("request_ms", row["ipc_and_engine_ms"])
        if "load_end_ms" in row and "stop_monotonic_ms" in row:
            row["waited_for_load"] = row["load_end_ms"] > row["stop_monotonic_ms"]
            if "audio_finalize_ms" in row:
                row["load_wait_ms"] = round(max(0, row["load_end_ms"] - row["stop_monotonic_ms"]
                                                  - row["audio_finalize_ms"]), 3)
        elif row["cold"] and "process_pid" in row and "stop_to_inference_ms" not in row:
            row["waited_for_load"] = None
        elif "finalization_ms" in row and "stop_to_inference_ms" in row:
            # The wait for the inference worker once the audio was ready: on a cold dictation the
            # rest of the model load, on a warm one a millisecond or two.
            row["load_wait_ms"] = round(row["stop_to_inference_ms"] - row["finalization_ms"], 3)
        if "audio_seconds" in row:
            row.update(seconds_past_preview=seconds_past_preview(row), gap_source=gap_source(row))
    return list(rows.values())


def timings(delivered):
    return {field: distribution([row[field] for row in delivered if row.get(field) is not None])
            for field in TIMINGS}


def instant_finishes(rows):
    """How many Stops reused a finished draft, and why the others did not, also for Stops after a pause."""
    def count(stops):
        reused = [row for row in stops if row["decision"] == "speaker"]
        waited = sum(row.get("pending_ms", 0) >= WAITED_MS for row in reused)
        instant = len(reused) - waited
        return {
            "n": len(stops), "instant": instant, "share": round(instant / len(stops), 4) if stops else None,
            "waited_for_draft": waited,
            "not_instant_because": dict(Counter(row.get("draft_reuse", "unknown") for row in stops
                                                if row["decision"] != "speaker").most_common()),
        }
    stops = [row for row in rows if "decision" in row]
    return {**count(stops), f"after_a_pause_of_{PAUSE_MS}_ms": count(
        [row for row in stops if row.get("quiet_before_stop_ms", 0) >= PAUSE_MS])}


def start_summary(rows):
    """Outcomes, cancel rate and delivered timings for the dictations that did, or did not, carry a model load."""
    finished = [row for row in rows if row["outcome"]]
    canceled = sum(row["outcome"] == "canceled" for row in finished)
    return {
        "dictations": len(rows),
        "outcomes": dict(Counter(f"{row['outcome']} at {row['phase']}" for row in finished).most_common()),
        "cancel_rate": round(canceled / len(finished), 4) if finished else None,
        "delivered_timings": timings([row for row in finished if row["outcome"] == "delivered"]),
    }


def summarize(rows, events):
    finished = [row for row in rows if row["outcome"]]
    delivered = [row for row in finished if row["outcome"] == "delivered"]
    cold = [row for row in rows if row["cold"]]
    loads = [event for event in events if event["event"] == "model_load"]
    load_outcomes = Counter(load_outcome(event) for event in loads)
    return {
        "dictations": len(rows),
        "unfinished": len(rows) - len(finished),
        "delivered_rate": round(len(delivered) / len(finished), 4) if finished else None,
        "outcomes": dict(Counter(f"{row['outcome']} at {row['phase']}" for row in finished).most_common()),
        "failures": dict(Counter(row["error"] for row in finished if row["outcome"] == "failed").most_common()),
        "failed_steps": dict(Counter(step for row in rows for step in row["failed_steps"]).most_common()),
        "cold_dictations": len(cold),
        "unknown_load_wait": sum(row["waited_for_load"] is None for row in cold),
        "waited_for_load": sum(row["waited_for_load"] is True for row in cold),
        # The two readiness figures: the model was loaded when recording began, and nobody
        # waited for a load after Stop.
        "warm_start_rate": round(1 - len(cold) / len(rows), 4) if rows else None,
        "ready_at_stop_rate": round(1 - sum(row["waited_for_load"] is True for row in cold) / len(rows), 4) if rows and all(row["waited_for_load"] is not None for row in cold) else None,
        "model_unloads": dict(Counter(event.get("reason", "unknown") for event in events
                                      if event["event"] == "model_unload").most_common()),
        "cold": start_summary(cold),
        "warm": start_summary([row for row in rows if not row["cold"]]),
        "audio_seconds": distribution([row["audio_seconds"] for row in delivered if "audio_seconds" in row]),
        "delivered_timings": timings(delivered),
        "instant_finishes": instant_finishes(delivered),
        "sound_levels": {field: distribution([row[field] for row in delivered if field in row])
                         for field in SOUND_LEVELS},
        "model_loads": {"n": len(loads), "succeeded": load_outcomes["succeeded"],
                        "canceled": load_outcomes["canceled"], "failed": load_outcomes["failed"],
                        "load_ms": distribution([event["load_ms"] for event in loads
                                                 if load_outcome(event) == "succeeded" and "load_ms" in event])},
    }


def band(value, edges):
    """The half-open band between two edges that holds `value`, as a label such as `4-8 s`."""
    if value < edges[0]:
        return f"under {edges[0]} s"
    return next((f"{low}-{high} s" for low, high in zip(edges, edges[1:]) if value < high), f"{edges[-1]}+ s")


def by_gap(rows):
    """request_ms spread for each second past the last preview the recordings ended at, those with none first."""
    bins = {}
    gaps = sorted(((row["seconds_past_preview"], row["request_ms"]) for row in rows),
                  key=lambda pair: -1 if pair[0] is None else pair[0])
    for gap, request_ms in gaps:
        bins.setdefault("no preview" if gap is None else band(gap, GAP_SECONDS), []).append(request_ms)
    return {gap: distribution(values) for gap, values in bins.items()}


def previews(rows, _events):
    """request_ms of warm delivered dictations by seconds past the last preview point, pooled and per length band.

    Cold dictations are left out: the model load holds up their previews, so the schedule does not describe them.
    """
    warm = sorted((row for row in rows if row["outcome"] == "delivered" and not row["cold"]
                   and row.get("gap_source") != "unknown"
                   and "audio_seconds" in row and "request_ms" in row), key=lambda row: row["audio_seconds"])
    first, last = LENGTH_SECONDS[0], LENGTH_SECONDS[-1]
    lengths = {}
    for row in warm:
        lengths.setdefault(band(row["audio_seconds"], LENGTH_SECONDS), []).append(row)
    long_enough = [row for row in warm if row["audio_seconds"] >= first]
    # Only a build that logs preview_tokens says whether a hint was offered.
    logged = [row for row in long_enough if "preview_tokens" in row]
    offered = sum(row["preview_tokens"] > 0 for row in logged)
    return {
        "warm_delivered": len(warm),
        "gap_source": dict(Counter(row["gap_source"] for row in warm).most_common()),
        "hint_offered": {f"recordings_of_{first}_s_or_more": len(long_enough), "logged_preview_tokens": len(logged),
                         "offered": offered, "rate": round(offered / len(logged), 4) if logged else None},
        f"request_ms_{first}_to_{last}_s": by_gap([row for row in warm if first <= row["audio_seconds"] < last]),
        "request_ms_by_length": {length: by_gap(group) for length, group in lengths.items()},
    }


def tail_label(row):
    """One likely cause, read from the slowest step: a wait for the load, or what the request lacked."""
    slowest = max(TAIL_STEPS, key=lambda step: row.get(step) or 0)
    if slowest == "handoff_ms":
        return "worker handoff"
    if slowest == "load_wait_ms" and row["cold"]:
        return "cold start"
    if slowest != "request_ms" or "audio_seconds" not in row:
        return "unexplained"
    if row.get("decision"):
        return "engine " + row["decision"]
    if row.get("nemo_fast_decision"):
        return "Fast " + row["nemo_fast_decision"]
    if row["audio_seconds"] >= LENGTH_SECONDS[-1]:
        return "long recording"
    if row["seconds_past_preview"] is None or row.get("preview_tokens") == 0:
        return "no hint"
    return "late-ending" if row["seconds_past_preview"] >= LATE_SECONDS else "unexplained"


def tail(rows, _events):
    """Delivered dictations slower than the p95 stop_to_dispatch_ms, slowest first, each with one label."""
    delivered = [row for row in rows if row["outcome"] == "delivered" and row.get("stop_to_dispatch_ms") is not None]
    spread = distribution([row["stop_to_dispatch_ms"] for row in delivered])
    slow = sorted((row for row in delivered if row["stop_to_dispatch_ms"] > spread["p95"]),
                  key=lambda row: row["stop_to_dispatch_ms"], reverse=True) if spread else []
    listed = [{**{key: row.get(key) for key in TAIL_FIELDS}, "label": tail_label(row)} for row in slow]
    return {
        "stop_to_dispatch_ms": spread,
        "labels": dict(Counter(item["label"] for item in listed).most_common()),
        "dictations": listed,
    }


def automatic_paste(rows):
    dispatches = [row for row in rows
                  if row.get("delivery_target") == "frontmost_app" and row.get("delivery_success") is True
                  and row.get("delivery_outcome") in (None, "pasted")
                  and "stop_to_dispatch_ms" in row]
    times = [row["stop_to_dispatch_ms"] for row in dispatches]
    misses = sum(ms > 50 for ms in times)
    latency = distribution(times)
    return {
        "stop_to_dispatch_ms": latency,
        "within_50_ms": all(latency[k] <= 50 for k in ("p50", "p95", "p99")) if latency else None,
        "stop_to_formatted_text_ms": distribution([row["stop_to_formatted_text_ms"] for row in dispatches
                                                  if "stop_to_formatted_text_ms" in row]),
        "over_50_ms": misses,
        "share_over_50_ms": misses / len(times) if times else None,
    }


def comparison(rows, _events):
    """Aggregate the field workload without free-form errors or per-dictation details."""
    cohorts = {}
    for row in rows:
        if row["outcome"] == "delivered" and 5 <= row.get("audio_seconds", 0) <= 15:
            cohorts.setdefault(row.get("engine", "unknown"), []).append(row)
    result = {}
    for engine, typical in sorted(cohorts.items()):
        cold = [row for row in typical if row["cold"]]
        warm = [row for row in typical if not row["cold"]]
        result[engine] = {
            "delivered": len(typical),
            "waited_for_load": sum(row["waited_for_load"] is True for row in cold),
            "unknown_load_wait": sum(row["waited_for_load"] is None for row in cold),
            **{
                label: {
                    "delivered": len(cohort),
                    "delivery_targets": dict(Counter(row.get("delivery_target", "unknown") for row in cohort)),
                    "automatic_paste": automatic_paste(cohort),
                    "instant_finishes": instant_finishes(cohort),
                    "timings": {
                        field: distribution([row[field] for row in cohort if field in row])
                        for field in dict.fromkeys(("stop_to_dispatch_ms", *TAIL_STEPS, *DELIVERY_TIMINGS, *CAPTURE_TIMINGS, *STREAM_TIMINGS))
                    },
                }
                for label, cohort in (("all", typical), ("warm", warm), ("cold", cold))
            },
        }
    return result


def group_key(record, by):
    return {"all": "all", "build": record.get("build") or "no build",
            "version": record.get("version") or "no version", "day": record["ts"][:10],
            "profile": record.get("speech_profile") or "unknown"}[by]


def report(lines, by="all", since=None, until=None, view=summarize):
    events, unstamped = stamped_events(lines)
    events = [event for event in events
              if (since is None or event["ts"] >= since) and (until is None or event["ts"] < until)]
    rows = dictation_rows(events)
    excluded = {row_key(row, row["dictation"]) for row in rows if row.get("session_kind") in ("setup", "dry_run")}
    if excluded:
        rows = [row for row in rows if row_key(row, row["dictation"]) not in excluded]
        events = [ev for ev in events if row_key(ev, event_dictation_id(ev)) not in excluded]
    keys = sorted({group_key(record, by) for record in rows + events})
    if view is comparison:
        scope = COMPARISON_SCOPE
        dates = {"first_day_utc": min((event["ts"][:10] for event in events), default=None),
                 "last_day_utc": max((event["ts"][:10] for event in events), default=None)}
    else:
        scope = SCOPE if view is summarize else f"{SCOPE}; {PREVIEW_GAP}"
        dates = {"first_ts": events[0]["ts"] if events else None, "last_ts": events[-1]["ts"] if events else None}
    return {
        "scope": scope,
        "unstamped_events_skipped": unstamped,
        "non_live_sessions_excluded": len(excluded),
        **dates,
        "groups": {key: view([row for row in rows if group_key(row, by) == key],
                             [event for event in events if group_key(event, by) == key])
                   for key in keys},
    }


def trace(lines, which):
    """Every event of one dictation: an ID, `last`, or the delivered one `slowest` by stop_to_dispatch_ms."""
    events, _ = stamped_events(lines)
    rows = dictation_rows(events)
    if not rows:
        raise ValueError("no stamped dictations in the log")
    target_key = None
    if which == "last":
        target = rows[-1]
        identifier = target["dictation"]
        target_key = (target.get("build"), target.get("process_pid"), identifier)
    elif which == "slowest":
        # A delivery that failed or was canceled logs the field too, and it is not a slow dictation.
        delivered = [row for row in rows if row["outcome"] == "delivered"]
        if not delivered:
            raise ValueError("no delivered dictations in the log")
        target = max(delivered, key=lambda row: row.get("stop_to_dispatch_ms") or 0)
        identifier = target["dictation"]
        target_key = (target.get("build"), target.get("process_pid"), identifier)
    else:
        identifier = int(which)
    if target_key is not None:
        found = [event for event in events if row_key(event, event_dictation_id(event)) == target_key]
    else:
        found = [event for event in events if event_dictation_id(event) == identifier]
    if not found:
        raise ValueError(f"no events for dictation {identifier}")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path.home() / "Library/Application Support/Nemo/daemon.log")
    parser.add_argument("--by", choices=("all", "build", "version", "day", "profile"), default="all")
    parser.add_argument("--since", help="keep events at or after this UTC timestamp prefix, e.g. 2026-11-22T01:24")
    parser.add_argument("--until", help="keep events before this UTC timestamp prefix")
    parser.add_argument("--dictation", help="print one dictation's events: an ID, 'last' or 'slowest'")
    parser.add_argument("--rows", action="store_true", help="print one JSON row per dictation instead of a summary")
    parser.add_argument("--previews", action="store_true",
                        help="print warm request_ms by recording length and by seconds past the last preview point")
    parser.add_argument("--tail", action="store_true",
                        help="list each delivered dictation above the p95 stop_to_dispatch_ms with a likely cause")
    parser.add_argument("--comparison", action="store_true",
                        help="summarize delivery and request timings for 5–15 s recordings by engine and model readiness")
    parser.add_argument("--output", type=Path, help="optional new JSON report; refuses to overwrite")
    args = parser.parse_args()
    if args.comparison and (args.dictation or args.rows or args.previews or args.tail):
        parser.error("--comparison cannot be combined with --dictation, --rows, --previews, or --tail")
    with args.log.open(errors="replace") as source:
        lines = list(source)
    if args.dictation:
        result = trace(lines, args.dictation)
    elif args.rows:
        events, _ = stamped_events(lines)
        result = dictation_rows([event for event in events
                                 if (args.since is None or event["ts"] >= args.since)
                                 and (args.until is None or event["ts"] < args.until)])
        print(PREVIEW_GAP, file=sys.stderr)
    else:
        view = comparison if args.comparison else tail if args.tail else previews if args.previews else summarize
        result = report(lines, args.by, args.since, args.until, view)
    text = "\n".join(json.dumps(item) for item in result) if isinstance(result, list) else json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as destination:
            destination.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
