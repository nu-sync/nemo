#!/usr/bin/env python3
"""Check exported Instruments XML for verifier projection and counter coverage."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


LABEL = re.compile(r"nemo\.expert layer=(\d+) projection=(fc[12]) run=(\d+)(?![\w=])")
COUNTER_GROUPS = (
    "memory_read_bandwidth", "memory_write_bandwidth", "memory_bandwidth",
    "neural_accelerator_utilization", "alu_utilization", "occupancy",
)


class TraceTable:
    """An xctrace export node, including its table-local dictionary of values."""

    def __init__(self, node):
        self.columns = [column.findtext("mnemonic") for column in node.findall("schema/col")]
        self.rows = node.findall("row")
        self.values = {item.attrib["id"]: item for item in node.iter() if "id" in item.attrib}

    def resolve(self, element):
        if element is not None and "ref" in element.attrib:
            ref = element.attrib["ref"]
            if ref not in self.values:
                raise ValueError(f"unresolved xctrace value reference {ref!r}")
            element = self.values[ref]
        return element

    def items(self):
        for row in self.rows:
            yield dict(zip(self.columns, row, strict=True))

    def string(self, item):
        item = self.resolve(item)
        if item is None or item.tag == "sentinel":
            return None
        return item.text or item.get("fmt")

    def integer(self, item):
        item = self.resolve(item)
        if item is None or item.tag == "sentinel" or item.text is None:
            return None
        return int(item.text)

    def pid(self, item):
        item = self.resolve(item)
        return None if item is None else self.integer(item.find("pid"))


def read_tables(path, schema, run_position):
    root = ET.parse(path).getroot()
    result = []
    for node in root.findall("node"):
        descriptor = node.find("schema")
        if descriptor is None or descriptor.get("name") != schema:
            continue
        match = re.search(r"/run\[(\d+)\]", node.get("xpath", ""))
        if match is None or int(match[1]) == run_position:
            result.append(TraceTable(node))
    if not result:
        raise ValueError(f"{path} has no {schema} table for trace run position {run_position}")
    return result


def read_toc(path, run):
    if path is None:
        return set(), [], run
    runs = ET.parse(path).getroot().findall("run")
    position, selected = next(((position, item) for position, item in enumerate(runs, 1)
                               if item.get("number") == str(run)), (None, None))
    if position is None:
        raise ValueError(f"{path} has no run {run}")
    pids = {int(item.attrib["pid"]) for item in selected.findall(".//process")
            if item.get("name") == "nemo-metal-verifier" and "pid" in item.attrib}
    settings = sorted({item.text.strip() for item in selected.iter("value")
                       if item.text and item.text.strip().startswith("Counter Set:")})
    return pids, settings, position


def read_markers(path):
    by_pid = defaultdict(dict)
    if path is None:
        return by_pid
    with path.open() as lines:
        for line_no, line in enumerate(lines, 1):
            if not line.lstrip().startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                if "metal_expert_projection" in line:
                    raise ValueError(f"invalid projection marker at {path}:{line_no}") from None
                continue
            if event.get("event") != "metal_expert_projection":
                continue
            label = event.get("label")
            match = LABEL.fullmatch(label) if isinstance(label, str) else None
            pid = event.get("pid")
            if (match is None or type(pid) is not int or pid <= 0
                    or type(event.get("layer")) is not int or type(event.get("run")) is not int
                    or (int(match[1]), match[2], int(match[3]))
                    != (event.get("layer"), event.get("projection"), event.get("run"))):
                raise ValueError(f"inconsistent projection marker at {path}:{line_no}")
            label = match[0]
            if label in by_pid[pid]:
                raise ValueError(f"duplicate projection marker at {path}:{line_no}: {label}")
            by_pid[pid][label] = event
    return by_pid


def select_pid(explicit, toc_pids, marker_pids):
    if explicit is not None:
        return explicit, "explicit"
    candidates = toc_pids & marker_pids if toc_pids and marker_pids else toc_pids | marker_pids
    if len(candidates) != 1:
        return None, "ambiguous" if toc_pids or marker_pids else "unavailable"
    return next(iter(candidates)), "toc_and_markers" if toc_pids and marker_pids else (
        "toc" if toc_pids else "markers"
    )


class ObjectLabels:
    """Resolve a Metal object label at the start of an interval for one PID."""

    def __init__(self, tables, pid):
        versions = defaultdict(lambda: defaultdict(set))
        for table in tables:
            for row in table.items():
                if table.integer(row.get("pid")) != pid:
                    continue
                obj = table.integer(row.get("object-id"))
                time = table.integer(row.get("timestamp"))
                if obj and time is not None:
                    versions[obj][time].add(table.string(row.get("label")))
        self.versions = {obj: (sorted(history), history) for obj, history in versions.items()}

    def lookup(self, obj, start):
        version = self.versions.get(obj)
        if version is None:
            return set()
        times, history = version
        index = bisect_right(times, start) - 1
        return history[times[index]] if index >= 0 else set()


@dataclass(frozen=True)
class Interval:
    start: int
    end: int
    device: str | None
    buffer: int | None = None


def merge_ranges(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def activity(intervals):
    union = merge_ranges((row.start, row.end) for row in intervals)
    return {
        "interval_rows": len(intervals),
        "interval_sum_ns": sum(row.end - row.start for row in intervals),
        "active_union_ns": sum(end - start for start, end in union),
        "first_start_ns": union[0][0] if union else None,
        "last_end_ns": union[-1][1] if union else None,
    }


def projection_intervals(tables, pid, objects, start_ns, end_ns):
    worker, labeled = [], defaultdict(list)
    conflicting_rows = 0
    for table in tables:
        for row in table.items():
            if (table.pid(row.get("process")) != pid
                    or table.string(row.get("channel-name")) != "Compute"
                    or table.string(row.get("state")) != "Active"):
                continue
            start = table.integer(row.get("start"))
            duration = table.integer(row.get("duration"))
            if start is None or duration is None or duration <= 0:
                continue
            stop = start + duration
            left = start if start_ns is None else max(start, start_ns)
            right = stop if end_ns is None else min(stop, end_ns)
            if right <= left:
                continue
            buffer = table.integer(row.get("cmdbuffer-id"))
            encoder = table.integer(row.get("encoder-id"))
            interval = Interval(left, right, table.string(row.get("gpu")), buffer)
            worker.append(interval)
            names = {table.string(row.get(field)) for field in ("event-label", "channel-subtitle")}
            ambiguous_objects = False
            for obj in {buffer, encoder} - {None, 0}:
                values = objects.lookup(obj, start)
                names.update(values)
                ambiguous_objects |= len(values) > 1
            labels = {match[0] for name in names if name for match in LABEL.finditer(name)}
            if len(labels) > 1 or (labels and ambiguous_objects):
                conflicting_rows += 1
            elif labels:
                labeled[next(iter(labels))].append(interval)
    return worker, labeled, conflicting_rows


def counter_group(name):
    words = set(re.findall(r"[a-z0-9]+", name.lower()))
    if "bandwidth" in words and not words & {"cache", "l1", "l2", "slc", "llc"} and (
            words & {"dram", "memory", "external"} or {"gpu", "read"} <= words or {"gpu", "write"} <= words):
        if "read" in words and "write" not in words:
            return "memory_read_bandwidth"
        if "write" in words and "read" not in words:
            return "memory_write_bandwidth"
        return "memory_bandwidth"
    if "utilization" in words and "limiter" not in words:
        if {"neural", "accelerator"} <= words:
            return "neural_accelerator_utilization"
        if "alu" in words:
            return "alu_utilization"
    if "occupancy" in words and not words & {"target", "theoretical", "limiter", "influence"}:
        return "occupancy"
    return None


def numeric(text):
    try:
        return text is not None and Decimal(text).is_finite()
    except InvalidOperation:
        return False


def read_counters(metadata, intervals):
    names, samples = set(), defaultdict(list)
    for table in metadata:
        names.update(name for row in table.items() if (name := table.string(row.get("name"))))
    for table in intervals:
        for row in table.items():
            name = table.string(row.get("name"))
            if not name:
                continue
            names.add(name)
            start = table.integer(row.get("start"))
            duration = table.integer(row.get("duration"))
            if (start is not None and duration is not None and duration >= 0
                    and any(numeric(table.string(row.get(key))) for key in ("value", "percent-value"))):
                samples[name].append(Interval(start, start + duration, table.string(row.get("gpu"))))
    return names, samples


def counter_windows(intervals):
    by_device = defaultdict(list)
    for interval in intervals:
        by_device[interval.device].append((interval.start, interval.end))
    # Device identity is required when either side has that identity.
    return {device: ([end for _, end in merged], merged)
            for device, items in by_device.items() if (merged := merge_ranges(items))}


def overlaps(sample, windows):
    if sample.device is None or sample.device not in windows:
        return False
    ends, ranges = windows[sample.device]
    index = bisect_right(ends, sample.start)
    if index == len(ranges):
        return False
    left = ranges[index][0]
    return left <= sample.start if sample.start == sample.end else left < sample.end


def counter_coverage(names, samples, intervals, exported):
    windows = counter_windows(intervals)
    result = {}
    for group in COUNTER_GROUPS:
        series = sorted(name for name in names if counter_group(name) == group)
        trace_rows = sum(len(samples[name]) for name in series)
        window_rows = sum(overlaps(sample, windows) for name in series for sample in samples[name])
        if not exported:
            status = "export_missing"
        elif not series:
            status = "metric_missing"
        elif trace_rows == 0:
            status = "unpopulated"
        elif not windows:
            status = "no_gpu_window"
        elif not window_rows:
            status = "no_overlapping_samples"
        else:
            status = "observed"
        result[group] = {"status": status, "series": series, "trace_samples": trace_rows,
                         "overlapping_samples": window_rows}
    return result


def has_required_counters(coverage):
    observed = {group for group, result in coverage.items() if result["status"] == "observed"}
    arithmetic_and_occupancy = {"neural_accelerator_utilization", "alu_utilization", "occupancy"}
    return bool(observed & {"memory_read_bandwidth", "memory_bandwidth"}) and arithmetic_and_occupancy <= observed


def retained_projection(marker):
    return marker is None or marker.get("warmup") is not True


def optional_export(directory, explicit, filename):
    if explicit is not None:
        return explicit
    candidate = directory / filename
    return candidate if candidate.is_file() else None


def report(args):
    source = args.evidence
    toc = optional_export(source, args.toc, "toc.xml")
    timeline = optional_export(source, args.gpu_intervals, "metal-gpu-intervals.xml")
    label_path = optional_export(source, args.object_labels, "metal-object-label.xml")
    counter_path = optional_export(source, args.counter_intervals, "metal-gpu-counter-intervals.xml")
    counter_info = args.counter_info if args.counter_info is not None else sorted(source.glob("gpu-counter-info*.xml"))
    toc_pids, settings, run_position = read_toc(toc, args.run)
    markers = read_markers(args.markers)
    pid, selection = select_pid(args.pid, toc_pids, set(markers))
    gpu_tables = read_tables(timeline, "metal-gpu-intervals", run_position) if timeline else []
    label_tables = read_tables(label_path, "metal-object-label", run_position) if label_path else []
    if pid is None:
        worker, labeled, conflicting = [], {}, 0
    else:
        objects = ObjectLabels(label_tables, pid)
        worker, labeled, conflicting = projection_intervals(gpu_tables, pid, objects, args.start_ns, args.end_ns)
    metadata = [table for path in counter_info for table in read_tables(path, "gpu-counter-info", run_position)]
    counter_tables = read_tables(counter_path, "metal-gpu-counter-intervals", run_position) if counter_path else []
    names, samples = read_counters(metadata, counter_tables)
    matched = []
    ambiguous = []
    labeled_samples = []
    expected = markers.get(pid, {})
    for label, rows in sorted(labeled.items()):
        if len({row.buffer for row in rows} - {None, 0}) > 1:
            ambiguous.append(label)
            continue
        match = LABEL.fullmatch(label)
        marker = expected.get(label)
        if retained_projection(marker):
            labeled_samples.extend(rows)
        matched.append({"label": label, "layer": int(match[1]), "projection": match[2],
                        "run": int(match[3]), "gpu_activity": activity(rows), "marker": marker,
                        "counter_overlap": counter_coverage(names, samples, rows, counter_path is not None)})
    matched_labels = {item["label"] for item in matched}
    unmatched = sorted(expected.keys() - matched_labels)
    labels_without_markers = sorted(matched_labels - expected.keys()) if args.markers is not None else []
    if labeled_samples:
        window_kind, windows = "projection_intervals", labeled_samples
    elif worker and not matched:
        window_kind, windows = "worker_intervals", worker
    else:
        window_kind, windows = "unavailable", []
    return {
        "trace_run": args.run,
        "worker_pid": pid,
        "worker_selection": selection,
        "toc_worker_pids": sorted(toc_pids),
        "marker_worker_pids": sorted(markers),
        "gpu_interval_export": str(timeline) if timeline else None,
        "object_label_export": str(label_path) if label_path else None,
        "timeline_interval_rows": sum(len(table.rows) for table in gpu_tables),
        "worker_gpu_activity": activity(worker),
        "matched_projection_gpu_activity": activity(
            [row for label in matched_labels for row in labeled[label]]
        ),
        "matched_projections": matched,
        "unmatched_markers": unmatched,
        "labels_without_markers": labels_without_markers,
        "ambiguous_labels": ambiguous,
        "conflicting_interval_rows": conflicting,
        "counter_settings": settings,
        "counter_metadata_exports": [str(path) for path in counter_info],
        "counter_interval_export": str(counter_path) if counter_path else None,
        "counter_interval_rows": sum(len(table.rows) for table in counter_tables),
        "counter_series": {name: len(samples[name]) for name in sorted(names)},
        "counter_window": window_kind,
        "counter_scope": "device-wide samples by temporal overlap",
        "counter_coverage": counter_coverage(names, samples, windows, counter_path is not None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="directory of xctrace XML exports")
    parser.add_argument("--run", type=int, default=1, help="xctrace run number (default: 1)")
    parser.add_argument("--pid", type=int, help="verifier PID when the TOC or markers are ambiguous")
    parser.add_argument("--markers", type=Path, help="verifier stderr with projection JSONL markers")
    parser.add_argument("--start-ns", type=int, help="inclusive trace window start in relative nanoseconds")
    parser.add_argument("--end-ns", type=int, help="exclusive trace window end in relative nanoseconds")
    parser.add_argument("--toc", type=Path)
    parser.add_argument("--gpu-intervals", type=Path)
    parser.add_argument("--object-labels", type=Path)
    parser.add_argument("--counter-info", type=Path, action="append")
    parser.add_argument("--counter-intervals", type=Path)
    parser.add_argument("--require-projections", action="store_true",
                        help="require unambiguous projection labels and matching markers when supplied")
    parser.add_argument("--require-counters", action="store_true",
                        help="require read bandwidth, accelerator and ALU utilization, and occupancy "
                             "in every retained projection or the unlabeled worker window")
    args = parser.parse_args()
    if not args.evidence.is_dir():
        parser.error("evidence must be a directory")
    if args.run < 1 or (args.pid is not None and args.pid < 1):
        parser.error("run and PID must be positive")
    if (args.start_ns is not None and args.start_ns < 0
            or args.end_ns is not None and (args.end_ns <= 0 or (
                args.start_ns is not None and args.end_ns <= args.start_ns))):
        parser.error("trace window must have a positive length and nonnegative start")
    try:
        results = report(args)
    except (OSError, ET.ParseError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(results, indent=2))
    projections = results["matched_projections"]
    if args.require_projections and (not projections or results["unmatched_markers"]
                                     or results["labels_without_markers"] or results["ambiguous_labels"]
                                     or results["conflicting_interval_rows"]):
        return 1
    if args.require_counters:
        windows = ([item["counter_overlap"] for item in projections if retained_projection(item["marker"])]
                   if projections else [results["counter_coverage"]])
        if not windows or not all(map(has_required_counters, windows)):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
