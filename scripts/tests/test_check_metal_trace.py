import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET


SCRIPT = Path(__file__).resolve().parents[1] / "check-metal-trace.py"
spec = importlib.util.spec_from_file_location("check_metal_trace", SCRIPT)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

GPU_COLUMNS = ("start", "duration", "channel-name", "event-label", "state", "process", "gpu",
               "channel-subtitle", "cmdbuffer-id", "encoder-id")
LABEL_COLUMNS = ("timestamp", "object-id", "frame-number", "label", "object-type", "pid")
COUNTER_COLUMNS = ("start", "duration", "counter-id", "name", "value", "percent-value", "gpu")
UTILIZATION_COUNTERS = ("Neural Accelerator Utilization", "ALU Utilization", "Compute Occupancy")


def field(tag, text=None, **attributes):
    element = ET.Element(tag, attributes)
    element.text = str(text) if text is not None else None
    return element


def process(pid=7, **attributes):
    element = field("process", **attributes)
    element.append(field("pid", pid))
    return element


def gpu_row(start, duration, *, pid=7, label="Command Buffer 0:Compute Command 0", buffer=1,
            encoder=2, state="Active", subtitle="", device="M5 Max"):
    return [field("start-time", start), field("duration", duration), field("gpu-channel-name", "Compute"),
            field("formatted-label", fmt=label), field("gpu-state", state), process(pid),
            field("metal-device-name", device), field("metal-object-label", subtitle),
            field("metal-command-buffer-id", buffer), field("metal-command-buffer-id", encoder)]


def counter_row(start, duration, name, value=None, percent=None, device="M5 Max"):
    return [field("start-time", start), field("duration", duration), field("uint32", 1),
            field("gpu-counter-name", name), field("fixed-decimal", value), field("percent", percent),
            field("metal-device-name", device)]


def marker(label, *, pid=7, warmup=False):
    match = checker.LABEL.fullmatch(label)
    return {"event": "metal_expert_projection", "pid": pid, "label": label, "layer": int(match[1]),
            "projection": match[2], "run": int(match[3]), "arm": "reuse", "warmup": warmup,
            "gpu_start_s": 5.0, "gpu_end_s": 5.1, "gpu_ms": 100}


class MetalTraceCheckerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.args = SimpleNamespace(evidence=self.root, run=1, pid=None, markers=None, toc=None,
                                    gpu_intervals=None, object_labels=None, counter_info=None,
                                    counter_intervals=None, start_ns=None, end_ns=None)

    def toc(self, *pids, run=1):
        text = "".join(f'<process name="nemo-metal-verifier" pid="{pid}"/>' for pid in pids)
        (self.root / "toc.xml").write_text(
            f'<trace-toc><run number="{run}"><processes>{text}</processes><info>'
            '<value>Counter Set: Performance Limiters</value></info></run></trace-toc>'
        )

    def export(self, schema, columns, rows, *, filename=None, position=1):
        root = ET.Element("trace-query-result")
        node = ET.SubElement(root, "node", xpath=f"//trace-toc[1]/run[{position}]/data[1]/table[1]")
        descriptor = ET.SubElement(node, "schema", name=schema)
        for column in columns:
            ET.SubElement(ET.SubElement(descriptor, "col"), "mnemonic").text = column
        for row in rows:
            ET.SubElement(node, "row").extend(row)
        ET.ElementTree(root).write(self.root / (filename or f"{schema}.xml"), encoding="utf-8")

    def markers(self, *rows):
        self.args.markers = self.root / "worker.log"
        self.args.markers.write_text("[verifier] started\n" + "\n".join(map(json.dumps, rows)) + "\n")

    def run_cli(self, *arguments):
        result = subprocess.run([sys.executable, str(SCRIPT), str(self.root), *arguments],
                                capture_output=True, text=True)
        self.assertFalse(result.stderr, result.stderr)
        return result.returncode, json.loads(result.stdout)

    def test_matches_object_and_inline_labels_with_references_without_double_counting(self):
        first, second = "nemo.expert layer=3 projection=fc1 run=0", "nemo.expert layer=3 projection=fc2 run=1"
        self.toc(7)
        self.markers(marker(first), marker(second))
        first_gpu = gpu_row(100, 20, buffer=21, encoder=22)
        first_gpu[5] = process(id="42")
        nested = gpu_row(104, 12, buffer=21, encoder=22)
        nested[5] = field("process", ref="42")
        self.export("metal-gpu-intervals", GPU_COLUMNS, [
            first_gpu, nested, gpu_row(116, 15, label=f"{second}     (Verifier (7))", buffer=31, encoder=32),
            gpu_row(200, 10), gpu_row(201, 10, pid=8, label=first, buffer=21, encoder=22),
            gpu_row(0, 2000, label=first, state="Pending", buffer=21),
        ])
        self.export("metal-object-label", LABEL_COLUMNS, [
            [field("start-time", 90, id="1"), field("uint64", 21), field("uint32", 0),
             field("metal-object-label", first, id="2"), field("uint32", 10), field("uint64", 7, id="3")],
            [field("start-time", ref="1"), field("uint64", 22), field("uint32", 0),
             field("metal-object-label", ref="2"), field("uint32", 11), field("uint64", ref="3")],
            [field("start-time", 207), field("uint64", 21), field("uint32", 0),
             field("metal-object-label", second), field("uint32", 10), field("uint64", ref="3")],
        ])
        report = checker.report(self.args)
        self.assertEqual(report["worker_pid"], 7)
        self.assertEqual(report["worker_gpu_activity"]["interval_rows"], 4)
        self.assertEqual(report["worker_gpu_activity"]["active_union_ns"], 41)
        self.assertEqual(report["matched_projection_gpu_activity"]["active_union_ns"], 31)
        self.assertEqual(report["matched_projection_gpu_activity"]["interval_sum_ns"], 47)
        self.assertEqual(report["unmatched_markers"], [])
        first_match, second_match = report["matched_projections"]
        self.assertEqual(first_match["gpu_activity"]["active_union_ns"], 20)
        self.assertEqual(first_match["gpu_activity"]["interval_sum_ns"], 32)
        self.assertEqual((first_match["marker"]["arm"], second_match["projection"]), ("reuse", "fc2"))
        self.assertEqual(report["counter_window"], "projection_intervals")

    def test_counters_require_numeric_same_device_samples_within_the_selected_window(self):
        label = "nemo.expert layer=3 projection=fc1 run=0"
        self.toc(7)
        self.export("metal-gpu-intervals", GPU_COLUMNS, [gpu_row(100, 20, label=label)])
        self.export("gpu-counter-info", ("name",), [
            [field("gpu-counter-name", "ALU Utilization")],
            [field("gpu-counter-name", "Neural Accelerator Utilization")],
            [field("gpu-counter-name", "GPU Memory Read Bandwidth")],
            [field("gpu-counter-name", "RT Unit Active")],
        ], filename="gpu-counter-info-3.xml")
        first = counter_row(98, 4, "GPU Memory Read Bandwidth", value=0)
        first[3].set("id", "1")
        other_device = counter_row(101, 3, "ignored", value=15, device="Another GPU")
        other_device[3] = field("gpu-counter-name", ref="1")
        self.export("metal-gpu-counter-intervals", COUNTER_COLUMNS, [
            first, other_device, counter_row(120, 5, "GPU Memory Write Bandwidth", value=1),
            counter_row(121, 0, "ALU Utilization", percent=20),
            counter_row(101, 0, "Compute Occupancy", percent=0),
            counter_row(102, 4, "Neural Accelerator Utilization", value="nan"),
            counter_row(105, 4, "L2 Cache Read Bandwidth", value=5),
            counter_row(106, 4, "Occupancy Target", percent=100),
        ])
        report = checker.report(self.args)
        counters = report["counter_coverage"]
        self.assertEqual(counters["memory_read_bandwidth"]["status"], "observed")
        self.assertEqual(counters["memory_read_bandwidth"]["trace_samples"], 2)
        self.assertEqual(counters["memory_read_bandwidth"]["overlapping_samples"], 1)
        self.assertEqual(counters["memory_write_bandwidth"]["status"], "no_overlapping_samples")
        self.assertEqual(counters["neural_accelerator_utilization"]["status"], "unpopulated")
        self.assertEqual(counters["alu_utilization"]["status"], "no_overlapping_samples")
        self.assertEqual(counters["occupancy"]["series"], ["Compute Occupancy"])
        self.assertEqual(counters["occupancy"]["status"], "observed")
        self.assertEqual(report["counter_series"]["RT Unit Active"], 0)
        self.assertEqual(report["matched_projections"][0]["counter_overlap"], counters)

    def test_selected_counter_set_does_not_make_an_empty_export_usable(self):
        self.toc(7)
        self.export("metal-gpu-intervals", GPU_COLUMNS, [gpu_row(100, 20)])
        report = checker.report(self.args)
        self.assertEqual(report["counter_coverage"]["occupancy"]["status"], "export_missing")
        self.export("metal-gpu-counter-intervals", COUNTER_COLUMNS, [])
        code, report = self.run_cli("--require-counters")
        self.assertEqual(code, 1)
        self.assertEqual(report["counter_settings"], ["Counter Set: Performance Limiters"])
        self.assertEqual(report["counter_interval_rows"], 0)
        self.assertEqual(report["counter_coverage"]["occupancy"]["status"], "metric_missing")
        self.assertEqual(report["matched_projections"], [])
        self.assertEqual(report["counter_window"], "worker_intervals")

    def test_refuses_conflicting_or_reused_projection_labels(self):
        first, second = "nemo.expert layer=5 projection=fc1 run=0", "nemo.expert layer=5 projection=fc2 run=1"
        self.toc(7)
        self.markers(marker(first), marker(second))
        self.export("metal-gpu-intervals", GPU_COLUMNS, [
            gpu_row(100, 10, label=first, buffer=1), gpu_row(200, 10, label=first, buffer=2),
            gpu_row(300, 10, label=first, subtitle=second, buffer=3),
        ])
        report = checker.report(self.args)
        self.assertEqual(report["matched_projections"], [])
        self.assertEqual(report["ambiguous_labels"], [first])
        self.assertEqual(report["unmatched_markers"], [first, second])
        self.assertEqual(report["conflicting_interval_rows"], 1)

    def test_trace_run_and_process_identity_are_selected_explicitly(self):
        label = "nemo.expert layer=3 projection=fc1 run=0"
        self.toc(7, 8, run=5)
        self.args.run = 5
        self.export("metal-gpu-intervals", GPU_COLUMNS, [
            gpu_row(100, 50, label=label), gpu_row(100, 45, label=label, pid=8),
        ])
        report = checker.report(self.args)
        self.assertEqual(report["worker_selection"], "ambiguous")
        self.assertEqual(report["matched_projections"], [])
        self.markers(marker(label, pid=8))
        self.args.start_ns = 110
        self.args.end_ns = 120
        report = checker.report(self.args)
        self.assertEqual((report["worker_pid"], report["worker_selection"]), (8, "toc_and_markers"))
        self.assertEqual(report["matched_projections"][0]["gpu_activity"]["active_union_ns"], 10)

    def test_warmup_only_counter_samples_do_not_qualify_timed_projections(self):
        warm, timed = "nemo.expert layer=3 projection=fc1 run=0", "nemo.expert layer=3 projection=fc1 run=1"
        self.toc(7)
        self.markers(marker(warm, warmup=True), marker(timed))
        self.export("metal-gpu-intervals", GPU_COLUMNS, [
            gpu_row(100, 10, label=warm), gpu_row(200, 10, label=timed, buffer=3),
        ])
        self.export("metal-gpu-counter-intervals", COUNTER_COLUMNS,
                    [counter_row(100, 10, "ALU Utilization", percent=10)])
        report = checker.report(self.args)
        self.assertEqual(report["matched_projections"][0]["counter_overlap"]["alu_utilization"]["status"], "observed")
        self.assertEqual(report["counter_coverage"]["alu_utilization"]["status"], "no_overlapping_samples")

    def test_strict_counters_reject_write_only_worker_coverage(self):
        self.toc(7)
        self.export("metal-gpu-intervals", GPU_COLUMNS, [gpu_row(100, 10)])
        samples = [counter_row(100, 10, name, value=10) for name in UTILIZATION_COUNTERS]
        samples.append(counter_row(100, 10, "GPU Memory Write Bandwidth", value=10))
        self.export("metal-gpu-counter-intervals", COUNTER_COLUMNS, samples)
        code, report = self.run_cli("--require-counters")
        self.assertEqual(code, 1)
        self.assertEqual(report["counter_window"], "worker_intervals")
        self.assertEqual(report["counter_coverage"]["memory_write_bandwidth"]["status"], "observed")
        samples.append(counter_row(100, 10, "GPU Memory Read Bandwidth", value=10))
        self.export("metal-gpu-counter-intervals", COUNTER_COLUMNS, samples)
        code, _ = self.run_cli("--require-counters")
        self.assertEqual(code, 0)

    def test_strict_counters_require_each_retained_projection_window(self):
        first = "nemo.expert layer=3 projection=fc1 run=0"
        second = "nemo.expert layer=3 projection=fc2 run=1"
        warm = "nemo.expert layer=3 projection=fc2 run=2"
        self.toc(7)
        self.markers(marker(first), marker(second), marker(warm, warmup=True))
        self.export("metal-gpu-intervals", GPU_COLUMNS, [
            gpu_row(100, 10, label=first), gpu_row(200, 10, label=second, buffer=3),
            gpu_row(300, 10, label=warm, buffer=4),
        ])
        samples = [counter_row(time, 10, name, value=10)
                   for time in (100, 200) for name in UTILIZATION_COUNTERS]
        samples.append(counter_row(100, 10, "GPU Memory Read Bandwidth", value=10))
        self.export("metal-gpu-counter-intervals", COUNTER_COLUMNS, samples)
        flags = ("--require-counters", "--markers", str(self.args.markers))
        code, report = self.run_cli(*flags)
        self.assertEqual(code, 1)
        self.assertEqual(report["counter_coverage"]["memory_read_bandwidth"]["status"], "observed")
        self.assertEqual(report["matched_projections"][1]["counter_overlap"]["memory_read_bandwidth"]["status"],
                         "no_overlapping_samples")
        samples.append(counter_row(200, 10, "GPU Memory Bandwidth", value=10))
        self.export("metal-gpu-counter-intervals", COUNTER_COLUMNS, samples)
        code, _ = self.run_cli(*flags)
        self.assertEqual(code, 0)

    def test_strict_projections_require_all_markers_to_match_the_selected_pid(self):
        first, second = "nemo.expert layer=3 projection=fc1 run=0", "nemo.expert layer=3 projection=fc2 run=1"
        self.toc(7)
        self.export("metal-gpu-intervals", GPU_COLUMNS, [
            gpu_row(100, 10, label=first), gpu_row(200, 10, label=second, buffer=3),
        ])
        self.markers(marker(first, pid=8), marker(second, pid=8))
        base_flags = ("--require-projections", "--pid", "7")
        marker_flags = (*base_flags, "--markers", str(self.args.markers))
        code, report = self.run_cli(*marker_flags)
        self.assertEqual(code, 1)
        self.assertEqual(report["labels_without_markers"], [first, second])
        self.markers(marker(first), marker(second, pid=8))
        code, report = self.run_cli(*marker_flags)
        self.assertEqual(code, 1)
        self.assertEqual(report["labels_without_markers"], [second])
        self.markers(marker(first), marker(second))
        code, _ = self.run_cli(*marker_flags)
        self.assertEqual(code, 0)
        code, _ = self.run_cli(*base_flags)
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
