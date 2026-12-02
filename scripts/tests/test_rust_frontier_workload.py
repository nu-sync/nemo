import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rust_frontier_workload as frontier


class RustFrontierWorkloadTests(unittest.TestCase):
    def setUp(self):
        self.workload = frontier.read(frontier.WORKLOAD)

    @unittest.skipUnless(Path("/usr/bin/afconvert").exists(), "requires the macOS audio converter")
    def test_public_corpus_reconstructs_the_18_frozen_replay_wavs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "wavs"
            frontier.prepare(out, self.workload)
            self.assertEqual(len(list(out.glob("*.wav"))), 18)
            for case in self.workload["clips"]:
                self.assertEqual(frontier.sha256(out / (case["id"] + ".wav")), case["wav_sha256"])

    def test_fallback_and_mlx_draft_state_cannot_be_reported_as_native_eos(self):
        end = "[rust-verifier] final passes=1 ids=2\n[prefix-bank] {}"
        audio = "[rust-audio] applied rows=200 boundary_ms=15\n"
        score = {"eos": True, "native_score_ipc_ms": 17.2, "target_hidden_source": "rust"}
        def trace():
            return audio + "[rust-verifier] continuation trace " + json.dumps([score]) + "\n" + end
        self.assertEqual(frontier.decoder_routes(trace(), "rust"),
                         [{"route": "first_score", "acoustic": "rust", "native_score_ipc_ms": [17.2]}])
        with self.assertRaisesRegex(ValueError, "acoustic route"):
            frontier.decoder_routes(trace().removeprefix(audio), "rust")
        score["target_hidden_source"] = "mlx"
        with self.assertRaisesRegex(ValueError, "Rust target"):
            frontier.decoder_routes(trace(), "rust")
        with self.assertRaisesRegex(ValueError, "fallback"):
            frontier.decoder_routes(audio + "[rust-verifier] nonterminal draft; using MLX recovery\n[prefix-bank] {}",
                                    "rust")
        with self.assertRaisesRegex(ValueError, "stock"):
            frontier.decoder_routes(trace(), "stock")

    def test_each_cohort_must_beat_the_strict_paired_floor_and_both_tails_in_each_order(self):
        clips = self.workload["clips"]
        visits = {label: {c["id"]: {"stop_to_text_ms": 100 if arm == "stock" else 99.4} for c in clips}
                  for label, arm in frontier.VISITS}
        self.assertTrue(all(v["passes_both_orders"] for v in frontier.summarize(clips, visits).values()))
        for c in clips:
            if c["cohort"] == "holdout":
                visits["1-stock"][c["id"]]["stop_to_text_ms"] = 90.50004100000001
                visits["1-candidate"][c["id"]]["stop_to_text_ms"] = 90.000041
        visits["2-candidate"]["grid-582"]["stop_to_text_ms"] = 101
        result = frontier.summarize(clips, visits)
        self.assertEqual(result["holdout"]["orders"][0]["paired_saving_ms"], 0.5)
        self.assertEqual([o["passed"] for o in result["holdout"]["orders"]], [False, True])
        self.assertEqual([o["passed"] for o in result["speech_ending"]["orders"]], [True, False])

    def test_overwritten_stock_helper_is_rejected_even_when_launcher_is_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            profile = base / "profile"
            reference = base / "reference"
            model = base / "model"
            for directory in (profile, reference, model):
                directory.mkdir()
            controller, stock, rust = base / "nemo", reference / "runner.sh", profile / "run-helper.sh"
            for path in (controller, stock, rust):
                path.write_text("#!/bin/sh\n")
                path.chmod(0o755)
            index = model / "model.safetensors.index.json"
            index.write_text("{}")
            (reference / "mlx-serve.py").write_text("changed")
            frontier.write(reference / "identities.json", {
                "model": str(model), "model_index_sha256": frontier.sha256(index),
                "mlx": "0.32.4", "mlx_audio_revision": "ref", "runner": str(stock),
                "runner_sha256": frontier.sha256(stock), "launcher_sha256": frontier.sha256(stock),
            })
            frontier.write(profile / "identities.json", {
                "protocol": "NVR3", "target_hidden": "rust", "stage_timing": False, "experimental_trace": None,
                "qualified_profile_receipt": str(reference),
                "sha256": {str(p): frontier.sha256(p) for p in (controller, stock, rust)},
            })
            workload = {"model_index_sha256": frontier.sha256(index), "mlx": "0.32.4", "mlx_audio_revision": "ref",
                        "stock_sources": {"mlx-serve.py": hashlib.sha256(b"original").hexdigest()}}
            with self.assertRaisesRegex(ValueError, "stock helper differs"):
                frontier.profile_assets(profile, controller, workload)

    def test_equivalent_acoustic_copies_are_accepted_and_both_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, staged = [Path(tmp) / name for name in ("original", "staged")]
            original.mkdir()
            staged.mkdir()
            name = "encoder.bin"
            files = {name: {"sha256": hashlib.sha256(b"graph").hexdigest()}}
            wavs = {"clip": {"samples": 48_000}}
            bank = {"files": files, "wavs": wavs, "shapes": 38}
            for directory in (original, staged):
                (directory / name).write_bytes(b"graph")
                frontier.write(directory / "manifest.json", bank)
            data = json.dumps({"files": files, "wavs": list(wavs.values())},
                              sort_keys=True, separators=(",", ":")).encode()
            workload = {"acoustic_payload_sha256": hashlib.sha256(data).hexdigest()}
            frontier.check_acoustics(original, staged, workload)
            for directory in (original, staged):
                (directory / name).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "acoustic payload differs"):
                    frontier.check_acoustics(original, staged, workload)
                (directory / name).write_bytes(b"graph")
