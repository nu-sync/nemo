"""Cold loader ordering, fallback and checkpoint errors without a device or model."""
import importlib.util
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[1] / "mlx-serve.py"
spec = importlib.util.spec_from_file_location("nemo_cold_serve", SCRIPT)
serve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve)


class TokenizerModel:
    def __init__(self, hook):
        self.hook = hook
        self.arrays = [object()]
        self.training = True

    def parameters(self):
        return self.arrays

    def eval(self):
        self.training = False

    @classmethod
    def post_load_hook(cls, model, path):
        return model.hook(model, path)


class ColdLoaderTests(unittest.TestCase):
    def test_official_hook_runs_during_weight_evaluation_and_finishes_before_ready(self):
        started, weights_done = threading.Event(), threading.Event()
        tokenizer = object()

        def post_load(model, path):
            self.assertFalse(model.training)
            self.assertEqual(path, Path("/local/model"))
            started.set()
            self.assertTrue(weights_done.wait(3))
            return tokenizer

        model = TokenizerModel(post_load)

        def evaluate(arrays):
            self.assertIs(arrays, model.arrays)
            try:
                self.assertTrue(started.wait(3))
            finally:
                weights_done.set()

        self.assertIs(serve.finish_nemotron_load(model, Path("/local/model"), evaluate), tokenizer)

    def test_ordinary_readiness_leaves_timestamp_weights_attached_for_alignment(self):
        class TimestampModel(TokenizerModel):
            def parameters(self):
                return {"llm": self.arrays, "ctc_timestamp": self.ctc_timestamp}

        model = TimestampModel(lambda loaded, path: loaded)
        model.ctc_timestamp = {"decoder": object()}
        original = model.ctc_timestamp
        evaluate = Mock()
        self.assertIs(serve.finish_nemotron_load(model, Path("/local/model"), evaluate), model)
        evaluate.assert_called_once_with({"llm": model.arrays})
        self.assertIs(model.parameters()["ctc_timestamp"], original)

    def test_weight_and_tokenizer_exceptions_retain_stock_precedence(self):
        model = TokenizerModel(Mock(side_effect=ValueError("invalid audio token")))
        evaluate = Mock(side_effect=OSError("bad checkpoint"))
        with self.assertRaisesRegex(OSError, "bad checkpoint"):
            serve.finish_nemotron_load(model, Path("/local/model"), evaluate)
        with self.assertRaisesRegex(ValueError, "invalid audio token"):
            serve.finish_nemotron_load(model, Path("/local/model"), Mock())
        self.assertEqual(model.hook.call_count, 2)

    def test_serial_fallback_finishes_the_same_hook_once(self):
        order = []
        model = TokenizerModel(lambda model, path: order.append("tokenizers") or model)
        with patch("concurrent.futures.ThreadPoolExecutor.submit", side_effect=RuntimeError("no thread")):
            result = serve.finish_nemotron_load(model, Path("/local/model"), lambda arrays: order.append("weights"))
        self.assertIs(result, model)
        self.assertEqual(order, ["weights", "tokenizers"])

    def test_unrecognized_checkpoint_uses_the_standard_strict_local_loader(self):
        utils = types.ModuleType("mlx_audio.utils")
        utils.load_config = Mock(return_value={"model_type": "other"})
        default = Mock(return_value=object())
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules, {"mlx_audio.utils": utils}):
            result = serve.load_local_model(root, default)
        self.assertIs(result, default.return_value)
        utils.load_config.assert_called_once_with(Path(root))
        default.assert_called_once_with(Path(root), strict=True)

    def test_known_checkpoint_uses_upstream_strict_transforms_before_the_hook(self):
        names = ["mlx", "mlx.core", "mlx_audio.utils", "mlx_audio.quantization.modelopt",
                 "mlx_audio.stt.models.nemotron_transcribe"]
        modules = {name: types.ModuleType(name) for name in names}
        utils, modelopt, speech = (modules[k] for k in names[2:])
        modules["mlx"].core = modules["mlx.core"]
        cfg = {"model_type": "nemo_speechlm", "architectures": ["Nemotron3_5TranscribeForConditionalGeneration"]}
        model = Mock()
        speech.ModelConfig = types.SimpleNamespace(from_dict=Mock(return_value="config"))
        speech.Model = Mock(return_value=model)
        utils.load_config = Mock(return_value=cfg)
        utils.load_weights = Mock(return_value={"source": 1})
        modelopt.prepare_modelopt_weights = Mock(return_value={"converted": 2})
        model.sanitize.return_value = {"stored": 3}
        utils.apply_quantization = Mock()
        modules["mlx.core"].eval = Mock()
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules, modules), \
                patch.object(serve, "finish_nemotron_load", return_value=model) as finish:
            path = Path(root)
            self.assertIs(serve.load_local_model(path, Mock(side_effect=AssertionError)), model)
        self.assertEqual(cfg["model_path"], str(path))
        speech.Model.assert_called_once_with("config")
        modelopt.prepare_modelopt_weights.assert_called_once_with({"source": 1}, cfg, path)
        model.sanitize.assert_called_once_with({"converted": 2})
        utils.apply_quantization.assert_called_once_with(model, cfg, {"stored": 3}, model.model_quant_predicate)
        model.load_weights.assert_called_once_with([("stored", 3)], strict=True)
        finish.assert_called_once_with(model, path, modules["mlx.core"].eval)


if __name__ == "__main__":
    unittest.main()
