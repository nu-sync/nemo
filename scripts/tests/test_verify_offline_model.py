import contextlib
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import patch
import urllib.error

PATH = Path(__file__).parents[1] / "verify-offline-model.py"
SPEC = importlib.util.spec_from_file_location("nemo_verify_offline_model", PATH)
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)


class FetchTests(unittest.TestCase):
    def fetch(self, *answers):
        with (patch.object(verifier.urllib.request, "urlopen", side_effect=answers) as urlopen,
              patch.object(verifier.time, "sleep"), contextlib.redirect_stderr(io.StringIO())):
            try:
                return verifier.fetch("https://example.test/tool.jar", attempts=3)
            finally:
                self.calls = urlopen.call_count

    def test_a_brief_outage_is_retried(self):
        self.assertEqual(self.fetch(urllib.error.URLError("reset"), TimeoutError(), io.BytesIO(b"jar")), b"jar")
        self.assertEqual(self.calls, 3)

    def test_a_lasting_outage_is_reported(self):
        with self.assertRaises(urllib.error.URLError):
            self.fetch(*[urllib.error.URLError("down")] * 3)
        self.assertEqual(self.calls, 3)


if __name__ == "__main__":
    unittest.main()
