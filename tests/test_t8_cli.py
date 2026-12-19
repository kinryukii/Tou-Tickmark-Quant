"""T8 public command checks that require no market observations."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tickmark import __main__ as cli, layout, methods, pipeline, registry, storage, t8_data


class T8PublicCommands(unittest.TestCase):
    def test_registry_and_cutoff_blocked_entry(self):
        from contextlib import redirect_stdout
        spec = registry.describe("T8_ACTION_V3")
        self.assertEqual(spec["methods"], {"ridge": methods.PARAMS["ridge"]})
        self.assertEqual(spec["features"], list(t8_data.FEATURES))
        self.assertEqual(spec["feature_inputs"][:2], ["daily", "one_minute"])
        # All roots are isolated siblings and this test supplies no observations.
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base = Path(tmp)
            project = layout.Layout(*(base / name for name in (
                "source", "data", "training", "results", "analysis", "formal")))
            with patch.object(pipeline, "LAYOUT", project), patch.object(
                    t8_data, "iter_t8", side_effect=AssertionError("read rows before admission")):
                for action in ("status", "train"):
                    with patch("sys.argv", ["tickmark", action, "--target", "T8_ACTION_V3"]):
                        result, code = cli.main()
                    self.assertEqual(code, 0 if action == "status" else 2)
                    self.assertFalse(result["ready"])
                self.assertFalse(project.formal.exists())
                self.assertFalse(project.results.exists())
                blocked = storage.read(project.path("training", "development", "t8", "last_preflight.json"))
                self.assertEqual(blocked["fit_count"], 0)
                self.assertEqual(blocked["observation_rows_read"], 0)
                self.assertFalse(blocked["real_training_started"])

    def test_synthetic_delivery_is_rejected_at_real_entry(self):
        state = {"ready": True, "kind": "synthetic", "cutoff": "2026-01-01"}
        with patch.object(t8_data, "preflight", return_value=state), patch(
                "sys.argv", ["tickmark", "status", "--target", "T8_ACTION_V3"]):
            result, _ = cli.main()
        self.assertFalse(result["ready"])
        self.assertEqual(result["status"], "wrong_delivery_kind")