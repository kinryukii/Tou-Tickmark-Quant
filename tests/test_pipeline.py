import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tickmark import data, pipeline
from tickmark.__main__ import main


class ReadinessTest(unittest.TestCase):
    def test_real_train_entry_without_delivery_reads_no_rows(self):
        with TemporaryDirectory() as empty:
            with patch.dict(pipeline.CONFIG, data_root=empty), patch.object(sys, "argv", ["tickmark", "train"]), \
                    patch.object(data, "_load", side_effect=AssertionError("row read during preflight")), \
                    patch.object(pipeline, "fit", side_effect=AssertionError("fit during preflight")):
                result, code = main()
            self.assertEqual(code, 2)
            self.assertEqual(result["status"], "waiting_for_data")
            self.assertFalse(any(result["delivery_tables_present"].values()))
            self.assertEqual(list(Path(empty).iterdir()), [])

    def test_real_train_rejects_synthetic_delivery(self):
        report = {"ready": True, "kind": "synthetic", "status": "manifest_ready"}
        with patch.object(data, "preflight", return_value=report), \
                patch.object(sys, "argv", ["tickmark", "train"]), \
                patch.object(pipeline, "fit", side_effect=AssertionError("misdirected fit")):
            outcome, code = main()
        self.assertEqual(code, 2)
        self.assertEqual(outcome["status"], "waiting_for_real_data")
