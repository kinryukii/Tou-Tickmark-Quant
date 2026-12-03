import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tickmark import data, fixture, pipeline, storage
from tickmark.__main__ import main
from tickmark.layout import Layout


class ReadinessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.layout = Layout(**{role: self.tmp / role for role in
                                ("source", "data", "training", "results", "analysis", "formal")})
        self.enterContext(patch.object(pipeline, "LAYOUT", self.layout))

    def test_real_train_entry_without_delivery_reads_no_rows(self):
        with patch.object(sys, "argv", ["tickmark", "train"]), \
                patch.object(data, "_load", side_effect=AssertionError("row read during preflight")), \
                patch.object(pipeline, "fit", side_effect=AssertionError("fit during preflight")):
            result, code = main()
        self.assertEqual(code, 2)
        self.assertEqual(result["status"], "waiting_for_data")
        self.assertFalse(any(result["delivery_tables_present"].values()))
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_formal_root_is_rejected_before_data_preflight(self):
        with patch.object(data, "preflight", side_effect=AssertionError("formal test was inspected")):
            for scope in ("engineering", "development", "formal"):
                with self.subTest(scope=scope), self.assertRaises(ValueError):
                    pipeline.fit(scope, self.layout.formal, None)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_evaluation_rejects_saved_reference_from_another_scope(self):
        ref = self.layout.path("training", "engineering", "last_fit.json")
        storage.atomic_write(ref, {"scope": "development"})
        with patch.object(sys, "argv", ["tickmark", "evaluate", "--scope", "engineering"]), \
                patch.object(pipeline, "evaluate", side_effect=AssertionError("cross-scope evaluation")), \
                self.assertRaisesRegex(ValueError, "another scope"):
            main()

    def test_acceptance_rejects_an_incomplete_published_fixture(self):
        version = storage.file_hash(fixture.__file__)[:16]
        root = self.layout.path("training", "engineering", "fixtures", version)
        root.mkdir(parents=True)
        with patch.object(sys, "argv", ["tickmark", "acceptance"]), \
                patch.object(pipeline, "fit", side_effect=AssertionError("fit on partial fixture")), \
                self.assertRaisesRegex(ValueError, "missing its delivery manifest"):
            main()
        self.assertEqual(list(root.iterdir()), [])
        self.assertFalse(self.layout.results.exists())

    def test_real_train_rejects_synthetic_delivery(self):
        report = {"ready": True, "kind": "synthetic", "status": "manifest_ready"}
        with patch.object(data, "preflight", return_value=report), \
                patch.object(sys, "argv", ["tickmark", "train"]), \
                patch.object(pipeline, "fit", side_effect=AssertionError("misdirected fit")):
            outcome, code = main()
        self.assertEqual(code, 2)
        self.assertEqual(outcome["status"], "waiting_for_real_data")
