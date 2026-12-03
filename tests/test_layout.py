import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tickmark.layout import Layout, check_tree, safe_child


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name)
        self.source = self.parent / "system"
        self.source.mkdir()
        self.names = ("data_root", "training_root", "results_root", "analysis_root", "formal_test_root")
        self.config = {key: "../system-" + key.removesuffix("_root").replace("_", "-").upper()
                       for key in self.names}
        self.layout = Layout.from_config(self.source, self.config)

    def test_six_roots_and_no_formal_development_scope(self):
        self.assertEqual(self.layout.path("analysis", "development", "reports", "one.json"),
                         self.parent / "system-ANALYSIS" / "development" / "reports" / "one.json")
        for role, scope in (("formal", "development"), ("results", "formal"), ("source", "engineering")):
            with self.assertRaises(ValueError):
                self.layout.scope(role, scope)
        self.assertFalse(self.layout.formal.exists())
        with self.assertRaises(ValueError):
            self.layout.path("results", "development", "../system-FORMAL-TEST")
        with self.assertRaises(ValueError):
            self.layout.path("results", "development", self.layout.formal)

    def test_data_freeze_admits_only_data_domain_before_reading(self):
        self.assertEqual(self.layout.delivery_path(self.layout.data / "version-2"), self.layout.data / "version-2")
        for other in (self.source, self.layout.formal / "archive", self.layout.results):
            with self.assertRaisesRegex(ValueError, "configured data root"):
                self.layout.delivery_path(other)

    def test_rejects_swapped_or_nested_domains(self):
        config = {**self.config, "training_root":self.config["formal_test_root"],
                  "formal_test_root":self.config["training_root"]}
        with self.assertRaises(ValueError):
            Layout.from_config(self.source, config)
        for bad in (self.source, self.layout.data, self.layout.formal / "experiments"):
            with self.assertRaises(ValueError):
                Layout(self.source, self.layout.data, bad, self.layout.results, self.layout.analysis, self.layout.formal)

    def test_linked_output_rejected_without_reading_target(self):
        base = self.layout.scope("training", "engineering")
        base.mkdir(parents=True)
        self.layout.formal.mkdir()
        link = base / "models"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(self.layout.formal), str(link))
        else:
            link.symlink_to(self.layout.formal, target_is_directory=True)
        # Refusal occurs by inspecting the redirect itself, without listing its target.
        with self.assertRaises(ValueError):
            safe_child(base, "models", "run")
        with self.assertRaises(ValueError):
            check_tree(base)

    def test_status_does_not_list_formal_or_create_production_artifacts(self):
        from tickmark import pipeline
        self.layout.data.mkdir()
        self.layout.formal.mkdir()
        orig_scan = os.scandir
        def bounded_scan(path):
            if not isinstance(path, int) and Path(path).is_relative_to(self.layout.formal):
                raise AssertionError("formal test enumerated")
            return orig_scan(path)
        with patch.object(pipeline, "LAYOUT", self.layout), patch("os.scandir", side_effect=bounded_scan):
            self.assertEqual(pipeline.status()["status"], "waiting_for_data")
        self.assertFalse(self.layout.training.exists())
        self.assertFalse(self.layout.results.exists())
        self.assertFalse(self.layout.analysis.exists())
