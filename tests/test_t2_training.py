"""Exercise T2 training and artifact reuse with isolated synthetic data."""
import math
import sys
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import joblib
from sklearn.linear_model import Ridge

from tickmark import __main__ as cli
from tickmark import data, storage, t1_samples, t2_samples, t2_training
from tickmark.layout import Layout
from tickmark.resources import JobMeter
from test_t2_samples import write_t2_fixture


class T2TrainingTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        roles = ("source", "data", "training", "results", "analysis", "formal")
        self.project = Layout(*(base / role for role in roles))
        self.project.data.mkdir()
        self.config = dict(development_end_exclusive="2026-01-01", first_train_dates=4, fold_dates=5)

    def test_dual_frequency_fit_and_zero_increment_rerun(self):
        root = self.project.path("training", "engineering", "fixtures", "t2")
        write_t2_fixture(root, decision_days=22)
        meter = JobMeter()
        result, code = t2_training.train(self.project, "engineering", self.config, meter)
        self.assertEqual(code, 0)
        self.assertEqual(result["target"], "T2")
        self.assertGreater(result["fit_count"], 0)
        self.assertEqual(result["final_fit_count"], 1)
        self.assertTrue(result["coverage"])
        self.assertTrue(result["scores"])

        names = result["feature_names"]
        self.assertIn("relative_return_20", names)
        self.assertIn("member_last30_return", names)
        self.assertIn("minute_member_coverage", names)
        path = Path(result["model"])
        self.assertTrue(path.is_relative_to(self.project.scope("training", "engineering")))
        model = joblib.load(path)
        self.assertEqual(model.n_features_in_, len(names))
        prediction = model.predict([[0.0] * len(names)])
        self.assertTrue(math.isfinite(prediction[0]))

        with patch.object(Ridge, "fit", side_effect=AssertionError("A rerun fitted Ridge again")):
            repeated, code = t2_training.train(self.project, "engineering", self.config, meter)
        self.assertEqual(code, 0)
        self.assertEqual(repeated["fit_count"], 0)
        self.assertEqual(repeated["final_fit_count"], 0)
        self.assertEqual(repeated["model"], result["model"])
        self.assertEqual(repeated["scores"], result["scores"])

    def test_late_sector_hierarchy_refused_before_fit(self):
        root = self.project.path("training", "engineering", "fixtures", "t2")
        write_t2_fixture(root, decision_days=2)
        last = date.fromisoformat(storage.read(root / data.MANIFEST)["last_decision"])
        hierarchy = storage.read(root / t2_samples.HIERARCHY)
        hierarchy["published_at"] = f"{last + timedelta(days=1)}T00:00:00+00:00"
        storage.write(root / t2_samples.HIERARCHY, hierarchy)
        with patch.object(Ridge, "fit", side_effect=AssertionError("Late hierarchy reached fit")):
            result, code = t2_training.train(self.project, "engineering", self.config, JobMeter())
        self.assertEqual(code, 2)
        self.assertFalse(result["ready"])
        self.assertTrue(result["missing"])
        self.assertFalse(list(self.project.training.rglob("*.joblib")))

    def test_cli_refuses_empty_real_delivery_before_fit(self):
        with patch.object(cli.pipeline, "LAYOUT", self.project), \
             patch.object(cli.pipeline, "CONFIG", self.config), \
             patch.object(sys, "argv", ["tickmark", "train", "--target", "T2"]), \
             patch.object(Ridge, "fit", side_effect=AssertionError("Unadmitted delivery reached fit")):
            result, code = cli.main()
        self.assertEqual(code, 2)
        self.assertEqual(result["target"], "T2")
        self.assertFalse(result["ready"])
        self.assertTrue({data.MANIFEST, t1_samples.T1_MINUTES, t2_samples.HIERARCHY} <= set(result["missing"]))
        self.assertFalse(list(self.project.training.rglob("*.joblib")))
