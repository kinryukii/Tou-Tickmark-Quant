"""T6-only coverage for tail identity, pinned forecasts, scores and final-model reuse."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tickmark import storage, t6_samples
from tickmark.t6_fit import _Score, fit_t6, load_t6_model, shared_panels


def sample_panel():
    rows = []
    start = datetime(2025, 1, 2, 21, 5, tzinfo=timezone.utc)
    for day in range(32):
        decision = start + timedelta(days=day)
        end = decision + timedelta(days=5)
        for asset in ("A", "B"):
            missing = asset == "B" and day == 17
            amplitude = (1 + day % 9 + (asset == "A")) / 200
            rows.append({
                "sample_id": f"{asset}-{day}", "asset": asset, "target": "T6", "unit": "return",
                "benchmark": "decision_reference", "feature_version": "t6-synthetic",
                "decision_at": decision.isoformat(), "end_at": end.isoformat(),
                "available_at": (decision + timedelta(hours=17)).isoformat(),
                "features_available_at": decision.isoformat(), "label_available_at": end.isoformat(),
                "features": [day % 9 + .2, int(asset == "B")] if not missing else None,
                "missing_reason": "missing_minute_features" if missing else "",
                "label_missing_reason": "unavailable" if day == 23 else "",
                "downside": None if day == 23 else -amplitude, "upside": None if day == 23 else amplitude,
                "baselines": {"downside": None if day < 7 else -.04, "upside": None if day < 7 else .04},
                "stress_at_decision": day in (16, 17, 18, 21, 22, 23, 24),
                "sector": "technology", "market": "US",
            })
    return rows


class T6FitTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.stores = (base / "training", base / "results")
        self.args = dict(data_version="synthetic-t6", cutoff="2025-03-01", min_train_dates=5, fold_dates=5)
        self.joined = sample_panel()
        self.outputs = {"downside": "quantile_10", "upside": "quantile_90"}
        self.panels = {name: list(t6_samples.output_rows(self.joined, direction))
                       for direction, name in self.outputs.items()}

    def test_pinball_and_strict_exceedance(self):
        lower, upper = _Score(.1), _Score(.9)
        for y in (-.2, -.1, 0):
            lower.observe(y, -.1)
            upper.observe(-y, .1)
        for score in (lower, upper):
            self.assertAlmostEqual(score.report()["pinball"], .1 / 3)
            self.assertAlmostEqual(score.report()["exceedance_rate"], 1 / 3)
            self.assertEqual(score.report()["exceedances"], 1)
            self.assertAlmostEqual(score.report()["mean_excess_on_exceedance"], .1)
        at_boundary = _Score(.9)
        at_boundary.observe(.1, .1)
        self.assertIsNone(at_boundary.report()["mean_excess_on_exceedance"])

    def test_both_sides_final_load_oof_coverage_and_resume(self):
        for panel in self.panels.values():
            panel.reverse()
        result = fit_t6(self.panels, *self.stores, **self.args)
        self.assertGreater(result["fit_count"], 2)
        predictions = []
        for name, direction in result["directions"].items():
            model = load_t6_model(direction["final_model"])
            predictions.append(float(model.predict([[1, 0]])[0]))
            report = storage.read(direction["score_report"])
            self.assertEqual(direction["final_train_rows"], 61)
            self.assertEqual(report["coverage"]["population_rows"], 64)
            self.assertGreater(direction["paired_scored_rows"], 0)
            self.assertIsNotNone(report["stress_longest_run_days"])
            for fold in report["folds"]:
                if fold["metrics"]["model"]["rows"]:
                    self.assertLess(fold["training_labels_mature_through"], fold["validation_start"])
        self.assertLess(predictions[0], 0)
        self.assertGreater(predictions[1], 0)
        lazy = shared_panels(reversed(self.joined), self.outputs)
        with patch("tickmark.methods._model", side_effect=AssertionError("duplicate fit")):
            reused = fit_t6(lazy, *self.stores, **self.args)
        self.assertEqual(reused["directions"], result["directions"])
        self.assertEqual(reused["fit_count"], 0)
        self.assertEqual(reused["incremental_bytes"], 0)
        directory = Path(result["directions"]["quantile_90"]["final_model"])
        (directory / "model.joblib").write_bytes(b"damaged synthetic file")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_t6_model(directory)

    def test_refuses_wrong_label_sign_panel_or_cutoff(self):
        row = self.panels["quantile_10"][0]
        row["y"] *= -1
        with self.assertRaisesRegex(ValueError, "signed"):
            fit_t6(self.panels, *self.stores, **self.args)
        row["y"] *= -1
        row["label_available_at"] = "2026-01-01T00:00:00Z"
        with self.assertRaisesRegex(ValueError, "Unusable"):
            fit_t6(self.panels, *self.stores, **self.args)
        self.panels["quantile_90"][0]["asset"] = "X"
        with self.assertRaisesRegex(ValueError, "same decision panel"):
            fit_t6(self.panels, *self.stores, **self.args)
