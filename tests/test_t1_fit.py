"""T1 walk-forward, baseline clocks and content reuse, with synthetic observations."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tickmark import storage, t1_anchor, t1_fit
from tickmark.layout import Layout
from tickmark.t1_samples import CASH_BASIS


class Meter:
    def __init__(self):
        self.ticks = 0

    def snapshot(self):
        self.ticks += 1
        return {"elapsed_s": self.ticks, "job_peak_commit_bytes": 100, "io_read_bytes": self.ticks * 3,
                "io_write_bytes": self.ticks * 2, "processes": 1}


def sample_panel():
    start = datetime(2025, 1, 3, 21, 5, tzinfo=timezone.utc)
    for day in range(36):
        decision = start + timedelta(days=day)
        end = decision + timedelta(days=5)
        for asset, offset in (("MARKET", 0.0), ("SECTOR", .02)):
            outcome = (day % 5 - 2) * .01 + offset
            yield {"sample_id": f"{day}-{asset}", "asset": asset, "target": "T1", "unit": "return",
                   "decision_at": decision.isoformat(), "available_at": (decision + timedelta(hours=17)).isoformat(),
                   "end_at": end.isoformat(), "label_available_at": end.isoformat(),
                   "features_available_at": decision.isoformat(), "features": [day % 3, offset],
                   "simple_baseline": .01 if day % 2 else -.01,
                   "own_return": outcome, "cash_relative": outcome, "cash_basis": CASH_BASIS,
                   "missing_reason": "unavailable_minute_features" if day == 11 and offset else ""}


class T1FitTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.layout = Layout(*(Path(tmp.name) / name for name in ("source", "data", "train", "result", "analysis", "sealed")))
        self.panel = list(sample_panel())

    def fit(self, **kwargs):
        return t1_fit.fit(self.layout, "engineering", rows=self.panel, cutoff="2026-01-01",
                          data_version="synthetic-T1", min_train_dates=4, fold_dates=5, meter=Meter(), **kwargs)

    def test_equal_labels_one_fit_family_reload_and_zero_increment(self):
        first = self.fit()
        own, cash = (first["outputs"][key] for key in t1_fit.OUTPUTS)
        self.assertEqual(own["final"]["train_rows"], len(self.panel) - 1)
        self.assertTrue(own["final"]["reload_verified"])
        self.assertGreater(own["representative"]["fold_payload_bytes"], 0)
        self.assertGreater(own["representative"]["job_peak_commit_bytes"], 0)
        self.assertEqual(own["final"]["model_path"], cash["final"]["model_path"])
        self.assertEqual(cash["final"]["fit_count"], 0)
        report = storage.read(own["report_path"])
        self.assertEqual(set(report["by_asset"]), {"SECTOR", "MARKET"})
        self.assertEqual(set(report["overall"]["methods"]), {"ridge", "object_historical_mean", "simple_trend"})
        self.assertGreater(report["overall"]["common_rows"], 0)
        own_forecast = list(t1_fit.iter_oof(self.layout, "engineering", own))
        cash_forecast = list(t1_fit.iter_oof(self.layout, "engineering", cash))
        self.assertEqual([r["prediction"] for r in own_forecast], [r["prediction"] for r in cash_forecast])
        self.assertEqual({r["benchmark"] for r in cash_forecast}, {CASH_BASIS})
        self.assertEqual({r["method"] for r in own_forecast}, {t1_fit.PRIMARY})
        self.assertEqual(own["primary_forecast"]["id"], cash["primary_forecast"]["id"])
        self.assertGreater(own["primary_scored_rows"], own["oof_scored_rows"])
        missing_minutes = next(r for r in own_forecast if r["sample_id"] == "11-SECTOR")
        self.assertAlmostEqual(missing_minutes["prediction"], .10 / 6)
        self.assertNotIn("label_available_at", missing_minutes)
        self.assertNotIn("y", missing_minutes)
        ridge = list(t1_fit.iter_oof(self.layout, "engineering", own, method="ridge"))
        self.assertEqual({r["method"] for r in ridge}, {"ridge"})
        self.assertEqual([r["fold"] for r in own_forecast], [r["fold"] for r in ridge])
        with self.assertRaisesRegex(ValueError, "binding"):
            list(t1_fit.iter_oof(self.layout, "engineering", {**cash, "benchmark": "invalid"}))
        self.assertFalse(self.layout.formal.exists())
        with patch("tickmark.methods._model", side_effect=AssertionError("unexpected refit")):
            repeated = self.fit()
        self.assertEqual((repeated["fit_count"], repeated["incremental_bytes"]), (0, 0))
        with Path(own["final"]["model_path"]).open("ab") as stream:
            stream.write(b"invalid")
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.fit()

    def test_unequal_labels_are_independent_and_enforce_cutoff(self):
        for row in self.panel:
            row["cash_relative"] -= .001
        result = self.fit()
        own, cash = (result["outputs"][key] for key in t1_fit.OUTPUTS)
        self.assertNotEqual(own["run_id"], cash["run_id"])
        self.assertNotEqual(own["final"]["model_sha256"], cash["final"]["model_sha256"])
        self.panel[-1]["label_available_at"] = "2026-01-01T00:00:00+00:00"
        with self.assertRaisesRegex(ValueError, "Unusable label"):
            self.fit()

    def test_historical_mean_strict_at_decision_and_by_object(self):
        clock = datetime(2025, 4, 10, tzinfo=timezone.utc)
        rows = []
        for ix, asset, day, maturity, outcome in [(0, "A", 0, 1, .3), (1, "B", 0, 1, .9),
                                                  (2, "A", 1, 2, .4), (3, "A", 2, 3, .3)]:
            rows.append({"decision_at": (clock + timedelta(days=day)).isoformat(), "simple_baseline": .1,
                         "sample_id": str(ix), "asset": asset, "y": outcome,
                         "label_available_at": (clock + timedelta(days=maturity)).isoformat()})
        result = t1_fit._scores(rows, ({**r, "prediction": .1} for r in rows))
        mean = result["overall"]["methods"]["object_historical_mean"]
        self.assertEqual(mean["rows"], 1)
        self.assertEqual(mean["mae"], 0)

    def test_mean_adjustment_fit_forecasts_and_repeat(self):
        first = self.fit(mean_anchored=True)
        own, cash = (first["outputs"][name] for name in t1_fit.OUTPUTS)
        adjusted = own["mean_adjustment"]
        self.assertTrue(adjusted["residual_final"]["reload_verified"])
        self.assertEqual(cash["mean_adjustment"]["fit_count"], 0)
        self.assertEqual(cash["mean_adjustment"]["residual_final"]["fit_count"], 0)
        report = storage.read(own["report_path"])
        self.assertIn(t1_anchor.METHOD, report["overall"]["methods"])
        self.assertGreater(report["mean_adjustment"]["coverage"]["scored_forecasts"], 0)

        forecasts = list(t1_fit.iter_oof(self.layout, "engineering", own, mean_anchored=True))
        cash_forecasts = list(t1_fit.iter_oof(self.layout, "engineering", cash, mean_anchored=True))
        self.assertEqual([row["prediction"] for row in forecasts], [row["prediction"] for row in cash_forecasts])
        self.assertEqual({row["benchmark"] for row in cash_forecasts}, {CASH_BASIS})
        fallback = next(row for row in forecasts if row["sample_id"] == "11-SECTOR")
        self.assertIsNotNone(fallback["historical_mean"])
        self.assertEqual(fallback["prediction"], fallback["historical_mean"])
        self.assertFalse(fallback["correction_applied"])
        with patch("tickmark.methods._model", side_effect=AssertionError("unexpected refit")):
            repeat = self.fit(mean_anchored=True)
        self.assertEqual((repeat["fit_count"], repeat["incremental_bytes"]), (0, 0))

    def test_gate_learns_from_prior_mature_paired_proposals_only(self):
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        gate = t1_anchor.DeviationGate()
        required = t1_anchor.DESIGN["gate_min_decision_dates"]

        def row(day, actual):
            clock = start + timedelta(days=day)
            return {"decision_at": clock.isoformat(), "label_available_at": (clock + timedelta(days=1)).isoformat(),
                    "y": actual}

        for day in range(required):
            gate.advance(start + timedelta(days=day))
            self.assertEqual(gate.apply(.01, .02, row(day, .03)), (.01, False))
            self.assertEqual(gate.apply(.01, -.02, row(day, .03)), (.01, False))
        gate.advance(start + timedelta(days=required))
        self.assertEqual(gate.apply(.01, .02, row(required, None)), (.01, False))
        # A label that matures during the fold can influence only the next fold's gate.
        self.assertEqual(gate.apply(.01, .02, row(required + 1, None)), (.01, False))
        gate.advance(start + timedelta(days=required + 1))
        forecast, active = gate.apply(.01, .02, row(required + 1, -.5))
        self.assertAlmostEqual(forecast, .03)
        self.assertTrue(active)
        self.assertEqual(gate.apply(.01, -.02, row(required + 1, .03)), (.01, False))
        self.assertEqual(gate.apply(.01, None, row(required + 1, None)), (.01, False))

    def test_frozen_resource_limits_block_expansion(self):
        with self.assertRaisesRegex(RuntimeError, "resource budget"):
            self.fit(resource_limits={"max_job_peak_commit_bytes": 99})
        self.assertFalse(self.layout.training.exists())

