"""Exercise T5 registration, single-model OOF, cached reruns and data-boundary refusals."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tickmark import study, t5, t5_data


class T5FitTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.training = Path(temp.name) / "training"
        self.results = Path(temp.name) / "results"
        self.args = dict(delivery_id="synthetic-v1", cutoff="2025-01-01",
                         upstream={t: "synthetic-" + t for t in ("T1", "T2", "T3")},
                         min_train_dates=2, fold_dates=2)

    def rows(self):
        start = datetime(2024, 3, 4, 15, tzinfo=timezone.utc)
        for i in range(10):
            now = start + timedelta(days=i)
            end = now + timedelta(days=1)
            for sign in (-1, 1):
                yield {"sample_id": f"{i}/{sign}", "asset": "X", "target": "T5",
                       "unit": "USD", "benchmark": "fixed_horizon_exit", "clock": "regular_half_hour",
                       "horizon": "next_session_same_clock", "delivery_id": self.args["delivery_id"],
                       "decision_at": now.isoformat(), "available_at": now.isoformat(),
                       "end_at": end.isoformat(), "features_available_at": now.isoformat(),
                       "label_available_at": end.isoformat(), "simple_baseline": int(i % 2 == 1),
                       "features": [sign] * len(t5_data.FEATURES), "y": sign * 5,
                       "feature_version": t5_data.FEATURE_VERSION, "label_version": t5_data.LABEL_VERSION}

    def test_registered_before_data_full_coverage_and_zero_increment_rerun(self):
        # A different target uses the same research database.
        with study.track(self.training, "fit", {"protocol": {"target": "T3"}}):
            pass

        def registered_rows():
            self.assertEqual(study.summary(self.training)["attempts_by_status"]["started"], 1)
            yield from self.rows()

        first = t5.fit(registered_rows, self.training, self.results, **self.args)
        self.assertEqual(first["study_classification"], "registered_initial_development")
        self.assertEqual(first["methods"], ["shallow_gbr"])
        self.assertEqual(first["input_rows"], 20)
        self.assertEqual(first["fit_count"], first["fitted_folds"])
        self.assertGreater(first["fitted_folds"], 0)
        review = first["paired_review"]
        self.assertEqual(review["paired_rows"], 12)
        self.assertEqual(review["mean_paired_delta_usd"], 2.5)
        self.assertEqual(review["outcomes"]["early_exit_avoided_loss"]["rows"], 3)
        self.assertEqual(review["outcomes"]["extension_gain"]["rows"], 3)
        second = t5.fit(registered_rows, self.training, self.results, **self.args)
        self.assertEqual(second["registered_fit"], first["registered_fit"])
        self.assertEqual(second["paired_review"], review)
        self.assertEqual((second["fit_count"], second["incremental_bytes"]), (0, 0))

    def test_intermediate_fixed_expiry_keeps_training_and_excludes_only_the_comparison(self):
        no_comparison = lambda: (dict(row, simple_baseline=None) for row in self.rows())
        result = t5.fit(no_comparison, self.training, self.results, **self.args)
        self.assertGreater(result["fit_count"], 0)
        review = result["paired_review"]
        self.assertEqual(review["baseline_unavailable_rows"], 20)
        self.assertEqual(review["baseline_unavailable_scored_rows"], 12)
        self.assertEqual(review["scored_rows"], 12)
        self.assertEqual(review["paired_rows"], 0)
        self.assertIsNone(review["mean_paired_delta_usd"])

    def test_failed_delivery_identity_and_late_labels(self):
        for override, reason in (({"delivery_id": "changed"}, "registered identity"),
                                 ({"label_available_at": "2025-01-01T00:00:00Z"}, "Unusable label")):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, reason):
                rows = lambda: (dict(row, **override) for row in self.rows())
                t5.fit(rows, self.training, self.results, **self.args)
        self.assertEqual(study.summary(self.training)["attempts_by_status"], {"failed": 2})

    def test_insufficient_mature_rows_cannot_claim_completed_training(self):
        empty = lambda: (dict(row, y=None, label_available_at=None) for row in self.rows())
        with self.assertRaisesRegex(ValueError, "No scored T5"):
            t5.fit(empty, self.training, self.results, **self.args)
        self.assertEqual(study.summary(self.training)["attempts_by_status"], {"failed": 1})
