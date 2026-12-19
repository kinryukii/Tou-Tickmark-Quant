"""Synthetic acceptance of the T7 chronology, model, capacity output and cache."""
from datetime import datetime, timedelta, timezone
import csv
import gzip
from pathlib import Path
import sqlite3
import tempfile
import unittest

from tickmark import storage, t7_fit


def rows():
    for day in range(8):
        for i, asset in enumerate(("SYN-A", "SYN-B")):
            decision = datetime(2019, 1, 1, 15, tzinfo=timezone.utc) + timedelta(days=day)
            end = decision + timedelta(minutes=10)
            status = ("observed", "zero", "halt", "missing")[(day + i) % 4]
            volume = 100 + day if status == "observed" else (None if status == "missing" else 0)
            # Reported cancels can refer to a print from an earlier window.
            cancel = ((None, None), (None, 0), (0, 3), (400, 2))[(day + i) % 4]
            yield {"cancel_shares": cancel[0], "cancel_reported_minutes": cancel[1],
                   "sample_id": f"{day}/{asset}", "asset": asset, "decision_at": decision.isoformat(),
                   "end_at": end.isoformat(), "label_available_at": end.isoformat() if volume is not None else None,
                   "volume_status": status, "y": volume, "features": [day, i],
                   "feature_version": "synthetic-f1", "label_version": "synthetic-l1",
                   "features_available_at": decision.isoformat(), "simple_baseline": 1,
                   "stress_at_decision": i == 0}


class T7Fit(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.training = root / "training"
        self.results = root / "results"
        self.kw = dict(delivery_id="synthetic-v1", cutoff="2020-01-01", min_train_dates=3,
                       fold_dates=2, participation_rate=.1,
                       sample_recipe=dict(feature_names=["session", "security"], feature_version="synthetic-f1",
                                          label_version="synthetic-l1", baseline_lookback=10,
                                          sampling_implementation="synthetic-fixture-v1"))

    def fit(self, factory=rows, **kwargs):
        return t7_fit.fit(factory, self.training, self.results, **(self.kw | kwargs))

    def test_publication_and_reuse(self):
        def registered_rows():
            with sqlite3.connect(self.training / "research_trials.sqlite3") as db:
                self.assertEqual(db.execute("SELECT count(*) FROM attempts WHERE status='started'").fetchone()[0], 1)
            return rows()
        first = self.fit(registered_rows)
        self.assertEqual(first["fit_count"], 4)
        self.assertEqual(first["final_train_rows"], 12)
        self.assertEqual(first["scores"]["paired/model"]["rows"], 7)
        model = t7_fit.load_model(Path(first["final_model"]))
        self.assertEqual(len(model.predict([[1., 2.]])), 1)
        fold = Path(first["fold_directory"]) / "fold-00000"
        rec = storage.read(fold / "receipt.json")
        self.assertLess(rec["training_labels_mature_through"], rec["validation_start"])
        with gzip.open(fold / "predictions.csv.gz", "rt") as stream:
            expected = {r["sample_id"]: r for r in rows()}
            for row in csv.DictReader(stream):
                for name in ("cancel_shares", "cancel_reported_minutes"):
                    value = expected[row["sample_id"]][name]
                    self.assertEqual(row[name], "" if value is None else str(value))
                if row["volume_status"] == "missing":
                    self.assertFalse(row["observed_market_shares"] or row["label_available_at"])
                else:
                    self.assertGreaterEqual(int(row["observed_market_shares"]), 0)
                    self.assertTrue(row["label_available_at"])
                self.assertAlmostEqual(float(row["capacity_shares_at_participation_rate"]),
                                       float(row["predicted_market_shares_q20"]) * .1)
        second = self.fit()
        self.assertEqual((second["fit_count"], second["incremental_bytes"]), (0, 0))
        self.assertEqual(first["identity"], second["identity"])
        def rejected_scan():
            raise AssertionError("A verified reuse may not regenerate samples")
        with self.assertRaisesRegex(ValueError, "Frozen T7 delivery"):
            self.fit(rejected_scan, verify_delivery=lambda: "wrong digest")
        reused = self.fit(rejected_scan, verify_delivery=lambda: "synthetic-v1")
        self.assertEqual((reused["fit_count"], reused["scratch_peak_bytes"]), (0, 0))
        (fold / "predictions.csv.gz").write_bytes(b"invalid synthetic payload")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.fit(rejected_scan, verify_delivery=lambda: "synthetic-v1")

    def test_late_feature_and_zero_budget(self):
        invalid = list(rows())
        invalid[0]["features_available_at"] = invalid[0]["end_at"]
        with self.assertRaisesRegex(ValueError, "after the decision"):
            self.fit(lambda: iter(invalid))
        with self.assertRaisesRegex(MemoryError, "RAM budget"):
            self.fit(ram_budget_bytes=1)
        self.assertEqual(list((self.training / "scratch").iterdir()), [])

    def test_cancel_evidence_identity_and_limits(self):
        def project(cancel, minutes):
            sample = next(rows())
            sample.update(cancel_shares=cancel, cancel_reported_minutes=minutes)
            with sqlite3.connect(":memory:") as db:
                return t7_fit._panel(db, [sample], "fixture", datetime(2020, 1, 1, tzinfo=timezone.utc),
                                     2**20, self.kw["sample_recipe"])["projection_sha256"]
        self.assertEqual(len({project(None, None), project(None, 0), project(None, 2),
                              project(0, 2), project(1, 2), project(1, 10)}), 6)
        for values in ((1, 0), (0, None), (-1, 1), (.5, 1), (0, 11), (None, -1), (True, 2), (2**63, 1)):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "cancel"):
                project(*values)

    def test_maturity_purge(self):
        delayed = list(rows())
        delayed[0]["label_available_at"] = delayed[7]["end_at"]
        result = self.fit(lambda: iter(delayed))
        first = storage.read(Path(result["fold_directory"]) / "fold-00000" / "receipt.json")
        count = sum(r["y"] is not None for r in delayed[:6]) - 1
        self.assertEqual(first["train_rows"], count)
        self.assertEqual(result["final_train_rows"], 12)


if __name__ == "__main__":
    unittest.main()

