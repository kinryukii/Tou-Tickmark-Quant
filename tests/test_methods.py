import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tickmark.methods import evaluate_methods, list_methods, run_methods


def example():
    start = datetime(2025, 1, 10, 14, 30, tzinfo=timezone.utc)
    for day in range(37):
        t = start + timedelta(days=day)
        for asset, sign in (("X", 1), ("Y", -1)):
            yield {"sample_id": f"{day}-{asset}", "asset": asset, "target": "T3",
                   "benchmark": "INDUSTRY", "unit": "return", "decision_at": t.isoformat(),
                   "available_at": (t + timedelta(minutes=1)).isoformat(),
                   "end_at": (t + timedelta(days=5)).isoformat(),
                   "y": (0.011 * sign * (day % 9)) - 0.024, "features": [day, sign, day % 9],
                   "missing_reason": "missing_history" if day == 18 and sign < 0 else ""}


class MethodTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rows = list(example())
        self.kw = dict(data_version="synthetic", min_train_dates=5, fold_dates=4)

    def run_fit(self, rows=None, **kwargs):
        return run_methods(self.rows if rows is None else rows, self.tmp.name, **(self.kw | kwargs))

    def test_separate_fits_resume_and_zero_fit_fusion(self):
        snapshots = []
        def measure():
            snapshots.append(len(snapshots) + 1)
            return {"test_counter": snapshots[-1]}
        a = self.run_fit(methods=("elastic_net",), resource_snapshot=measure)
        b = self.run_fit(methods=("shallow_gbr",))
        self.assertEqual(a["run_dir"], b["run_dir"])
        self.assertGreater(a["fit_count"], 0)
        run = Path(a["run_dir"])
        receipts = [json.loads(p.read_bytes()) for p in (run / "elastic_net").glob("*/receipt.json")]
        representatives = [r["fold"] for r in receipts if r["representative_fold"]]
        self.assertEqual(representatives, [a["representative_folds"]["elastic_net"]])
        for receipt in receipts:
            self.assertGreater(receipt["job_after"]["test_counter"], receipt["job_before"]["test_counter"])
            if receipt["fit_count"]:
                self.assertGreater(receipt["fit_seconds"], 0)
                self.assertGreaterEqual(receipt["inference_seconds"], 0)
                self.assertLess(receipt["training_labels_mature_through"], receipt["validation_start"])
        samples = list((Path(self.tmp.name) / "datasets").glob("*/evaluation_inputs.jsonl"))
        self.assertEqual(len(samples), 1)
        self.assertNotIn("features", json.loads(samples[0].read_text().splitlines()[0]))
        with patch("tickmark.methods._model", side_effect=AssertionError("unexpected refit")):
            rerun = self.run_fit()
            result = evaluate_methods(run)
            changed = evaluate_methods(run, fixed_weight=0.25)
        self.assertEqual(0, rerun["fit_count"])
        self.assertEqual(0, changed["fit_count"])
        self.assertEqual(set(result["predictions"]), {"A", "B", "equal", "learned"})
        for strategy, rows in result["predictions"].items():
            self.assertEqual(len(rows), len(self.rows), strategy)
            self.assertTrue(all(row["prediction"] is None for row in rows if row["fold"] == 0))
            excluded = next(row for row in rows if row["sample_id"] == "18-Y")
            self.assertIsNone(excluded["prediction"])
            self.assertTrue(excluded["model_ready"])
            self.assertTrue(all(row["model_ready"] == (row["fold"] >= min(representatives)) for row in rows))
            self.assertEqual(excluded["missing_reason"], "missing_history")
        all_values = result["predictions"]
        for a, b, equal, changed_equal in zip(all_values["A"], all_values["B"], all_values["equal"],
                                             changed["predictions"]["equal"]):
            if a["prediction"] is not None:
                self.assertAlmostEqual(equal["prediction"], (a["prediction"] + b["prediction"]) / 2)
                self.assertAlmostEqual(changed_equal["prediction"], a["prediction"] * .25 + b["prediction"] * .75)
        for weight in result["weights"]:
            previous = [(a, b) for a, b in zip(all_values["A"], all_values["B"])
                        if a["end_at"] < weight["start"] and a["prediction"] is not None and
                        b["prediction"] is not None and a["y"] is not None]
            den = sum((a["prediction"] - b["prediction"]) ** 2 for a, b in previous)
            num = sum((a["y"] - b["prediction"]) * (a["prediction"] - b["prediction"]) for a, b in previous)
            self.assertAlmostEqual(weight["weight_a"], min(1, max(0, num / den)) if den else .5)
        out = next((run / "elastic_net").glob("*/predictions.jsonl"))
        self.assertNotIn("y", json.loads(out.read_text().splitlines()[0]))

    def test_boundaries_and_data_identity(self):
        for change in ({"end_at": "2026-01-01"}, {"decision_at": "2026-01-01"},
                       {"end_at": "2025-01-01"}, {"sample_id": self.rows[1]["sample_id"]},
                       {"decision_at": "2025-01-10T09:30:00"}, {"features": [1]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_fit([{**self.rows[0], **change}, *self.rows[1:]])
        for cutoff in ("2027-01-01", "2025-02-01"):
            with self.assertRaises(ValueError):
                self.run_fit(cutoff=cutoff)
        first = self.run_fit(methods=("elastic_net",))
        changed = self.run_fit([{**self.rows[0], "y": 12.5}, *self.rows[1:]], methods=("shallow_gbr",))
        self.assertNotEqual(first["run_dir"], changed["run_dir"])
        with self.assertRaises(ValueError):
            evaluate_methods(first["run_dir"], second_run_dir=changed["run_dir"])

    def test_interruption_and_damaged_prediction(self):
        original = __import__("tickmark.methods", fromlist=["_model"])._model
        calls = []
        def stop_on_second(name):
            calls.append(name)
            if len(calls) == 2:
                raise RuntimeError("injected failure")
            return original(name)
        with self.assertRaisesRegex(RuntimeError, "injected"), patch("tickmark.methods._model", stop_on_second):
            self.run_fit()
        resumed = self.run_fit()
        self.assertGreater(resumed["reused_folds"], 0)
        run = Path(resumed["run_dir"])
        self.assertEqual(len(list((run / "failures").glob("*.json"))), 1)
        out = next((run / "elastic_net").glob("*/predictions.jsonl"))
        out.write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            evaluate_methods(run)

    def test_future_label_loss_does_not_remove_prediction(self):
        baseline = self.run_fit()
        original = evaluate_methods(baseline["run_dir"])["predictions"]["A"]
        i = next(i for i, r in enumerate(self.rows) if r["sample_id"] == "25-X")
        changed = list(self.rows)
        changed[i] = {**changed[i], "y": None, "label_missing_reason": "future_peer_missing"}
        updated = evaluate_methods(self.run_fit(changed)["run_dir"])["predictions"]["A"]
        ref = next(r for r in original if r["sample_id"] == "25-X")
        observed = next(r for r in updated if r["sample_id"] == "25-X")
        self.assertIsNotNone(observed["prediction"])
        self.assertEqual(ref["prediction"], observed["prediction"])
        self.assertEqual(observed["missing_reason"], "")
        self.assertEqual(observed["label_missing_reason"], "future_peer_missing")

    def test_availability_and_time_zones(self):
        # Labels reported after their economic endpoint are unavailable to intervening folds.
        rows = [{**r, "label_available_at": (datetime.fromisoformat(r["end_at"]) +
                 timedelta(days=4)).isoformat()} for r in self.rows]
        a = self.run_fit(rows)
        for receipt_path in (Path(a["run_dir"]) / "elastic_net").glob("*/receipt.json"):
            receipt = json.loads(receipt_path.read_bytes())
            if receipt["fit_count"]:
                expected = sum(1 for r in rows if r["label_available_at"] < receipt["validation_start"]
                               and not r["missing_reason"])
                self.assertEqual(expected, receipt["train_rows"])
        shifted = [{**r, **{k: datetime.fromisoformat(r[k]).astimezone(timezone(
                     timedelta(hours=8))).isoformat() for k in ("decision_at", "available_at",
                     "end_at", "label_available_at")}} for r in rows]
        equivalent = self.run_fit(shifted)
        self.assertEqual(a["run_dir"], equivalent["run_dir"])
        self.assertEqual(0, equivalent["fit_count"])
        invalid = [{**rows[0], "label_available_at": "2026-01-01"}, *rows[1:]]
        with self.assertRaisesRegex(ValueError, "Unusable label"):
            self.run_fit(invalid)

    def test_method_registry(self):
        self.assertEqual(list_methods("T7"), ("quantile_20",))
        self.assertIn("quantile_90", list_methods("T6"))
        for target in ("T1", "T2", "T3", "T3_INTRADAY", "T4", "T5", "T6", "T7", "T8"):
            from tickmark.methods import _model
            for method in list_methods(target):
                self.assertTrue(hasattr(_model(method), "fit"))
