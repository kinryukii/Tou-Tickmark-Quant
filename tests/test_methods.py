import json
from collections import defaultdict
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
                   "features_available_at": (t - timedelta(minutes=3)).isoformat(),
                   "end_at": (t + timedelta(days=5)).isoformat(),
                   "label_available_at": (t + timedelta(days=5)).isoformat(),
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
            days = defaultdict(list)
            for a, b in previous:
                days[a["decision_at"][:10]].append((a, b))
            partial = []
            for pairs in days.values():
                num = sum((a["prediction"] - b["prediction"]) * (a["y"] - b["prediction"]) for a, b in pairs)
                den = sum((a["prediction"] - b["prediction"]) ** 2 for a, b in pairs)
                partial.append((num / len(pairs), den / len(pairs)))
            learn = sum(den > 0 for num, den in partial) >= max(2, self.kw["fold_dates"])
            expected = (max(0, min(1, sum(p[0] for p in partial) / sum(p[1] for p in partial)))
                        if learn else .5)
            self.assertAlmostEqual(weight["weight_a"], expected)
            self.assertEqual(weight["mature_oof_dates"], len(days))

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
                     "end_at", "label_available_at", "features_available_at")}} for r in rows]
        equivalent = self.run_fit(shifted)
        self.assertEqual(a["run_dir"], equivalent["run_dir"])
        self.assertEqual(0, equivalent["fit_count"])
        invalid = [{**rows[0], "label_available_at": "2026-01-01T00:00:00Z"}, *rows[1:]]
        with self.assertRaisesRegex(ValueError, "Unusable label"):
            self.run_fit(invalid)

    def test_direct_input_clock_evidence_and_earlier_cutoff(self):
        head = self.rows[0]
        for overrides in (
                {"label_available_at": None}, {"features_available_at": None},
                {"features_available_at": head["available_at"]},
                {"features_available_at": head["decision_at"][:10]},
                {"label_available_at": head["decision_at"]},
                {"asset": self.rows[1]["asset"]}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.run_fit([{**head, **overrides}, *self.rows[1:]])
        frozen = datetime.fromisoformat(self.rows[39]["decision_at"])
        allowed = [r for r in self.rows if datetime.fromisoformat(r["end_at"]) < frozen]
        self.assertGreater(self.run_fit(allowed, cutoff=frozen.isoformat())["fit_count"], 0)
        for when in (frozen, frozen + timedelta(microseconds=1)):
            invalid = [{**allowed[0], "label_available_at": when.isoformat()}, *allowed[1:]]
            with self.assertRaisesRegex(ValueError, "Unusable label"):
                self.run_fit(invalid, cutoff=frozen.isoformat())

    def test_future_counterfactual_and_serialized_preprocessor(self):
        import joblib
        import numpy as np

        # Fold 6 starts on decision day 25. One historic label arrives exactly on the fold
        # boundary; another becomes available one microsecond earlier.
        chosen = 6
        start = datetime.fromisoformat(self.rows[50]["decision_at"])
        rows = [dict(r) for r in self.rows]
        rows[24]["label_available_at"] = start.isoformat()
        rows[25]["label_available_at"] = (start - timedelta(microseconds=1)).isoformat()
        base = self.run_fit(rows)
        before = evaluate_methods(base["run_dir"])
        self.assertEqual(datetime.fromisoformat(before["weights"][chosen]["start"]), start)
        changed_labels = [{**r, "y": -r["y"] + 7.0}
                          if datetime.fromisoformat(r["label_available_at"]) >= start else dict(r) for r in rows]
        labels_result = evaluate_methods(self.run_fit(changed_labels)["run_dir"])
        changed_inputs = [{**r, "features": [r["features"][0], r["features"][1] + 150, 444.0]}
                          if datetime.fromisoformat(r["decision_at"]) >= start and r["asset"] == "X"
                          else dict(r) for r in changed_labels]
        next_run = self.run_fit(changed_inputs)
        after = evaluate_methods(next_run["run_dir"])
        # Same-fold predictions may respond to the sample's own inputs, but not to labels
        # unavailable at the start of that fold or other validation examples.
        for method in before["predictions"]:
            for a, b, c in zip(before["predictions"][method], labels_result["predictions"][method],
                               after["predictions"][method], strict=True):
                self.assertEqual((a["sample_id"], a["fold"]), (c["sample_id"], c["fold"]))
                if a["fold"] <= chosen:
                    self.assertEqual(a["prediction"], b["prediction"])
                if a["fold"] < chosen or (a["fold"] == chosen and a["asset"] == "Y"):
                    self.assertEqual(a["prediction"], c["prediction"])
        self.assertTrue(any(a["prediction"] != c["prediction"]
                            for a, c in zip(before["predictions"]["A"], after["predictions"]["A"])
                            if a["fold"] == chosen and a["asset"] == "X"))
        self.assertEqual(before["weights"][:chosen + 1], after["weights"][:chosen + 1])
        actual_past = [r["features"] for r in rows if not r["missing_reason"] and
                       datetime.fromisoformat(r["label_available_at"]) < start]
        self.assertNotIn(rows[24]["features"], actual_past)
        self.assertIn(rows[25]["features"], actual_past)
        for run in (base, next_run):
            directory = Path(run["run_dir"]) / "elastic_net" / f"fold-{chosen:05d}"
            scaler = joblib.load(directory / "model.joblib").named_steps["standardscaler"]
            np.testing.assert_allclose(scaler.mean_, np.mean(actual_past, axis=0), rtol=0, atol=1e-12)
            np.testing.assert_allclose(scaler.var_, np.var(actual_past, axis=0), rtol=0, atol=1e-12)
            self.assertEqual(scaler.n_samples_seen_, len(actual_past))
            receipt = json.loads((directory / "receipt.json").read_bytes())
            self.assertEqual(datetime.fromisoformat(receipt["training_labels_mature_through"]),
                             start - timedelta(microseconds=1))
        folds_by_time = defaultdict(set)
        for r in after["predictions"]["learned"]:
            folds_by_time[r["decision_at"]].add(r["fold"])
        self.assertTrue(all(len(folds) == 1 for folds in folds_by_time.values()))

    def test_dense_decision_date_has_one_vote(self):
        from sklearn.dummy import DummyRegressor
        rows = [{**r, "y": float(r["sample_id"].startswith("13-"))} for r in self.rows
                if r["asset"] == "X"]
        dense = rows[13]
        for i in range(39):
            rows.append({**dense, "asset": f"other-{i}", "sample_id": f"13-other-{i}"})
        def constant(name):
            return DummyRegressor(strategy="constant", constant=int(name == "elastic_net"))
        # Fixed predictions isolate the blend estimator from the base models.
        with patch("tickmark.methods._model", side_effect=constant):
            result = evaluate_methods(self.run_fit(rows, min_train_dates=2, fold_dates=2)["run_dir"])
        weights = result["weights"]
        self.assertTrue(any(w["informative_oof_dates"] == 1 and w["fallback_equal"] and w["weight_a"] == .5
                            for w in weights))
        final = weights[-1]
        self.assertEqual(final["minimum_oof_dates"], 2)
        self.assertGreater(final["mature_oof_rows"], final["mature_oof_dates"] + 30)
        self.assertAlmostEqual(final["weight_a"], 1 / final["mature_oof_dates"])
        self.assertNotAlmostEqual(final["weight_a"], 40 / final["mature_oof_rows"])

    def test_split_stores_reuse_repair_and_no_cross_domain_copies(self):
        root = Path(self.tmp.name)
        train, results = root / "training", root / "results"
        def fit():
            return run_methods(self.rows, train, result_store=results, **self.kw)
        first = fit()
        run = Path(first["run_dir"])
        self.assertGreater(first["fit_count"], 0)
        self.assertFalse(list(train.rglob("*.jsonl")))
        self.assertFalse(list(results.rglob("*.joblib")))
        self.assertEqual(len(list(results.glob("datasets/*/evaluation_inputs.jsonl"))), 1)
        files = [p for p in root.rglob("*") if p.is_file()]
        self.assertEqual(sum(p.stat().st_size for p in files), first["incremental_bytes"])
        receipts = [json.loads(p.read_bytes()) for p in run.glob("*/fold-*/receipt.json")]
        digests = {r["predictions_sha256"] for r in receipts}
        self.assertEqual({p.stem for p in (results / "predictions").glob("*.jsonl")}, digests)
        with self.assertRaisesRegex(ValueError, "requires.*result_store"):
            evaluate_methods(run)
        before = evaluate_methods(run, result_store=results)
        self.assertGreater(len(before["predictions"]["learned"]), 0)
        with patch("tickmark.methods._model", side_effect=AssertionError("unexpected fit")):
            reused = fit()
            self.assertEqual((reused["fit_count"], reused["incremental_bytes"]), (0, 0))
            self.assertEqual(set(files), {p for p in root.rglob("*") if p.is_file()})
            lost = next(r for r in receipts if r["method"] == "shallow_gbr" and r["fit_count"])
            blob = results / "predictions" / (lost["predictions_sha256"] + ".jsonl")
            size = blob.stat().st_size
            blob.unlink()
            with self.assertRaisesRegex(ValueError, "resume its original fit"):
                evaluate_methods(run, result_store=results)
            repaired = fit()
            self.assertEqual((repaired["fit_count"], repaired["recovered_prediction_files"],
                              repaired["incremental_bytes"]), (0, 1, size))
            self.assertEqual(evaluate_methods(run, result_store=results), before)
            blob.write_text("damaged", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                fit()
            self.assertEqual(blob.read_text(encoding="utf-8"), "damaged")
        with self.assertRaisesRegex(ValueError, "separate physical"):
            run_methods(self.rows, train, result_store=train / "results", **self.kw)

    def test_concurrent_result_publish_has_one_winner(self):
        from concurrent.futures import ThreadPoolExecutor
        from tickmark.methods import _publish_predictions
        from threading import Barrier
        ready = Barrier(2)
        store = Path(self.tmp.name)
        def publish():
            ready.wait(timeout=10)
            return _publish_predictions(store, [{"sample_id": "same", "prediction": .125}])
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(publish) for _ in range(2)]
            results = [task.result() for task in tasks]
        self.assertEqual(results[0][0], results[1][0])
        path, = (store / "predictions").iterdir()
        self.assertEqual(sorted(r[1] for r in results), [0, path.stat().st_size])

    def test_interrupted_external_publish_is_idempotent(self):
        from tickmark import methods
        root = Path(self.tmp.name)
        train, results = root / "train", root / "result"
        original = methods._put
        def stop_before_receipt(path, value):
            if path.name == "receipt.json":
                raise OSError("injected before training commit")
            original(path, value)
        with patch("tickmark.methods._put", side_effect=stop_before_receipt):
            with self.assertRaisesRegex(OSError, "injected"):
                run_methods(self.rows, train, result_store=results, **self.kw)
        self.assertFalse(list(train.rglob("receipt.json")))
        orphan, = (results / "predictions").glob("*.jsonl")
        original_time = orphan.stat().st_mtime_ns
        done = run_methods(self.rows, train, result_store=results, **self.kw)
        self.assertEqual(orphan.stat().st_mtime_ns, original_time)
        published = {json.loads(p.read_bytes())["predictions_sha256"]
                     for p in Path(done["run_dir"]).glob("*/fold-*/receipt.json")}
        self.assertEqual(published, {p.stem for p in (results / "predictions").glob("*.jsonl")})
        self.assertIn(orphan.stem, published)

    def test_method_registry(self):
        self.assertEqual(list_methods("T7_CAPACITY"), ("quantile_20",))
        self.assertEqual(list_methods("T7"), ())
        self.assertIn("quantile_90", list_methods("T6"))
        for target in ("T1", "T2", "T3", "T3_INTRADAY", "T4", "T5", "T6", "T7", "T8"):
            from tickmark.methods import _model
            for method in list_methods(target):
                self.assertTrue(hasattr(_model(method), "fit"))
