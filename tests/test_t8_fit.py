"""T8 registration, mature folds, verified reuse and numeric parity on synthetic actions."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from tickmark import methods, storage, study, t8_data, t8_fit
from tickmark.layout import Layout


class Meter:
    def snapshot(self):
        return {"elapsed_s": 0., "job_peak_commit_bytes": 1024, "processes": 1}


class T8FitTests(TestCase):
    def test_sufficient_statistics_match_registered_pipeline(self):
        rng = np.random.default_rng(87)
        x = rng.normal(size=(1003, 12))
        x[:, 3] = 1
        x[:, 4] = x[:, 0] + x[:, 2]
        y = rng.normal(size=len(x))
        streaming = t8_fit.StreamingRidge(x.shape[1])
        for block in np.array_split(np.arange(len(x)), 13):
            streaming.update(x[block], y[block])
        ref = methods._model("ridge").fit(x, y)
        np.testing.assert_allclose(streaming.model().predict(x), ref.predict(x), rtol=1e-10, atol=1e-12)

    def test_training_clocks_reuse_and_corruption(self):
        with TemporaryDirectory() as temp:
            project = Layout(*(Path(temp) / name for name in
                               ("src", "data", "training", "results", "analysis", "formal")))
            state = {"ready": True, "kind": "synthetic", "cutoff": "2025-06-01", "delivery_id": "fixture"}
            config = {"first_train_dates": 3, "fold_dates": 4, "development_end_exclusive": "2026-01-01"}
            root = datetime(2025, 1, 1, 16, tzinfo=timezone.utc)
            matrix = []
            for day in range(19):
                clock = root + timedelta(days=day)
                for pos, kind in enumerate(("maintain", "buy")):
                    x = [(day + 1) * pos / (j + 1) for j in range(len(t8_data.FEATURES))]
                    matrix.append(dict(delivery_id="fixture", target="T8", unit="USD", sample_id=f"{day}-{pos}",
                        decision_at=clock.isoformat(), available_at=clock.isoformat(), features_available_at=clock.isoformat(),
                        end_at=(clock + timedelta(days=5)).isoformat(), label_available_at=(clock + timedelta(days=5)).isoformat(),
                        feature_version=t8_data.FEATURE_VERSION, label_version=t8_data.LABEL_VERSION,
                        account_id="synthetic", panel_id=f"panel-{day}", panel_size=2,
                        action_id=kind, action_kind=kind, y=0.1 * pos * day, features=x))
            def rows():
                ledger = study.summary(project.scope("training", "engineering"))
                self.assertEqual(ledger["attempts_by_status"]["started"], 1)
                return reversed(matrix)

            args = project, "engineering", state, config, Meter()
            first = t8_fit.fit(*args, rows)
            self.assertEqual(first["final_train_rows"], len(matrix))
            self.assertEqual(first["fit_count"], first["fold_count"] + 1)
            # Days 0,1,2 mature on 5,6,7 at the decision clock; equality is still unavailable.
            self.assertEqual(first["oof_rows"], (19 - 8) * 2)
            fold = storage.read(Path(first["representative_fold"]))["receipt"]
            self.assertEqual(fold["train_rows"], 6)
            self.assertLess(fold["training_labels_mature_through"], fold["validation_start"])
            model = t8_fit.load_model(first["final_model"])
            x = np.array([row["features"] for row in matrix])
            y = np.array([row["y"] for row in matrix])
            oracle = methods._model("ridge").fit(x, y)
            np.testing.assert_allclose(model.predict(x), oracle.predict(x), atol=1e-10)
            second = t8_fit.fit(*args, lambda: iter(matrix))
            self.assertEqual((first["identity"], 0, 0), (second["identity"], second["fit_count"], second["incremental_bytes"]))
            self.assertEqual(second["scores"]["selected_panels"], 11)
            final = Path(first["final_model"])
            final.rename(Path(temp) / "saved-model")
            recovered = t8_fit.fit(*args, rows)
            self.assertEqual((1, first["model_sha256"]), (recovered["fit_count"], recovered["model_sha256"]))
            matrix[0]["features_available_at"] = state["cutoff"] + "T00:00:00+00:00"
            with self.assertRaisesRegex(ValueError, "availability"):
                t8_fit.fit(*args, rows)
            payload = Path(first["final_model"]) / "model.joblib"
            with payload.open("ab") as stream:
                stream.write(b"damage")
            with self.assertRaisesRegex(ValueError, "integrity"):
                t8_fit.load_model(first["final_model"])
