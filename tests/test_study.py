import sqlite3
from contextlib import closing
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tickmark import evaluation, pipeline, storage, study
from tickmark.layout import Layout


def temporary_layout(tmp):
    root = Path(tmp)
    return Layout(**{role: root / role for role in ("source", "data", "training", "results", "analysis", "formal")})


class StudyTest(unittest.TestCase):
    def test_registered_reference_and_posthoc_trials(self):
        with TemporaryDirectory() as tmp:
            scope = Path(tmp)
            plan = {"features": ["past_return"], "fold_dates": 20}
            spec = {"cutoff": "2025-01-01", "delivery_id": "v1", "protocol": plan}
            identity = {"run": "original"}
            with study.track(scope, "fit", spec) as fit:
                self.assertEqual(fit.classification, "registered_initial_development")
                fit.result = identity
            def check(w, result, protocol):
                candidate = {"fit_identity": result, "protocol_id": storage.digest(protocol), "fixed_weight": w}
                with study.track(scope, "evaluation", candidate, planned_fit=fit.key, weight=w) as attempt:
                    return attempt.classification
            self.assertEqual(check(.5, identity, plan), "registered_development_comparison")
            self.assertEqual(check(.25, identity, plan), "exploratory_development")
            self.assertEqual(check(.5, {"run": "different"}, plan), "exploratory_development")
            self.assertEqual(check(.5, identity, {**plan, "fold_dates": 1}), "exploratory_development")
            check(.25, identity, plan)
            self.assertEqual(study.summary(scope)["evaluation_designs"], 4)
            self.assertEqual(study.summary(scope)["attempts_by_status"], {"completed": 6})
            with study.track(scope, "fit", {**spec, "delivery_id": "v2"}) as updated:
                self.assertEqual(updated.classification, "revised_development")

    def test_multiple_completed_fit_attempts_release_eligibility_reader(self):
        with TemporaryDirectory() as tmp:
            scope = Path(tmp)
            spec = {"protocol": {"fold_dates": 20}}
            identity = {"run": "reused"}
            for _ in range(2):
                with study.track(scope, "fit", spec) as fit:
                    fit.result = identity
            comparison = {"fit_identity": identity, "protocol_id": storage.digest(spec["protocol"])}
            def open_with_short_timeout(root):
                return sqlite3.connect(root / "research_trials.sqlite3", timeout=0.25)

            with patch.object(study, "_database", side_effect=open_with_short_timeout):
                with study.track(scope, "evaluation", comparison, planned_fit=fit.key, weight=.5) as trial:
                    self.assertEqual(trial.classification, "registered_development_comparison")
            self.assertEqual(study.summary(scope)["attempts_by_status"], {"completed": 3})

    def test_failure_is_registered_before_rows_and_preserved_on_retry(self):
        with TemporaryDirectory() as tmp:
            layout = temporary_layout(tmp)
            scope = layout.scope("training", "engineering")
            fixture = scope / "fixtures" / "test"
            pf = {"ready": True, "kind": "synthetic", "cutoff": "2026-01-01", "delivery_id": "original"}
            def fail(*args, **kwargs):
                self.assertEqual(study.summary(scope)["attempts_by_status"].get("started"), 1)
                raise ValueError("incomplete input")
            with patch.object(pipeline, "LAYOUT", layout), patch.object(pipeline.data, "preflight", return_value=pf), \
                    patch.object(pipeline.data, "prepare_t3", side_effect=fail):
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, "incomplete input"):
                        pipeline.fit("engineering", fixture, None)
            self.assertEqual(study.summary(scope), {"fit_designs": 1, "evaluation_designs": 0,
                                                  "attempts_by_status": {"failed": 2}})
            with closing(sqlite3.connect(scope / "research_trials.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM attempts WHERE ended IS NOT NULL").fetchone()[0], 2)

    def test_normal_fit_reference_is_bound_to_registered_comparison(self):
        with TemporaryDirectory() as tmp:
            pf = {"ready": True, "kind": "synthetic", "cutoff": "2026-01-01", "delivery_id": "original"}
            layout = temporary_layout(tmp)
            fixture = layout.scope("training", "engineering") / "fixtures" / "test"
            identity = {"run_id": "a"*64, "execution_inputs": "b"*64, "scope": "engineering", "kind": "synthetic"}
            def checked(ref, scope, meter, weight, trial):
                return {"report": "fixture.json", "study_classification": trial.classification}
            with patch.object(pipeline, "LAYOUT", layout), patch.object(pipeline.data, "preflight", return_value=pf), \
                    patch.object(pipeline, "_fit", return_value={"reference": dict(identity)}), \
                    patch.object(pipeline, "_evaluate", side_effect=checked):
                fitted = pipeline.fit("engineering", fixture, None)
                saved = storage.read(layout.path("training", "engineering", "last_fit.json"))
                self.assertEqual(fitted["reference"], saved)
                self.assertEqual(pipeline.evaluate(saved, None)["study_classification"],
                                 "registered_development_comparison")
                self.assertEqual(storage.read(layout.path("results", "engineering", "last_evaluation.json"))["report"],
                                 "fixture.json")
                self.assertFalse(layout.path("training", "engineering", "last_evaluation.json").exists())
                self.assertFalse(layout.formal.exists())
                self.assertEqual(pipeline.evaluate(saved, None, fixed_weight=.4)["study_classification"],
                                 "exploratory_development")
                with patch.object(pipeline, "_protocol", return_value={"changed_metric": True}):
                    self.assertEqual(pipeline.evaluate(saved, None)["study_classification"],
                                     "exploratory_development")

    def test_prior_result_is_never_backdated_and_missing_ledger_is_read_only(self):
        with TemporaryDirectory() as tmp:
            scope = Path(tmp) / "development"
            self.assertEqual(study.summary(scope)["fit_designs"], 0)
            self.assertFalse(scope.exists())
            (scope / "reports").mkdir(parents=True)
            with study.track(scope, "fit", {"protocol": {}}) as f:
                self.assertEqual(f.classification, "revised_development")

    def test_date_weighting_and_overlapping_outcome_windows(self):
        a, b = {}, {}
        for day in range(10):
            d = date(2024, 1, 1) + timedelta(days=day)
            entrants = 15 if day == 0 else 1
            for i in range(entrants):
                key = f"{day}/{i}"
                decision = d.isoformat() + "T10:00:00Z"
                start = d.isoformat() + "T15:00:00Z"
                end = (d + timedelta(days=4)).isoformat() + "T20:00:00Z"
                a[key] = dict(fold=day // 5, decision_at=decision, available_at=start, end_at=end,
                              model_ready=True, y=0, prediction=1 if day == 0 else 0)
                b[key] = {**a[key], "prediction": 0 if day == 0 else 1}
        measured = evaluation.primary_stability(a, b)
        self.assertAlmostEqual(measured["mean_delta"], -.8)
        self.assertEqual(measured["folds_favouring_B"], 0)
        self.assertEqual(len(measured["disjoint_label_windows_by_start_offset"]), 5)
        self.assertTrue(all(r["scored_dates"] == 2 for r in measured["disjoint_label_windows_by_start_offset"]))
