"""Synthetic regressions for T5 paired fitting, maturity and action accounting."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tickmark import methods, storage, t5_data, t5_gam_fit, t5_gam_scores


class T5GAMPairTest(unittest.TestCase):
    delivery = "synthetic-t5-pair"
    cutoff = "2025-01-01"

    def rows(self):
        days = [datetime(2024, 3, day, 15, tzinfo=timezone.utc)
                for day in (4, 5, 6, 7, 8, 11, 12, 13, 14)]
        mode, version, horizon = t5_data.label_contract(True)
        for i, now in enumerate(days[:-1]):
            end = days[i + 1] + timedelta(minutes=1)
            # Late publication of the first observation coincides with fold two's start.
            maturity = days[4] if i == 0 else end
            yield dict(sample_id=f"review-{i}", asset="X", target="T5", unit="USD",
                       benchmark="fixed_horizon_exit", clock="regular_half_hour",
                       decision_at=now.isoformat(), available_at=now.isoformat(),
                       end_at=end.isoformat(), features_available_at=now.isoformat(),
                       delivery_id=self.delivery, evidence_mode=mode, horizon=horizon,
                       label_version=version, feature_version=t5_data.FEATURE_VERSION,
                       features=None if i == 7 else [float(i)] * len(t5_data.FEATURES),
                       missing_reason="missing_minute" if i == 7 else "",
                       label_available_at=None if i == 5 else maturity.isoformat(),
                       y=None if i == 5 else float(1 + i),
                       label_missing_reason="missing_quote" if i == 5 else "",
                       extended_features=None, extension_missing_reason="no_verified_mark",
                       price_source=None, holding_id="holding-X",
                       fixed_exit_at=days[4].isoformat(),
                       simple_baseline=1 if i < 4 else 0)

    def prepare(self, raw):
        return t5_gam_fit.prepare(raw, self.cutoff, self.delivery, ["state"])

    def test_mature_prefix_final_coverage_and_cache_with_empty_extension(self):
        indexed, details, outcomes, _ = self.prepare(list(self.rows()))
        folds = methods._units(indexed, 2, 2)
        with TemporaryDirectory() as tmp:
            def run():
                return t5_gam_fit.train_models(indexed, details, outcomes, folds, Path(tmp),
                                               minimum=2, optimization=5, extra_names=["state"])

            first, added = run()
            self.assertGreater(added, 0)
            base = first["base"]
            self.assertEqual(base["folds"][2]["train_rows"], 2)
            self.assertEqual(base["folds"][2]["train_sample_ids_sha256"],
                             storage.digest(["review-1", "review-2"]))
            self.assertLess(base["folds"][2]["label_mature_through"],
                            base["folds"][2]["validation_start"])
            self.assertEqual(base["final"]["train_rows"], 6)
            expected = ["review-1", "review-2", "review-0", "review-3", "review-4", "review-6"]
            self.assertEqual(base["final"]["train_sample_ids_sha256"], storage.digest(expected))
            self.assertTrue(base["final"]["fitted"])
            self.assertFalse(first["state"]["final"]["fitted"])
            self.assertEqual(first["state"]["final"]["train_rows"], 0)
            self.assertIsNotNone(outcomes[4]["base_gam"])
            self.assertIsNone(outcomes[4]["state_gam"])
            prior_outcomes = [row.copy() for row in outcomes]
            second, added = run()
            self.assertEqual((first, prior_outcomes), (second, outcomes))
            self.assertEqual(added, 0)

    def test_priced_extension_reuses_base_and_rejects_a_future_mark(self):
        raw = list(self.rows())
        before, context, results, _ = self.prepare(raw)
        folds = methods._units(before, 2, 2)
        with TemporaryDirectory() as tmp:
            parent = Path(tmp) / "first"
            t5_gam_fit.train_models(before, context, results, folds, parent,
                                    minimum=2, optimization=3, extra_names=["state"])
            for row in raw:
                if row["features"] is not None:
                    row.update(extended_features=[*row["features"], 9.0], extension_missing_reason="",
                               price_source="historical_fixture", price_at=row["decision_at"],
                               price_known_at=row["decision_at"])
            indexed, info, decisions, _ = self.prepare(raw)
            target = Path(tmp) / "follow-up"
            records, added = t5_gam_fit.train_models(indexed, info, decisions, folds, target,
                minimum=2, optimization=3, extra_names=["state"], base_reference=parent)
            self.assertFalse((target / "base").exists())
            self.assertTrue(records["state"]["final"]["fitted"])
            self.assertEqual(records["state"]["final"]["train_rows"], 6)
            self.assertEqual([r["base_gam"] for r in results], [r["base_gam"] for r in decisions])
            self.assertEqual(added, 2 * sum(r["fitted"] for r in [*records["state"]["folds"], records["state"]["final"]]))
            raw[2].update(extended_features=None, extension_missing_reason="no_verified_mark")
            indexed, info, decisions, _ = self.prepare(raw)
            matched, _ = t5_gam_fit.train_models(indexed, info, decisions, folds, Path(tmp)/"matched",
                minimum=2, optimization=3, extra_names=["state"], base_reference=parent, matched_control=True)
            self.assertEqual(matched["state"]["final"]["train_rows"], 5)
            self.assertEqual(matched["state"]["final"]["train_sample_ids_sha256"],
                             matched["matched"]["final"]["train_sample_ids_sha256"])
            self.assertEqual([r["matched_gam"] is None for r in decisions], [r["state_gam"] is None for r in decisions])
        raw[0]["price_known_at"] = raw[1]["decision_at"]
        with self.assertRaisesRegex(ValueError, "available price"):
            self.prepare(raw)

    def test_future_feature_and_cutoff_maturity_rejected(self):
        for field, value in (("features_available_at", "2024-03-04T15:00:01Z"),
                             ("label_available_at", "2025-01-01T00:00:00Z")):
            rows = list(self.rows())
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.prepare(rows)

    def test_due_overdue_and_baseline_not_comparable(self):
        raw = list(self.rows())
        # Intermediate expiry makes the fixed action incomparable while both models can score.
        raw[1].update(fixed_exit_at="2024-03-05T18:00:00Z", simple_baseline=None)
        _, _, rows, _ = self.prepare(raw)
        selected = [rows[i] for i in (1, 4, 6)]
        self.assertEqual([r["phase"] for r in selected], ["before_due", "at_due", "past_due"])
        for row in selected:
            row.update(base_gam=1., base_tree=0., state_gam=None, state_tree=None, fold=2)
        score = t5_gam_scores.compare(selected, [r["decision_at"][:10] for r in selected])
        fixed = score["base_gam_vs_fixed"]
        self.assertEqual(fixed["all"]["rows"], 2)
        self.assertEqual(fixed["by_phase"]["before_due"]["rows"], 0)
        self.assertEqual(fixed["by_phase"]["at_due"]["mean_delta_usd"], 5.)
        self.assertEqual(fixed["by_phase"]["past_due"]["mean_delta_usd"], 7.)
        tree = score["base_gam_vs_base_tree"]
        self.assertEqual(tree["all"]["rows"], 3)
        self.assertEqual(tree["by_phase"]["before_due"]["mean_delta_usd"], 2.)
