import unittest
from datetime import date, timedelta

import numpy as np

from tickmark import t3_industrial_trees as trees


def row(day, asset, value, scores, *, age=None, progress=None):
    return {
        "decision_at": day + "T21:05:00+00:00", "industry": "XLI", "asset": asset,
        "own_return": value, "y": value,
        "rank_predictions": dict(zip(trees.SCORES, scores, strict=True)),
        "signal_event": {"signal_age_sessions": age, "signal_directional_realized_relative_change": progress},
    }


class IndustrialTreesTests(unittest.TestCase):
    def test_both_estimators_fit_same_mature_xli_feature_rows(self):
        rows = [
            {"industry": "XLI", "decision_at": "2024-01-02T21:05:00+00:00",
             "label_available_at": "2024-01-10T21:05:00+00:00",
             "peer_context_features": [float(i), float(i % 7)], "y": i / 1000.}
            for i in range(70)
        ]
        fitted = trees.fit(rows, validation_start="2024-02-01")
        scores = fitted.predict([[.5, 1.], [60., 0.]])
        self.assertEqual(set(scores), {trees.EXTRA, trees.LEAF20})
        self.assertTrue(all(len(a) == 2 and np.isfinite(a).all() for a in scores.values()))
        for model in (fitted.extra_trees, fitted.leaf20_gbdt):
            self.assertEqual((model.max_depth, model.n_estimators, model.min_samples_leaf), (2, 48, 20))
        self.assertIsNone(trees.fit([]))
        with self.assertRaisesRegex(ValueError, "mature"):
            trees.fit(rows, validation_start="2024-01-10T21:05:00+00:00")
        with self.assertRaisesRegex(ValueError, "XLI"):
            trees.fit([dict(rows[0], industry="XLK")])

    def test_common_ex_ante_roster_actual_heads_and_fixed_phase(self):
        d1, d2, d3, d4 = ("2024-01-0" + str(n) for n in range(2, 6))
        rows = [
            row(d1, "A", -.04, (0, 2, 2, 2, 2, 2), age=5, progress=.01),
            row(d1, "B", .02, (2, 0, 0, 0, 0, 0), age=0),
            row(d1, "C", .99, (3, 3, None, 3, 3, 3), age=0),
            row(d2, "A", -.035, (2, 2, 2, 2, 2, 2), age=0),
            row(d2, "B", .02, (0, 0, 0, 0, 0, 0), age=2, progress=.02),
            row(d3, "A", -.01, (2, 2, 2, 2, 2, 2), age=3, progress=.01),
            row(d3, "B", None, (0, 0, 0, 3, 0, 0), age=0),
            row(d4, "A", .01, (2, 2, 2, 2, 2, 2), age=1, progress=-.01),
        ]
        scored = trees.evaluate(rows, intervals=False)
        stats = scored["comparisons"][trees.ORIGINAL]
        self.assertEqual(scored["coverage"]["common_score_rows"], 7)
        self.assertEqual(scored["coverage"]["missing_pick_outcome_dates"], 1)
        self.assertEqual(scored["coverage"]["singleton_common_score_dates"], 1)
        self.assertEqual((stats["dates"], stats["changed_picks"], stats["same_picks"]), (3, 1, 2))
        self.assertAlmostEqual(stats["mean_gross_delta_bps"], 200.)
        self.assertAlmostEqual(stats["mean_positive_return_delta_bps"], 200. / 3)
        self.assertAlmostEqual(stats["mean_loss_reduction_bps"], 400. / 3)
        self.assertEqual(stats["large_losses"]["avoided"]["dates"], 1)
        self.assertAlmostEqual(stats["large_losses"]["avoided"]["mean_loss_bps"], 400.)
        phase = scored["comparisons_by_original_pick_phase"]
        self.assertAlmostEqual(phase["paid_5_plus"][trees.ORIGINAL]["mean_gross_delta_bps"], 600.)
        self.assertEqual(scored["phase_coverage"]["paid_1_4"], {"selected_dates": 1})
        self.assertEqual(phase["fresh"][trees.ORIGINAL]["changed_picks"], 0)

    def test_date_block_intervals_on_constant_paired_payoff(self):
        examples = []
        for i in range(86):
            d = (date(2024, 1, 2) + timedelta(days=i)).isoformat()
            examples.extend([
                row(d, "A", -.04, (0, 2, 2, 2, 2, 2), age=5, progress=.01),
                row(d, "B", .02, (2, 0, 0, 0, 0, 0), age=0),
            ])
        scores = trees.evaluate(examples)
        for length in ("5", "20", "40"):
            bounds = scores["date_block_intervals_bps"]["gross"][length][trees.ORIGINAL]
            self.assertEqual(bounds, [600., 600.])
