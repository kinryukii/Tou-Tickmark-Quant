import unittest
from datetime import date, timedelta

import numpy as np

from tickmark import t3_consumer_tail as tail


def clock(day):
    return day.isoformat() + "T21:05:00+00:00"


class ConsumerTailTest(unittest.TestCase):
    def row(self, day, asset, own, *, x=0., industry="XLY", mature=None, rank=10):
        decision = clock(day)
        maturity = clock(mature or day + timedelta(days=7)) if own is not None else None
        return {"asset": asset, "sample_id": decision + asset, "industry": industry, "rank": rank,
                "decision_at": decision, "features_available_at": decision,
                "enhanced_features": None if x is None else [x] * len(tail.FEATURES),
                "own_return": own, "own_label_available_at": maturity,
                "y": None if own is None else own - .005, "label_available_at": maturity}

    def test_common_loss_only_fit_and_all_mature_loss_history(self):
        day = date(2024, 2, 1)
        start = date(2024, 3, 1)
        rows = [
            self.row(day, "A", -.01, x=1.),
            self.row(day, "B", -.02, x=2.),
            self.row(day, "C", -.03, x=3.),
            self.row(day, "MISSING", -.30, x=None),
            dict(self.row(day, "LATE_FEATURE", -.40), features_available_at=clock(day + timedelta(days=1))),
            self.row(day, "LATE_OUTCOME", -.95, mature=start),
            self.row(day, "OTHER", -.95, industry="XLK"),
            self.row(day, "RANK", -.95, rank=201),
            self.row(day, "ZERO", 0.),
            self.row(day, "GAIN", .95),
            self.row(start, "FUTURE", -.95),
        ]
        model = tail.fit_fold(rows, clock(start))
        self.assertEqual(model.audit["mature_loss_rows"], 5)
        self.assertEqual(model.audit["feature_complete_loss_rows"], 3)
        self.assertAlmostEqual(model.audit["historical_q90"], .36)
        np.testing.assert_array_equal(model.scaler.mean_, np.full(len(tail.FEATURES), 2.))
        future = self.row(start, "PREDICT", None, x=-30.)
        result = model.predict([future])[future["sample_id"]]
        self.assertEqual(result["q90"], 0.)
        self.assertEqual(result["ridge"], 0.)
        with self.assertRaisesRegex(ValueError, "outside the fitted scope"):
            model.predict([rows[0]])

    def scored(self, day, asset, own, *, tree, strength, q, ridge, age, realized=.02):
        row = self.row(day, asset, own)
        row["rank_predictions"] = {tail.TREE: tree, tail.STRENGTH: strength}
        if q is not None:
            row["tail_predictions"] = {"q90": q, "ridge": ridge, "historical_q90": .05}
        row["signal_event"] = {"signal_age_sessions": age, "signal_directional_realized_relative_change": realized}
        return row

    def test_freezes_signal_group_and_scores_wins_losses_and_excess(self):
        day = date(2024, 2, 1)
        ages = (4, 1, 5, 2)
        data = []
        for i, (first, second, q, ridge) in enumerate((
            (-.10, .03, .08, .07),
            (.025, -.075, .07, .04),
            (-.06, -.04, .05, .07),
            (.02, None, .07, .07),
        )):
            d = day + timedelta(days=i)
            data.extend([
                self.scored(d, "A", first, tree=3, strength=2, q=q, ridge=ridge, age=ages[i],
                            realized=-.02 if i == 3 else .02),
                self.scored(d, "B", second, tree=2, strength=1, q=.01, ridge=.01, age=9),
                self.scored(d, "C", -.02, tree=1, strength=3, q=.03, ridge=.03, age=8),
            ])
        data.append(self.scored(day + timedelta(days=3), "MISSING", -.09, tree=4, strength=4,
                                q=None, ridge=None, age=1))
        report, ledger = tail.evaluate(data, bands=False)
        self.assertEqual([day["signal_group"] for day in ledger],
                         ["signal_1_4_positive", "signal_1_4_positive", "signal_5_plus_positive", "other"])
        self.assertEqual([day["quantile_replaced"] for day in ledger], [True, True, False, True])
        self.assertEqual([day["ridge_replaced"] for day in ledger], [True, False, True, True])
        self.assertEqual(report["coverage"]["old_tree_strength_signal_1_4_positive_days"], 3)
        early = report["by_signal_group"]["signal_1_4_positive"]
        self.assertEqual(early["common_own_outcome_days"], 2)
        self.assertEqual(early["selections"][tail.TREE]["losing_days"], 1)
        self.assertEqual(early["selections"][tail.QUANTILE]["winning_days"], 1)
        self.assertAlmostEqual(early["selections"][tail.TREE]["tail_excess_sum_bps"], 500)
        self.assertAlmostEqual(early["selections"][tail.QUANTILE]["tail_excess_sum_bps"], 250)
        paired = early["paired"][tail.QUANTILE + "_vs_" + tail.TREE]
        self.assertAlmostEqual(paired["gross_own_returns"]["delta_bps"], 300)
        self.assertEqual(paired["changed_deals"]["new_losing_selection_days"], 1)
        self.assertEqual(paired["changed_deals"]["new_losing_selection_sum_bps"], 750.)
        card = report["conditional_loss_forecast_diagnostics"]["conditional_q90"]
        self.assertEqual(card["rows"], 8)
        self.assertEqual(card["exceedances"], 4)
        self.assertEqual(card["coverage"], .5)
        with self.assertRaisesRegex(ValueError, "before cutoff"):
            tail.evaluate(data, cutoff=day.isoformat(), bands=False)


if __name__ == "__main__":
    unittest.main()
