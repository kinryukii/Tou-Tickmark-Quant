"""T6 gap model tests use synthetic daily outcomes and availability clocks."""
import unittest

import numpy as np

from tickmark import t6_gap_fit


DAY_NS = 86_400_000_000_000


class GapFitTests(unittest.TestCase):
    def test_strict_maturity_for_nested_selection_and_unlabeled_inference(self):
        rng = np.random.default_rng(3912)
        calendar = np.busday_offset(np.datetime64("2025-01-02"), np.arange(61))
        clocks = calendar.astype("datetime64[ns]").astype(np.int64) + 21 * 3_600_000_000_000
        active = np.delete(np.arange(len(calendar)), 22)
        dates = np.repeat(calendar[active], 20)
        decisions = np.repeat(clocks[active], 20)
        x = rng.normal(size=(len(dates), 2))
        x[::11, 1] = np.nan
        severity = np.where(x[:, 0] > 0, .055 + .01 * x[:, 0], 0.)
        maturity = decisions + 5 * DAY_NS
        maturity[-1] = t6_gap_fit.NO_MATURITY
        severity[-1] = np.nan
        opts = {
            "feature_names": ("one", "two"), "cutoff_ns": clocks[-1] + 7 * DAY_NS,
            "first_train_dates": 15, "fold_dates": 10,
            "decision_dates": calendar, "calendar_decision_ns": clocks,
        }
        original = t6_gap_fit.run_fit(x, dates, decisions, severity, maturity, **opts)
        anchor = original["folds"][2]["anchor_ns"]
        prior = np.flatnonzero((decisions < anchor) & (maturity >= anchor) & np.isfinite(severity))[-1]
        maturity[prior] = anchor
        fixed_clock = t6_gap_fit.run_fit(x, dates, decisions, severity, maturity, **opts)
        severity[prior] = .42
        changed = t6_gap_fit.run_fit(x, dates, decisions, severity, maturity, **opts)

        second = fixed_clock["folds"][2]
        observed = (dates >= np.datetime64(second["first_date"])) & (dates <= np.datetime64(second["last_date"]))
        self.assertEqual(second["selection"], changed["folds"][2]["selection"])
        self.assertLess(second["latest_training_maturity_ns"], anchor)
        np.testing.assert_array_equal(fixed_clock["prob"][observed], changed["prob"][observed])
        np.testing.assert_array_equal(fixed_clock["q90"][observed], changed["q90"][observed])
        self.assertEqual(changed["final"]["train_rows"], len(dates) - 1)
        self.assertTrue(np.isfinite(changed["prob"][-1]))
        self.assertLessEqual(changed["q50"][-1], changed["q90"][-1])
        self.assertTrue(np.isfinite(changed["q90"][-1]))

    def test_single_class_returns_valid_historical_rate(self):
        days = np.arange("2025-01-01", "2025-02-01", dtype="datetime64[D]")
        dates = np.repeat(days, 17)
        decisions = dates.astype("datetime64[ns]").astype(np.int64)
        model = t6_gap_fit.run_fit(np.ones((len(dates), 1)), dates, decisions,
                                  np.full(len(dates), .075), decisions + 5 * DAY_NS,
                                  feature_names=("constant",), cutoff_ns=decisions[-1] + 6 * DAY_NS,
                                  first_train_dates=10, fold_dates=5)
        p = model["prob"][np.isfinite(model["prob"])]
        self.assertGreater(len(p), 0)
        np.testing.assert_array_equal(p, 1.)
        self.assertEqual(model["final"]["probability_status"], "historical_rate")


if __name__ == "__main__":
    unittest.main()
