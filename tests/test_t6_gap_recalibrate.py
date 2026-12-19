"""Regression checks for strict T6 intercept training and ranking."""
import unittest

import numpy as np
from scipy.special import expit, logit

from tickmark.t6_gap_recalibrate import _fit_shift, _ranks, _walk_forward


def _clock(day):
    return int(np.datetime64(f"{day}T20:05", "ns").astype(np.int64))


class GapRecalibrationTests(unittest.TestCase):
    def test_intercept_uses_only_strictly_mature_parent_oof(self):
        days = np.array(["2025-05-05", "2025-05-06", "2025-05-07", "2025-05-08"], dtype="datetime64[D]")
        dates = np.repeat(days, 2)
        decision = np.repeat([_clock(day) for day in days], 2)
        cutoff = _clock("2025-05-20")
        folds = [{"anchor_ns": _clock(day), "first_date": str(day), "last_date": str(day)} for day in days]
        maturity = np.repeat([_clock(days[2]), _clock(days[2]) - 1, _clock("2025-05-10"), _clock("2025-05-10")], 2)
        probability = np.tile([.18, .32], 4)
        events = np.tile([True, False], 4)
        adjusted, _, fits, final = _walk_forward(probability, events, dates, decision, maturity, folds, cutoff)
        changed = events.copy()
        changed[:2] = True
        _, _, other_fits, _ = _walk_forward(probability, changed, dates, decision, maturity, folds, cutoff)
        self.assertEqual(fits[0]["status"], "no_mature_oof_history")
        self.assertEqual(fits[2]["fit_rows"], 2)
        self.assertEqual(fits[2], other_fits[2])
        self.assertNotEqual(fits[3]["intercept"], other_fits[3]["intercept"])
        self.assertEqual(final["fit_rows"], 8)
        _, ranks, _, alerts, _ = _ranks(np.tile(["A", "B"], 4), probability, adjusted, np.repeat(np.arange(4), 2))
        np.testing.assert_array_equal(ranks, np.tile([2, 1], 4))
        np.testing.assert_array_equal(alerts, np.tile([False, True], 4))
        maturity[-1] = cutoff
        with self.assertRaisesRegex(ValueError, "point-in-time"):
            _walk_forward(probability, events, dates, decision, maturity, folds, cutoff)

    def test_fit_equalizes_date_weighted_rate_and_falls_back_on_one_class(self):
        logits = logit([.06, .24, .42, .32])
        events = np.array([True, False, True, False])
        dates = np.array(["2025-10-01", "2025-10-01", "2025-10-01", "2025-10-02"], dtype="datetime64[D]")
        maturity = np.arange(4)
        fit = _fit_shift(logits, events, dates, maturity)
        p = expit(logits + fit["intercept"])
        self.assertAlmostEqual((p[:3].mean() + p[-1]) / 2, 1 / 3)
        self.assertEqual(_fit_shift(logits, np.ones(4, dtype=bool), dates, maturity)["intercept"], 0.0)
