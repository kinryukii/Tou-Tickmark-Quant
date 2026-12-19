"""Hand-calculated checks for T4 as-of actions and settlement evidence."""
from datetime import datetime, timezone
from decimal import Decimal
import unittest

import numpy as np

from tickmark import t4_samples
from tickmark.t4_intraday_data import NORMAL_DELAY, STEP, _plans
from tickmark.t4_research_replay import paths, settle, trace


DAY = "2025-08-13"
OPEN = datetime(2025, 8, 13, 13, 30, tzinfo=timezone.utc)
CLOSE = OPEN + 390 * STEP
WINDOW = 3
FIRST = 60 + NORMAL_DELAY


def _plans_for(*, omit=(), halt=(), zero=(), prices=None, volumes=None):
    prices = prices or {}
    volumes = volumes or {}
    bars = []
    for i in range(390):
        if i in omit:
            continue
        price = prices.get(i, 110 if i == 389 else 100)
        status = "halt" if i in halt else "zero" if i in zero else "observed"
        bars.append(dict(
            asset="X", session=DAY, start_at=(OPEN + i * STEP).isoformat(),
            end_at=(OPEN + (i + 1) * STEP).isoformat(),
            published_at=(OPEN + (i + 2) * STEP).isoformat(),
            status=status, halt_evidence="verified halt" if status == "halt" else None,
            open=None if status == "halt" else price,
            high=None if status == "halt" else price,
            low=None if status == "halt" else price,
            close=None if status == "halt" else price,
            volume=volumes.get(i, 1000) if status == "observed" else 0,
        ))
    index = t4_samples.prepare_minutes(asset="X", session_open=OPEN, session_close=CLOSE,
                                      minutes=bars)
    return _plans(
        "X", DAY, OPEN, CLOSE, index, (), (Decimal("10"),),
        {"window_minutes": WINDOW, "participation": "0.1", "fee_bps": 0, "slippage_bps": 0},
        "2026-01-01",
    )


class T4ReplayContractTests(unittest.TestCase):
    def test_terminal_mark_does_not_control_action_or_known_fill(self):
        normal = _plans_for()[0]
        missing_mark = _plans_for(omit={389})[0]
        scores = np.zeros(len(normal.schedule))
        self.assertEqual(trace(normal, scores), trace(missing_mark, scores))
        self.assertIsNotNone(settle(normal, 0)["cost_bps"])
        settled = settle(missing_mark, 0)
        self.assertIsNone(settled["cost_bps"])
        self.assertEqual(settled["known_fill_fraction"], 1)
        self.assertTrue(settled["fill_complete_evidence"])
        self.assertEqual(settled["cost_reason"], "terminal_mark_unavailable")

    def test_full_fill_before_gap_survives_and_partial_before_gap_stays_known(self):
        full = _plans_for(omit={FIRST + 1}, prices={FIRST: 102})[0]
        partial = _plans_for(omit={FIRST + 1}, volumes={FIRST: 40})[0]
        completed = settle(full, 0)
        self.assertAlmostEqual(completed["cost_bps"], 200)
        self.assertEqual(completed["known_fill_fraction"], 1)
        self.assertTrue(completed["fill_complete_evidence"])
        self.assertEqual(completed["fill_reason"], "filled_before_data_gap")
        unresolved = settle(partial, 0)
        self.assertEqual(unresolved["known_fill_fraction"], 0.4)
        self.assertFalse(unresolved["fill_complete_evidence"])
        self.assertIsNone(unresolved["cost_bps"])
        self.assertEqual(unresolved["fill_reason"], "execution_data_gap")

    def test_persistent_wait_forces_one_deadline_attempt_and_distinguishes_no_trade(self):
        normal = _plans_for()[0]
        deadline = len(normal.schedule) - 1
        self.assertGreater(deadline, 10)
        start = FIRST + deadline
        halted = _plans_for(halt=range(start, start + WINDOW))[0]
        zero_volume = _plans_for(zero=range(start, start + WINDOW))[0]
        missing = _plans_for(omit={start})[0]
        scores = np.full(len(normal.schedule), -1.0)
        for plan in (halted, zero_volume, missing):
            self.assertEqual(trace(plan, scores),
                             dict(start=deadline, reason="deadline_attempt", fallback_at=None))
        for plan, reason in ((halted, "certified_halt_no_fill"), (zero_volume, "certified_zero_no_fill")):
            settled = settle(plan, deadline)
            self.assertEqual(settled["known_fill_fraction"], 0)
            self.assertTrue(settled["fill_complete_evidence"])
            self.assertAlmostEqual(settled["cost_bps"], 1000)
            self.assertEqual(settled["fill_reason"], reason)
        gap = settle(missing, deadline)
        self.assertEqual(gap["known_fill_fraction"], 0)
        self.assertFalse(gap["fill_complete_evidence"])
        self.assertIsNone(gap["cost_bps"])

    def test_missing_realtime_score_records_which_minute_caused_fallback(self):
        plan = _plans_for()[0]
        plan.schedule[12] = 20
        scores = np.full(len(plan.schedule), -1.0)
        scores[12] = np.nan
        scores[15] = 1
        self.assertEqual(trace(plan, scores),
                         dict(start=20, reason="missing_features_fallback", fallback_at=12))
        scores[12] = -1
        self.assertEqual(trace(plan, scores),
                         dict(start=15, reason="model_trigger", fallback_at=None))

    def test_complete_immediate_and_fixed_ten_recover_prior_104_108_cost_differences(self):
        for plan in _plans_for(prices={FIRST: 101, FIRST + 10: 104}):
            starts = [trace(plan, fixed=0)["start"], trace(plan, fixed=10)["start"]]
            for stress in (False, True):
                old = plan.outcomes(starts, stress=stress)
                new = paths(plan, starts, stress=stress)
                np.testing.assert_allclose(new[:, 1], old[:, 1], atol=1e-12, rtol=0)
                np.testing.assert_array_equal(new[:, 2], [1, 1])
                np.testing.assert_allclose(new[:, 3], old[:, 2], atol=1e-8, rtol=0)
                self.assertAlmostEqual(new[1, 0] - new[0, 0], old[0, 0] - old[1, 0], places=8)
            expected = [100, 400] if plan.side == "buy" else [-100, -400]
            np.testing.assert_allclose(paths(plan, starts)[:, 0], expected, atol=1e-8, rtol=0)

    def test_missing_reference_preserves_fills_independent_of_buying_power(self):
        buy, sell = _plans_for(omit=range(FIRST))
        purchased, sold = settle(buy, 0), settle(sell, 0)
        self.assertEqual(purchased["fill_reason"], "sizing_reference_unavailable")
        self.assertFalse(purchased["fill_complete_evidence"])
        self.assertEqual(sold["known_fill_fraction"], 1)
        self.assertTrue(sold["fill_complete_evidence"])
        for settled in (purchased, sold):
            self.assertEqual(settled["cost_reason"], "decision_reference_unavailable")
            self.assertIsNone(settled["cost_bps"])


if __name__ == "__main__":
    unittest.main()

