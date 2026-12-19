"""Synthetic checks for causal T4 waiting and one-shot start decisions."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest import TestCase

import numpy as np

from tickmark.t4_intraday import choose, teacher_paths
from tickmark.t4_intraday_data import _plans
from tickmark.t4_samples import prepare_minutes


class T4IntradayPolicyTests(TestCase):
    def test_static_teacher_uses_schedule_after_current_candidate(self):
        schedule = np.array([0, 2, 2, 4, 4])
        np.testing.assert_array_equal(
            teacher_paths(None, schedule),
            [2, 2, 4, 4, 4],
        )

    def test_previous_round_teacher_never_reuses_the_current_trigger(self):
        schedule = np.arange(6)
        trigger = np.array([True, False, True, False, False, True])
        np.testing.assert_array_equal(
            teacher_paths(trigger, schedule),
            [2, 2, 5, 5, 5, 5],
        )

    def test_zero_score_starts_before_later_positive_scores(self):
        scores = np.array([-1.0, 0.0, 4.0, np.nan])
        self.assertEqual(choose(scores, np.arange(4)), 1)

    def test_first_missing_score_commits_to_the_remaining_schedule(self):
        scores = np.array([-1.0, np.nan, 3.0, -1.0])
        schedule = np.array([0, 3, 3, 3])
        self.assertEqual(choose(scores, schedule), 3)

    def test_deadline_forces_an_attempt_despite_negative_scores(self):
        scores = np.array([-1.0, -2.0, -3.0])
        self.assertEqual(choose(scores, np.arange(3)), 2)


OPEN = datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc)
MINUTE = timedelta(minutes=1)
CLOSE = OPEN + 90 * MINUTE


def buy_plan(edits=None):
    bars = []
    for minute in range(90):
        start = OPEN + minute * MINUTE
        bar = dict(asset="X", session="2024-01-03", start_at=start.isoformat(),
                   end_at=(start + MINUTE).isoformat(),
                   published_at=(start + 2 * MINUTE).isoformat(),
                   status="observed", open=100, high=101, low=99, close=100, volume=1000)
        bar.update((edits or {}).get(minute, {}))
        bars.append(bar)
    index = prepare_minutes(asset="X", session_open=OPEN, session_close=CLOSE, minutes=bars)
    execution = dict(window_minutes=1, participation=1, fee_bps=0, slippage_bps=0)
    plans = _plans("X", "2024-01-03", OPEN, CLOSE, index, (), (Decimal("100"),),
                   execution, "2026-01-01")
    return next(plan for plan in plans if plan.side == "buy")


class T4IntradayMinuteTests(TestCase):
    def test_decision_precedes_execution_and_deadline_keeps_window(self):
        plan = buy_plan({
            60: {"open": 110, "high": 110},
            61: {"open": 101},
        })
        self.assertEqual(plan.first_at, OPEN + 60 * MINUTE)
        self.assertEqual(plan.deadline_at, CLOSE - 3 * MINUTE)
        self.assertEqual(plan.outcome(0)[1], 1)
        self.assertAlmostEqual(plan.outcome(0)[0], -100)
        self.assertEqual(plan.outcome(len(plan.schedule) - 1, stress=True)[1], 1)

    def test_unpublished_price_cannot_reach_current_features(self):
        ordinary = buy_plan()
        moved = buy_plan({61: {"open": 101, "high": 110, "close": 110}})
        np.testing.assert_equal(ordinary.realtime[0], moved.realtime[0])
        self.assertNotEqual(ordinary.outcome(0)[0], moved.outcome(0)[0])

    def test_certified_halt_is_a_zero_fill_while_a_gap_is_unscorable(self):
        halt = dict(status="halt", open=None, high=None, low=None, close=None, volume=0,
                    halt_evidence="synthetic exchange notice")
        missing = dict(status="missing", open=None, high=None, low=None, close=None,
                       volume=None, published_at=None)
        self.assertEqual(buy_plan({61: halt}).outcome(0)[1], 0)
        self.assertIsNone(buy_plan({61: missing}).outcome(0))
