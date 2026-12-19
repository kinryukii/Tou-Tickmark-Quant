"""Only generated prices; compare extension rows against the original T4 teacher."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

from test_t4_intraday import MINUTE, OPEN, buy_plan
from test_t4_intraday_bulk import _case
from tickmark import t4_candidate_rows as rows
from tickmark import t4_intraday


class _Teacher:
    def predict(self, x):
        # A frozen deterministic two-clock wait/attempt pattern.
        return np.where(x[:, 1] % 7 == 0, 1.0, -1.0)


class CandidateRowsTests(TestCase):
    def test_sequence_ends_at_latest_release_and_keeps_chronological_channels(self):
        plan = buy_plan({
            29: {"volume": 3},
            58: {"open": 100, "high": 109, "low": 98, "close": 105, "volume": 7},
            59: {"volume": 11},
        })
        seq = rows.seq_for_plan(plan)
        self.assertEqual(seq.shape, (len(plan.schedule), 30, 3))
        self.assertEqual(seq.dtype, np.float32)
        self.assertAlmostEqual(float(seq[0, 0, 2]), np.log1p(3))
        np.testing.assert_allclose(seq[0, -1], [0.05, 109 / 98 - 1, np.log1p(7)])
        self.assertAlmostEqual(float(seq[1, -1, 2]), np.log1p(11), places=6)
        sell = rows.seq_for_plan(replace(plan, side="sell"), [0])
        np.testing.assert_array_equal(sell[0, :, 1:], seq[0, :, 1:])
        np.testing.assert_array_equal(sell[0, :, 0], -seq[0, :, 0])
        with self.assertRaises(IndexError):
            rows.seq_for_plan(plan, [len(plan.schedule)])

    def test_hidden_interior_bar_and_later_prices_cannot_reach_shared_decisions(self):
        base = buy_plan()
        edited = buy_plan({65: {"high": 999, "close": 999, "volume": 91000}})
        # Bar 65 is first published at clock 67.
        np.testing.assert_array_equal(rows.seq_for_plan(base)[:7], rows.seq_for_plan(edited)[:7])
        self.assertFalse(np.array_equal(rows.seq_for_plan(base)[7], rows.seq_for_plan(edited)[7]))
        delayed = buy_plan({48: {"published_at": (OPEN + 62 * MINUTE).isoformat()}})
        self.assertTrue(np.isnan(rows.seq_for_plan(delayed, [0, 1])).all())
        self.assertTrue(np.isfinite(rows.seq_for_plan(delayed, [2])).all())
        gap = buy_plan({48: {"status": "missing", "published_at": None, "volume": None}})
        self.assertTrue(np.isnan(rows.seq_for_plan(gap, [0])).all())

    def test_finite_rows_match_original_sample_labels_and_replay_indices(self):
        original = _case(window=3, mixed=True)
        # Reorder sides, include multiple sizes, repeated assets and one
        # unfunded label day. Trading eligibility must not reduce training.
        plans = [replace(original[3], trade_eligible=False), original[0],
                 replace(original[1], maturity=None), original[2], original[1]]
        teacher = {side: (_Teacher(), _Teacher()) for side in ("buy", "sell")}
        scores = t4_intraday._predict(teacher, plans, "realtime")
        old = t4_intraday._samples(plans[0].day, plans, scores, step=3)
        batch = rows.fit_day(plans, teacher, 3, return_indices=True)
        simple = rows.fit_day(plans, teacher, 3)
        for side, (x, s, y, assets, plan_ids, offsets) in batch.items():
            old_x, _, old_y = old[side]
            np.testing.assert_array_equal(x, old_x[np.isfinite(old_y)])
            np.testing.assert_array_equal(y, old_y[np.isfinite(old_y)])
            for actual, expected in zip(simple[side], batch[side][:4], strict=True):
                np.testing.assert_array_equal(actual, expected)
            for i in np.unique(plan_ids):
                use = plan_ids == i
                plan = plans[i]
                np.testing.assert_array_equal(assets[use], np.repeat(plan.asset, use.sum()))
                np.testing.assert_allclose(x[use], plan.realtime[offsets[use]].astype(np.float32))
                np.testing.assert_array_equal(s[use], rows.seq_for_plan(plan)[offsets[use]])
            self.assertNotIn(2, plan_ids)
        self.assertIn(0, batch["sell"][4])
        self.assertEqual(rows.fit_day(plans, None, 1), {})
        with self.assertRaisesRegex(ValueError, "one session"):
            rows.fit_day([plans[0], replace(plans[0], day="2025-08-14")], teacher, 3)