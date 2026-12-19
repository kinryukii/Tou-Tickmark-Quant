"""Synthetic paired-order and point-in-time boundary checks."""
from datetime import datetime, timedelta, timezone
from unittest import TestCase

from tickmark.t4_samples import sample_pair, FEATURES

OPEN = datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc)
STEP = timedelta(minutes=1)


def source(delay=0):
    bars = []
    for i in range(90):
        start = OPEN + i * STEP
        bars.append(dict(asset="X", session="2024-01-03", start_at=start.isoformat(),
                         end_at=(start + STEP).isoformat(), status="observed",
                         published_at=(start + STEP + timedelta(seconds=delay)).isoformat(),
                         open=100, high=101, low=99, close=100, volume=20))
    return dict(asset="X", decision_at=OPEN + 30 * STEP, session_open=OPEN, session_close=OPEN + 90 * STEP,
                prior_daily=dict(session="2024-01-02", published_at="2024-01-02T21:05:00Z",
                                 open=99, close=101, volume=500, price_basis="as_traded"),
                minutes=bars, quantity=10, participation=1, fee_bps=10, window_minutes=1)


class TestT4Samples(TestCase):
    def test_common_terminal_partial_fills_both_directions(self):
        for side, prices, mark, expected in (("buy", (100, 104), 110, -193.6),
                                              ("sell", (109, 105), 103, 46.14)):
            with self.subTest(side=side):
                args = source()
                args["minutes"][30].update(open=prices[0], high=112, volume=4)
                args["minutes"][40].update(open=prices[1], high=112, close=mark)
                row = next(r for r in sample_pair(**args) if r["side"] == side)
                self.assertAlmostEqual(row["y"], expected)
                self.assertEqual(row["now_fill_fraction"], .4)
                self.assertEqual(row["wait_fill_fraction"], 1)
                self.assertEqual(row["label_available_at"], (OPEN + 41 * STEP).isoformat())
                self.assertEqual(len(row["features"]), len(FEATURES))
                self.assertEqual(row["features_available_at"], args["decision_at"].isoformat())
                self.assertEqual(row["evidence"], "minute_execution_proxy")

    def test_missing_features_and_labels_are_independent(self):
        args = source()
        good = sample_pair(**args)[0]
        args["minutes"][40].update(status="missing", published_at=None, volume=None)
        future_missing = sample_pair(**args)[0]
        self.assertEqual(future_missing["features"], good["features"])
        self.assertFalse(future_missing["missing_reason"])
        self.assertIsNone(future_missing["y"])
        self.assertEqual(future_missing["label_missing_reason"], "minute_missing")
        args = source()
        args["prior_daily"].update(published_at="2024-01-03T15:01:00Z")
        late_daily = sample_pair(**args)[0]
        self.assertIsNone(late_daily["features"])
        self.assertEqual(late_daily["y"], good["y"])
        self.assertEqual(late_daily["missing_reason"], "prior_daily_not_yet_published")
        args = source()
        args["minutes"][21].update(status="missing", published_at=None, volume=None)
        history_missing = sample_pair(**args)[0]
        self.assertIsNone(history_missing["features"])
        self.assertEqual(history_missing["y"], good["y"])

    def test_zero_halt_and_publication_delay(self):
        args = source(delay=4)
        args.update(decision_at=OPEN + 60 * STEP, window_minutes=2)
        args["minutes"][59]["close"] = 1000    # unobservable at t=60
        args["minutes"][60].update(status="zero", volume=0)
        args["minutes"][61].update(status="halt", open=None, close=None, volume=0, halt_evidence="synthetic")
        row = sample_pair(**args)[0]
        self.assertEqual(row["features"][FEATURES.index("minute_lag")], 1)
        self.assertEqual(row["features"][FEATURES.index("return_5m")], 0)
        self.assertEqual(row["now_fill_fraction"], 0)
        self.assertIsNone(row["now_deviation_bps"])
        self.assertIsNone(row["wait_move_bps"])
        self.assertTrue(row["label_available_at"].endswith("15:42:04+00:00"))
        args["minutes"][61]["published_at"] = None
        self.assertTrue(sample_pair(**args)[0]["label_missing_reason"])

    def test_terminal_halt_uses_only_supported_mark_and_maturity(self):
        args = source()
        args["minutes"][40].update(status="halt", volume=0, close=None, halt_evidence="synthetic")
        args["minutes"][39]["published_at"] = "2024-01-03T15:14:00Z"
        row = sample_pair(**args)[0]
        self.assertEqual(row["wait_fill_fraction"], 0)
        self.assertEqual(row["label_available_at"], "2024-01-03T15:14:00+00:00")
        args["minutes"][39].update(status="missing", published_at=None)
        self.assertIsNone(sample_pair(**args)[0]["y"])

    def test_grid_asset_and_cutoff(self):
        for change in (dict(decision_at=OPEN + 45 * STEP), dict(session_close=OPEN + 40 * STEP),
                       dict(asset="Y"), dict(window_minutes=0), dict(participation=1.1),
                       dict(session_open=OPEN.replace(year=2026), decision_at=OPEN.replace(year=2026) + 30*STEP,
                            session_close=OPEN.replace(year=2026) + 90*STEP)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                sample_pair(**{**source(), **change})
        args = source()
        args["minutes"][40]["published_at"] = "2026-01-01T00:00:00Z"
        row = sample_pair(**args)[0]
        self.assertEqual(row["label_missing_reason"], "label_immature_at_cutoff")
        self.assertIsNotNone(row["features"])