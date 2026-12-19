import unittest
from datetime import date, timedelta

from tickmark import t6_lines


class StopTakeLinesTest(unittest.TestCase):
    def setUp(self):
        first = date(2025, 1, 1)
        self.days = [(first + timedelta(days=i)).isoformat() for i in range(62)
                     if (first + timedelta(days=i)).weekday() < 5]
        self.sessions = {d: tuple(d + t for t in ("T14:30:00+00:00", "T21:00:00+00:00", "T21:05:00+00:00"))
                         for d in self.days}
        self.prices = {("X", d): [dict(open=100., high=109., low=94., close=100., split_ratio=1.,
                                       published_at=self.sessions[d][1])] for d in self.days}

    def lines(self, i=32):
        return t6_lines.forecast("X", self.days[i], self.sessions, self.prices, "synthetic")

    def test_prices_maturity_and_future_revision(self):
        expected = self.lines()
        self.assertEqual((expected["stop_loss"]["price"], expected["take_profit"]["price"]), (94., 109.))
        self.assertEqual(expected["valid_sessions"], self.days[33:38])
        self.assertIsNone(self.lines(17)["stop_loss"]["price"])
        self.prices["X", self.days[32]].append(dict(self.prices["X", self.days[32]][0],
                                                   close=108., published_at=self.sessions[self.days[33]][1]))
        self.prices["X", self.days[33]][0].update(high=999., low=1.)
        self.assertEqual(self.lines(), expected)

    def test_stale_reference_and_missing_bridge(self):
        self.prices["X", self.days[32]][0].update(close=None, split_ratio=2.)
        lines = self.lines()
        self.assertEqual(lines["reference_session"], self.days[31])
        self.assertEqual(lines["stop_loss"]["price"], 47.)
        self.prices["X", self.days[32]][0]["split_ratio"] = None
        lines = self.lines()
        self.assertIsNone(lines["stop_loss"]["price"])
        self.assertAlmostEqual(lines["stop_loss"]["reference_unit_price"], 94.)
        self.assertEqual(lines["stop_loss"]["reason"], "unverified_split_bridge")
        self.assertEqual(t6_lines.first_touch(lines, {})["event"], "incomplete_split_history")
        bars = {self.days[32]: {"split_ratio": 2.},
                self.days[33]: dict(open=47., high=51., low=46., split_ratio=1.)}
        self.assertEqual(t6_lines.first_touch(lines, bars), {"event": "stop_loss", "session": self.days[33]})
        self.assertIsNone(lines["stop_loss"]["price"])

    def test_first_touch_split_open_order_and_expiry(self):
        lines = self.lines()
        days = lines["valid_sessions"]
        bars = {d: dict(open=100., high=102., low=96., split_ratio=1.) for d in days}
        self.assertEqual(t6_lines.first_touch(lines, bars)["event"], "expired")
        bars[days[0]].update(open=50., high=51., low=48., split_ratio=2.)
        bars[days[1]].update(open=50., high=54.5, low=47.)
        self.assertEqual(t6_lines.first_touch(lines, bars), {"event": "ambiguous_both", "session": days[1]})
        bars[days[1]]["open"] = 47.
        self.assertEqual(t6_lines.first_touch(lines, bars)["event"], "stop_loss")
        bars[days[1]]["open"] = 54.5
        self.assertEqual(t6_lines.first_touch(lines, bars)["event"], "take_profit")
        del bars[days[0]]
        self.assertEqual(t6_lines.first_touch(lines, bars), {"event": "incomplete", "session": days[0]})

    def test_missing_or_flat_tails(self):
        from decimal import Decimal
        levels = t6_lines._price_lines(100, {"downside": None, "upside": 0.}, Decimal(1))
        self.assertEqual(levels["stop_loss"]["reason"], "insufficient_mature_history")
        self.assertEqual(levels["take_profit"]["reason"], "no_distinct_positive_price")
        self.assertEqual(t6_lines.first_touch(levels, {})["event"], "no_active_lines")

    def test_lookup_checks_cutoff_before_opening_delivery(self):
        with self.assertRaisesRegex(ValueError, "before the cutoff"):
            t6_lines.command("X", "2026-01-01")
