import math
import unittest
from datetime import date, timedelta

from tickmark import t3_history, t3_residual_momentum as momentum


class T3ResidualMomentumTest(unittest.TestCase):
    def setUp(self):
        start = date(2024, 1, 2)
        days = [start + timedelta(days=i) for i in range(220)]
        self.days = [day.isoformat() for day in days if day.weekday() < 5][:142]
        self.sessions = {day: (day + "T14:30:00+00:00", day + "T21:00:00+00:00",
                               day + "T21:05:00+00:00") for day in self.days}

    def prices(self, *, stock_break=False, future=1., flat_market=False, no_industry_risk=False):
        panel = t3_history.PricePanel(self.sessions)
        market = {}
        market_level, industry_level, stock_level = 100., 100., 100.
        for i, day in enumerate(self.days):
            if i:
                market_return = 0. if flat_market else 0.008 * math.sin(i)
                industry_return = 0.003 + 1.3 * market_return
                if not no_industry_risk:
                    industry_return += 0.004 * math.cos(i)
                excess = 0. if i <= 120 else 0.0002 * (i - 120)
                stock_return = 0.002 + 0.2 * market_return + 0.7 * industry_return + excess
                market_level *= math.exp(market_return)
                industry_level *= math.exp(industry_return)
                stock_level *= math.exp(stock_return)
            scale = future if i == 141 else 1.
            market[day] = market_level * scale
            benchmark = industry_level * scale
            stock = stock_level * scale
            panel.put("XLK", day, benchmark, benchmark, 0, 0, 1, 3, i in (50, 110))
            panel.put("ABC", day, stock, stock, 100, 0, 1, 2, stock_break and i == 103)
        panel.finish()
        return panel, market

    def row(self, i=140):
        return {"asset": "ABC", "benchmark": "XLK", "y": None,
                "decision_at": self.sessions[self.days[i]][2]}

    def context(self, panel, market, i=140):
        (row, context), = momentum.iter_context([self.row(i)], panel, market)
        self.assertEqual(row, self.row(i))
        return context

    def test_uses_disjoint_fit_window_and_frozen_coefficients(self):
        panel, market = self.prices()
        context = self.context(panel, market)
        self.assertEqual(context["features_available_at"], self.row()["decision_at"])
        self.assertIsNone(context["missing_reason"])
        self.assertAlmostEqual(context["features"][0], 0.042, places=12)
        self.assertGreater(panel.get(("XLK", self.days[140]))[0]["tri_segment_start"], self.days[0])

    def test_preserves_prior_feature_when_forward_prices_or_later_revisions_change(self):
        panel, market = self.prices(future=100.)
        asof_day, after_day = self.days[100], self.days[141]

        class WithLaterRevisions:
            days, index, sessions = panel.days, panel.index, panel.sessions

            def get(self, key, default=None):
                rows = panel.get(key, default)
                if key[1] != asof_day or not rows:
                    return rows
                revised = dict(rows[-1], published_at=self.sessions[after_day][2],
                               close=1000., tri_close=1000.)
                return (*rows, revised)

        original = self.context(*self.prices())
        revised_rows = [dict(self.row(), y=0.8)]
        (_, revised), = momentum.iter_context(revised_rows, WithLaterRevisions(), market)
        self.assertEqual(original, revised)

    def test_keeps_missing_rows_and_rejects_insufficient_or_singular_histories(self):
        panel, market = self.prices(stock_break=True)
        broken = self.context(panel, market)
        self.assertIsNone(broken["features"])
        self.assertIn("stock history", broken["missing_reason"])
        self.assertIn("insufficient", self.context(panel, market, i=139)["missing_reason"])
        del market[self.days[67]]
        self.assertIn("SPY history", self.context(panel, market)["missing_reason"])
        self.assertIn("rank-deficient SPY", self.context(*self.prices(flat_market=True))["missing_reason"])
        self.assertIn("rank-deficient market and industry",
                      self.context(*self.prices(no_industry_risk=True))["missing_reason"])
        with self.assertRaisesRegex(ValueError, "invalid historical T3 decision clock"):
            list(momentum.iter_context([self.row()], panel, market, cutoff=self.days[140]))


if __name__ == "__main__":
    unittest.main()
