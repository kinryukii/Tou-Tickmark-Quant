import unittest
from datetime import date, timedelta

from tickmark import t3_history, t3_industry_features


class T3IndustryFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.days = [(date(2025, 1, 2) + timedelta(days=i)).isoformat() for i in range(22)]
        self.sessions = {day: (day + "T14:30:00+00:00", day + "T21:00:00+00:00",
                               day + "T21:05:00+00:00") for day in self.days}

    def panel(self, future_level=750., *, break_etf=False):
        panel = t3_history.PricePanel(self.sessions)
        for i, day in enumerate(self.days):
            level = 100. * 1.01 ** i if i < 21 else future_level
            panel.put("XLK", day, level, level, 0, 0, 1, 3, break_etf and i == 10)
            panel.put("XLF", day, 100., 100., 0, 0, 1, 3)
        for asset, end in (("A", 110.), ("B", 90.), ("D", 120.)):
            for day, level in zip(self.days[19:21], (100., end)):
                panel.put(asset, day, level, level, 100, 0, 1, 2)
        panel.finish()
        return panel

    def rows(self, index=20):
        clock = self.sessions[self.days[index]][2]
        return [dict(asset=asset, benchmark=industry, decision_at=clock, features=None, y=None)
                for asset, industry in (("A", "XLK"), ("B", "XLK"), ("C", "XLK"),
                                        ("D", "XLF"), ("E", None))]

    def test_context_uses_full_point_in_time_industry_section(self):
        rows = self.rows()
        result = list(t3_industry_features.iter_context(rows, self.panel()))
        self.assertEqual([row for row, _ in result], rows)
        context = result[0][1]
        self.assertIs(context, result[1][1])
        self.assertIs(context, result[2][1])
        self.assertEqual(context["features_available_at"], rows[0]["decision_at"])
        self.assertEqual((context["member_count"], context["observed_member_count"]), (3, 2))
        expected = (1.01 ** 5 - 1, 1.01 ** 20 - 1, 0., 0.5, 0.1, 2 / 3)
        for actual, field in zip(context["features"], expected, strict=True):
            self.assertAlmostEqual(actual, field)
        self.assertEqual(result[3][1]["features"], (0., 0., 0., 1., 0., 1.))
        self.assertIn("no historical industry", result[4][1]["missing_reason"])

    def test_future_bar_and_label_cannot_change_an_earlier_context(self):
        rows = self.rows()
        original = list(t3_industry_features.iter_context(rows, self.panel()))
        changed_rows = [dict(row, y=1000.0) for row in rows]
        changed = list(t3_industry_features.iter_context(changed_rows, self.panel(future_level=0.01)))
        self.assertEqual([context for _, context in original], [context for _, context in changed])

    def test_discontinuous_and_unpublished_bars_are_unavailable(self):
        rows = self.rows()
        broken = list(t3_industry_features.iter_context(rows, self.panel(break_etf=True)))
        self.assertIsNone(broken[0][1]["features"])
        self.assertIn("discontinuous", broken[0][1]["missing_reason"])

        inner = self.panel()

        class LateMemberPanel:
            sessions, index, days = inner.sessions, inner.index, inner.days

            def get(self, key, default=None):
                if key == ("B", inner.days[20]):
                    bar, = inner.get(key)
                    return (dict(bar, published_at=inner.sessions[inner.days[21]][2]),)
                return inner.get(key, default)

        late = list(t3_industry_features.iter_context(rows, LateMemberPanel()))
        self.assertEqual(late[0][1]["observed_member_count"], 1)
        self.assertEqual(late[0][1]["features"][-3:], (1., 0., 1 / 3))

    def test_requires_ordered_unique_candidates(self):
        rows = self.rows()
        with self.assertRaisesRegex(ValueError, "Duplicate candidate"):
            list(t3_industry_features.iter_context([rows[0], rows[0]], self.panel()))
        with self.assertRaisesRegex(ValueError, "Out-of-order"):
            list(t3_industry_features.iter_context(rows + self.rows(19), self.panel()))


if __name__ == "__main__":
    unittest.main()
