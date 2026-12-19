import unittest
from datetime import date, timedelta

from tickmark import data, t3_direction_features as direction, t3_history


class T3DirectionFeaturesTest(unittest.TestCase):
    def setUp(self):
        first = date(2024, 1, 2)
        business_days = (d for i in range(180) if (d := first + timedelta(days=i)).weekday() < 5)
        self.days = [d.isoformat() for d in business_days][:106]
        self.sessions = {day: (day + "T14:30:00+00:00", day + "T21:00:00+00:00", day + "T21:05:00+00:00")
                         for day in self.days}
        self.panel = t3_history.PricePanel(self.sessions)
        self.changes = [0., *[((i * 23 % 53) - 26) / 1000. for i in range(1, len(self.days))]]
        level = {asset: 100. for asset in ("A", "B", "C", "U", "XLK")}
        for i, day in enumerate(self.days):
            if i:
                level["A"] *= 1. + 0.004 + 0.5 * self.changes[i - 1]
                if i == 64:
                    level["A"] *= 0.6
                level["B"] *= 1. + self.changes[i]
                level["C"] *= 1. + self.changes[i]
                level["U"] *= 1.005
            for asset, close in level.items():
                self.panel.put(asset, day, close / 1.002, close, 1000, 0, 1, 2)
        self.panel.finish()

    def loaded(self, first=60, last=98, panel=None):
        def member(sector):
            return [{"sector": sector, "benchmark": sector, "rank": 1, "trade_eligible": True,
                     "valid_from": self.days[0], "valid_to": self.days[-1],
                     "published_at": self.sessions[self.days[0]][0]}]
        manifest = {"first_decision": self.days[first], "last_decision": self.days[last], "version": "synthetic"}
        members = {asset: member(sector) for asset, sector in
                   (("A", "XLK"), ("B", "XLK"), ("C", "XLK"), ("U", None))}
        return manifest, data.HARD_STOP, self.sessions, members, panel or self.panel

    def test_normal_entry_preserves_old_eight_and_unknown_industry_labels(self):
        rows = list(direction.iter_rows(self.loaded(first=60, last=60)))
        by_asset = {row["asset"]: row for row in rows}
        a, u = by_asset["A"], by_asset["U"]
        self.assertEqual(a["base_features"], tuple(a["features"]))
        self.assertEqual(a["strength20"], a["baseline"])
        self.assertEqual(a["enhanced_features_available_at"], a["decision_at"])
        self.assertAlmostEqual(a["signal_path_features"][
            direction.SIGNAL_PATH_FEATURES.index("session_open_to_close_return")], 0.002)
        for name, schema in (("enhanced_features", direction.ENHANCED_FEATURES),
                             ("signal_path_features", direction.SIGNAL_PATH_FEATURES),
                             ("peer_context_features", direction.PEER_CONTEXT_FEATURES)):
            self.assertEqual(len(a[name]), len(schema))
            self.assertEqual(a[name][:len(direction.BASE_FEATURES)], a["base_features"])
            self.assertIsNone(u[name])
        self.assertEqual(a["peer_context_features"][-4:], (0.,) * 4)
        self.assertIsNone(u["base_features"])
        self.assertIsNone(u["y"])
        self.assertAlmostEqual(u["own_return"], 1.002 * 1.005**4 - 1.)
        self.assertIsNotNone(u["own_label_available_at"])

    def test_observable_signal_start_sign_toggle_and_leave_one_out(self):
        rows = {row["decision_at"][:10]: row for row in direction.iter_rows(self.loaded())
                if row["asset"] == "A"}
        start, following, toggle = (rows[self.days[i]] for i in (60, 61, 64))
        self.assertEqual((start["signal_at"], start["signal_direction"], start["signal_age_sessions"]),
                         (start["decision_at"], 1, 0))
        self.assertEqual(following["signal_at"], start["decision_at"])
        self.assertAlmostEqual(following["signal_realized_change"], 0.004 + 0.5 * self.changes[60])
        self.assertEqual((toggle["signal_at"], toggle["signal_direction"], toggle["signal_age_sessions"]),
                         (toggle["decision_at"], -1, 0))
        self.assertEqual(following["prior_other_peers"], 2)
        self.assertAlmostEqual(following["peer_context_features"][
            direction.PEER_CONTEXT_FEATURES.index("prior_peer_excess_mean")], self.changes[60])
        self.assertEqual(rows[self.days[80]]["peer_slope_prior_pairs"], 19)
        self.assertIsNone(rows[self.days[80]]["peer_context_features"][-1] or None)
        self.assertEqual(rows[self.days[81]]["peer_slope_prior_pairs"], 20)
        self.assertEqual(rows[self.days[81]]["peer_context_features"][-1], 1.)

    def test_forward_vintages_are_ignored_and_cutoff_decision_is_rejected(self):
        panel, revised_day = self.panel, self.days[56]
        after = self.sessions[self.days[70]][2]

        class LaterRevision:
            def get(self, key, default=None):
                bars = panel.get(key, default)
                if key[1] != revised_day or bars is None:
                    return bars
                return (*bars, dict(bars[-1], tri_close=800., published_at=after))

        fields = ("base_features", "enhanced_features", "signal_at", "signal_realized_change")
        def projection(rows):
            return [tuple(row[field] for field in fields) for row in rows]
        original = direction.iter_rows(self.loaded(last=69))
        revised = direction.iter_rows(self.loaded(last=69, panel=LaterRevision()))
        self.assertEqual(projection(original), projection(revised))
        loaded = self.loaded(last=60)
        decision_rows = data._iter_loaded(loaded, 32, independent_own=True)
        with self.assertRaisesRegex(ValueError, "Invalid T3 direction decision clock"):
            list(direction._context_rows(decision_rows, panel, self.sessions, self.days[60]))


if __name__ == "__main__":
    unittest.main()
