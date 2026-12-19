import unittest

import numpy as np

from tickmark import t2_clusters, t2_structure


class SectorClustersTests(unittest.TestCase):
    def test_training_state_ignores_same_day_and_future(self):
        panel = t2_structure._fixture()
        days = panel["sessions"][:150]
        original = {**panel, "sessions": days, "decision_at": panel["decision_at"][:150],
                    "returns": panel["returns"][:150]}
        shocked = {**original, "returns": original["returns"].copy()}
        shocked["returns"][115:] *= 3
        rows = []
        rows2 = []
        t2_clusters.evaluate(original, t2_structure._fake_signals(original),
                             cutoff="2026-01-01", forecast_sink=rows.append)
        t2_clusters.evaluate(shocked, t2_structure._fake_signals(shocked),
                             cutoff="2026-01-01", forecast_sink=rows2.append)
        self.assertTrue(rows)
        cutoff = days[115]
        self.assertEqual([r for r in rows if r["session"] <= cutoff],
                         [r for r in rows2 if r["session"] <= cutoff])

    def test_groups_and_stability_preserve_fixed_fixture(self):
        panel = t2_structure._fixture()
        panel["sessions"] = panel["sessions"][:195]
        panel["decision_at"] = panel["decision_at"][:195]
        panel["returns"] = panel["returns"][:195]
        baseline = list(t2_structure._fake_signals(panel))
        one, two = [], []
        first = t2_clusters.evaluate(panel, iter(baseline), cutoff="2026-01-01", stage=0, forecast_sink=one.append)
        second = t2_clusters.evaluate(panel, iter(baseline), cutoff="2026-01-01", stage=2, forecast_sink=two.append)
        self.assertEqual(one, two)
        self.assertEqual(first["coverage"], second["coverage"])
        self.assertGreater(first["coverage"]["paired_previous_dates"], 0)

    def test_refuses_protected_sessions(self):
        with self.assertRaisesRegex(ValueError, "development"):
            t2_clusters.evaluate({"returns": np.zeros((1, 3)), "sessions": ("2026-01-01",),
                                  "symbols": ("SPY", "A", "B")}, (), cutoff="2026-01-01")
