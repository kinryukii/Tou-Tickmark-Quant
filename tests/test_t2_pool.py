import unittest

import numpy as np

from tickmark import methods, t2_pool


class T2PoolTests(unittest.TestCase):
    def test_small_sector_predictions_shrink_toward_global_intercept(self):
        x = np.zeros((16, 13))
        x[:, 10] = 12
        x[:8, 11] = x[8:, 12] = 1
        model = methods._model(t2_pool.METHOD).fit(x, np.r_[np.ones(8), -np.ones(8)])
        small, large = x[0].copy(), x[0].copy()
        small[10], large[10] = 1, 30
        tiny, wide = model.predict(np.array([small, large]))
        center = model.regressor_.intercept_
        self.assertLess(abs(tiny - center), abs(wide - center))

    def test_future_coverage_does_not_change_the_decision_roster(self):
        def point(price, time):
            return ({"tri_segment": 0, "tri_open": price, "tri_close": price, "published_at": time},)
        prices = {("A", "01"): point(99, "01T21"), ("A", "02"): point(100, "02T21"),
                  ("A", "03"): point(101, "03T21"), ("A", "07"): point(106, "07T21")}
        before = t2_pool._pool_row(prices, "A", "02", "01", "03", "07", "02T22")
        del prices["A", "07"]
        after = t2_pool._pool_row(prices, "A", "02", "01", "03", "07", "02T22")
        self.assertEqual(before[0], after[0])
        self.assertIsNone(after[1])
        self.assertIsNone(t2_pool._basket([before[1], after[1]]))

    def test_partial_label_keeps_fixed_sector_weights_and_checks_coverage(self):
        members = [(.1, "07T21")] * 4 + [None]
        parent = (.02, "07T22")
        value, latest = t2_pool._basket(members, .80, fill=parent)
        self.assertAlmostEqual(value - parent[0], .8 * (.1 - .02))
        self.assertEqual(latest, parent[1])
        self.assertIsNone(t2_pool._basket(members, .95, fill=parent))

    def test_allocation_preserves_exposure_and_caps_and_missing_inputs_fall_back(self):
        base = {"A": .35, "B": .30, "C": .25, "D": .10}
        caps = dict.fromkeys(base, .35)
        result = t2_pool._shift(base, caps, {"A": -1, "B": -2, "C": 2})
        self.assertAlmostEqual(sum(result.values()), sum(base.values()))
        self.assertEqual(result["D"], base["D"])
        self.assertGreater(result["C"], base["C"])
        self.assertTrue(all(0 <= result[k] <= caps[k] and abs(result[k] - base[k]) <= .025 + 1e-12
                            for k in base))
        self.assertEqual(t2_pool._shift(base, caps, {"A": 1}), base)
