import unittest

import numpy as np

from tickmark import t2_etf


class T2ObservationTests(unittest.TestCase):
    def test_optimized_state_preserves_periods_and_missing_values(self):
        data = t2_etf._fixture()
        arrays = data["returns"][:490]
        for width in t2_etf.WINDOWS:
            expected = t2_etf._compound(arrays, width, 0)
            for stage in (1, 2):
                np.testing.assert_allclose(t2_etf._compound(arrays, width, stage), expected, atol=1e-10)
        volume = data["volume"][:710]
        source = data["volume_source"][:710]
        expected = t2_etf._relative_volume(volume, source, 0)
        for stage in (1, 2):
            np.testing.assert_allclose(t2_etf._relative_volume(volume, source, stage), expected, atol=1e-10)

    def test_lagged_price_features_ignore_decision_and_future_bars(self):
        data = t2_etf._fixture()
        old = data["returns"].copy()
        new = old.copy()
        new[50:] *= 30
        for build in (t2_etf._volatility, lambda x: t2_etf._compound(x, 20, 2)):
            np.testing.assert_array_equal(build(old)[:51], build(new)[:51])
