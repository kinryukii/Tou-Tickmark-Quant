import unittest

import numpy as np

from tickmark.t2_etf_data import close_returns


class ETFArchiveTests(unittest.TestCase):
    def test_adjacent_cross_section_keeps_gaps_and_no_initial_return(self):
        prices = np.array([[100., np.nan, 100.], [101., np.nan, np.nan], [100., 25., 102.], [99., 26., 103.]])
        r = close_returns(prices)
        self.assertTrue(np.isnan(r[0]).all())
        self.assertAlmostEqual(r[1, 0], .01)
        self.assertTrue(np.isnan(r[2, 1]))
        self.assertAlmostEqual(r[3, 1], .04)
        self.assertTrue(np.isnan(r[2, 2]))
        self.assertAlmostEqual(r[3, 2], 103 / 102 - 1)

