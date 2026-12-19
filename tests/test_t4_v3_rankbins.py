"""Unweighted thresholds over finite numeric training columns."""
import unittest
import numpy as np
from sklearn.ensemble._hist_gradient_boosting import binning
from tickmark import t4_v3_fast22 as fast
class Bins(unittest.TestCase):
    def test_ranks(self):
        rng=np.random.default_rng(1741)
        native=binning._find_binning_thresholds
        with fast.enable('denseforest') as stats:
            for n in (255,256,257,510,511,512,2048,5000,65535,65536):
                a=rng.normal(size=n)
                for x in (a,a.astype('f').astype('d'),np.round(a,1),np.zeros(n),np.arange(n,dtype=float)):
                    for m in (3,32,255):
                        np.testing.assert_array_equal(native(x,m),binning._find_binning_thresholds(x,m))
            self.assertEqual(stats['columns'],135)
            self.assertEqual(stats['fallback'],15)
