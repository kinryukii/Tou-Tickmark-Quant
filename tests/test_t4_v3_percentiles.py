"""Numeric-only histogram parity, no market input."""
import unittest
import numpy as np
from sklearn.ensemble._hist_gradient_boosting import binning
from tickmark import t4_v3_fast21 as opt

class Histogram(unittest.TestCase):
    def test_bins(self):
        native=binning._find_binning_thresholds
        rng=np.random.default_rng(1741)
        with opt.enable('conditional') as counts:
            for n in (1,24,257,400,4000):
                a=rng.normal(size=n)
                for x in (a,np.round(a,2),np.arange(n,dtype=float),np.zeros(n)):
                    for w in (rng.uniform(.1,3,n),np.ones(n),np.full(n,1./51)):
                        if n>10:
                            w[1:4]=0
                            x[9]=np.nan
                        for m in (8,255):
                            ref=native(x,m,w)
                            candidate=binning._find_binning_thresholds(x,m,w)
                            self.assertEqual(ref.tobytes(),candidate.tobytes())
            self.assertGreater(counts['columns'],100)
            self.assertEqual(counts['fallback'],0)
        self.assertIs(native,binning._find_binning_thresholds)
