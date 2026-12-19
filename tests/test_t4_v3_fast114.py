import unittest
import numpy as np
from tickmark import t4_v3_fast111 as before,t4_v3_fast114 as opt,t4_research_models as tab
from tests import test_t4_v3_fast111 as baseline

class Cubic(unittest.TestCase):
    def test_original_cases(self):
        with opt.temporary(baseline,'fast',opt):
            baseline.TestCubic('test_clipped_features').test_clipped_features()
            baseline.TestCubic('test_fit_and_other_methods').test_fit_and_other_methods()
    def test_edges(self):
        rng=np.random.default_rng(114)
        for w in [1,2,3,5,14,27]:
            m=tab._Features('gam',np.zeros(w),np.ones(w))
            with before.enable('smooth'):
                for n in [1,2,3,4,5,9,1025,3001]:
                    z=rng.uniform(-5.,5.,(n,w))
                    z[::5]=-0.
                    a=m(z)
                    with opt.enable('smooth'):b=m(z)
                    self.assertTrue(a.tobytes()==b.tobytes(),(n,w))
        for bad in (np.nan,np.inf,-np.inf):
            x=np.zeros(20)
            x[5]=bad
            self.assertEqual(opt.library()(x,len(x),np.empty(8*len(x))),1)
