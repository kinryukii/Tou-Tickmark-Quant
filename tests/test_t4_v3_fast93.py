import unittest
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as H
from tickmark import t4_v3_fast93 as root

class RootHistogram(unittest.TestCase):
    def test_all_bins(self):
        rng=np.random.default_rng(376)
        for n,d in ((4096,1),(5001,2),(7000,5),(65536,14),(10001,21)):
            x=np.asfortranarray(rng.integers(0,256,(n,d),dtype=np.uint8))
            x[:,0]%=3
            g=rng.standard_normal(n,dtype=np.float32)
            g[::11]*=1.e14
            h=np.ones(1,dtype=np.float32)
            idx=np.arange(n,dtype='u4')
            builder=root.grower.HistogramBuilder
            ref=builder(x,256,g,h,True,1)
            with root.enable('denseforest') as count:
                fast=root.grower.HistogramBuilder(x,256,g,h,True,1)
                for indices in (idx,idx[10:],idx[:20].copy()):
                    a=np.asarray(ref.compute_histograms_brute(indices,None))
                    b=np.asarray(fast.compute_histograms_brute(indices,None))
                    self.assertEqual(a.tobytes(),b.tobytes())
                self.assertEqual(count['roots'],1)
                self.assertEqual(count['other'],2)
    def test_regressors(self):
        rng=np.random.default_rng(184)
        x=rng.normal(size=(19827,14))
        x[::17,1]=np.nan
        y=x[:,3]**2+x[:,9]
        for kw in ({},{'loss':'quantile','quantile':.9}):
            def fit():return H(max_leaf_nodes=4,max_depth=2,max_iter=24,early_stopping=False,random_state=47,**kw).fit(x,y)
            a=fit()
            with root.enable('denseforest') as hits:
                b=fit()
                self.assertTrue(hits['roots'])
            for (s,),(t,) in zip(a._predictors,b._predictors,strict=True):
                self.assertEqual(s.nodes.tobytes(),t.nodes.tobytes())
            self.assertEqual(a.predict(x).tobytes(),b.predict(x).tobytes())
