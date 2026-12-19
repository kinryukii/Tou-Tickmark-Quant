import unittest
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as H
from tickmark import t4_v3_fast145 as opt,t4_v3_fast144 as bins,t4_v3_fast93 as root

class IntradayChildren(unittest.TestCase):
    def test_parent_and_unsupported_sizes(self):
        for d in (5,6,14):
            n=22837
            rng=np.random.default_rng(d+19)
            x=np.asfortranarray(rng.integers(0,256,(n,d),dtype='u1'))
            g=rng.normal(size=n).astype('f')
            g[::7]*=1.e13
            ix=rng.permutation(n).astype('u4')
            args=(x,256,g,np.ones(1,'f'),True,1)
            old=root.grower.HistogramBuilder(*args)
            with root.enable('intraday'),opt.enable('intraday') as stats:
                actual=root.grower.HistogramBuilder(*args)
                # Real root first. Keep the adversarial re-entry after the child test.
                for order in (np.arange(n,dtype='u4'),ix[:4095],ix[:4096],ix[:n//2],ix):
                    a=old.compute_histograms_brute(order)
                    b=actual.compute_histograms_brute(order)
                    self.assertEqual(np.asarray(a).tobytes(),np.asarray(b).tobytes())
                    if len(order)!=n:
                        self.assertEqual(np.asarray(old.ordered_gradients)[:len(order)].tobytes(),
                                         np.asarray(actual.ordered_gradients)[:len(order)].tobytes())
                self.assertEqual(stats['children'],0 if d==6 else 2)
    def test_joint_fit(self):
        rng=np.random.default_rng(5314)
        for d in (5,14):
            a=rng.normal(size=(65291,d))
            y=a[:,2]+a[:,0]*a[:,3]+rng.normal(size=len(a))
            def train():
                return H(max_iter=8,max_depth=2,max_leaf_nodes=3,random_state=73,early_stopping=False).fit(a,y)
            reference=train()
            with root.enable('intraday'),bins.enable('intraday'),opt.enable('intraday') as stats:
                actual=train()
            self.assertGreater(stats['children'],0)
            self.assertEqual(reference.predict(a).tobytes(),actual.predict(a).tobytes())
            for (x,),(z,) in zip(reference._predictors,actual._predictors,strict=True):
                self.assertEqual(x.nodes.tobytes(),z.nodes.tobytes())
