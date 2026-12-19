import unittest
import numpy as np
from tickmark import t4_tech_r29 as fast,t4_tech_r28 as cubic

tab=fast.tab


class SharedMoments(unittest.TestCase):
    def test_distinct_and_identical_masks(self):
        rng=np.random.default_rng(8723)
        x=rng.normal(size=(1703,len(tab.REALTIME_FEATURES))).astype('f')
        y=rng.normal(size=(len(x),4))
        assets=np.arange(len(x))%7
        x[:,2]=0
        x[33,0]=np.nan
        x[34,0]=np.inf
        def batches():
            for lo,hi in ((0,1),(1,405),(405,1158),(1158,len(x))):
                yield x[lo:hi],y[lo:hi],assets[lo:hi]
        saved=tab._ridge
        for missing in (False,True):
            if missing:
                y[::5,0]=np.nan
                y[::7,1]=np.nan
                y[::5,2]=np.inf
                y[1:405,3]=-np.inf
            for family in ('ridge','str','str_ablation','gam','mixed_ridge'):
                ref=tab.fit_tabular(family,batches)
                with cubic.enabled(True),fast.enabled(True):
                    got=tab.fit_tabular(family,batches)
                self.assertEqual(ref.predict(x,assets).tobytes(),got.predict(x,assets).tobytes())
                a,b=ref.mean,got.mean
                if family=='mixed_ridge':
                    a,b=a.fixed,b.fixed
                for left,right in zip(a.heads,b.heads,strict=True):
                    for old,new in zip(left,right,strict=True):
                        self.assertEqual(np.asarray(old).tobytes(),np.asarray(new).tobytes())
        self.assertIs(tab._ridge,saved)

    def test_empty(self):
        with self.assertRaises(tab.MissingTargets):
            fast.ridge(lambda:iter(()))
        with self.assertRaises(tab.MissingTargets):
            fast.ridge(lambda:iter([(np.ones((4,len(tab.REALTIME_FEATURES))),np.full((4,4),np.nan),np.zeros(4,int))]))
