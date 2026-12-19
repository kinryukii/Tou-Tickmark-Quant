import unittest
import numpy as np
from tickmark import t4_v3_fast142 as opt

class Bins(unittest.TestCase):
    def test_shared_fit(self):
        rng=np.random.default_rng(142)
        h=opt.H
        for n in (80,501,6204):
            x=rng.normal(size=(n,14)).astype('f')
            x[:,0]=0
            x[:,1]=rng.integers(0,300,n)
            y=rng.normal(size=n)
            old=opt.two.intra._estimators(x,y,5)
            with opt.enable('intraday') as count:
                fitted=opt.two.intra._estimators(x,y,5)
            self.assertEqual(count['shared'],n*5 if n>=128 else 0)
            for name,values in [('historical',x[:,:5]),('realtime',x)]:
                a=old[name][1]
                b=fitted[name][1]
                self.assertEqual(a.predict(values).tobytes(),b.predict(values).tobytes())
                for u,v in zip(a._bin_mapper.bin_thresholds_,b._bin_mapper.bin_thresholds_,strict=True):
                    self.assertEqual(u.tobytes(),v.tobytes())
                self.assertEqual(a._bin_mapper.transform(values).tobytes(),b._bin_mapper.transform(values).tobytes())
    def test_different_support(self):
        rng=np.random.default_rng(143)
        x=rng.normal(size=(2021,14))
        y=rng.normal(size=len(x))
        def fit(v,seed=62):
            return opt.H(max_iter=2,max_depth=2,early_stopping=False,random_state=seed).fit(v,y)
        stats=dict(shared=0,other=0)
        with opt.temporary(opt.H,'_bin_data',opt.reuse(opt.H._bin_data,stats)):
            fit(x[:,:5])
            fit(x[::-1])
            fit(x,67)
        self.assertEqual(stats,dict(shared=0,other=2))
