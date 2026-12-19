"""Verify the numerical path against the installed, fixed-version reference for T4."""
import unittest
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from tickmark import (t4_research_models as m,t4_research_fast_fit as fast,
                      t4_tech_r19 as order,t4_tech_r20 as kernel)


class Permutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with kernel.temporary(kernel.accel,'SOURCE',kernel.SOURCE):
            if not (kernel.accel.binary()[0]/'wide.dll').is_file():
                raise unittest.SkipTest('Prepare this exact T4 AVX2 build with t4_tech_tree_audit first')
        cls.dll=kernel.load()

    def check(self,x,c,rng):
        n=len(x)
        ids=rng.permutation(n).astype('i')
        gold=ids.copy()
        vals=x.copy()
        a,b=0,n
        while a<b:
            if float(vals[a])<=c:
                a+=1
            else:
                b-=1
                gold[a],gold[b]=gold[b],gold[a]
                vals[a],vals[b]=vals[b],vals[a]
        self.assertEqual(self.dll.t4_partition(ids,x,n,c),b)
        self.assertTrue(np.array_equal(ids,gold),(n,c))

    def test_boundaries(self):
        rng=np.random.default_rng(472)
        for n in [1,2,3,15,31,32,33,63,64,65,77,95,96,97,125,127,128,129,511,4007,65536]:
            x=rng.normal(size=n).astype('f')
            for c in [-6.,-1.,0.,1.,6.,float(x[-1]),np.nextafter(float(x[-1]),-np.inf)]:
                self.check(x,c,rng)
            for v in (np.arange(n,dtype='f'),np.arange(n,dtype='f')[::-1].copy(),(np.arange(n)%2).astype('f')):
                self.check(v,(float(v.max())+float(v.min()))*.5,rng)

    def test_constant_and_roundoff(self):
        rng=np.random.default_rng(473)
        for n in (1,31,32,63,64,128,2001,4097):
            x=rng.normal(size=(n,len(m.REALTIME_FEATURES))).astype('f')
            x[:,0]=42.
            x[:,1]=np.round(x[:,1])
            x[:,2]=rng.integers(2,size=n)*np.float32(1e-7)
            x[::2,3]=-0.
            x[1::2,3]=0.
            x[::3,5]=np.float32(1e-23)
            y=np.zeros(n) if n==128 else rng.normal(size=n)+.001*x[:,4]
            before=ExtraTreesRegressor(**m.EXTRA_TREES).fit(x,y)
            after=ExtraTreesRegressor(**m.EXTRA_TREES)
            with order.enabled(True),kernel.enabled(True,audit=True) as counts:
                fast._fit_extra(after,x,y,1)
            self.assertEqual(counts['fallback'],0)
            self.assertEqual(counts['trees'],m.EXTRA_TREES['n_estimators'])
            self.assertEqual(before.predict(x).tobytes(),after.predict(x).tobytes())
            for old,new in zip(before.estimators_,after.estimators_):
                self.assertEqual(old.get_params(),new.get_params())
                kernel.match(old.tree_.__getstate__(),new.tree_.__getstate__())

    def test_non_interchangeable_pow(self):
        # This exact binary64 value distinguishes pow(mean,2.) from mean*mean in the pinned CRT.
        v=0.5470790326999786
        x=np.ones((2,2),np.float32)
        y=np.full(2,v)
        model=ExtraTreesRegressor(**m.EXTRA_TREES)
        with order.enabled(True),kernel.enabled(True,audit=True) as counts:
            fast._fit_extra(model,x,y,1)
        self.assertEqual(counts['trees'],32)
        self.assertEqual(model.estimators_[0].tree_.impurity[0],v*v-v**2.)

    def test_unrelated_model_falls_back(self):
        rng=np.random.default_rng(11)
        model=ExtraTreesRegressor(n_estimators=3,random_state=47)
        with order.enabled(True),kernel.enabled(True,audit=True) as counts:
            fast._fit_extra(model,rng.normal(size=(64,5)).astype('f'),np.ones(64),1)
        self.assertEqual(counts,dict(trees=0,nodes=0,fallback=1))


if __name__=='__main__':
    unittest.main()
