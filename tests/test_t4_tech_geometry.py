"""Byte-for-byte checks for the small symmetric MARS solves in the opening-clock benchmark."""
import unittest,pickle,hashlib
import numpy as np
from threadpoolctl import threadpool_limits
from tickmark import t4_tech_geometry as geo,t4_timing_models as tm,t4_sector_models as sm


class TestSmallGeometry(unittest.TestCase):
    def check(self,a,b):
        self.assertEqual((a.dtype,a.shape),(b.dtype,b.shape))
        self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest(),hashlib.sha256(b.tobytes()).hexdigest())

    def test_single_and_batched(self):
        rng=np.random.default_rng(1041)
        for n in range(1,19):
            for rank in (n+2,max(1,n-2),1):
                v=rng.normal(size=(12,n,rank))
                a=v@v.swapaxes(-1,-2)
                a[0]=0
                a[1]=np.eye(n)
                a[2]=np.diag(np.linspace(-2,2,n))
                if n>2:
                    a[3]=np.diag([1.,1.e-10,*([1.e-11]*(n-2))])
                for block in (a,*a):
                    x=np.linalg.pinv(block,hermitian=True,rcond=1.e-10)
                    self.check(x,geo.inverse(*np.linalg.eigh(block)))

    def test_invalid_cache_and_unwind(self):
        gram=np.eye(12)
        g=geo.Geometry(gram)
        order=[0,3,5]
        g.inverse(order)
        state=sm._Stats(gram.copy(),np.zeros((12,3)),0.)
        with self.assertRaises(ValueError):
            geo.prune(state,order,geometry=g,screens={})
        with self.assertRaises(ValueError),geo.enabled(True):
            with geo.enabled(True):
                raise AssertionError('nested intervention')
        self.assertIs(tm._prune_mars,geo.PRUNE)
        self.assertIs(sm._MarsGeometry,geo.BASE)
        self.assertIs(tm.np,np)

    def test_duplicate_and_singular_pruning(self):
        rng=np.random.default_rng(4833)
        for rank in (3,15):
            matrix=rng.normal(size=(rank,11))
            gram=matrix.T@matrix
            state=sm._Stats(gram,rng.normal(size=(11,3)),25.)
            allcols=[0,2,3,4,5,6,7]
            subsets=[allcols[:i]+allcols[i+1:] for i in range(1,len(allcols))]
            before=sm._MarsGeometry(gram)
            after=geo.Geometry(gram)
            for trial in (before,after):
                trial.prime_subsets(subsets+subsets[:1])
            cache={}
            for cols in subsets+[allcols]:
                self.check(before.inverse(cols),after.inverse(cols))
                left=tm._prune_mars(state,cols,geometry=before,screens={})
                right=geo.prune(state,cols,geometry=after,screens=cache)
                self.assertEqual(left,right)
                self.assertEqual(right,geo.prune(state,cols,geometry=after,screens=cache))
                self.assertIs(tm.np,np)

    def test_entire_level(self):
        rng=np.random.default_rng(742)
        with threadpool_limits(limits=1):
            for n in (112,512,3200):
                x=rng.normal(size=(n,26)).astype('f')
                x[:,1]=120
                x[:,2]=190
                side=np.arange(n)%2
                arms=tm._ARMS
                y=rng.normal(size=(n,len(arms),2))
                y[:,:,1][y[:,:,1]<.8]=0
                mask=np.broadcast_to((rng.uniform(size=(n,1,2))>.09),y.shape).copy()
                mask[:,1::2,:]&=rng.uniform(size=(n,1,1))>.20
                saved=tm._fit_level(x,y,mask,side,arms)
                with geo.enabled(True):
                    actual=tm._fit_level(x,y,mask,side,arms)
                self.assertEqual(hashlib.sha256(pickle.dumps(saved,protocol=5)).digest(),
                                 hashlib.sha256(pickle.dumps(actual,protocol=5)).digest())


if __name__=='__main__':
    unittest.main()
