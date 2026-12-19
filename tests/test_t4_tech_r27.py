"""Do not change a coefficient, threshold, rank-deficient direction or tie."""
import unittest
import numpy as np
from tickmark import t4_tech_r27 as r


class Pruning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with r.temporary(r.accel,'SOURCE',r.SOURCE):
            if not (r.accel.binary()[0]/'wide.dll').is_file():
                raise unittest.SkipTest('Prepare t4_tech_r27 first')
        r.kernel()

    def test_indices(self):
        for a in (np.array([8,3,5,2]),np.array([2,1,1]),np.array([],dtype=np.intp),np.array([True,False])):
            result=r.indices(a,a)
            expected=np.ix_(a,a)
            for j,k in zip(result,expected):
                np.testing.assert_array_equal(j,k)
                self.assertEqual(j.dtype,k.dtype)

    def test_exact(self):
        rng=np.random.default_rng(48231)
        for n in (1,2,3,5,8,13,17,32,33):
            for shape in ((n,n),(4,n,n),(n,n,n)):
                x=rng.normal(size=shape)
                for y in (x,x*0.,x@x.swapaxes(-1,-2)):
                    e,u=np.linalg.eigh(y)
                    self.assertEqual(r.factors(e,u).tobytes(),r.BASIC(e,u).tobytes())
        e=np.array([-1.5,-1.e-10,-0.,0.,1.e-10,2.e-10,1.5])
        vectors=np.eye(len(e))
        self.assertEqual(r.factors(e,vectors).tobytes(),r.BASIC(e,vectors).tobytes())

    def test_prune(self):
        rng=np.random.default_rng(15)
        for d in (4,5,6,7,11,16,17):
            x=rng.normal(size=(120,d))
            x[:,0]=1.
            for rank in (d,d-1,3):
                x[:,rank:]=x[:,0,None]
                for y in (rng.normal(size=len(x)),np.zeros(len(x))):
                    b=np.zeros((d,3));b[:,2]=x.T@y
                    state=r.models._Stats(x.T@x,b,y@y)
                    cols=list(range(d))
                    def choose(use):
                        with r.geo.enabled(True),r.earlier.enabled(True),r.enabled(use,audit=True) as trace:
                            g=r.geo.Geometry(state.gram)
                            g.inverse(cols)
                            screens={}
                            result=r.timing._prune_mars(state,cols,geometry=g,screens=screens)
                            self.assertEqual(result,r.timing._prune_mars(state,cols,geometry=g,screens=screens))
                            self.assertEqual(cols,list(range(d)))
                            return result,trace
                    before,_=choose(False)
                    after,trace=choose(True)
                    self.assertEqual(before,after)
                    if rank<d and d>4:
                        self.assertGreaterEqual(trace['alternatives'],d-1)
        self.assertIs(r.geo.PRUNE,r.BASE)
