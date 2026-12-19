import unittest
import numpy as np
from tickmark import t4_v3_fast88 as fast, t4_sector_models as sm

class Gain(unittest.TestCase):
    def test_operations(self):
        rng=np.random.default_rng(88)
        counts=dict(pairs=0,other=0)
        fn=fast.scorer(counts)
        for n in (1,5,6,7,20,31,32,33,128,233,1281):
            for case in range(35):
                r=rng.normal(size=2*n)
                u=rng.normal(size=(n,2,2))
                p=rng.permutation(2*n).reshape(n,2)
                e=rng.normal(size=(n,2))
                tol=10.**(-(case%14))
                e[0]=[0,tol]
                if case%5==0:
                    r[::3]=-0.
                    e[::4]=0.
                elif case%5==1:
                    r*=1.e-128
                elif case%5==2:
                    u[1:]=u[0]
                elif case%5==3:
                    u=np.asfortranarray(u)
                z=(u.swapaxes(1,2)@r[p,None]).squeeze(-1)
                ref=np.divide(np.square(z),e,out=np.zeros_like(e),where=e>tol).sum(axis=1)
                self.assertTrue(ref.tobytes()==fn(r,p,e,u,tol).tobytes(),(n,case))
        self.assertGreater(counts['pairs'],40000)
        self.assertGreater(counts['other'],0)

    def test_selection(self):
        rng=np.random.default_rng(887)
        canonical=sm._mars
        with fast.enable('backward') as counts:
            for size in (8,20,89,417):
                for k in range(6):
                    x=rng.normal(size=(size,6))
                    if k%2==0:x[:,0]=0
                    if k==2:x[:,2]=x[:,1]
                    mat=sm._Basis(np.zeros(6),np.ones(6)).full(x)
                    y=rng.normal(size=(size,3))
                    if k==5:y.fill(0)
                    g=mat.T@mat
                    state=sm._Stats(g,mat.T@y,float(y[:,2]@y[:,2]))
                    for geom in (False,True):
                        def compute(f):
                            return f(state,7,geometry=sm._MarsGeometry(g) if geom else None)
                        a,b=compute(canonical),compute(sm._mars)
                        self.assertTrue(a.columns.tobytes()==b.columns.tobytes())
                        self.assertTrue(a.coefficients.tobytes()==b.coefficients.tobytes())
            self.assertGreater(counts['pairs'],0)
        self.assertIs(canonical,sm._mars)
