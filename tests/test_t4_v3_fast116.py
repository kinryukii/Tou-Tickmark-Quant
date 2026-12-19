import unittest
from contextlib import ExitStack
import numpy as np
from tickmark import t4_v3_fast111 as scalar,t4_v3_fast114 as vector,t4_v3_fast115 as norm,t4_v3_fast116 as opt

class OwnedMatrices(unittest.TestCase):
    def test_bytewise_projections(self):
        rng=np.random.default_rng(116)
        with ExitStack() as stack:
            for module in (scalar,vector,norm):
                stack.enter_context(module.enable('smooth'))
            for kind in ('gam','ridge','str','str_ablation'):
                mapping=opt.model._Features(kind,np.zeros(14),np.ones(14))
                for n in (3,127,128,813,2049,8593):
                    a=rng.normal(size=(n,14)).astype('f')
                    a[::6]=0.
                    d=mapping(a).shape[1]
                    mean=rng.normal(size=d)
                    mean[0]=0.
                    scale=rng.uniform(.01,3.,size=d)
                    heads=tuple((mean.copy(),scale.copy(),rng.normal(),rng.normal(size=d)) for _ in range(4))
                    model=opt.model._Ridge(mapping,heads)
                    for X in (a.astype(float),a):
                        X.flags.writeable=False
                        copy=X.tobytes()
                        ref=model.predict(X)
                        with opt.enable('smooth') as c:
                            actual=model.predict(X)
                        self.assertEqual(ref.tobytes(),actual.tobytes(),(kind,n))
                        self.assertEqual(c['blocks'],int(n>=128 and X is a))
                        self.assertEqual(X.tobytes(),copy)
                    heads[-1][0][0]=-0.
                    expected=model.predict(a)
                    with opt.enable('smooth') as c:
                        actual=model.predict(a)
                    self.assertEqual(c['blocks'],0)
                    self.assertEqual(expected.tobytes(),actual.tobytes())
