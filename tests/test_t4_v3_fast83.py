import unittest
import numpy as np
from tickmark import t4_v3_fast83 as fast

class Symmetry(unittest.TestCase):
    def test_kernel_and_fallback(self):
        rng=np.random.default_rng(783)
        ref=fast.model._forward_geometry
        with fast.enable('backward') as stats:
            for size in (1,3,7,11,15,17):
                for method in range(24):
                    g=rng.standard_normal((151,151))
                    if method%3==0:g=g@g.T
                    if method%5==0:g[::2,1::2]=0.
                    if method%7==0:g=np.round(g,1)
                    if method%8==0:g=np.zeros_like(g)
                    if method==1:g[20,21]=g[21,20]=1.e-131;g[:size,:]=0.
                    if method==2:g=np.asfortranarray(g)
                    ids=np.arange(size)
                    pairs=np.arange(20,150).reshape(-1,2)
                    solver=g[:size,:size]
                    a=ref(g,ids,pairs,solver)
                    b=fast.model._forward_geometry(g,ids,pairs,solver)
                    for x,y in zip(a,b,strict=True):
                        self.assertEqual(x.tobytes(),y.tobytes())
            self.assertTrue(all(x>0 for x in stats.values()),stats)
        self.assertIs(fast.model._forward_geometry,ref)
