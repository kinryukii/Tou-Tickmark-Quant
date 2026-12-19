import unittest
import numpy as np
from tickmark import t4_tech_r28 as fast


class CubicBasis(unittest.TestCase):
    def test_spline_bits(self):
        rng=np.random.default_rng(703)
        knots=np.array(fast.tab.SPLINE_KNOTS,dtype=float)
        special=np.r_[knots,np.nextafter(knots,-np.inf),np.nextafter(knots,np.inf),-0.,0.,-20.,20.]
        saved=fast.tab._Features.__call__
        for n,p in [(1,1),(77,3),(1024,14),(1025,14),(8220,14)]:
            x=rng.normal(size=(n,p))
            x.ravel()[:len(special)]=special[:x.size]
            for z in (x,x.astype('f'),np.asfortranarray(x),x[::-1]):
                mapping=fast.tab._Features('gam',np.zeros(p),np.ones(p))
                a=mapping(z)
                with fast.enabled(True):
                    b=mapping(z)
                self.assertTrue(b.flags.c_contiguous)
                self.assertEqual(a.shape,b.shape)
                self.assertEqual(a.tobytes(),b.tobytes())
        self.assertIs(fast.tab._Features.__call__,saved)

    def test_scaling_and_unchanged_other_families(self):
        rng=np.random.default_rng(321)
        x=rng.normal(size=(287,14)).astype('f')
        for kind in ('gam','str','str_ablation','ridge'):
            f=fast.tab._Features(kind,rng.normal(size=14),rng.uniform(.2,2,14))
            a=f(x)
            with fast.enabled(True):
                self.assertEqual(f(x).tobytes(),a.tobytes())
        bad=fast.tab._Features('gam',np.zeros(14),np.ones(14))
        x[0,1]=np.nan
        with fast.enabled(True),self.assertRaises(ValueError):
            bad(x)
