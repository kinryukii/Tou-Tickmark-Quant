"""Exercise equality at singular cutoffs and every pruning decision of the full-rank path."""
import unittest
import numpy as np
from tickmark import t4_tech_r21 as direct,t4_tech_geometry as geo
from tickmark import t4_timing_models as tm,t4_sector_models as sm


class DirectSpectral(unittest.TestCase):
    def test_cutoff(self):
        rng=np.random.default_rng(263)
        for n in range(1,19):
            u=rng.normal(size=(n+3,n))
            for mat in (u.T@u,np.eye(n),np.diag(np.linspace(-1.,1.,n)),
                        np.diag(np.linspace(1.e-10,1.,n)),np.zeros((n,n))):
                e,v=np.linalg.eigh(mat)
                self.assertEqual(direct.inverse(e,v).tobytes(),geo.inverse(e,v).tobytes())
            e,v=np.linalg.eigh(np.stack((u.T@u,np.eye(n))))
            self.assertEqual(direct.inverse(e,v).tobytes(),geo.inverse(e,v).tobytes())

    def test_exact_screens(self):
        rng=np.random.default_rng(267)
        for n in (3,6,11,17):
            for rows in (3,17,98):
                m=rng.normal(size=(rows,n))
                gram=m.T@m
                state=sm._Stats(gram,rng.normal(size=(n,3)),24.)
                order=rng.permutation(n).tolist()
                original=geo.Geometry(gram)
                candidate=geo.Geometry(gram)
                a,b={},{}
                while len(order)>2:
                    original.inverse(order)
                    with geo.enabled(True),direct.enabled(True):
                        candidate.inverse(order)
                        right=tm._prune_mars(state,order,geometry=candidate,screens=b)
                    left=geo.prune(state,order,geometry=original,screens=a)
                    self.assertEqual(left,right)
                    x,y=a[tuple(order)],b[tuple(order)]
                    if x is not None:
                        for before,after in zip(x,y):
                            self.assertEqual(np.asarray(before).tobytes(),np.asarray(after).tobytes())
                    else:
                        self.assertIsNone(y)
                    order=left
        self.assertIs(tm._prune_mars,geo.PRUNE)
        self.assertIs(geo.inverse,direct.BASE)

    def test_wrong_profile(self):
        with self.assertRaises(ValueError),direct.enabled(True):
            raise AssertionError('missing dependency admitted')


if __name__=='__main__':
    unittest.main()
