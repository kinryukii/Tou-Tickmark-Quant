import unittest
import numpy as np
from tickmark import t4_v3_fast132 as exp

class PairedBasis(unittest.TestCase):
    def test_equal_splines_and_weighted_gram(self):
        rng=np.random.default_rng(132)
        orig=exp.paired._Basis.full
        with exp.enable('paired') as stat:
            for n in (1,8,113,4096):
                x=rng.standard_normal((n,26))
                x[0,:7]=[*exp.paired.KNOTS,0.,-0.]
                w=rng.uniform(size=(n,1))
                for z in [x,np.asfortranarray(x),x[:,::2]]:
                    d=z.shape[1]
                    b=exp.paired._Basis(np.zeros(d),np.ones(d))
                    u=orig(b,z)
                    v=b.full(z)
                    self.assertTrue(u.tobytes()==v.tobytes())
                    self.assertEqual(u.flags.c_contiguous,v.flags.c_contiguous)
                    self.assertTrue((u.T@(u*w)).tobytes()==(v.T@(v*w)).tobytes())
            self.assertGreater(stat['rows'],0)
            self.assertGreater(stat['fallback'],0)
        self.assertIs(exp.paired._Basis.full,orig)
