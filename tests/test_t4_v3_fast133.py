import unittest
import numpy as np
from tickmark import t4_v3_fast133 as trial
class Projected(unittest.TestCase):
    def test_selected(self):
        rng=np.random.default_rng(133)
        m=trial.m
        b=m._Basis(np.zeros(26),np.ones(26))
        base=m._Basis.selected
        with trial.enable('paired') as calls:
            for n in (1,16,250,4096):
                data=rng.normal(size=(n,26))
                data[0,:7]=[*m.KNOTS,-0.,0.]
                if n>=16:data[1:8]=data[0]
                for z in (data,np.asfortranarray(data)):
                    cases=[np.r_[0,27:97],np.arange(27),np.array([0]),np.arange(1,9),
                           *[np.r_[0,rng.choice(np.arange(1,287),j,replace=False)] for j in (2,7,16,17,41)]]
                    for ids in cases:
                        ids=ids.astype('i8')
                        old,new=base(b,z,ids),b.selected(z,ids)
                        self.assertTrue(old.tobytes()==new.tobytes())
                        c=rng.normal(size=len(ids))
                        self.assertTrue((old@c).tobytes()==(new@c).tobytes())
            self.assertTrue(all(calls.values()))
        self.assertIs(m._Basis.selected,base)
