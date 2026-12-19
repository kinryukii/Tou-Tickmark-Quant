import unittest
import numpy as np
from tickmark import t4_v3_fast87 as opt,t4_sector_models as sector

class Pairs(unittest.TestCase):
    def test_pair_solutions(self):
        rng=np.random.default_rng(870)
        before=sector._forward_geometry
        with opt.enable('backward') as counts:
            for n in range(1,18):
                for j in range(45):
                    width=80+j
                    x=rng.normal(size=(j+1,width))
                    if j%6==0:x[:,10:12]=0
                    if j%11==0:x[:,6]=x[:,7]
                    gram=x.T@x
                    if j%4==0:gram=np.round(gram,3)
                    if j%9==0:gram=np.eye(width)
                    if j%13==0:gram*=1.e-110
                    if j%17==0:gram=np.asfortranarray(gram)
                    a=rng.permutation(width)
                    c=a[:n]
                    pairs=a[n:n+60].reshape(-1,2)
                    inv=np.linalg.pinv(gram[np.ix_(c,c)],hermitian=True,rcond=1.e-10)
                    baseline=before(gram,c,pairs,inv)
                    candidate=sector._forward_geometry(gram,c,pairs,inv)
                    for index,(u,v) in enumerate(zip(baseline,candidate,strict=True)):
                        if u.tobytes()!=v.tobytes():
                            self.fail(f'n={n} case={j} field={index} delta={np.abs(u-v).max()}')
            self.assertGreater(counts['pairs'],10000)
            self.assertGreater(counts['exceptional'],0)
            self.assertGreater(counts['other'],0)
        self.assertIs(before,sector._forward_geometry)
