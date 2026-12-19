import unittest
import numpy as np
from tickmark import t4_v3_fast84 as fast
from tickmark.t4_research_ten_hooks import temporary

class Inverse(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(8442)
        geo=fast.geo
        with temporary(geo,'inverse',fast.prior.inverse):
            original=geo.Geometry.inverse
            with fast.enable('backward') as counts:
                for width in range(1,18):
                    for mode in range(160):
                        z=rng.normal(size=(1+mode%25,36))
                        g=z.T@z
                        if mode%5==0:g=np.round(g,4)
                        if mode%7==0:g=g-np.eye(36)*.02
                        if mode%11==0:g=np.eye(36)
                        if mode%13==0:g=np.zeros((36,36))
                        if mode%23==0:g=np.asfortranarray(g)
                        g*=10.**(mode%81-40)
                        order=rng.permutation(36)[:width][::-1]
                        expected=geo.Geometry(g)
                        out=geo.Geometry(g)
                        a=original(expected,order)
                        b=out.inverse(order)
                        if a.tobytes()!=b.tobytes():
                            self.fail(f'changed inverse at n={width} mode={mode} abs={np.max(np.abs(a-b))}')
                        self.assertIs(out.inverse(order.tolist()),b)
                        if width>=3:
                            for l,r in zip(expected.spectral[tuple(order)],out.spectral[tuple(order)]):
                                if l.tobytes()!=r.tobytes():
                                    self.fail(f'changed eigenpair at n={width} mode={mode}')
                self.assertTrue(all(counts.values()),counts)
