import unittest
import numpy as np
from tickmark import t4_v3_fast126 as opt, t4_sector_models as sm, t4_tech_runtime as rt

class Project(unittest.TestCase):
    def test_window(self):
        rng=np.random.default_rng(126)
        win=opt.win
        tm=win.timing
        with opt.temporary(tm._Head,'predict',rt.predict),opt.enable('window',True) as counts:
            total=0
            for n in (2,32,95,96,501,8192,8193):
                x=rng.standard_normal((n,26),dtype='f')
                for j,val in enumerate([*sm.KNOTS,-0.,0.]):
                    if j<n:x[j]=val
                for arm in win._ARMS:
                    p=len(arm.columns)
                    for j in (1,2,4,9,16,19):
                        b=sm._Basis(rng.standard_normal(p),rng.uniform(.0001,2,p)) if j%2 else sm._Basis(np.zeros(p),np.ones(p))
                        cols=np.r_[0,rng.integers(1,p*11+1,size=j)] if j!=19 else np.arange(p+1)
                        head=tm._Head(b,sm._Terms(cols,rng.normal(size=len(cols))),arm.columns)
                        expected=rt.predict(head,x)
                        self.assertEqual(head.predict(x).tobytes(),expected.tobytes())
                        if n<=win._BLOCK_ROWS:total+=n
            self.assertEqual(counts['rows'],total)
            self.assertGreater(counts['other'],0)
            for data in (x[::2],x[:90].astype(float),x[:0]):
                self.assertEqual(head.predict(data).tobytes(),rt.predict(head,data).tobytes())
