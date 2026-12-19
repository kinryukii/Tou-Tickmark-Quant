import unittest
import numpy as np
from tickmark import t4_v3_fast128 as opt,t4_tech_runtime as rt

class Rows(unittest.TestCase):
    def test_window_output(self):
        win=opt.window.win
        sm=win.models
        tm=win.timing
        rng=np.random.default_rng(128)
        def head(arm):
            p=len(arm.columns)
            b=sm._Basis(rng.normal(size=p),rng.uniform(.001,2,p))
            ids=np.r_[0,rng.integers(1,p*11+1,size=16)]
            return tm._Head(b,sm._Terms(ids,rng.normal(size=len(ids))),arm.columns)
        groups=[[head(a) for a in win._ARMS] for _ in range(2)]
        groups[1][1]=None
        model={'heads':groups}
        with opt.temporary(tm._Head,'predict',rt.predict),opt.window.enable('window'):
            for n,w,dtype in ((72,330,'f'),(12,150,'f'),(1,1,'f'),(4,63,'d')):
                x=rng.normal(size=(n*w,26)).astype(dtype)
                x[:n*w//2]=0.
                data=dict(x=x,side=np.arange(n)%2,schedule=np.tile(np.arange(w),(n,1)))
                expected=win._signals(data,model)
                with opt.enable('window',True) as cnt:
                    actual=win._signals(data,model)
                    self.assertEqual(bool(cnt['rows']),dtype=='f' and w>1)
                for l,r in zip(expected,actual,strict=True):
                    self.assertEqual(l.tobytes(),r.tobytes())
                self.assertIs(tm._grid(data).__class__,np.ndarray)
