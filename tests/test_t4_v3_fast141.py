import unittest
import numpy as np
from tickmark import t4_v3_fast141 as opt, t4_tech_time_rules as timing

class Compact(unittest.TestCase):
    def test_both_orders(self):
        rt=opt.rt
        rng=np.random.default_rng(141)
        b=rt.two.b
        for phase in opt.PHASES:
            with timing.activate(),rt.fast.enabled([6]):
                def forecast(a,n,side):
                    bb=rt.two.b
                    return bb.realtime(bb.fixed(a,n,side))
                with opt.temporary(rt.two,'predict',forecast),opt.enable(phase) as counts:
                    for length in (1,timing.SHORT,timing.WIDTH):
                        live=rng.normal(size=(8,length,9)).astype('f')
                        live[:,:min(3,length),:]=np.nan
                        live[2,-1,0]=-0.
                        live[3,-1,1]=-np.inf
                        live[5,-1,4]=np.inf
                        hist=rng.normal(size=(8,2,length,5)).astype('f')
                        hist[::3,:,:,:1]=np.nan
                        a=dict(day=np.arange(8),width=np.array([timing.WIDTH,timing.SHORT]*4),history=hist,live=live)
                        for offset in (0,7):
                            a['warm_offset']=offset
                            for side in (0,1):
                                before=forecast(a,length,side)
                                after=rt.two.predict(a,length,side)
                                self.assertEqual(before.shape,after.shape)
                                self.assertTrue(before.tobytes()==after.tobytes())
                                self.assertIs(rt.two.b,b)
                    self.assertGreater(counts['rows'],0)
