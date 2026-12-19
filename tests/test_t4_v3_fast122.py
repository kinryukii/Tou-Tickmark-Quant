import unittest
import numpy as np
from tickmark import t4_v3_fast122 as fast,t4_windowed_models as win,t4_sector_models as model,t4_tech_r24 as original

class WindowGram(unittest.TestCase):
    def test_fully_and_partially_paired(self):
        r=np.random.default_rng(89022)
        arm=len(win.ARMS)
        x=r.normal(size=(2001,26)).astype('f')
        y=r.normal(size=(len(x),arm))
        sides=np.arange(len(x))%2
        scalers=tuple(tuple(model._Basis(np.zeros(len(g)),np.ones(len(g))) for g in win._GROUPS)
                      for _ in range(2))
        a,b=win._new_states(None),win._new_states(None)
        with original.enabled(True):
            for keep in (np.ones_like(y,dtype=bool),r.random(y.shape)>.35,np.zeros_like(y,dtype=bool)):
                win._accumulate(a,scalers,x,sides,y,keep)
                with fast.enable('window') as stats:
                    win._accumulate(b,scalers,x,sides,y,keep)
                self.assertEqual(stats['views']>0,keep.any())
                for left,right in zip(a,b,strict=True):
                    for m,n in zip(left,right,strict=True):
                        self.assertEqual(m.gram.tobytes(),n.gram.tobytes())
                        self.assertEqual(m.cross.tobytes(),n.cross.tobytes())
                        self.assertEqual(m.square,n.square)
