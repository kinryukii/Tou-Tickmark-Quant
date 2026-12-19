import unittest
import numpy as np
from tickmark import t4_v3_fast127 as opt,t4_v3_fast122 as gram,t4_sector_models as model

class Memory(unittest.TestCase):
    def test_full_partial_and_empty_orders(self):
        win=opt.win
        rng=np.random.default_rng(127)
        scalers=tuple(tuple(model._Basis(rng.normal(size=len(g)),rng.uniform(.1,2,len(g)))
                    for g in win._GROUPS) for j in range(2))
        batches=[]
        for n in (101,1281,4977,8192,57):
            x=rng.normal(size=(n,26)).astype('f')
            x[:,0]=0.
            side=rng.integers(0,2,n) if n!=8192 else np.ones(n)
            y=rng.normal(size=(n,len(win.ARMS)))
            keep=np.ones_like(y,dtype=bool) if n in (1281,8192) else rng.uniform(size=y.shape)>.25
            if n==57:keep[:]=False
            batches.append((x,side,y,keep))
        def run():
            states=win._new_states(None)
            for batch in batches:
                win._accumulate(states,scalers,*batch)
            return states
        with opt.basis.enabled(True),gram.enable('window'):
            ref=run()
            with opt.enable('window') as b:
                actual=run()
                self.assertEqual(b['first'],1)
                self.assertGreater(b['reused'],opt.LIMIT)
                self.assertIs(opt.basis.np,np)
                # A second projection must not mutate any state saved by the first.
                run()
            for a,c in zip(ref,actual,strict=True):
                for m,n in zip(a,c,strict=True):
                    self.assertEqual(m.gram.tobytes(),n.gram.tobytes())
                    self.assertEqual(m.cross.tobytes(),n.cross.tobytes())
                    self.assertEqual(m.square,n.square)
        self.assertIs(opt.basis.np,np)
