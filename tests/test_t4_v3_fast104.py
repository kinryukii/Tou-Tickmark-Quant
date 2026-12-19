import unittest
import numpy as np
from tickmark import t4_v3_fast104 as fast
from tickmark import t4_candidate_models as tables

class Temporal(unittest.TestCase):
    def test_block(self):
        import torch
        q=fast.seq
        base=q._blocks
        rng=np.random.default_rng(4963)
        with torch.random.fork_rng(devices=[]):
            for i,w in enumerate((len(tables.REALTIME_FEATURES),0,8,23)):
                torch.manual_seed(48+i)
                net=q._network(torch,3,w).eval()
                s=rng.normal(size=(8200,30,3)).astype('f')
                x=rng.normal(size=(len(s),w)).astype('f')
                t=rng.normal(size=len(s))
                norm=q._Scaling.fit(s,x,t)
                model=q._SequenceRegressor(norm,network=net)
                for n in (1,255,257,511,512,769,1031,2048,6143,8192):
                    ref=model.predict(s[:n],x[:n])
                    with fast.enable('candidates') as hits:
                        y=model.predict(s[:n],x[:n])
                        self.assertIs(q._blocks,base)
                    self.assertEqual(ref.tobytes(),y.tobytes(),'n=%d, w=%d differing rows %d'%(n,w,(y!=ref).sum()))
                    self.assertEqual(bool(hits['joined']),n>=512)
