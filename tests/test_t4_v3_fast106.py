import unittest
import numpy as np
from tickmark import t4_v3_fast106 as fast
from tickmark import t4_candidate_models as tab

class Tcn(unittest.TestCase):
    def test_tail(self):
        import torch
        seq=fast.seq
        w=len(tab.REALTIME_FEATURES)
        rng=np.random.default_rng(73)
        baseline=seq._forward
        with seq._torch_cpu(),torch.random.fork_rng(devices=[]),fast.enable('candidates') as hits:
            for seed in (1,4,16,47,202,392,969,32855):
                torch.manual_seed(seed)
                model=seq._network(torch,3,w).eval()
                for n in (12,256,512,768,1024,1280,1536,1792,2048):
                    s=rng.normal(size=(n,30,3)).astype('f')
                    s[:16]=0.
                    x=rng.normal(size=(n,w)).astype('f')
                    with torch.inference_mode():
                        ref=baseline(torch,model,s,x)
                        out=seq._forward(torch,model,s,x)
                        if n>=256:
                            e=model[0](torch.from_numpy(s).transpose(1,2))[:,:,-1]
                            c=fast.compact(torch,model,s)
                            self.assertTrue(torch.equal(e,c),f'seed {seed}, n={n}, errors={(e!=c).sum().item()}')
                        self.assertTrue(torch.equal(out,ref))
            self.assertTrue(hits['rows']>0 and hits['original']==8,hits)
