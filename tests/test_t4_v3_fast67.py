import unittest
import torch
from tickmark import t4_research_sequence as seq,t4_sector_sequence as paired,t4_v3_fast61 as released,t4_v3_fast67 as candidate

class TestTCN(unittest.TestCase):
    def test_dilated_gradient(self):
        previous=torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,previous)
        torch.set_num_threads(seq.THREADS)
        with torch.random.fork_rng(devices=[]),released.enable('densepairedseq'):
            for width in (14,26):
                torch.manual_seed(seq.SEED)
                factory=(lambda:seq._network('tcn',width)) if width==14 else (lambda:paired._network('tcn'))
                a=factory()
                with candidate.enable('densepairedseq') as counts:
                    b=factory()
                    b.load_state_dict(a.state_dict())
                    for n in [1,15,16,37,128,471,1024]:
                        x=torch.randn(n,width)
                        c=torch.randn(n,30,5)
                        c[::17]=0.
                        u=a(x,c)
                        v=b(x,c)
                        self.assertTrue(torch.equal(u,v))
                        dy=torch.randn_like(u)
                        u.backward(dy)
                        v.backward(dy)
                        for p,q in zip(a.parameters(),b.parameters(),strict=True):
                            self.assertEqual(p.grad.numpy().tobytes(),q.grad.numpy().tobytes())
                        a.zero_grad(set_to_none=True)
                        b.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        self.assertTrue(torch.equal(a(x,c),b(x,c)))
                    self.assertEqual(counts['backwards'],5)
                    self.assertEqual(counts['fallback'],3)
