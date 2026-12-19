import unittest
import torch
from tickmark import t4_tech_r22 as eager, t4_v3_fast66 as cached
from tickmark import t4_v3_fast61 as six,t4_v3_fast62 as rows
from tests import test_t4_v3_neural as prior

class Optimizer(unittest.TestCase):
    def test_fit_weights(self):
        with six.enable('densesequence'),rows.enable('densesequence'):
            prior.SequenceTimeTests().compare_fits(cached)
    def test_trajectory(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(465)
            ps=[torch.nn.Parameter(torch.randn(8,8,6)),torch.nn.Parameter(torch.randn(8)),torch.nn.Parameter(torch.randn(4,14))]
            qs=[torch.nn.Parameter(p.detach().clone()) for p in ps]
            base=eager.optimizer
            a=base(torch.optim.AdamW)(ps,lr=.002,weight_decay=.001)
            with cached.enable('densesequence') as count:
                b=eager.optimizer(torch.optim.AdamW)(qs,lr=.002,weight_decay=.001)
                for step in range(240):
                    a.zero_grad()
                    b.zero_grad()
                    for j,(p,q) in enumerate(zip(ps,qs)):
                        if step==35 and j==2:continue
                        x=torch.randn_like(p)
                        p.grad=x
                        q.grad=x.clone()
                    a.step()
                    b.step()
                    for p,q in zip(ps,qs):
                        self.assertTrue(torch.equal(p,q))
                        for name in ('step','exp_avg','exp_avg_sq'):
                            self.assertTrue(torch.equal(a.state[p][name],b.state[q][name]))
                self.assertEqual(count,dict(reused=237,initialized=2,fallback=1))
            self.assertIs(eager.optimizer,base)
