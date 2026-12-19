"""Gradient, state, hook and whole model checks for the eager CPU path."""
import unittest
import numpy as np
from tickmark import t4_tech_r22 as eager


class OptimizerTests(unittest.TestCase):
    def test_step_and_hooks(self):
        import torch
        base=torch.optim.AdamW
        probe=eager.optimizer(base)
        a=[torch.nn.Parameter(torch.linspace(-1.,1.,width)) for width in (4,6)]
        b=[torch.nn.Parameter(p.detach().clone()) for p in a]
        old=base(a,lr=0.002,weight_decay=0.1)
        new=probe(b,lr=0.002,weight_decay=0.1)
        calls=[]
        new.register_step_pre_hook(lambda *args:calls.append('in'))
        new.register_step_post_hook(lambda *args:calls.append('out'))
        with torch.enable_grad():
            for j in range(41):
                for params,opt in ((a,old),(b,new)):
                    opt.zero_grad(set_to_none=True)
                    (sum(t.square().sum() for t in params[:1+j%2])/(j+1)).backward()
                    opt.step()
                    self.assertTrue(torch.is_grad_enabled())
                for x,y in zip(a,b):
                    self.assertTrue(torch.equal(x,y))
                    self.assertEqual(set(old.state[x]),set(new.state[y]))
                    for k,v in old.state[x].items():
                        self.assertTrue(torch.equal(v,new.state[y][k]))
        self.assertEqual(calls,['in','out']*41)

    def test_fitted_weights_and_counts(self):
        import torch
        from tickmark import t4_research_sequence as seq,t4_sector_sequence as paired
        rng=np.random.default_rng(212)
        n=513
        ids=np.arange(n)
        y=rng.normal(size=(n,4))
        y[::5,2]=np.nan
        candles=rng.normal(size=(n,30,5)).astype('f')
        candles[::11]=np.nan
        x=rng.normal(size=(n,len(seq.STATIC_SCALE))).astype('f')
        z=rng.normal(size=(n,len(paired.STATIC_SCALE))).astype('f')
        w=np.ones((n,len(paired.TARGET_SCALE)))
        w[::5]=0.
        orig=torch.optim.AdamW
        def learn():
            a=[seq.fit_sequence(k,lambda:[(x,y,ids,candles)]) for k in ('sequence_linear','tcn')]
            b=paired.fit_pair(lambda:[(z,y,w,ids,ids,candles)])
            return a+[b[k] for k in paired.METHODS]
        with eager.enabled(True):
            treatment=learn()
        self.assertIs(torch.optim.AdamW,orig)
        for a,b in zip(treatment,learn(),strict=True):
            self.assertEqual(a.training_rows,b.training_rows)
            self.assertEqual(a.head_counts,b.head_counts)
            self.assertEqual(set(a.weights),set(b.weights))
            for name,t in a.weights.items():
                self.assertEqual(t.tobytes(),b.weights[name].tobytes())


if __name__=='__main__':
    unittest.main()
