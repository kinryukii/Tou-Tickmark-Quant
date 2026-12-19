import unittest
import numpy as np
from tickmark import t4_tech_r32 as fast


class CandidateAdam(unittest.TestCase):
    def test_hook_state_and_step(self):
        import torch
        params=dict(lr=.003,betas=(.9,.999),eps=1e-8)
        def trace(cls):
            p=torch.tensor([.3,-.1,.4],requires_grad=True)
            opt=cls([p],**params)
            hooks=[]
            opt.register_step_pre_hook(lambda *args:hooks.append(1))
            opt.register_step_post_hook(lambda *args:hooks.append(2))
            for _ in range(7):
                opt.zero_grad(set_to_none=True)
                (p**2+.4*p).sum().backward()
                opt.step()
            return p.detach().numpy().tobytes(),{k:v.numpy().tobytes() for k,v in opt.state[p].items()},hooks
        cls=fast.eager_adam(torch.optim.Adam)
        self.assertEqual(trace(cls),trace(torch.optim.Adam))
        with self.assertRaises(ValueError):
            cls([torch.empty(2,device='meta')],**params)
        with self.assertRaises(ValueError):
            cls([torch.ones(2)],**params).step(lambda:None)

    def test_registered_network(self):
        import torch
        rng=np.random.default_rng(417)
        s=rng.normal(size=(530,30,3)).astype('f')
        x=rng.normal(size=(530,14)).astype('f')
        y=rng.normal(size=530)
        adam=torch.optim.Adam
        fn=fast.candidates.fit_sequence
        with fast.enabled(True):
            got=fast.candidates.fit_sequence(s,y,x)
        self.assertIs(adam,torch.optim.Adam)
        self.assertIs(fn,fast.candidates.fit_sequence)
        ref=fn(s,y,x)
        for name,model in ref.items():
            self.assertEqual(model.predict(s,x).tobytes(),got[name].predict(s,x).tobytes())
        for key,v in ref['tcn'].network.state_dict().items():
            self.assertEqual(v.numpy().tobytes(),got['tcn'].network.state_dict()[key].numpy().tobytes())
