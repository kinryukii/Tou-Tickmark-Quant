import unittest
from tickmark import t4_v3_fast69 as fast,t4_research_sequence as seq

class Spin(unittest.TestCase):
    def test_restore(self):
        import torch
        n=torch.get_num_threads()
        get,_=fast.runtime()
        initial=get()
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seq.SEED)
                torch.set_num_threads(seq.THREADS)
                m=torch.nn.Conv1d(5,8,5)
                x=torch.randn(97,5,30)
                def gradients():
                    m.zero_grad(set_to_none=True)
                    out=m(x).square().mean()
                    out.backward()
                    return out.detach().numpy().tobytes(),[p.grad.numpy().tobytes() for p in m.parameters()]
                before=gradients()
                with self.assertRaises(InterruptedError):
                    with fast.enable('densesequence'):
                        self.assertEqual(get(),min(fast.BURST,initial))
                        self.assertEqual(torch.get_num_threads(),seq.THREADS)
                        self.assertEqual(before,gradients())
                        raise InterruptedError()
                self.assertEqual(get(),initial)
        finally:
            torch.set_num_threads(n)
