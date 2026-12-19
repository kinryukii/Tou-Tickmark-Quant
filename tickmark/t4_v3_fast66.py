"""Reuse the one-group CPU AdamW state across minibatches. Same installed single-tensor arithmetic."""
from contextlib import contextmanager
from functools import lru_cache
from . import t4_tech_r22 as eager
from .t4_research_ten_hooks import temporary

PHASES=('sequence','densesequence','pairedseq','densepairedseq')
GOAL='Keep the eager optimizer initialization and the installed single-tensor AdamW function. In fixed CPU fits, bind the step tensors once and only gather the new gradients. Preserve step counters, parameter order and decay.'

@contextmanager
def enable(phase):
    import torch
    from torch.optim.adam import _single_tensor_adam
    if phase not in PHASES or torch.__version__.split('+')[0]!='2.13.0':
        raise ValueError('Revalidate eager optimizer')
    original=eager.optimizer
    counts=dict(reused=0,initialized=0,fallback=0)
    @lru_cache(maxsize=1)
    def factory(base):
        parent=original(base)
        class Adam(parent):
            def __init__(self,params,*,lr,weight_decay):
                super().__init__(params,lr=lr,weight_decay=weight_decay)
                g,=self.param_groups
                ps=g['params']
                if (any(g[k] for k in ('amsgrad','fused','foreach','capturable','differentiable','maximize'))
                    or not g['decoupled_weight_decay'] or any(p.device.type!='cpu' or p.dtype!=torch.float32 for p in ps)):
                    raise ValueError('Unexpected optimizer group')
                self.bound=None
                self.params=ps
                self.options=dict(amsgrad=False,has_complex=False,beta1=g['betas'][0],beta2=g['betas'][1],
                    lr=g['lr'],eps=g['eps'],weight_decay=g['weight_decay'],differentiable=False,
                    capturable=False,maximize=False,decoupled_weight_decay=True)
            def zero_grad(self,set_to_none=True):
                if not set_to_none:
                    return super().zero_grad(set_to_none=False)
                for p in self.params:
                    p.grad=None
            @torch.no_grad()
            def step(self,closure=None):
                grads=[p.grad for p in self.params]
                if closure is not None or any(t is None or t.is_sparse for t in grads):
                    self.bound=None
                    counts['fallback']+=1
                    return super().step(closure)
                if self.bound is None:
                    result=super().step()
                    state=[self.state[p] for p in self.params]
                    self.bound=([t['exp_avg'] for t in state],[t['exp_avg_sq'] for t in state],[],[t['step'] for t in state])
                    counts['initialized']+=1
                    return result
                counts['reused']+=1
                _single_tensor_adam(self.params,grads,*self.bound,grad_scale=None,found_inf=None,**self.options)
        return Adam
    with temporary(eager,'optimizer',factory):
        yield counts
