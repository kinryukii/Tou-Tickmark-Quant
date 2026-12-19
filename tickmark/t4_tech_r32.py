"""Use eager CPU Adam in the three-channel candidate fit. Preserve the library update."""
from contextlib import contextmanager
from functools import lru_cache,wraps
from inspect import unwrap
from . import t4_candidate_sequence as candidates
from .t4_research_ten_hooks import temporary

PHASES=('candidates',)
PURPOSE='Keep the three-channel CPU TCN on eager Adam without initializing the graph compiler. Preserve its own optimizer, betas, epsilon, seed, order and per-parameter state.'


@lru_cache(maxsize=1)
def eager_adam(base):
    import torch
    if torch.__version__.split('+')[0]!='2.13.0' or base is not torch.optim.Adam:
        raise ValueError('Unverified Adam version')
    update,add,clear=map(unwrap,(base.step,base.add_param_group,base.zero_grad))
    if ((update.__module__,update.__name__)!=('torch.optim.adam','step') or
            any(fn.__module__!='torch.optim.optimizer' for fn in (add,clear))):
        raise ValueError('Changed optimizer wrapper')

    class EagerAdam(base):
        add_param_group=add
        zero_grad=clear

        def __init__(self,params,*,lr,betas,eps):
            group=list(params)
            if (torch.compiler.is_compiling() or torch.jit.is_scripting()
                    or any(not isinstance(p,torch.Tensor) or p.device.type!='cpu' for p in group)):
                raise ValueError('Only uncompiled CPU candidates are supported')
            super().__init__(group,lr=lr,betas=betas,eps=eps)

        @torch.no_grad()
        def step(self,closure=None):
            if closure is not None or self.defaults['differentiable'] or torch.compiler.is_compiling():
                raise ValueError('Unsupported Adam mode')
            return update(self)
    return EagerAdam


@contextmanager
def enabled(use):
    if not use:
        yield
        return
    original=candidates.fit_sequence
    @wraps(original)
    def fit(*args,**kwargs):
        import torch
        with temporary(torch.optim,'Adam',eager_adam(torch.optim.Adam)):
            return original(*args,**kwargs)
    with temporary(candidates,'fit_sequence',fit):
        yield
