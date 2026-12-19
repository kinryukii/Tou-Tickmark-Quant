"""Keep T4 CPU AdamW eager. Reuse the installed implementation without loading a graph compiler."""
from contextlib import contextmanager
from functools import lru_cache,wraps
from inspect import unwrap
from . import t4_research_sequence as seq,t4_sector_sequence as dual
from .t4_research_ten_hooks import temporary

PHASES=('sequence','densesequence','pairedseq','densepairedseq')
PURPOSE='Avoid importing the graph compiler in CPU-only eager sequence fits. Keep the same optimizer step, state initialization, gradient clearing, hooks and parameter groups.'


@lru_cache(maxsize=1)
def optimizer(base):
    import torch
    if torch.__version__.split('+')[0]!='2.13.0' or base is not torch.optim.AdamW:
        raise ValueError('Revalidate CPU optimizer and its wrappers')
    update=unwrap(base.step)
    add=unwrap(base.add_param_group)
    clear=unwrap(base.zero_grad)
    if (update.__module__!='torch.optim.adam' or update.__name__!='step'
        or add.__module__!='torch.optim.optimizer' or clear.__module__!='torch.optim.optimizer'):
        raise ValueError('Unexpected optimizer implementation')

    class EagerAdamW(base):
        # The original module uses AdamW on fresh CPU parameters in a single group.
        # The base constructor still installs step hooks and validates the options.
        add_param_group=add
        zero_grad=clear

        def __init__(self,params,*,lr,weight_decay):
            group=list(params)
            if (torch.compiler.is_compiling() or torch.jit.is_scripting()
                or any(not isinstance(p,torch.Tensor) or p.device.type!='cpu' for p in group)):
                raise ValueError('Only the registered eager CPU training is supported')
            super().__init__(group,lr=lr,weight_decay=weight_decay)

        @torch.no_grad()
        def step(self,closure=None):
            if closure is not None or self.defaults['differentiable'] or torch.compiler.is_compiling():
                raise ValueError('Unexpected optimizer mode')
            return update(self)

    return EagerAdamW


def eager(fit):
    @wraps(fit)
    def invoke(*args,**kwargs):
        # Defer import until the model really starts. Setup belongs in the timed fit.
        import torch
        base=torch.optim.AdamW
        with temporary(torch.optim,'AdamW',optimizer(base)):
            return fit(*args,**kwargs)
    return invoke


@contextmanager
def enabled(use):
    if not use:
        yield
        return
    with temporary(seq,'fit_sequence',eager(seq.fit_sequence)),temporary(dual,'fit_pair',eager(dual.fit_pair)):
        yield
