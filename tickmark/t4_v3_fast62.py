"""Avoid advanced row gathers and loss-index scatters when the minibatch is complete."""
from contextlib import contextmanager
from functools import wraps
from . import t4_research_sequence as seq
from .t4_research_ten_hooks import temporary
import numpy as np

GOAL='Expose views of contiguous eligible minibatches and flatten all-observed losses directly. Preserve the original network, gradients, observed counts and the original mask path for any missing labels.'
PHASES=('densesequence','sequence')

class Rows:
    """These indices come from flatnonzero. Accept only a proved ascending unit stride."""
    __slots__=('a','counter')
    def __init__(self,a,counter):
        self.a=a
        self.counter=counter
    def __len__(self):
        return len(self.a)
    def __getitem__(self,part):
        if (type(part) is np.ndarray and part.ndim==1 and part.dtype==np.intp and len(part)
            and 0<=part[0] and part[-1]<len(self.a) and part[-1]-part[0]==len(part)-1
            and np.all(np.diff(part)==1)):
            self.counter['slices']+=1
            return self.a[part[0]:part[-1]+1]
        return self.a[part]

class Losses:
    __slots__=('values','counter')
    def __init__(self,values,counter):
        self.values=values
        self.counter=counter
    def __getitem__(self,mask):
        import torch
        if (mask.dtype==torch.bool and mask.shape==self.values.shape and mask.device.type=='cpu'
            and mask.numpy().all()):
            self.counter['full']+=1
            return self.values.reshape(-1)
        self.counter['fallback']+=1
        return self.values[mask]

@contextmanager
def enable(phase):
    import torch
    if phase not in PHASES or torch.__version__.split('+')[0]!='2.13.0':
        raise ValueError('Expected approved sequence worker')
    counters=dict(slices=0,full=0,fallback=0)
    original=seq.fit_sequence
    base=seq._inputs
    fn=torch.nn.functional.huber_loss
    def inputs(*args):
        x,windows,ready=base(*args)
        return x,Rows(windows,counters),ready
    def huber(*args,**kw):
        out=fn(*args,**kw)
        if kw.get('reduction')!='none':
            return out
        return Losses(out,counters)
    @wraps(original)
    def fit(*args,**kwargs):
        with temporary(torch.nn.functional,'huber_loss',huber),temporary(seq,'_inputs',inputs):
            return original(*args,**kwargs)
    with temporary(seq,'fit_sequence',fit):
        yield counters
