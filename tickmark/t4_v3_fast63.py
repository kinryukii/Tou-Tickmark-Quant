"""Bounded reuse of immutable 30-bar tensors within one fit_round call only."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_research_sequence as seq, t4_wide_four as four
from .t4_research_ten_hooks import temporary

PHASES=('densesequence','sequence')
GOAL='Reuse previously expanded, identical training windows across the linear control and TCN in one side and one stage. Maximum 16 MiB. No sharing across tapes, forecasts or origins.'
CAP=16*2**20

class Windows:
    def __init__(self,fn,counts):
        self.fn=fn
        self.counts=counts
        self.windows={}
        self.size=0
        self.raw=None
    def __call__(self,raw,anchors):
        if (not isinstance(raw,np.ndarray) or raw.ndim!=2 or raw.dtype!=np.float64 or raw.shape[1]!=5 or
            not raw.flags.c_contiguous or not isinstance(anchors,np.ndarray) or anchors.ndim!=1 or
            anchors.dtype!=np.int64 or not len(anchors) or len(anchors)>8192):
            return self.fn(raw,anchors)
        if self.raw is None:
            self.raw=raw  # pin this local read-only tape, never compare recycled pointers
        if raw.ctypes.data!=self.raw.ctypes.data or raw.shape!=self.raw.shape:
            return self.fn(raw,anchors)
        key=anchors.tobytes()
        saved=self.windows.pop(key,None)
        if saved is not None:
            self.size-=len(key)+saved.nbytes
            self.counts['hits']+=1
            self.counts['rows']+=len(anchors)
            return saved
        z=self.fn(raw,anchors)
        self.counts['misses']+=1
        if self.size+len(key)+z.nbytes<=CAP and len(self.windows)<24:
            self.windows[key]=z
            self.size+=len(key)+z.nbytes
        return z

@contextmanager
def enable(phase):
    if phase not in PHASES or four.SETTINGS[phase][0]!=('sequence_linear','tcn'):
        raise ValueError('Unexpected phase')
    original=four.fit_round
    counts=dict(hits=0,rows=0,misses=0)
    @wraps(original)
    def fit(*args,**kwargs):
        with temporary(seq,'expand_sequence',Windows(seq.expand_sequence,counts)):
            return original(*args,**kwargs)
    with temporary(four,'fit_round',fit):
        yield counts
