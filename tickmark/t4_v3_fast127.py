"""Bound temporary full designs to one reusable allocation in a window accumulation."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import storage,t4_tech_r24 as basis,t4_windowed_models as win
from .t4_tech_scores import Proxy
from .t4_research_ten_hooks import temporary

PHASES=('window',)
GOAL='Within the synchronous window statistic updates, reuse storage for the full spline design. Keep the original native projector and BLAS array layout. Only Gram, product and target sums survive. No reuse for inference, other estimators or persisted model matrices.'
LIMIT=20*1024**2//8

@contextmanager
def enable(k):
    if (k not in PHASES or basis.np is not np or
        storage.file_hash(basis.__file__)!='f9236f7510b2dd5e53fca20fbe5b9cba30660f22638c810f7ef7aaed06fd2761' or
        storage.file_hash(win.__file__)!='e5ca72a889b80438fd1ff2bce2918b1c637bbd0291160f7fe406568a60329a82'):
        raise ValueError('Recheck synchronous projection and caller')
    counts=dict(first=0,reused=0,other=0)
    widths={1+11*len(g) for g in win._GROUPS}
    original=win._accumulate
    buffer=None
    def reserve(shape,dtype=float,*args,**kwargs):
        nonlocal buffer
        if (dtype is np.float64 and type(shape) is tuple and len(shape)==2 and
            0<shape[0]<=win._BLOCK_ROWS and shape[1] in widths and not args and not kwargs):
            cells=shape[0]*shape[1]
            if cells<=LIMIT:
                if buffer is None:
                    buffer=np.empty(LIMIT,dtype=np.float64)
                    counts['first']+=1
                else:
                    counts['reused']+=cells
                return buffer[:cells].reshape(shape)
        counts['other']+=1
        return np.empty(shape,dtype,*args,**kwargs)
    factory=Proxy(np,empty=reserve)
    @wraps(original)
    def run(*args,**kwargs):
        # Only the allocation inside r24.expand. A new design is not requested
        # until every state referring to the preceding design has been updated.
        with temporary(basis,'np',factory):
            return original(*args,**kwargs)
    with temporary(win,'_accumulate',run):
        yield counts
