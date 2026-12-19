"""Share identical normalized sequence inputs of lag ridge and temporal inference only."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_candidate_run as run,t4_candidate_sequence as seq
from .t4_research_ten_hooks import temporary

PHASES=('candidates',)
GOAL='Normalize one bounded candidate forecast block once for both heads with the identical scaler. Preserve each model call, numerical reduction and training path. Require proven equal view offsets.'
def offset(view,base,ptr):
    if (type(view) is np.ndarray and view.dtype==base.dtype and view.shape[1:]==base.shape[1:]
        and view.strides==base.strides and view.flags.c_contiguous and len(view)
        and np.shares_memory(view,base)):
        pos,rem=divmod(view.ctypes.data-ptr,base.strides[0])
        if not rem and 0<=pos<=len(base)-len(view):
            return pos
    return None

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Wrong family')
    counts=dict(blocks=0,requested=0,rows=0,other=0)
    base=seq._Scaling.inputs
    orig=run.model_scores
    @wraps(orig)
    def score(bundle,X,S,assets,frozen_gbdt):
        m=bundle['temporal']
        target=m['lag_ridge'].scaling
        if (target is not m['tcn'].scaling or type(X) is not np.ndarray or type(S) is not np.ndarray
            or not 256<=len(X)==len(S)<=8192 or not X.flags.c_contiguous or not S.flags.c_contiguous
            or S.shape[1:]!=(30,3) or X.ndim!=2 or not X.shape[1]):
            return orig(bundle,X,S,assets,frozen_gbdt)
        norm,static=base(target,S,X)
        ptr1=S.ctypes.data
        ptr2=X.ctypes.data
        counts['blocks']+=1
        counts['rows']+=len(S)
        def cached(self,sequence,state):
            if self is target and len(sequence)==len(state):
                index=offset(sequence,S,ptr1)
                if index is not None and offset(state,X,ptr2)==index:
                    counts['requested']+=len(sequence)
                    stop=index+len(sequence)
                    return norm[index:stop],static[index:stop]
            counts['other']+=1
            return base(self,sequence,state)
        with temporary(seq._Scaling,'inputs',cached):
            return orig(bundle,X,S,assets,frozen_gbdt)
    with temporary(run,'model_scores',score):
        yield counts
