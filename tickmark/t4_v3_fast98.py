"""Vectorize fixed-depth ExtraTrees packing without changing the native predictor."""
from contextlib import contextmanager
import numpy as np
from . import t4_wide_accel as accel,storage
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest')
GOAL='Traverse all 32 depth-6 tree layouts together. Retain the original repeated leaf convention, threshold rounding, model order and native prediction. No persistent buffer.'

def pack(trees):
    nt=len(trees)
    starts=np.zeros((nt,1),dtype=np.intp)
    starts[1:,0]=np.cumsum([t.node_count for t in trees[:-1]])
    left=np.concatenate([t.children_left for t in trees])
    right=np.concatenate([t.children_right for t in trees])
    features=np.concatenate([t.feature for t in trees])
    thresholds=np.concatenate([t.threshold for t in trees])
    values=np.concatenate([t.value[:,0,0] for t in trees])
    column=np.empty((nt,63),np.int32)
    upper=np.empty((nt,63),np.float64)
    active=starts
    for level in range(6):
        split=left[active]>=0
        positions=slice(2**level-1,2**(level+1)-1)
        column[:,positions]=np.where(split,features[active],0)
        upper[:,positions]=np.where(split,thresholds[active],0.)
        child=np.empty((nt,2**(level+1)),np.intp)
        child[:,0::2]=np.where(split,starts+left[active],active)
        child[:,1::2]=np.where(split,starts+right[active],active)
        active=child
    if (left[active]>=0).any():
        raise ValueError('ExtraTrees depth exceeded')
    answer=values[active]
    cut=upper.astype(np.float32)
    up=cut>upper
    cut[up]=np.nextafter(cut[up],np.float32(-np.inf))
    return column.ravel(),cut.ravel(),answer.ravel(),nt

@contextmanager
def enable(k):
    if k not in PHASES or storage.file_hash(accel.__file__)!='d620028f33aeeb34a047cc6a59bfd3dc05c37063f9a5b52b9e79088700d7bdd0':
        raise ValueError('Changed forest packing')
    orig=accel.extra_pack
    counts=dict(models=0,other=0)
    def exact(model):
        if (len(model.estimators_)==32 and model.n_features_in_==14
            and model.max_depth==6 and model.n_outputs_==1):
            trees=[e.tree_ for e in model.estimators_]
            if all(0<t.node_count<=127 for t in trees):
                counts['models']+=1
                return pack(trees)
        counts['other']+=1
        return orig(model)
    with temporary(accel,'extra_pack',exact):
        yield counts
