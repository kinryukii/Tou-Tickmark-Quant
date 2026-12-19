"""Synchronized noncircular V3 draw table. The original T4 index generator is the oracle."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
from . import t4_v3_labels as labels,t4_v3 as v,t4_research_score as score
from .t4_research_ten_hooks import temporary
RULE=v.STUDY['assessment']
SEED=v.STUDY['extensions']['seed']
B=RULE['resamples']
SOURCE=Path(__file__).with_suffix('.cpp')
def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)
@lru_cache(maxsize=1)
def kernel():
    lib=ct.CDLL(str(binary()[0]))
    i=ct.c_int
    a,b=[np.ctypeslib.ndpointer(dtype=k,flags='C_CONTIGUOUS, ALIGNED') for k in ('i4','i2')]
    lib.block_weights.argtypes=[a,i,i,i,i,b]
    lib.block_weights.restype=i
    return lib
def weights(n,length,fast=True):
    if length not in RULE['blocks'] or n<length or n>=32000:
        raise ValueError('Calendar unsupported')
    if not fast:
        with temporary(score,'BLOCK_DAYS',length),temporary(score,'DRAWS',B),temporary(score,'SEED',SEED):
            ref=score._blocks(range(n))
        return np.stack([np.bincount(k,minlength=n) for k in ref]).astype('i2')
    nb=(n+length-1)//length
    rng=np.random.default_rng(SEED)
    starts=rng.integers(0,n-length+1,size=(B,nb),dtype='i4')
    out=np.zeros((B,n),'i2')
    if kernel().block_weights(starts,B,n,length,nb,out):
        raise ValueError('Bad moving block')
    return out
@lru_cache(maxsize=3)
def table(n,length):
    w=weights(n,length)
    if np.any(w<0) or not np.all(w.sum(axis=1)==n):
        raise ValueError('Changed resampling support')
    w.flags.writeable=False
    return w
