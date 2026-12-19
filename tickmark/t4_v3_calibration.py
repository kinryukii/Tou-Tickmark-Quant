"""Day-level T4.1 diagnostics. Pair each individual term only with its actual observable."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
from . import t4_v3_labels as labels,t4_v3_batch as batch
from .t4_research_ten_hooks import temporary

SOURCE=Path(__file__).with_suffix('.cpp')
NAMES=tuple(f'{kind}.{name}' for kind in ('issued','known','matched','pred','actual','mae')
            for name in batch.METRICS)+('classes','brier','risk_issued','risk_pairs','within_q95','excess_bp')
M=len(NAMES)

def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def kernel():
    dll=ct.CDLL(str(binary()[0]))
    d=np.ctypeslib.ndpointer(dtype='d',flags='C_CONTIGUOUS, ALIGNED')
    i=ct.c_int
    ix=np.ctypeslib.ndpointer(dtype='i4',flags='C_CONTIGUOUS, ALIGNED')
    dll.calibrate.argtypes=[i,i,i,ix,d,d,d,d]
    dll.calibrate.restype=i
    return dll.calibrate

def errors(forecast,truth,risk):
    issued=np.isfinite(forecast)
    observed=np.isfinite(truth)
    pair=issued&observed
    forecast=np.where(pair,forecast,0.)
    truth=np.where(pair,truth,0.)
    diff=forecast-truth
    risk_valid=np.isfinite(risk)
    supported=risk_valid&pair[...,0]
    cls=pair[...,7:].all(axis=-1)
    return np.concatenate((issued,observed,pair,forecast,truth,np.abs(diff),
        np.stack((cls,np.where(cls,np.square(diff[...,7:]).sum(axis=-1),0.),risk_valid,supported,
            supported&(truth[...,0]<=risk),np.where(supported,np.maximum(truth[...,0]-risk,0.),0.)),axis=-1)),axis=-1)

def contributions(date,forecast,truth,risk,days,fast=True):
    """Sum security-day contributions separately for each day and exact action."""
    n=len(date)
    if (forecast.shape!=truth.shape or truth.shape!=(*risk.shape,10) or risk.shape[0]!=n or date.shape!=(n,)
        or not (0<=days<=64 and n<=4096) or date.dtype.kind not in 'iu'
        or (n and (date.min()<0 or date.max()>=days))):
        raise ValueError('Invalid T4.1 calibration surface')
    out=np.zeros((days,*risk.shape[1:],M))
    if not n:
        return out
    if not fast:
        values=errors(forecast,truth,risk)
        for i,d in enumerate(date):
            out[d]+=values[i]
        return out
    k=risk.size//n
    if k>2000 or M!=66:
        raise ValueError('Changed T4.1 format')
    p,t,r=[np.ascontiguousarray(x,dtype='d') for x in (forecast,truth,risk)]
    if kernel()(n,k,days,np.ascontiguousarray(date,dtype='i4'),p,t,r,out):
        raise ValueError('Invalid day in T4.1 comparison')
    return out
