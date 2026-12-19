"""T4.1 adverse cost. Prior OOF errors only, per policy, direction, scenario and exact plan."""
from pathlib import Path
from functools import lru_cache
from collections import deque
import ctypes as ct
import numpy as np
from . import t4_v3_labels as labels,t4_v3_offer as model,t4_v3_pool as pool,t4_v3_learning as learn
from .t4_research_ten_hooks import temporary
SOURCE=Path(__file__).with_suffix('.cpp')
SHAPE=(model.K,*pool.DIMS)
WINDOW=252

def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)
@lru_cache(maxsize=1)
def kernel():
    dll=ct.CDLL(str(binary()[0]))
    i=ct.c_int
    q,d=[np.ctypeslib.ndpointer(dtype=k,flags='C_CONTIGUOUS, ALIGNED') for k in ('i4','d')]
    dll.upper_cost.argtypes=[i,i,q,d,q,q,d]
    dll.upper_cost.restype=i
    return dll

def residual(yhat,targets):
    out=np.full(yhat.shape[:-1],np.nan)
    for j,z,s,y in targets:
        out[:,:,j,z,s]=y[:,:,0]-yhat[:,:,j,z,s,0]
    return out

def estimate(day,values,fast=True):
    d=np.ascontiguousarray(day,dtype='i4')
    x=np.ascontiguousarray(values,dtype='d')
    n=len(d)
    if (d.shape!=(n,) or x.shape!=(n,*SHAPE) or n>=2**31 or np.any(d[1:]<d[:-1])):
        raise ValueError('Incorrect prior residual layout')
    m=int(np.prod(SHAPE))
    counts=np.zeros(SHAPE,'i4')
    days=np.zeros(SHAPE,'i4')
    q=np.full(SHAPE,np.nan)
    if fast:
        if kernel().upper_cost(n,m,d,x,counts,days,q):
            raise ValueError('Unknown residual order')
    else:
        for index in np.ndindex(*SHAPE):
            a=x[(slice(None),*index)]
            keep=np.isfinite(a)
            counts[index]=t=int(keep.sum())
            days[index]=len(np.unique(d[keep]))
            if learn.ready(t,days[index]):
                q[index]=np.sort(a[keep])[(95*(t-1)+99)//100]
    return dict(q95=q,valid=counts,days=days)

class Ring:
    def __init__(self):
        self.parts=deque()
    def add(self,b,observations):
        if self.parts and self.parts[-1][0][-1]>b.day[0]:
            raise ValueError('Out of sequence residuals')
        self.parts.append((b.day.copy(),observations))
    def prior(self,origin):
        low=origin-WINDOW
        while self.parts and self.parts[0][0][-1]<low:
            self.parts.popleft()
        if not self.parts:
            return estimate([],np.empty((0,*SHAPE)))
        if self.parts[-1][0][-1]>=origin:
            raise ValueError('Late calibration error')
        d,x=self.parts[0]
        k=int(np.searchsorted(d,low))
        if k:
            self.parts[0]=(d[k:],x[k:])
        return estimate(*(np.concatenate(a) for a in zip(*self.parts,strict=True)))
