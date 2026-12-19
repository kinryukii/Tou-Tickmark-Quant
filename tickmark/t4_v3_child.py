"""Exact child-level price, share and confirmation projection for shadow orders only."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
from . import t4_v3_batch as batch,t4_v3_labels as labels
from .t4_research_ten_hooks import temporary
SOURCE=Path(__file__).with_suffix('.cpp')
def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)
@lru_cache(maxsize=1)
def kernel():
    lib=ct.CDLL(str(binary()[0]))
    i=ct.c_int
    q,d,l,b=[np.ctypeslib.ndpointer(dtype=k,flags='C_CONTIGUOUS, ALIGNED') for k in ('i4','d','i8','?')]
    lib.released_fill.argtypes=[i,i,d,q,q,q,i,i,l,d,q,b]
    lib.released_fill.restype=i
    return lib
def fill5(raw,rows,starts,qty,scenario):
    x=np.ascontiguousarray(raw,dtype='d')
    a,c,z=[np.asarray(t) for t in (rows,starts,qty)]
    n,m=len(x),len(a)
    if (x.shape!=(n,390,5) or scenario not in range(3) or max(n,m)>=2**31
            or any(t.shape!=(m,) or t.dtype.kind not in 'iu' or
            (t.dtype.itemsize>=4 and t.dtype!=np.int32 and m and (t.min()<0 or t.max()>=2**31)) for t in (a,c,z))):
        raise ValueError('Invalid child order')
    lag,rate,_,_=batch.SCENARIOS[scenario]
    out=tuple(np.empty(m,k) for k in ('i8','d','i4','?'))
    if kernel().released_fill(n,m,x,*(np.ascontiguousarray(t,'i4') for t in (a,c,z)),lag,rate,*out):
        raise ValueError('Invalid proof or child quantity')
    return out
