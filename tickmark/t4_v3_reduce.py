"""Full, common and model-only denominators for one block of complete trading dates."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
from . import t4_v3_paired as paired,t4_v3_labels as labels
from .t4_research_ten_hooks import temporary
SOURCE=Path(__file__).with_suffix('.cpp')
def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def kernel():
    dll=ct.CDLL(str(binary()[0]))
    i=ct.c_int
    q,d,b=[np.ctypeslib.ndpointer(dtype=k,flags='C_CONTIGUOUS, ALIGNED') for k in ('i4','d','u1')]
    dll.t4_daily.argtypes=[i,i,i,q,d,d,b,d,d,d]
    dll.t4_daily.restype=i
    return dll.t4_daily

def reduce(day,a,base,flags,length,fast):
    n,k=flags.shape
    if (a.shape!=(n,k,3,10) or base.shape!=(n,2,3,10) or day.shape!=(n,)
        or day.dtype.kind not in 'iu' or flags.dtype.kind not in 'iu'
        or not 0<n<=65536 or not 0<k<=512 or not 0<length<=366
        or day[0]<0 or day[-1]>=length or (day[1:]<day[:-1]).any() or flags.min()<1 or flags.max()>5):
        raise ValueError('Invalid T4 daily input')
    if fast:
        shape=(length,k,3,10)
        count=np.zeros(shape)
        raw=np.zeros(shape)
        relatives=np.zeros((3,length,k,9))
        if kernel()(n,k,length,np.ascontiguousarray(day,dtype='i4'),np.ascontiguousarray(a,dtype='d'),
                np.ascontiguousarray(base,dtype='d'),np.ascontiguousarray(flags,dtype='u1'),count,raw,relatives):
            raise ValueError('Invalid T4 date')
        return count,raw,relatives
    dates,starts=np.unique(day,return_index=True)
    valid=np.isfinite(a)
    count=np.zeros((length,k,3,10))
    raw=np.zeros_like(count)
    count[dates]=np.add.reduceat(valid,starts,axis=0,dtype=np.int32)
    raw[dates]=np.add.reduceat(np.where(valid,a,0.),starts,axis=0)
    p,keep=paired.daily(day,a,base,length)
    common=keep.all(axis=1)
    c=paired.daily(day[common],a[common],base[common],length)[0]
    direct=a.copy()
    direct[(flags!=1)&(flags!=2)]=np.nan
    z=paired.daily(day,direct,base,length)[0]
    return count,raw,np.stack((p,c,z))
