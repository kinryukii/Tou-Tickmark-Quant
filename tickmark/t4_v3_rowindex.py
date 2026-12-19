"""Stable inverse launch map and direct placement for single-order evidence."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import t4_v3_labels as labels, t4_v3_clockproof as clocks
from .t4_research_ten_hooks import temporary
SOURCE=Path(__file__).with_suffix('.cpp')
ORIGINAL=clocks.replay

def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def lib():
    dll=ct.CDLL(str(binary()[0]))
    i=ct.c_int
    a,b=[np.ctypeslib.ndpointer(dtype=d,flags='C_CONTIGUOUS, ALIGNED') for d in ('i4','d')]
    dll.t4_index.argtypes=[a,a,i,i,a,a,a]
    dll.t4_index.restype=i
    dll.t4_scatter.argtypes=[a,i,i,b,b,i]
    dll.t4_scatter.restype=i
    return dll

def map_rows(width,slots):
    n,k=slots.shape
    if (width.shape!=(n,) or width.dtype.kind not in 'iu' or slots.dtype.kind!='i'
        or n<1 or n>16384 or k<1 or k>512 or not np.isin(width,[175,355]).all()
        or slots.min()<-1 or slots.max()>354):
        raise ValueError('Invalid T4 release shape')
    index=np.empty((3,n*k),'i4')
    r,t,pos=index
    count=lib().t4_index(np.ascontiguousarray(slots,dtype='i4'),
                         np.ascontiguousarray(width,dtype='i4'),n,k,r,t,pos)
    if not 0<=count<=n*k:
        raise ValueError('Invalid T4 release time')
    return r[:count],t[:count],pos

def scatter(pos,values,out,z):
    if (pos.size*30!=out.size or values.shape!=(len(values),10) or not out.flags.writeable
        or lib().t4_scatter(pos,pos.size,len(values),np.ascontiguousarray(values),out,z)):
        raise ValueError('Invalid cost map')

def replay(raw,width,slots,qty,side,fast=True):
    econ=clocks.econ
    n,k=slots.shape
    if not fast or not n or k>512:
        return ORIGINAL(raw,width,slots,qty,side,fast)
    if (raw.shape!=(n,390,5) or side not in (0,1)
        or qty not in (*econ.v.SHARES,*econ.v.SUPPLEMENT)):
        raise ValueError('Invalid release slate')
    rows,t,pos=map_rows(width,slots)
    out=np.empty((n,k,3,10))
    count=len(rows)
    if not count:
        out.fill(np.nan)
        return out
    ref,last=econ.feeds.marks(raw,width)
    ref,last=ref[rows],last[rows]
    q=np.full(count,qty,'i4')
    a=econ.batch.empty(count)
    a[:,4]=q
    a[:,5]=q*t
    if econ.batch.SCENARIOS[1][:2]!=econ.batch.SCENARIOS[2][:2]:
        raise ValueError('Stress participation diverged')
    for z in range(3):
        if z<2:
            lots,paid,_,gap=econ.child.fill5(raw,rows,t,q,z)
            a[:,0]=lots
            a[:,1]=paid
            a[:,3]=gap
        scatter(pos,econ.batch.metrics(a,q,ref,last,side,z),out,z)
    return out
