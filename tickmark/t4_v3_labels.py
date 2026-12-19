"""Compiled V3 order-label projection under the original T4 participation and proof convention."""
from functools import lru_cache
from pathlib import Path
from decimal import Decimal
from datetime import datetime
from dataclasses import replace
import ctypes as ct
import numpy as np
from . import storage,t4_v3 as v,t4_wide as w,t4_v3_feeds as feeds
from .t4_research_ten_hooks import temporary

SOURCE=Path(__file__).with_name('t4_v3_kernel.cpp')

def compiler(compile=False):
    from . import t4_wide_accel as accel
    with temporary(accel,'SOURCE',SOURCE):
        folder,key=accel.binary()
        if compile:
            accel.compile_if_needed()
    proof=w.verify(folder,key)
    if proof['source']!=storage.file_hash(SOURCE) or proof['options']!=accel.OPTIONS:
        raise ValueError('Wrong V3 kernel')
    return folder/'wide.dll',proof

@lru_cache(maxsize=1)
def library():
    f,_=compiler()
    lib=ct.CDLL(str(f))
    def arg(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags='C_CONTIGUOUS, ALIGNED')
    lib.paths3.argtypes=[ct.c_int,ct.c_int,arg('i4'),arg('d'),arg('i2'),arg('d'),arg('d'),arg('d'),arg('d'),ct.c_int]
    lib.paths3.restype=ct.c_int
    return lib

def original(raw,day,asset,times,sizes,prior=None,legacy=False):
    from . import t4_wide_pack as pack
    op,end=map(datetime.fromisoformat,times[:2])
    width=(end-op)//pack.CLOCK
    idx,profile=pack.indexed(asset,op,end,raw[:width])
    plans=pack.orders._plans(asset,day,op,end,idx,(),sizes,w.EXECUTION,w.END,first_minute=v.clock.FIRST,
                            profile=profile,trade_eligible=True,window_features=pack.local._Features)
    if legacy:
        return pack.legacy(plans,prior)
    result=np.full((len(sizes),2,2,355,2),np.nan)
    for k,plan in enumerate(plans):
        for j in (0,1):
            result[k//2,k%2,j,:len(plan.schedule)]=pack.encode(plan,np.arange(len(plan.schedule)),bool(j))
    return result

def mark_changes(ref,last):
    return np.fromiter((float(Decimal(10000)*(Decimal(str(float(t)))/Decimal(str(float(a)))-1))
            if np.isfinite(t) else np.nan for a,t in zip(ref,last,strict=True)),float,len(ref))

def paths(raw,width,sizes=(10,1000),*,shared=True,fallback=None):
    x=np.ascontiguousarray(raw,dtype='d')
    width=np.ascontiguousarray(width,dtype='i2')
    s=np.ascontiguousarray(sizes,dtype='i4')
    if (s.ndim!=1 or not len(s) or (s<=0).any() or (s>1000).any() or x.shape!=(len(x),390,5)
            or width.shape!=(len(x),) or not np.isin(width,[175,355]).all()):
        raise ValueError('Malformed V3 quote grid')
    ref,last=feeds.marks(x,width)
    if not np.all(np.isfinite(ref)&(ref>0)):
        raise ValueError('No decision mark')
    marked=mark_changes(ref,last)
    out=np.full((len(x),len(s),2,2,355,2),np.nan)
    risk=np.flatnonzero(((x[:,:,0]*1.001>=1.999999999*ref[:,None])|(x[:,:,4]>=2**49)).any(axis=1))
    if len(risk) and fallback is None:
        raise ValueError('Need original ledger for exceptional bars')
    if len(risk):
        x=x.copy()
        x[risk]=np.nan
    if library().paths3(len(x),len(s),s,x,width,ref,last,marked,out,int(shared)):
        raise ValueError('V3 path calculation failed')
    for j in risk:
        out[j]=fallback(j,tuple(map(int,s)))
    return out

def for_rows(m,r,raw,ix,sizes=(10,1000),shared=True):
    def reference(k,q):
        i=ix[k]
        d=str(r['date'][i])
        return original(raw[i],d,r['asset'][i],m.calendar[d],q)
    return paths(raw[ix],r['valid_minutes'][ix],sizes,shared=shared,fallback=reference)

if __name__=='__main__':
    compiler(True)
