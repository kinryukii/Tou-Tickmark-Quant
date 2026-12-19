"""Bounded scoring: keep initial and selected scores, never the order/arm/time product."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import ctypes as ct
import numpy as np
from . import t4_v3_learning as learn,t4_v3_features as f,t4_wide_accel as accel,t4_wide as w,storage
from .t4_research_ten_hooks import temporary
SOURCE=Path(__file__).with_suffix('.cpp')

def binary(compile=False):
    with temporary(accel,'SOURCE',SOURCE):
        folder,key=accel.binary()
        if compile:
            accel.compile_if_needed()
    cfg=w.verify(folder,key)
    if cfg['source']!=storage.file_hash(SOURCE) or cfg['options']!=accel.OPTIONS:
        raise ValueError('Incompatible crossing kernel')
    return folder/'wide.dll',cfg

@lru_cache(maxsize=1)
def library():
    lib=ct.CDLL(str(binary()[0]))
    def ptr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags='C_CONTIGUOUS, ALIGNED')
    lib.first_v3.argtypes=[ct.c_int]*6+[ptr(x) for x in ('i2','f','f','d','d','d','i4','i4','i2','f','f','u1')]
    lib.first_v3.restype=ct.c_int
    return lib

def parts(b,n=8):
    for low in range(0,len(b.ids),n):
        yield SimpleNamespace(**{k:getattr(b,k)[low:low+n] for k in ('day','ids','width','daily','minute','info','schedule')})

def reference(model,b):
    output=[learn.predict(model,p) for p in parts(b)]
    return {k:np.concatenate([q[k] for q in output]) for k in output[0]}

def predict(model,b,*,fast=True):
    if not fast:
        return reference(model,b)
    out=learn.empty(b)
    if model is None:
        return out
    if np.any(b.day<model['until']):
        raise ValueError('In-sample prediction')
    keys,beta,tree=learn.projection(model,b.daily)
    names=keys+list(learn.TREES)
    slots=np.array([learn.ARMS.index(k) for k in (*names,*learn.MIX)],'i4')
    mix=np.array([[names.index(a),names.index(c)] for a,c in learn.PAIRS],'i4')
    n=len(b.day)
    width=int(b.width.max())
    common=b.daily@beta[1+f.M:]+beta[0]
    shared=common[:,None,:]+b.minute[:,:width]@beta[1+f.Q:1+f.M]
    coef=np.ascontiguousarray(beta[1:1+f.Q])
    if (n>256 or b.info.shape!=(n,len(f.SIZES),355,5) or shared.shape!=(n,width,2*(len(keys)+1))
       or tree.shape!=(2,n,2) or coef.shape!=(6,shared.shape[2]) or b.width.shape!=(n,)
       or out['start'].shape!=(n,len(f.SIZES),2,len(learn.ARMS)) or f.LOGSIZE.shape!=(len(f.SIZES),)):
        raise ValueError('Bad projection layout')
    flag=library().first_v3(n,len(f.SIZES),width,len(keys),len(mix),len(learn.ARMS),
          np.ascontiguousarray(b.width,dtype='i2'),f.LOGSIZE,b.info,np.ascontiguousarray(shared),coef,
          np.ascontiguousarray(tree),mix,slots,out['start'],out['initial'],out['score'],out['reason'])
    if flag==1:
        return reference(model,b)
    if flag:
        raise ValueError('Bad threshold inputs '+str(flag))
    return out

if __name__=='__main__':
    print(binary(True)[1]['files']['wide.dll'])
