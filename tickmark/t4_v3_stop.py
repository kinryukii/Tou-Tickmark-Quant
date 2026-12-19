"""F13 every-minute stopping on confirmed, non-overlapping releases."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import t4_v3_labels as labels,t4_v3_features as f,t4_v3_qty as qty,t4_v3_state as state
from .t4_research_ten_hooks import temporary
SOURCE=Path(__file__).with_suffix('.cpp')

def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)
@lru_cache(maxsize=1)
def kernel():
    lib=ct.CDLL(str(binary()[0]))
    i=ct.c_int
    q,d,a,b=[np.ctypeslib.ndpointer(dtype=k,flags='C_CONTIGUOUS, ALIGNED') for k in ('i4','d','f','u1')]
    lib.state_hit.argtypes=[i,i,i,q,q,q,q,d,d,d,d,d,a,d,d,q,a,a,b]
    lib.state_hit.restype=i
    return lib

class Policy:
    def __init__(self,b,cap,marks,coef,fast=True):
        self.cap=cap
        self.ref,_,bp,known=marks
        self.bp=np.ascontiguousarray(bp,'d')
        self.coef=coef
        self.fast=fast
        if coef is None:
            return
        if coef.shape!=(1+state.P,) or not np.all(np.isfinite(coef)):
            raise ValueError('Invalid release projection')
        daily=coef[0]+b.daily[:,state.DAILY]@coef[state.BASE+1:]
        t=1+f.M+len(state.STATIC)
        self.wv=np.ascontiguousarray(coef[t:t+3])
        self.wc=np.ascontiguousarray(coef[2:1+f.Q])
        self.common=np.ascontiguousarray((daily[:,None]+b.minute@coef[1+f.Q:1+f.M])+known*coef[t+3],'d')
        if self.common.shape!=self.bp.shape or self.common.shape!=(len(self.ref),355):
            raise ValueError('Outside clock')

    def __call__(self,r):
        ix=self.cap.index(r.row,r.child)
        n=len(ix)
        if self.coef is None:
            self.output=(self.cap.schedule[ix,r.release].astype('i4'),np.full(n,np.nan,'f'),
                         np.full(n,np.nan,'f'),np.zeros(n,'u1'))
            return self.output[0]
        st=state.fixed(r,self.ref)
        paid=np.ascontiguousarray(r.prior[:,2])
        left=np.ascontiguousarray(st[:,5])
        t=1+f.M
        term=st@self.coef[t:t+len(state.STATIC)]+qty.LOG[r.child].astype('d')*self.coef[1]
        args=(r.row,r.release,r.width,ix,paid,left,term,self.common,self.bp,self.cap.info,self.wc,self.wv)
        out=tuple(np.empty(n,dtype=k) for k in ('i4','f','f','u1'))
        if self.fast:
            if any(x.shape!=(n,) for x in args[:7]) or self.wc.shape!=(5,) or self.wv.shape!=(3,):
                raise ValueError('Row alignment')
            if kernel().state_hit(len(self.ref),n,self.cap.n,*args,*out):
                raise ValueError('Unusable score')
        else:
            reference(*args,*out)
        self.output=out
        return out[0]

def reference(row,release,width,index,paid,left,base,common,bp,info,wc,wv,slot,initial,final,reason):
    for lo in range(0,len(row),256):
        sl=slice(lo,lo+256)
        i=row[sl]
        t=np.arange(355)
        value=common[i]+base[sl,None]
        for j in range(5):
            value+=wc[j]*info[index[sl],:,j].astype('d')
        value+=wv[0]*np.where(paid[sl,None]<0,0.,t-paid[sl,None])
        value+=wv[1]*(t-release[sl,None])
        value+=wv[2]*(bp[i]*left[sl,None])
        start=np.argmax((t>=release[sl,None])&((value>=0)|(t==width[sl,None]-1)),axis=1)
        rows=np.arange(len(i))
        slot[sl]=start
        initial[sl]=value[rows,release[sl]]
        final[sl]=value[rows,start]
        reason[sl]=np.where(value[rows,start]>=0,1,2)
