"""Single-launch proof on an aligned slab of frozen T4 decisions, including explicit unsupported starts."""
import numpy as np
from . import t4_v3_batch as batch,t4_v3_child as child,t4_v3_feeds as feeds,t4_v3 as v

def single(raw,width,slot,qty,side,z,fast=True):
    n,m=slot.shape
    if (raw.shape!=(n,390,5) or width.shape!=(n,) or slot.dtype.kind!='i' or not m
        or z not in range(3) or side not in (0,1) or qty not in (*v.SHARES,*v.SUPPLEMENT)
        or (slot>=width[:,None]).any() or (slot< -1).any()):
        raise ValueError('Outside released clock or plan')
    ref,last=feeds.marks(raw,width)
    if not fast:
        amounts=np.full(n,qty,'i4')
        out=[]
        for t in slot.T:
            state=batch.empty(n)
            ix=np.flatnonzero(t>=0)
            batch.advance(state,raw,ix,t[ix].astype('i4'),amounts[ix],z)
            state[t<0,3]=1.
            out.append(batch.metrics(state,qty,ref,last,side,z))
        return np.stack(out,axis=1)
    i,k=np.where(slot>=0)
    out=np.full((n,m,len(batch.METRICS)),np.nan)
    q=np.full(len(i),qty,'i4')
    t=slot[i,k].astype('i4')
    lots,money,_,gap=child.fill5(raw,i,t,q,z)
    # Same parent totals as the non-overlap reference. No action in a missing slot.
    a=batch.empty(len(i))
    a[:,0]=lots
    a[:,1]=money
    a[:,3]=gap
    a[:,4]=q
    a[:,5]=q*t
    out[i,k]=batch.metrics(a,q,ref[i],last[i],side,z)
    return out
