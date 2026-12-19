"""Single-release action replay. Share only identical starts, quantity, market row and delay."""
import numpy as np
from . import t4_v3_economics as econ
def replay(raw,width,slots,qty,side,fast=True):
    n,m=slots.shape
    if (raw.shape!=(n,390,5) or width.shape!=(n,) or slots.dtype.kind!='i' or not m
            or side not in (0,1) or qty not in (*econ.v.SHARES,*econ.v.SUPPLEMENT)
            or (slots>=width[:,None]).any() or (slots< -1).any() or not np.isin(width,[175,355]).all()
            or n>16384):
        raise ValueError('Invalid release slate')
    if not fast:
        return np.stack([econ.single(raw,width,slots,qty,side,z) for z in range(3)],axis=2)
    out=np.full((n,m,3,10),np.nan)
    valid=slots>=0
    if not valid.any():
        return out
    ref,last=econ.feeds.marks(raw,width)
    # Bound the lookup by rows x possible decision minutes, never the full cohort.
    table=np.full((n,355),-1,'i4')
    i,j=np.where(valid)
    launch=slots[i,j]
    table[i,launch]=0
    rows,t=np.where(table==0)
    t=t.astype('i4')
    count=len(rows)
    table[rows,t]=np.arange(count,dtype='i4')
    pos=table[i,launch]
    if (pos<0).any():
        raise ValueError('Missing proof lookup')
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
        y=econ.batch.metrics(a,q,ref[rows],last[rows],side,z)
        out[i,j,z]=y[pos]
    return out
