"""Pairwise support on original orders. Observed zero volume is distinct from missing evidence."""
import numpy as np
from . import t4_v3 as v,t4_wide_stats as stats
RULE=v.STUDY['assessment']
COORDS=tuple(reference+'.'+k for reference in stats.BOTH for k in stats.ROLL)

def daily(day,values,base,length,fast=True):
    # Input shapes: security-day by policy by scenario by ten execution measures.
    n,k=values.shape[:2]
    if (values.shape!=(n,k,3,10) or base.shape!=(n,2,3,10) or day.shape!=(n,) or
        n and (day.min()<0 or day.max()>=length or np.any(day[1:]<day[:-1]))):
        raise ValueError('Bad aligned order panel')
    table=np.zeros((length,k,9))
    keep=np.isfinite(values[:,:,:2,:2]).all(axis=(2,3))
    keep&=np.isfinite(base[:,:,:2,:2]).all(axis=(1,2,3))[:,None]
    if not n:
        return table,keep
    if not fast:
        for j in range(k):
            ix=keep[:,j]
            d=day[ix]
            a=values[ix,j,:2,:2]
            table[:,j,0]=np.bincount(d,minlength=length)
            for r in range(2):
                for s in range(2):
                    for w in range(2):
                        z=(base[ix,r,s,w]-a[:,s,w])*(1-2*w)
                        table[:,j,1+4*r+2*w+s]=np.bincount(d,weights=z,minlength=length)
        return table,keep
    starts=np.r_[0,np.flatnonzero(day[1:]!=day[:-1])+1]
    dates=day[starts]
    table[dates,:,0]=np.add.reduceat(keep,starts,axis=0,dtype='i8')
    for r in range(2):
        for j in range(2):
            delta=base[:,r,None,:2,j]-values[:,:,:2,j]
            delta[~keep]=0.
            slot=1+4*r+2*j
            table[dates,:,slot:slot+2]=(1-2*j)*np.add.reduceat(delta,starts,axis=0)
    return table,keep

def means(table):
    count=table[:,:,0]
    used=count>0
    data=np.divide(table[:,:,1:],count[:,:,None],out=np.zeros_like(table[:,:,1:]),where=used[:,:,None])
    days=used.sum(axis=0)
    center=np.divide(data.sum(axis=0),days[:,None],out=np.full(data.shape[1:],np.nan),where=days[:,None]>0)
    return count.sum(axis=0).astype('i8'),days,center,used,data
