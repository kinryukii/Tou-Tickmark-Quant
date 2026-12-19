"""Worst five percent of the actual order-cost distribution with equal mass per trading date."""
import numpy as np
from . import t4_v3 as v

def one(day,y,fast=True):
    if not len(day):
        return np.nan,np.nan
    if fast:
        per_day=np.bincount(day)
        w=1./per_day[day]
    else:
        segment=np.split(y,np.flatnonzero(np.diff(day))+1)
        w=np.concatenate([np.full(len(d),1/len(d)) for d in segment])
    # Original T4 order and fractional quantile boundary. Use the V3 tail probability.
    order=np.argsort(y)
    w,y=w[order],y[order]
    mass=np.cumsum(w)
    boundary=(1.-v.STUDY['assessment']['tail'])*mass[-1]
    k=np.searchsorted(mass,boundary)
    tail=(mass[k]-boundary)*y[k]+w[k+1:]@y[k+1:]
    return y[k],tail/(mass[-1]-boundary)

def tails(day,cost,fast=True):
    if (day.dtype.kind not in 'iu' or day.shape!=(len(cost),) or cost.ndim!=2
        or len(day) and (day[0]<0 or day[-1]>=32000 or (day[1:]<day[:-1]).any())):
        raise ValueError('Need sorted decision dates')
    out=np.empty((cost.shape[1],2))
    for j,column in enumerate(cost.T):
        ok=np.isfinite(column)
        out[j]=one(day[ok],column[ok],fast)
    return out
