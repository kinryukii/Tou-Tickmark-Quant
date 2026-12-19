"""Common-draw maximum over eight paired coordinates per eligible comparison."""
import numpy as np
from . import t4_v3_paired as paired
RULE=paired.RULE
B=RULE['resamples']

def bounds(mu,sample,orders,days,fast=True):
    k=len(mu)
    if mu.shape!=(k,8) or sample.shape!=(k,8,B) or orders.shape!=(k,) or days.shape!=(k,):
        raise ValueError('Bad bootstrap shape')
    ok=(orders>=RULE['min_plans'])&(days>=RULE['min_dates'])&np.isfinite(mu).all(axis=1)
    count=np.zeros(k,dtype='i4')
    se=np.full_like(mu,np.nan)
    maximum=np.zeros(B)
    def ordinary(i):
        valid=np.isfinite(sample[i]).all(axis=0)
        count[i]=int(valid.sum())
        if count[i]<B//2:
            return
        s=sample[i][:,valid].std(axis=1,ddof=1)
        se[i]=s
        z=np.divide(np.abs(sample[i]-mu[i,:,None]),s[:,None],
                    out=np.zeros_like(sample[i]),where=s[:,None]>1.e-12)
        z[:,~valid]=np.nan
        np.maximum(maximum,z.max(axis=0),out=maximum)
    if fast:
        # Draws with missing dates still follow the ordinary path. Never fill missing with zero.
        full=ok&np.isfinite(sample).all(axis=(1,2))
        ix=np.flatnonzero(full)
        count[ix]=B
        for block in range(0,len(ix),24):
            use=ix[block:block+24]
            draws=sample[use]
            # Match the column-major access of sample[i][:,mask] in the existing report.
            s=np.ascontiguousarray(draws.transpose(0,2,1)).std(axis=1,ddof=1)
            se[use]=s
            np.subtract(draws,mu[use,:,None],out=draws)
            np.abs(draws,out=draws)
            draws[s<=1.e-12]=0.
            np.divide(draws,s[:,:,None],out=draws,where=s[:,:,None]>1.e-12)
            np.maximum(maximum,draws.max(axis=(0,1)),out=maximum)
        ok&=~full
    for i in np.flatnonzero(ok):
        ordinary(i)
    return count,se,maximum

def critical(maximum):
    if maximum.shape!=(B,):
        raise ValueError('Different date draws')
    valid=np.isfinite(maximum)
    return float(np.quantile(maximum[valid],.95)) if valid.sum()>=B//2 else None
