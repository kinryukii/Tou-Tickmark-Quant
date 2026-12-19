"""Two baselines × normal/stress savings and fill, synchronized by tested exchange date."""
import numpy as np
from . import t4_v3_paired as paired,t4_v3_resample as draw,t4_research_score as legacy
def bootstrap(panel,weights,fast=True):
    n,k=panel.shape[:2]
    if not fast:
        w=weights.astype('d',copy=False)
        results=[]
        for j in range(2):
            cols=[0,*range(j*4+1,j*4+5)]
            rows=np.ascontiguousarray(panel[:,:,cols].transpose(1,2,0))
            results.append(paired.stats.bootstrap(rows,w))
        return tuple(np.concatenate(x,axis=1) for x in zip(*results,strict=True))
    _,days,mu,used,data=paired.means(panel)
    keep=used.any(axis=1)
    if not keep.all():
        data=data[keep]
        used=used[keep]
    if not len(data):
        return mu,np.full((k,8,len(weights)),np.nan)
    # One denominator for identical daily supports. No change of the draw universe.
    first,inverse=np.unique(np.packbits(used.T,axis=1),axis=0,return_index=True,return_inverse=True)[1:]
    d=used[:,first].astype('d')
    y=np.column_stack((d,data.reshape(len(used),-1)))
    if keep.all():
        w=weights.astype('d',copy=False)
    else:
        ix=np.flatnonzero(keep)
        w=weights[:,ix[0]:ix[-1]+1] if len(ix)==ix[-1]+1-ix[0] else weights[:,keep]
        w=w.astype('d',copy=False)
    r=y.T@w.T
    denom=r[inverse.ravel()][:,None,:]
    numer=r[len(first):].reshape(k,8,len(weights))
    sample=np.divide(numer,denom,out=np.full_like(numer,np.nan),where=denom>0)
    sample[days<legacy.MIN_SUPPORTED_DAYS]=np.nan
    return mu,sample
