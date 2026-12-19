"""Exact two-penalty kernel replay. One Gram allocation for the expanded historical cohort."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist
from sklearn.metrics.pairwise import rbf_kernel
from threadpoolctl import threadpool_limits

from . import t3_long_kernel as base,t3_joint_models as joint,t3_long_targets as target

NAME=base.NAME
HEAVY=base.HEAVY
include=base.include
BLOCK=256
SWITCH=5000
SPEC=dict(base.SPEC,allocation='one full precision Gram. Independent lower/upper Cholesky at the original two penalties',
                  block_rows=BLOCK,direct_at_most=SWITCH,verification='double precision parity with original on mixed and complete label masks')
DEPENDENCIES=(__file__,*base.DEPENDENCIES)


def solve(x,targets,assets,dates):
    z,y,_,days,center,scale=joint._prepare(x,targets,assets,dates)
    if len(base.ARMS)!=2:
        raise ValueError('Expected two distinct kernel penalties')
    distances=pdist(z,metric='sqeuclidean')
    median=float(np.median(distances,overwrite_input=True)) if len(distances) else 0.
    del distances
    gamma=1./(2*median) if median>1e-12 else 1.
    out={k:joint._Kernel(gamma,[]) for k in base.ARMS}
    masks=[]
    for valid,cols in joint._mask_groups(y):
        v=z[valid]
        n=len(v)
        q=y[np.ix_(valid,cols)]
        weight=joint._weights(days[valid])
        mu=np.average(q,axis=0,weights=weight)
        root=np.sqrt(weight)
        rhs=root[:,None]*(q-mu)
        full=np.empty((n,n),dtype=np.float64,order='F')
        for first in range(0,n,BLOCK):
            last=min(first+BLOCK,n)
            block=rbf_kernel(v[first:last],v,gamma=gamma)
            block*=root[first:last,None]
            block*=root[None,:]
            full[first:last]=block
            del block
        # The first factor overwrites the lower triangle only. The upper retains the Gram entries.
        # Set each diagonal afresh; an RBF kernel's unweighted diagonal is exactly one.
        for lower,(alpha,model) in zip((True,False),out.items(),strict=True):
            np.fill_diagonal(full,root*root+alpha)
            factor=cho_factor(full,lower=lower,overwrite_a=True,check_finite=False)
            if not np.shares_memory(full,factor[0]):
                raise RuntimeError('In-place Cholesky unavailable')
            dual=cho_solve(factor,rhs,check_finite=False)*root[:,None]
            if not np.isfinite(dual).all():
                raise ValueError('Invalid dual coefficients')
            model.heads.append((cols,v,dual,mu))
            del factor
        del full
        masks.append(dict(outputs=cols,training_rows=n,training_dates=int(len(np.unique(days[valid])))))
    observed=np.isfinite(y)
    meta=dict(gamma=gamma,median_squared_distance=median,masks=masks,
              fit_cases_by_output=observed.sum(axis=0).tolist(),
              fit_dates_by_output=[int(len(np.unique(days[k]))) for k in observed.T],
              stored_square_matrices=1)
    return {a:joint._Joint('krr',center,scale,body,dict(meta,option=a)) for a,body in out.items()}


def fit(g,start,origin,test,terminal):
    d=target.prepare(g,start,origin,test)
    if len(d.ids)<=SWITCH:
        return base.fit(g,start,origin,test,terminal)
    result=target.Block(d,target.prefix_units(base.ARMS.values(),target.RAW))
    with threadpool_limits(limits=1):
        for alpha,model in solve(d.x,d.y,d.asset,d.day).items():
            name=base.ARMS[alpha]
            d.stats[name]=model.audit
            result.moments(name,joint.predict(model,d.z,d.names_test))
            result.model[name]=model
            result.fits+=1
    return result.result()
