"""Penalized ETF, theme and common slopes. Block elimination solves a single joint Ridge."""
import numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.exceptions import ConvergenceWarning
import warnings
from . import t3_sector_estimators as estimators

GRID=(.05,.5,5.)
SHRINK=(4.,12.)
CLIP=4.
NET=dict(alpha=.00035,l1_ratio=.35,max_iter=200000,precompute=True,tol=1e-6,selection='cyclic')
WEIGHT_POLICY='equal date, equal observed theme, equal fund within theme'
WINDOW=756
HALF=504


def percentile(a,eligible):
    """Per-date percentile midrank in [-1,1]. A singleton is neutral."""
    if a.ndim not in (2,3) or eligible.shape!=a.shape[:2]:
        raise ValueError('Invalid cross section')
    ok=eligible if a.ndim==2 else eligible[:,:,None]
    x=np.where(ok,a,np.nan)
    if not np.isfinite(a[eligible]).all():
        raise ValueError('Nonfinite admitted cross section')
    rank=rankdata(x,axis=1,nan_policy='omit',method='average')
    n=ok.sum(axis=1,keepdims=True)
    return np.where(ok,(2*rank-n-1)/np.maximum(1,n-1),np.nan)


def weights(day,theme,age=None):
    if not len(day) or min(theme)<0 or max(theme)>=32:
        raise ValueError('No training rows or invalid theme count')
    w=estimators.weights(day,theme)
    if age is not None:
        w*=np.exp2(-age/HALF)
        w*=len(w)/w.sum()
    return w


def prepare(x,w):
    if not len(x) or not np.isfinite(x).all() or not (np.isfinite(w)&(w>0)).all():
        raise ValueError('Bad training inputs')
    # Avoid cancellation on weighted, exactly constant availability flags.
    varies=np.ptp(x,axis=0)>0
    mean=x[0].copy().astype(float)
    scale=np.ones(len(mean))
    if varies.any():
        scaler=StandardScaler().fit(x[:,varies],sample_weight=w)
        mean[varies],scale[varies]=scaler.mean_,scaler.scale_
    if not np.isfinite(scale).all() or np.min(scale)<=0:
        raise ValueError('Invalid training scale')
    return dict(mean=mean,scale=scale)


def transform(stats,x):
    return np.clip((x-stats['mean'])/stats['scale'],-CLIP,CLIP)


def moments(x,y,id_,w,width):
    """Per-fund sufficient statistics including an intercept."""
    d=x.shape[1]+1
    gram=np.zeros((width,d,d))
    rhs=np.zeros((width,d,y.shape[1]))
    order=np.argsort(id_,kind='stable')
    pos=0
    for j,n in enumerate(np.bincount(id_,minlength=width)):
        if not n:
            continue
        sel=order[pos:pos+n]
        pos+=n
        v=np.column_stack((np.ones(n),x[sel]))
        z=v.T*w[sel]
        gram[j]=z@v
        rhs[j]=z@y[sel]
    return gram,rhs


def peel(S,T,penalty):
    """Schur complement for a penalized deviation conditional on its parent coefficient."""
    d=S.shape[-1]
    reg=S+np.eye(d)[None]*penalty[:,None,None]
    sol=np.linalg.solve(reg,np.concatenate((S,T),axis=2))
    gain,offset=sol[:,:,:d],sol[:,:,d:]
    return S-S@gain,T-S@offset,gain,offset


def solve(S,T,theme,lam,mode):
    """Return (ETF, intercept+features, targets). Never allocate an observation x all-effects matrix."""
    K,d,_=S.shape
    if mode not in ('hier','pool','local') or lam<=0 or len(theme)!=K or S[:,0,0].sum()<=0:
        raise ValueError('Invalid structure')
    def root(A,B):
        diag=np.ones(d)*lam
        diag[0]=0.
        return np.linalg.solve(A+np.diag(diag)*A[0,0],B)
    if mode=='local':
        coef=np.zeros_like(T)
        for j in np.flatnonzero(S[:,0,0]>0):
            coef[j]=root(S[j],T[j])
        return coef
    if mode=='pool':
        return np.broadcast_to(root(S.sum(0),T.sum(0)),T.shape)
    group_count=int(theme.max()+1)
    mass=S[:,0,0]
    N=mass.sum()
    fund_pen=SHRINK[1]*lam*np.maximum(mass,N/K)
    reduced,target,leaf,leaf0=peel(S,T,fund_pen)
    A=np.zeros((group_count,d,d))
    B=np.zeros((group_count,d,T.shape[2]))
    np.add.at(A,theme,reduced)
    np.add.at(B,theme,target)
    group_pen=SHRINK[0]*lam*np.maximum(np.bincount(theme,weights=mass,minlength=group_count),N/group_count)
    reduced,target,branch,branch0=peel(A,B,group_pen)
    # Root slope penalty uses the original total weight, not residualized intercept mass.
    base=reduced.sum(0)+np.diag([0.]+[lam*N]*(d-1))
    shared=np.linalg.solve(base,target.sum(0))
    subtotal=(shared+branch0-branch@shared)[theme]
    return subtotal+leaf0-leaf@subtotal


def ridge_models(x,y,day,ids,theme,settings,*,age=None):
    w=weights(day,theme[ids],age)
    stats=prepare(x,w)
    S,T=moments(transform(stats,x),y,ids,w,len(theme))
    return {name:{**stats,'coef':solve(S,T,theme,reg,kind)} for name,kind,reg in settings}


def elastic(x,y,day,ids,theme):
    w=weights(day,theme[ids])
    stats=prepare(x,w)
    z=transform(stats,x)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        models=[ElasticNet(**NET).fit(z,v,sample_weight=w) for v in y.T]
    coef=np.stack([np.r_[m.intercept_,m.coef_] for m in models],axis=1)
    return {**stats,'coef':np.broadcast_to(coef,(len(theme),*coef.shape))}


def predict(model,x,ids):
    z=transform(model,x)
    a=model['coef'][ids]
    return a[:,0,:]+np.einsum('ij,ijk->ik',z,a[:,1:,:],optimize=True)
