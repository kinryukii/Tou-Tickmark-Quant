"""CPU kernels for order-conditional V3 Ridge. The dense route is an executable oracle."""
import numpy as np
from . import t4_v3_matrix as matrix
from .t4_v3_features import Q,M,D,MAIN,LOGSIZE
WIDTH=1+M+D+2

def gram(x,daily,y,weight,owner,fast=True):
    """Group repeated day columns by row, including size and minute weights."""
    if (x.shape!=(len(owner),M) or y.shape!=(len(owner),2) or weight.shape!=(len(owner),)
        or daily.shape[1]!=D or np.any(np.diff(owner)<0) or
        (len(owner) and (owner[0]<0 or owner[-1]>=len(daily)))):
        raise ValueError('Unaligned samples')
    if not len(owner):
        return np.zeros((WIDTH,WIDTH))
    if not fast:
        return matrix.weighted(np.column_stack((x,daily[owner])),y,weight)
    if not np.isfinite(y).all() or np.any(weight<=0) or not np.isfinite(daily).all():
        raise ValueError('Invalid targets or daily inputs')
    rows=np.r_[0,np.flatnonzero(owner[1:]!=owner[:-1])+1]
    days=daily[owner[rows]]
    # Put the two responses at the end, as required by matrix.fit.
    a=np.empty((len(x),M+3))
    a[:,0]=1.
    a[:,1:M+1]=x
    a[:,-2:]=y
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite design')
    a*=np.sqrt(weight)[:,None]
    part=a.T@a
    a*=a[:,:1].copy()
    sums=np.add.reduceat(a,rows,axis=0)
    cross=sums.T@days
    g=np.empty((WIDTH,WIDTH))
    left=np.r_[:M+1,WIDTH-2:WIDTH]
    g[np.ix_(left,left)]=part
    g[left,M+1:-2]=cross
    g[M+1:-2,left]=cross.T
    g[M+1:-2,M+1:-2]=days.T@(days*sums[:,:1])
    return g

def linear(g,ix,penalty=1.):
    fit=matrix.fit(matrix.select(g,ix,2),penalty,2)
    result=np.zeros((WIDTH-2,2))
    result[0]=fit[0]
    result[np.asarray(ix)+1]=fit[1:]
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite fitted projection')
    return result

def scores(block,coef,slots=None,fast=True):
    """Predict directions and models in a single pass, each with its own coefficients."""
    if coef.ndim!=2 or coef.shape[0]!=WIDTH-2:
        raise ValueError('Incompatible coefficients')
    slots=np.arange(len(LOGSIZE)) if slots is None else np.asarray(slots,dtype='i4')
    n=len(block.width)
    sizes=len(slots)
    width=int(block.width.max())
    if fast:
        shared=block.daily@coef[1+M:]+coef[0]
        shared=shared[:,None,:]+block.minute[:,:width]@coef[1+Q:1+M]
        y=np.empty((n,sizes,width,coef.shape[1]))
        for j,z in enumerate(slots):
            y[:,j]=block.info[:,z,:width]@coef[2:1+Q]
            y[:,j]+=shared
            y[:,j]+=LOGSIZE[z]*coef[1]
        return y
    a=np.empty((n,sizes,width,M+D+1))
    a[:,:,:,0]=1.
    a[:,:,:,1]=LOGSIZE[slots][None,:,None]
    a[:,:,:,2:1+Q]=block.info[:,slots,:width]
    a[:,:,:,1+Q:1+M]=block.minute[:,None,:width]
    a[:,:,:,1+M:]=block.daily[:,None,None,:]
    return (a.reshape(-1,a.shape[-1])@coef).reshape(n,sizes,width,-1)

def decide(values,width):
    """First nonnegative score. A no-match is forced to the common absolute last decision."""
    if len(values)!=len(width) or values.ndim!=4 or (width>values.shape[2]).any():
        raise ValueError('Incompatible minute axis')
    ok=values>=0.
    ok[np.arange(len(values)),:,width-1,:]=True
    return np.argmax(ok,axis=2).astype('i2')

def picked(values,indices):
    return np.take_along_axis(values,indices[:,:,None,:],axis=2)[:,:,0,:]
