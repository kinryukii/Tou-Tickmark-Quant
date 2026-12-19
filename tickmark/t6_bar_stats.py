"""Date-balanced paired inference for historical bar paths. All inputs are bps, higher is better."""
import numpy as np
from . import t6_a2_local_metrics as paired
from .t6_bar_protocol import require


def weights(day):
    _,idx,n=np.unique(day,return_inverse=True,return_counts=True)
    return 1./(len(n)*n[idx])


def tail(x,w):
    """Negative mean of the lowest 5% outcomes, allocating fractional mass at the boundary."""
    order=np.argsort(x,kind="stable")
    c=np.minimum(np.cumsum(w[order]),.05)
    return -float(x[order]@np.diff(c,prepend=0))/.05


def es_draws(day,values):
    # Circular blocks over actual session offsets including calendar gaps. Work on
    # short slices of draws, and expand the tail only if the exact 5% has not been reached.
    keys,index,counts=np.unique(day,return_inverse=True,return_counts=True)
    if len(keys)<20:
        return None
    n=int(keys[-1]-keys[0]+1)
    offsets=keys-keys[0]
    z=paired.starts(n,10)
    result=np.full((len(z),values.shape[1]),np.nan)
    per=1./counts[index]
    orders=[np.argsort(x,kind="stable") for x in values.T]
    window=[min(len(day),int(np.searchsorted(np.cumsum(per[o]),.16*len(keys)))+16) for o in orders]
    for lower in range(0,len(z),48):
        draws=z[lower:lower+48]
        m=len(draws)
        start=(draws[:,:,None]+np.arange(10)).reshape(m,-1)[:,:n]%n
        raw=np.bincount((start+n*np.arange(m)[:,None]).ravel(),minlength=m*n).reshape(m,n)
        mass=raw[:,offsets]
        boundary=.05*mass.sum(1)
        valid=boundary>0
        for j,order in enumerate(orders):
            width=window[j]
            while True:
                ids=order[:width]
                w=mass[:,index[ids]]*per[ids]
                c=np.cumsum(w,axis=1)
                if width==len(order) or (c[:,-1]>=boundary).all():
                    break
                width=min(len(order),width*2)
            np.minimum(c,boundary[:,None],out=c)
            w[:,0]=c[:,0]
            np.subtract(c[:,1:],c[:,:-1],out=w[:,1:])
            est=np.divide(-(w@values[ids,j]),boundary,out=np.full(m,np.nan),where=valid)
            result[lower:lower+m,j]=est
    return result


def interval(v):
    v=v[np.isfinite(v)]
    return np.quantile(v,[.025,.975]).tolist() if len(v) else None


def summarize(day,asset,v,names,reference,*,primary=False,other=(),extra=None):
    if not len(day):
        return None
    require(v.shape==(len(day),len(names)) and np.isfinite(v).all(),"Unpaired or non-finite endpoint")
    w=weights(day)
    ans=dict(rows=len(day),assets=len(np.unique(asset)),dates=len(np.unique(day)),reference=reference,arms={})
    draws=es_draws(day,v) if primary else None
    simple=names.index(reference)
    losses=[tail(x,w) for x in v.T]
    for j,name in enumerate(names):
        x=v[:,j]
        delta=x-v[:,simple]
        item=dict(value=float(w@x),es=losses[j],gain=float(w@delta),tail_gain=losses[simple]-losses[j],
                  better=float(w@(delta>1.e-8)),worse=float(w@(delta< -1.e-8)),comparisons={})
        if extra:
            for k,val in extra.items():
                require(val.shape==v.shape,"Misaligned event summaries")
                item[k]=float(w@val[:,j])
        for base in dict.fromkeys((reference,*other)):
            k=names.index(base)
            diff=x-v[:,k]
            record=dict(gain=float(w@diff),tail_gain=losses[k]-losses[j])
            if primary and k!=j:
                record["ci"]=paired.ci(day,diff)
                record["tail_ci"]=interval(draws[:,k]-draws[:,j]) if draws is not None else None
                record["phases"]=[float(weights(day[day%5==r])@diff[day%5==r])
                                  if (day%5==r).any() else None for r in range(5)]
            item["comparisons"][base]=record
        ans["arms"][name]=item
    if primary:
        paired.starts.cache_clear()
    return ans


def sliced(day,asset,v,names,reference,years,selections):
    labels={str(y):years==y for y in np.unique(years)}
    labels.update(selections)
    return {k:summarize(day[i],asset[i],v[i],names,reference) for k,i in labels.items()}
