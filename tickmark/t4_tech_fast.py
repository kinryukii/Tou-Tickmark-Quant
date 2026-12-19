"""Semantics-preserving numerical kernels for the 29-minute decision clock. Never change a fit sample."""
from contextlib import contextmanager,ExitStack
from types import SimpleNamespace
import weakref
import numpy as np
from . import (t4_wide_bank as b,t4_wide_backward as backward,t4_wide_context as context,
               t4_wide_accel as accel,t4_wide_two as two,t4_wide as w,t4_tech_clock as clock,
               t4_tech_time_rules as timing)
from .t4_research_ten_hooks import temporary

KERNELS=('bounded_choice','stage_rows','context_sample','realtime_tree','backward_matrix','minute_inputs')
Q=np.log1p(np.asarray(w.SHARES)).astype('f')
BASE_CHOOSE=b.choose
BASE_TRAIN=context.train_rows
BASE_SCORE=two.score
BASE_FIXED=b.fixed


def choose(values,schedule,ends,*,waits=False):
    n,width=values.shape
    if width>=32767 or len(ends)!=n or (ends<0).any() or (ends>=width).any():
        raise ValueError('Out of range deadline')
    missing=~np.isfinite(values)
    hit=values>=0
    hit|=missing
    row=np.arange(n)
    hit[row,ends]=True
    if not waits:
        first=hit.argmax(axis=1)
        ix=(row,first)
        gaps=missing[ix]&(first<ends)
        start=np.where(gaps,schedule[ix],first).astype(np.int16)
        reason=np.where(gaps,2,first==ends).astype(np.int8)
        return start,reason,values[:,0],values[ix]
    # A missing forecast freezes its start. A later trigger cannot replace it.
    col=np.arange(width,dtype=np.int16)
    at=np.where(hit,col,np.int16(width))
    np.minimum.accumulate(at[:,::-1],axis=1,out=at[:,::-1])
    np.minimum(at,ends[:,None],out=at,casting='unsafe')
    actual=np.where(missing,schedule,col)
    idx=np.minimum(col+1,ends[:,None]).astype(np.int16,copy=False)
    following=actual[row[:,None],at[row[:,None],idx]].astype(np.int16,copy=False)
    if np.any((following<=col)&(col<ends[:,None])) or np.any(following>ends[:,None]):
        raise ValueError('Invalid continuation')
    return following


def gather(a,i,j,side,real):
    # Preserve the exact registered float32 transformation, even if histories are float64.
    stock=i//2
    sizes=i%2
    h=a['history'][stock,sizes,j]
    x=np.empty((len(i),14 if real else 26),dtype='f')
    x[:,0]=Q[sizes]
    x[:,1]=j+clock.FIRST+a.get('warm_offset',0)
    x[:,2]=a['width'][stock]-1-j
    live=a['live'][stock,j]
    if real:
        x[:,3:5]=h[:,:2]
        x[:,5:]=live
        if side:
            x[:,5::3]*=-1
    else:
        x[:,3:6]=h[:,:3]
        x[:,15]=h[:,3]
        x[:,25]=h[:,4]
        mask=~np.isfinite(live)
        live[mask]=0
        x[:,6:15]=live
        if side:
            x[:,6:15:3]*=-1
        x[:,16:25]=mask
    return x


def cost(a):
    return a['paths'][:,:,0,0,:,0].reshape(-1,b.WIDTH)


def stage_rows(engine,ids,side,earlier,step,limit):
    bk=engine.bk
    for lo in range(0,len(ids),192):
        pos=slice(lo,lo+192)
        a=bk.load(ids[pos],(*two.FEATURES,'paths'),side=side,stress=0)
        end=b.deadline(a['width'])
        good=np.repeat(np.isfinite(a['live']).all(axis=2),2,axis=0)
        good&=np.isfinite(a['history'][:,:,:,:2]).all(axis=3).reshape(-1,b.WIDTH)
        good&=np.arange(b.WIDTH)<end[:,None]
        good&=np.repeat(a['rank']<=limit,2)[:,None]
        if step>1:
            good&=two.rotation(bk,a['day'],step)
        if earlier is not None:
            wait=earlier[pos,:,side].reshape(-1,b.WIDTH)
            good&=two.valid_waits(wait,end)[:,None]
        i,j=np.where(good)
        if not len(i):
            continue
        when=a['schedule'].reshape(-1,b.WIDTH)[i,j+1] if earlier is None else wait[i,j]
        if (when<=j).any() or (when>end[i]).any():
            raise ValueError('Invalid next minute')
        score=cost(a)
        y=score[i,when]-score[i,j]
        ok=np.isfinite(y)
        i,j=i[ok],j[ok]
        if len(i):
            yield gather(a,i,j,side,True),y[ok].astype(np.float64),a['idx'][i//2],j


def train_rows(bk,ids,side,*,sampled=False):
    if not sampled:
        return BASE_TRAIN(bk,ids,side,sampled=False)
    a=bk.load(ids,fields=('history','live','schedule','paths'),side=side,stress=0)
    steps=np.arange(b.WIDTH)
    ends=b.deadline(a['width'])
    ok=steps<ends[:,None]
    offset=np.repeat(a['day'],2)[:,None]%context.GRID
    ok&=(steps%context.GRID==offset)|(steps==0)|(steps==10)
    i,j=np.where(ok)
    next_step=a['schedule'].reshape(-1,b.WIDTH)[i,j+1]
    if np.any(next_step<=j) or np.any(next_step>ends[i]):
        raise ValueError('Invalid capacity path')
    p=cost(a)
    y=p[i,next_step]-p[i,j]
    good=np.isfinite(y)
    i,j=i[good],j[good]
    denom=np.bincount(i,minlength=len(ends))
    return gather(a,i,j,side,False),a['daily'][i//2],y[good],1./denom[i],a['day'][i//2],i


def score_for(lib):
    from sklearn.ensemble import HistGradientBoostingRegressor
    cache=weakref.WeakKeyDictionary()
    def score(models,x):
        if (models is None or x.shape[-1] not in (5,14) or x.dtype!=np.float32 or
            type(models[1]) is not HistGradientBoostingRegressor or models[1].n_features_in_!=x.shape[-1]):
            return BASE_SCORE(models,x)
        ready=np.isfinite(x).all(axis=2)
        out=np.full(ready.shape,np.nan)
        if not ready.any():
            return out
        tree=models[1]
        # The verified vector kernel has 14 input slots. Zero-pad only the unused columns of the five-input tree.
        if tree not in cache:
            if tree.n_features_in_==14:
                packed=accel.hist_pack(tree)
            else:
                args=SimpleNamespace(n_features_in_=14,_predictors=tree._predictors,
                       max_depth=tree.max_depth,is_categorical_=tree.is_categorical_,
                       _baseline_prediction=tree._baseline_prediction)
                packed=accel.hist_pack(args)
                if (packed[0].reshape(-1,10)[:,[0,2,4]]>=5).any():
                    raise ValueError('Unknown tree feature')
            cache[tree]=packed
        values=x[ready]
        prediction=models[0].predict(values)
        work=np.empty(len(values))
        for lo in range(0,len(values),32768):
            sl=slice(lo,lo+32768)
            v=values[sl]
            # Columns are adjacent. No split of a 5-input tree can address columns 6..14.
            data=np.ravel(v,order='F')
            if v.shape[1]==5:
                padded=np.zeros(14*len(v),dtype=np.float32)
                padded[:len(data)]=data
                data=padded
            if lib.wide_hist(data,len(v),14,*cache[tree],work[sl]):
                raise ValueError('Unexpected packed score')
        out[ready]=.5*(prediction+work)
        return out
    return score


def matrix(records,minute,remaining):
    x=np.empty((len(records),2,2,26),np.float32)
    x[:,:,:,0]=Q[None,:,None]
    x[:,:,:,1]=minute[:,None,None]+clock.FIRST
    x[:,:,:,2]=remaining
    h=records['h']
    x[:,:,:,3:6]=h[:,:,None,:3]
    x[:,:,:,15]=h[:,:,None,3]
    x[:,:,:,25]=h[:,:,None,4]
    v=records['v']
    missing=~np.isfinite(v)
    x[:,:,:,6:15]=np.where(missing,0.,v)[:,None,None,:]
    x[:,:,1,6:15:3]*=-1
    x[:,:,:,16:25]=missing[:,None,None,:]
    return x.reshape(-1,26)


def fixed(a,n,side):
    x=np.empty((len(a['day']),2,n,26),np.float32)
    elapsed=np.arange(n,dtype='f')
    x[:,:,:,0]=Q[None,:,None]
    x[:,:,:,1]=clock.FIRST+a.get('warm_offset',0)+elapsed
    x[:,:,:,2]=a['width'][:,None,None]-1-elapsed
    h=a['history'][:,:,:n]
    x[:,:,:,3:6]=h[:,:,:,:3]
    x[:,:,:,15]=h[:,:,:,3]
    x[:,:,:,25]=h[:,:,:,4]
    v=a['live'][:,:n]
    mask=~np.isfinite(v)
    x[:,:,:,6:15]=np.where(mask,0.,v)[:,None,:,:]
    if side:
        x[:,:,:,6:15:3]*=-1
    x[:,:,:,16:25]=mask[:,None,:,:]
    return x.reshape(-1,n,26)


@contextmanager
def enabled(choices):
    if w.PROTOCOL['orders']['first_minute']!=clock.FIRST or b.WIDTH!=clock.width(390):
        raise ValueError('Use only inside the opening-clock adapter')
    choices=set(choices)
    if choices-set(range(1,len(KERNELS)+1)):
        raise ValueError('Uncertified operation')
    with ExitStack() as stack:
        def patch(mod,key,value):
            stack.enter_context(temporary(mod,key,value))
        if 1 in choices:
            patch(b,'choose',timing.aligned_choice(choose))
        if 2 in choices:
            patch(two,'rows',stage_rows)
        if 3 in choices:
            patch(context,'train_rows',train_rows)
        if 4 in choices:
            patch(two,'score',timing.two_signals(score_for(accel.load_binary())))
        if 5 in choices:
            patch(backward,'matrix',matrix)
        if 6 in choices:
            patch(b,'fixed',fixed)
        yield
