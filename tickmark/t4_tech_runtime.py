"""Lossless, phase-local operations for the opening-clock research. No sampling changes."""
from contextlib import contextmanager,ExitStack
import numpy as np
from . import (t4_wide_bank as b,t4_wide_four as four,t4_wide_two as two,
               t4_timing_models as timing,t4_research_sequence as sequence,
               t4_tech_fast as fast,t4_tech_clock as clock,t4_wide as w)
from .t4_research_ten_hooks import temporary
from .t4_tech_scores import Proxy

STEPS={13:'realtime_direct',14:'select_training_minutes',15:'shared_window',
       16:'tiled_spline',17:'selected_prediction'}
BASE_WINDOW=sequence.expand_sequence
BASE_PREDICT=timing._Head.predict
PHASES={13:('smooth','forest','denseforest','sequence','densesequence'),
        14:('forest','sequence','pairedseq'),
        15:('sequence','pairedseq','densesequence','densepairedseq'),
        16:('backward','backward2y','backward3y'),17:('backward','backward2y','backward3y')}


def realtime(a,n,side):
    """Only four-head nonpaired models require the compact, missing-preserving view."""
    x=np.empty((len(a['day']),2,n,14),np.float32)
    elapsed=np.arange(n,dtype='f')
    x[:,:,:,0]=fast.Q[None,:,None]
    x[:,:,:,1]=clock.FIRST+a.get('warm_offset',0)+elapsed
    x[:,:,:,2]=a['width'][:,None,None]-1-elapsed
    x[:,:,:,3:5]=a['history'][:,:,:n,:2]
    raw=a['live'][:,:n]
    dest=x[:,:,:,5:]
    dest[:]=raw[:,None]
    if side:
        dest[:,:,:,::3]*=-1
    np.copyto(dest,np.float32(np.nan),where=(~np.isfinite(raw))[:,None])
    return x.reshape(-1,n,14)


def layout(engine,ids,side):
    """The original calendar rotation, deadline and readiness precede feature expansion."""
    rule=engine.rule
    step=rule['training_stride']
    if step<=1:
        raise ValueError('Sparse layout requires the registered rotation')
    a=engine.bk.load(ids,side=side,stress=0)
    ends=b.deadline(a['width'])
    ok=two.rotation(engine.bk,a['day'],step)
    ok&=np.arange(b.WIDTH)<ends[:,None]
    if rule['sequence']:
        ok&=np.repeat(a['anchor']>=0,2,axis=0)
    i,j=np.where(ok)
    x=fast.gather(a,i,j,side,not rule['paired'])
    good=np.isfinite(x).all(axis=1)
    if not good.all():
        i,j,x=i[good],j[good],x[good]
    tape=engine.bk.raw(ids) if rule['sequence'] and len(i) else None
    path=b.paths(a,0)
    capacity=b.grid(a['schedule'].reshape(-1,b.WIDTH),ends)
    return a['anchor'],a['ticker_id'][i//2],x,tape,i,j,ends,path,capacity


def expand(raw,anchors):
    """Avoid an N x 30 index table. Normalize each distinct 30-bar slice in private tiles."""
    raw=np.asarray(raw)
    anchors=np.asarray(anchors,dtype=np.intp)
    n=sequence.WINDOW
    if (raw.ndim!=2 or raw.shape[1]!=5 or raw.dtype!=np.float64 or anchors.ndim!=1 or
            len(raw)<n or np.any(anchors < -1) or np.any(anchors>len(raw)-n)):
        return BASE_WINDOW(raw,anchors)
    result=np.empty((len(anchors),n,5),np.float32)
    available=anchors>=0
    if not available.all():
        result[~available]=np.nan
    # Batched forecasts revisit the same tape for both quantities and every model.
    windows=np.lib.stride_tricks.sliding_window_view(raw,n,axis=0).swapaxes(1,2)
    if len(anchors)>256:
        starts,inverse=np.unique(anchors[available],return_inverse=True)
    else:
        starts,inverse=anchors[available],None
    shared=len(starts)<len(anchors)
    out=np.empty((len(starts),n,5),np.float32) if shared else result
    for lo in range(0,len(starts),512):
        block=slice(lo,lo+512)
        tile=windows[starts[block]]
        prices=tile[:,:,:4]
        prices/=tile[:,0,0].copy()[:,None,None]
        prices-=1
        prices*=100
        volume=tile[:,:,4]
        np.log1p(volume,out=volume)
        volume/=10
        out[block]=tile
    if shared:
        if inverse is None:
            result[available]=out
        elif available.all():
            np.take(out,inverse,axis=0,out=result,mode='clip')
        else:
            result[available]=out[inverse]
    elif inverse is not None and not np.array_equal(inverse,np.arange(len(inverse))):
        return out[inverse]
    return result


def spline(basis,z):
    """Write all terms in the original BLAS order, retaining only a small offset tile."""
    knots=np.asarray(timing.models.KNOTS)
    linear=basis.linear_width
    width=linear+z.shape[1]*2*len(knots)
    matrix=np.empty((len(z),width))
    batch=min(1024,len(z))
    scratch=np.empty((batch,z.shape[1],len(knots)))
    for lo in range(0,len(z),1024):
        rows=slice(lo,lo+1024)
        x=z[rows]
        dest=matrix[rows]
        dest[:,0]=1
        dest[:,1:linear]=x
        shift=scratch[:len(x)]
        both=dest[:,linear:].reshape(len(x),z.shape[1],len(knots),2)
        np.subtract(x[:,:,None],knots,out=shift)
        np.maximum(shift,0,out=both[...,0])
        np.minimum(shift,0,out=both[...,1])
        np.negative(both[...,1],out=both[...,1])
    return matrix


def predict(head,x):
    """Evaluate just the fitted columns. Keep float64 and the original matrix product."""
    if len(x)<96:
        return BASE_PREDICT(head,x)
    basis=head.basis
    knots=timing.models.KNOTS
    columns=head.term.columns
    result=np.empty((len(x),len(columns)))
    for j,key in enumerate(columns):
        col=result[:,j]
        k=int(key)
        if k==0:
            col.fill(1)
            continue
        if k<basis.linear_width:
            p=k-1
        else:
            pair,negative=divmod(k-basis.linear_width,2)
            p,knot=divmod(pair,len(knots))
        np.subtract(x[:,head.columns[p]],basis.location[p],out=col,dtype=np.float64)
        col/=basis.scale[p]
        if k>=basis.linear_width:
            col-=knots[knot]
            if negative:
                col*=-1
            np.maximum(col,0,out=col)
    return result @ head.term.coefficients


def active(choices,phase):
    if set(choices)-set(STEPS):
        raise ValueError('Unknown efficiency setting')
    return tuple(i for i in STEPS if i in choices and phase in PHASES[i])


@contextmanager
def enabled(choices,phase):
    if w.PROTOCOL['orders']['first_minute']!=clock.FIRST or b.WIDTH!=clock.width(390):
        raise ValueError('Earlier clock required')
    use=active(choices,phase)
    with ExitStack() as stack:
        if 13 in use:
            # Never replace b.fixed elsewhere, even when a four-head teacher is running.
            stack.enter_context(temporary(four,'b',Proxy(b,fixed=realtime,realtime=lambda x:x)))
        if 14 in use:
            stack.enter_context(temporary(four,'layout',layout))
        if 15 in use:
            stack.enter_context(temporary(sequence,'expand_sequence',expand))
        if 16 in use:
            stack.enter_context(temporary(timing,'_spline_design',spline))
        if 17 in use:
            stack.enter_context(temporary(timing._Head,'predict',predict))
        yield use
