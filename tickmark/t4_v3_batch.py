"""Pre-authorized parent/child shadow orders. Never changes a live target or balance."""
import numpy as np
from . import t4_v3 as v

NAMES=('single','halves','thirds','front','back','conditional')
SCENARIOS=((1,10000,5.,1.),(2,5000,10.,1.),(2,5000,20.,2.))
# Accumulator columns: lots, open consideration, last fill decision slot, missing evidence,
# committed shares, launch-weighted elapsed time, first and last starts.
FIELDS=('filled','notional','last_visible','unknown','released','volume_minutes','first','last')
METRICS=('cost_bp','fill','minutes','shortfall_bp','slippage_bp','fee_bp','opportunity_bp','zero','partial','full')

def parts(total,mode):
    if type(total)!=int or total not in (*v.SHARES,*v.SUPPLEMENT) or mode not in NAMES:
        raise ValueError('Outside registered batch scope')
    if mode=='single' or total==1:
        return (total,)
    if mode=='halves' or total==2:
        return ((total+1)//2,total//2)
    if mode=='thirds':
        return tuple(total//3+int(k<total%3) for k in range(3))
    a,b=max(1,total//2),max(1,3*total//10)
    if a+b>=total:
        b=total-a-1
    split=(a,b,total-a-b)
    return split[::-1] if mode=='back' else split

def fill5(raw,rows,starts,qty,scenario):
    lag,rate,_,_=SCENARIOS[scenario]
    slot=starts+29+lag
    size=qty.astype(np.int64)*1_000_000
    rem=size.copy()
    money=np.zeros(len(qty))
    invalid=np.zeros(len(qty),bool)
    visible=np.full(len(qty),-1,dtype='i4')
    # Stop at the first unknown minute. A complete fill is proved even before a later gap.
    for j in range(5):
        valid=(slot+j)<390
        ix=np.minimum(slot+j,389)
        vol=raw[rows,ix,4]
        invalid|=(~valid|~np.isfinite(vol))&(rem>0)
        cap=np.where(invalid|(rem==0),0,vol).astype('i8')*rate
        take=np.minimum(rem,cap)
        money+=np.where(take>0,take*raw[rows,ix,0],0.)
        visible=np.where(take>0,starts+lag+j+2,visible)
        rem-=take
    return size-rem,money/1_000_000,visible,invalid

def advance(state,raw,rows,starts,quantity,scenario):
    lots,notional,visible,gap=fill5(raw,rows,starts,quantity,scenario)
    a=state[rows].copy()
    a[:,0]+=lots
    a[:,1]+=notional
    a[:,2]=np.maximum(a[:,2],visible)
    a[:,3]=np.maximum(a[:,3],gap)
    a[:,4]+=quantity
    a[:,5]+=quantity*starts
    a[:,6]=np.where(a[:,6]<0,starts,a[:,6])
    a[:,7]=starts
    state[rows]=a

def empty(n):
    s=np.zeros((n,len(FIELDS)),dtype='d')
    s[:,[2,6,7]]=-1.
    return s

def simulate(raw,width,total,mode,scenario,choose=None,*,incremental=True,trace=None):
    # The T7 research fixture releases no overlapping orders. Publication delay applies
    # to confirmation as well as signal features. Partial children expire before reapproval.
    schedule=parts(total,mode)
    n=len(width)
    a=empty(n)
    if not n:
        return a
    history=[]
    lag=SCENARIOS[scenario][0]
    for k,part in enumerate(schedule):
        release=np.maximum(0,a[:,7].astype('i4')+lag+6) if k else np.zeros(n,'i4')
        if mode!='conditional':
            release=np.maximum(release,10*k)
        idx=np.flatnonzero((release<width)&(a[:,3]==0))
        if not len(idx):
            break
        remaining=total-np.rint(a[idx,0]/1e6).astype('i4')
        if mode=='conditional' and k:
            # Only the released quantity can be timed. At expiry, whole unfilled shares may be reauthorized.
            want=np.maximum(0,np.floor(total-a[idx,0]/1e6+1e-10).astype('i4'))
            missing=np.floor(a[idx,4]-a[idx,0]/1e6+1e-10).astype('i4')
            qty=np.minimum(want,part+np.maximum(missing,0))
        else:
            qty=np.full(len(idx),part,dtype='i4')
        if np.any(qty<1) or np.any(qty+a[idx,0]/1e6>total+1e-8):
            raise ValueError('Child would exceed authorized parent')
        start=release[idx]
        if choose is not None:
            start=np.asarray(choose(idx,start,qty,a[idx],width[idx],k),dtype='i4')
        if start.shape!=idx.shape or np.any(start<release[idx]) or np.any(start>=width[idx]):
            raise ValueError('Release, start or deadline violated')
        if trace is not None:
            trace(k,idx,release[idx],qty,a[idx],start)
        history.append((idx,start,qty))
        if incremental:
            advance(a,raw,idx,start,qty,scenario)
        else:
            a=empty(n)
            for q,when,amount in history:
                advance(a,raw,q,when,amount,scenario)
    if (a[:,0]>total*1e6).any():
        raise ValueError('Overfilled order')
    return a

def metrics(a,total,ref,close,side,scenario):
    sign=1-2*side
    _,_,slip,fee=SCENARIOS[scenario]
    filled=a[:,0]/1e6
    ratio=filled/total
    r=ref*total
    wait=np.divide(a[:,5],a[:,4],out=np.zeros(len(a)),where=a[:,4]>0)
    movement=sign*(a[:,1]-filled*ref)/r*10000.
    spread=a[:,1]*slip/r
    charge=a[:,1]*(1+sign*slip/10000)*fee/r
    unfilled=sign*(close-ref)*(1.-ratio)/ref*10000.
    net=movement+spread+charge+unfilled
    values=np.column_stack((net,ratio,wait,movement,spread,charge,unfilled,ratio==0,(ratio>0)&(ratio<1),ratio==1))
    # Absence of execution proof never becomes a measured zero.
    values[a[:,3]>0]=np.nan
    return values
