"""Non-overlapping child releases for all registered parent orders in a single pass."""
from dataclasses import dataclass
import numpy as np
from . import t4_v3 as v,t4_v3_batch as batch,t4_v3_child as child

PLANS=tuple((q,name) for q in v.SHARES for name in batch.NAMES)
KEYS=tuple((q,batch.parts(q,name),name=='conditional' and q>1) for q,name in PLANS)
UNIQUE=tuple(dict.fromkeys(KEYS))
ORDER=np.array([UNIQUE.index(k) for k in KEYS],dtype='i4')
PARENTS=np.array([k[0] for k in UNIQUE],dtype='i4')
PARTS=np.array([list(k[1])+[0]*(3-len(k[1])) for k in UNIQUE],dtype='i4')
DYNAMIC=np.array([k[2] for k in UNIQUE])

@dataclass
class Release:
    k:int
    row:np.ndarray
    release:np.ndarray
    child:np.ndarray
    prior:np.ndarray
    width:np.ndarray
    parent:np.ndarray
    plan:np.ndarray
    # Future fills, close and raw bars are intentionally not part of this view.

def simulate(raw,width,scenario,choose=None,*,trace=None,fill=child.fill5):
    """One policy, one physical scenario. Rows of state follow security days x UNIQUE."""
    n=len(width)
    m=len(UNIQUE)
    lag=batch.SCENARIOS[scenario][0]
    x=np.ascontiguousarray(raw,dtype='d')
    width=np.asarray(width,'i4')
    if x.shape!=(n,390,5) or width.shape!=(n,) or not np.isin(width,(175,355)).all():
        raise ValueError('Unrecognized market clock')
    a=batch.empty(n*m)
    for k in range(3):
        # Re-approval takes place only after the five proof bars could have been published.
        start=a[:,7].astype('i4')+lag+6 if k else np.zeros(n*m,'i4')
        release=start.reshape(n,m)
        if k:
            np.maximum(release,np.where(DYNAMIC,0,10*k),out=release)
        row,plan=np.where((PARTS[:,k]>0)&(a[:,3].reshape(n,m)==0)&(release<width[:,None]))
        if not len(row):
            break
        row,plan=row.astype('i4'),plan.astype('i4')
        i=row*m+plan
        old=a[i]
        total=PARENTS[plan]
        qty=PARTS[plan,k].copy()
        if k:
            dynamic=DYNAMIC[plan]
            shares=old[dynamic,0].astype('i8')
            missing=(old[dynamic,4].astype('i8')*1000000-shares)//1000000
            room=(total[dynamic].astype('i8')*1000000-shares)//1000000
            qty[dynamic]=np.minimum(room,qty[dynamic]+np.maximum(missing,0))
        if np.any(qty<=0) or np.any(qty*1000000+old[:,0]>total*1000000):
            raise ValueError('Child exceeds parent')
        b=Release(k,row,start[i],qty,old,width[row],total,plan)
        when=b.release if choose is None else np.asarray(choose(b))
        if when.dtype.kind not in 'iu' or when.shape!=i.shape or np.any(when<b.release) or np.any(when>=b.width):
            raise ValueError('Outside approved clock')
        when=when.astype('i4',copy=False)
        if trace is not None:
            trace(b,when)
        units,paid,visible,gap=fill(x,row,when,qty,scenario)
        old[:,0]+=units
        old[:,1]+=paid
        old[:,2]=np.maximum(old[:,2],visible)
        old[:,3]=gap
        old[:,4]+=qty
        old[:,5]+=qty*when
        if k==0:
            old[:,6]=when
        old[:,7]=when
        a[i]=old
    return a.reshape(n,m,-1) if n else a.reshape(0,m,len(batch.FIELDS))

def expand(a):
    return np.ascontiguousarray(a[:,ORDER])

def coupled(scenario):
    # Costs always use their own scenario. Only predictions independent of the price add-on qualify.
    if batch.SCENARIOS[1][:2]!=batch.SCENARIOS[2][:2]:
        raise ValueError('Stress and extreme participation forked')
    return min(scenario,1)

def metrics(state,ref,last,side,scenario):
    x=state.reshape(-1,len(batch.FIELDS))
    n,m=state.shape[:2]
    if m!=len(UNIQUE):
        raise ValueError('Wrong release set')
    return batch.metrics(x,np.tile(PARENTS,n),np.repeat(ref,m),np.repeat(last,m),side,scenario).reshape(n,m,len(batch.METRICS))
