"""Pack continuation by eligible order and recursive arm, with one bounded response buffer."""
from contextlib import contextmanager
import numpy as np
from . import t4_wide_backward as backward,t4_timing_models as tm
from .t4_research_ten_hooks import temporary

GOAL='Carry only reachable own-wait outcomes. Expand the immutable capacity heads directly into a single response matrix. Bound arithmetic scratch by 2048 orders. Do not tile any regression or change summation order.'
PHASES=('backward',)
TILE=2048

def differences(continuation,select,own,capacity,now):
    dst=np.empty((len(now),len(own),2),dtype='d')
    fixed=~own
    for low in range(0,len(now),TILE):
        sl=slice(low,low+TILE)
        block=dst[sl]
        block[:,own]=continuation[select[sl]]
        block[:,fixed]=capacity[sl,None,:]
        np.subtract(block,now[sl,None,:],out=block)
        np.multiply(block[:,:,1],-1.,out=block[:,:,1])
    return dst

def compact(history,start,primary,guard,counters):
    arms=tm._PRIMARY if primary else tm._ARMS
    own=np.array([a.wait=='own' for a in arms])
    remap=np.cumsum(own)-1
    eligible=np.concatenate(history.support)[4*start:]
    keep=eligible.any(axis=1)
    lengths=np.concatenate(history.widths)[start:].astype('i4')
    tail=history.read(0,start)['now'].reshape(-1,2)[keep]
    continuation=np.repeat(tail[:,None,:],int(own.sum()),axis=1)
    del tail
    seen=np.zeros((len(continuation),len(arms),2),bool)
    levels=[]
    candidate=np.zeros((len(arms),2),'i8')
    used=np.zeros_like(candidate)
    slots=np.flatnonzero(keep)
    for r in range(1,int(max(lengths))):
        if r==1 or r%15==0:
            guard()
        stocks=lengths>r
        orders=np.repeat(stocks,4)
        take=np.flatnonzero(orders[slots])
        if not len(take):
            levels.append(None)
            continue
        valid=keep[orders]
        if valid.all():
            valid=slice(None)
        rec=history.read(r,start)
        clocks=lengths[stocks]-1-r
        minute=np.repeat(clocks,4)[valid]
        side=(slots[take]%2).astype('i1')
        scheduled=np.repeat(rec['schedule'].reshape(-1),2)[valid]
        now=rec['now'].reshape(-1,2)[valid]
        labels=differences(continuation,take,own,rec['capacity'].reshape(-1,2)[valid],now)
        x=backward.matrix(rec,clocks,r)[valid]
        ready,paired,available=tm._fit_masks(x,arms,np.isfinite(now),labels)
        candidate+=available
        used+=paired.sum(axis=0)
        seen[take]|=paired
        level=tm._fit_level(x,labels,paired,side,arms)
        levels.append(level)
        counters['states']+=1
        counters['orders']+=len(take)
        del labels,paired
        go,missing=tm._decisions(x,side,scheduled,minute,level,arms,ready,own_wait_only=True)
        i,j=np.where(go)
        if not own[j].all():
            raise ValueError('Invalid update of immutable capacity arm')
        for low in range(0,len(i),TILE):
            q=slice(low,low+TILE)
            continuation[take[i[q]],remap[j[q]]]=now[i[q]]
        del x,now,rec,i,j,ready,go,missing
    count=seen.sum(axis=0)
    return dict(levels=tuple(levels),primary_only=primary,
        eligible=dict(training_plan_count=len(eligible),possibly_pairable_any_head=int(keep.sum()),
                      possibly_pairable_by_head=eligible.sum(axis=0).tolist()),
        coverage={arm.name:dict(available_now=candidate[i].tolist(),paired_used=used[i].tolist(),
                     distinct_fit_orders=count[i].tolist()) for i,arm in enumerate(arms)})

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Wrong T4 estimator')
    count=dict(states=0,orders=0)
    def induction(history,start,primary,guard):
        return compact(history,start,primary,guard,count)
    with temporary(backward,'induction',induction):
        yield count
