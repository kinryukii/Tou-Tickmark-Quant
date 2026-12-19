"""F13 supervised exercise and paired F12/F13 forward submissions, without any account simulation."""
import numpy as np
from . import (t4_v3_state as state,t4_v3_qty as qty,t4_v3_paths as paths,t4_v3_child as child,
               t4_v3_batch as batch,t4_v3_stop as stop,t4_v3_learning as learn)

FIELDS={'start':'i2','quantity':'i2','reason':'u1'}
def orders(n):
    shape=(n,2,2,2,len(paths.UNIQUE),3)
    return {k:np.full(shape,-1 if k=='start' else 0,code) for k,code in FIELDS.items()}

def check(a,width):
    x,q,r=a['start'],a['quantity'],a['reason']
    if (x.shape!=(len(width),2,2,2,len(paths.UNIQUE),3) or q.shape!=x.shape or r.shape!=x.shape or
        (x[...,0]<0).any() or (x< -1).any() or (x>=width[:,None,None,None,None,None]).any()
        or not np.array_equal(x>=0,q>0) or (q<0).any() or (q>paths.PARENTS[:,None]).any()
        or (r>2).any() or np.any((r!=0)&(x<0))):
        raise ValueError('Invalid saved child order')
    for z in (0,1):
        y=x[:,:,:,z]
        lag=batch.SCENARIOS[z][0]
        if np.any((y[...,1:]>=0)&((y[...,:-1]<0)|(y[...,1:]-y[...,:-1]<lag+6))):
            raise ValueError('Overlapping children')

def forecast(b,cap,marks,weights,fast=True):
    a=orders(len(b.ids))
    for j in range(len(state.ARMS)):
        for side in (0,1):
            if weights is None and (j or side) and fast:
                for v in a.values():
                    v[:,j,side]=v[:,0,0]
                continue
            c=None if weights is None else weights[j,side]
            act=stop.Policy(b,cap,marks,c,fast)
            def capture(r,start):
                ix=r.row,j,side,z,r.plan,r.k
                a['start'][ix]=start
                a['quantity'][ix]=r.child
                a['reason'][ix]=act.output[3]
            for z in (0,1):
                paths.simulate(b.raw,b.width,z,act,trace=capture,fill=child.fill5 if fast else batch.fill5)
    check(a,b.width)
    return a

def replay(raw,width,orders,j,side,z):
    def choose(r):
        ix=r.row,j,side,z,r.plan,r.k
        if not np.array_equal(r.child,orders['quantity'][ix]):
            raise ValueError('Replay changed released shares')
        return orders['start'][ix]
    return paths.simulate(raw,width,z,choose)

class Past:
    def __init__(self,bk,saved=None):
        self.bk=bk
        self.at=saved['asof'] if saved else bk.day0
        self.g=saved['gram'].copy() if saved else np.zeros(state.SHAPE)
        self.seen=saved['seen'].copy() if saved else np.zeros(bk.stop,dtype=bool)
        self.n=saved['plans'] if saved else 0
        self.samples=saved['examples'] if saved else 0
        if self.seen[self.at:].any() or abs(self.g[0,0]-self.n)>1e-4:
            raise ValueError('Misaligned parent moments')

    def predict(self):
        if learn.ready(self.n,int(self.seen.sum())):
            return state.fit(self.g)
        return None

    def snapshot(self,w):
        return dict(gram=self.g.copy(),asof=self.at,plans=self.n,seen=self.seen.copy(),
                    examples=self.samples,model=w)

    def advance(self,stop,src,batches,*,predict=False,weights=None,fast=True):
        if stop<=self.at:
            raise ValueError('Invalid release boundary')
        ids=self.bk.history(stop,stop-self.at)
        cursor=0
        all_orders=orders(len(ids)) if predict else None
        for b in batches(ids):
            sl=slice(cursor,cursor+len(b.ids))
            if (not np.array_equal(b.ids,ids[sl]) or np.any(b.day<self.at) or np.any(b.day>=stop)):
                raise ValueError('Incomplete or unordered release')
            cursor=sl.stop
            cap=qty.Capacity(src,self.bk,b,reuse=fast)
            marks=state.market(b)
            if predict:
                # Do not access the current block's outcomes to train today's policy.
                out=forecast(b,cap,marks,weights,fast)
                for name in FIELDS:
                    all_orders[name][sl]=out[name]
            e=state.collect(b,cap,marks)
            if e is not None:
                self.g+=state.moments(b,e,fast)
                self.seen[b.day[e[0]]]=True
                self.n+=e[-1]
                self.samples+=len(e[0])
            del cap,e
        if cursor!=len(ids):
            raise ValueError('Lost exercise rows')
        self.at=stop
        if predict:
            for k in ('row','day','rank','width'):
                all_orders[k]=self.bk.meta[k][ids] if self.bk.n else np.empty(0,'i4')
            return all_orders
