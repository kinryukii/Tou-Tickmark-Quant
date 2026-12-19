"""Common immutable lookups for daily and minute replays, with no imputation across dates."""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from . import (storage,t3_long_inputs as inputs,t3_long_baseline as baseline,t3_long_members as members,
               t3_sector_plan as plan,t3_peer_groups as policy,t3_sector_estimators as estimators)

RANK=plan.direction.TRADE_RANK
CUTOFF=inputs.END+'T00:00:00+00:00'
PEER=policy.STOCK+policy.CONTEXT
NAMES={'base':plan.BASE,'bridge':plan.ADAPTED,'enhanced':plan.ENHANCED,'peer':PEER,
       'stock':PEER[:5],'fund':PEER[:10]}


def strings(table,col,default=''):
    return np.array([v or default for v in table[col].to_pylist()],dtype=object)


def matrix(table,col,width):
    x=np.full((len(table),width),np.nan)
    for i,row in enumerate(table[col].to_pylist()):
        if row is not None:
            if len(row)!=width:
                raise ValueError('Feature width mismatch')
            x[i]=row
    return x


def extend(array,indices):
    use=indices>=0
    out=np.full((len(indices),array.shape[1]),np.nan)
    out[use]=array[indices[use]]
    return out


def validate(g):
    n=len(g.ids)
    if len(set(g.ids))!=n or any(not v for v in g.ids):
        raise ValueError('Nonunique forecast identities')
    if n and (np.any(g.day[1:]<g.day[:-1]) or np.any(g.decision>g.entry)
            or np.any(g.entry>=g.end) or max(g.end)>=inputs.END):
        raise ValueError('Invalid execution horizon')
    for outcome,release in ((g.y,g.mature),(g.own,g.own_mature)):
        valid=np.isfinite(outcome)
        if np.any(valid & ((release<g.end)|(release>=inputs.END))):
            raise ValueError('Invalid maturity')
    if np.any(g.shadow & g.fit) or np.any(g.fit & (g.rank>plan.direction.TRAIN_RANK)):
        raise ValueError('Unauthorized fit member')
    for k,v in g.x.items():
        if len(g.names[k])!=v.shape[1] or len(v)!=n or np.isinf(v).any() or v.shape[1]>34:
            raise ValueError('Invalid view '+k)
    g.ok={k:np.isfinite(v).all(axis=1) for k,v in g.x.items()}
    return g


class Bank:
    def __init__(self,layout,b,*,leaves=True):
        f,meta=inputs.verified(layout,b)
        self.layout,self.b=layout,b
        self.meta=meta
        self.id=meta['sha256']
        self.t=pq.read_table(f/'panel.parquet',use_threads=False)
        self.p=estimators.Panel(self.t,meta)
        self.days=self.p.days
        self.clocks=self.p.clocks
        self.starts=baseline.grid(meta['calendar'])
        self.ids=strings(self.t,'sample_id')
        self.asset=strings(self.t,'asset')
        self.rank=np.asarray(self.t['rank'])
        self.entry=strings(self.t,'available_at')
        self.end=strings(self.t,'end_at')
        self.own=self.t['own_return'].to_numpy()
        self.release=strings(self.t,'own_label_available_at','z')
        self.reason=strings(self.t,'missing_reason')
        self.rs=self.t['rs20'].to_numpy()
        self.index={v:i for i,v in enumerate(self.ids)}
        if len(self.index)!=len(self.t):
            raise ValueError('Duplicate panel ID')
        self.date_id={d:i for i,d in enumerate(self.days)}
        self.clock_id={d:i for i,d in enumerate(self.clocks)}
        if leaves:
            self.folder,self.groups=members.verified(layout,b)
            if self.groups['panel']!=self.id:
                raise ValueError('Different parent delivery')
            self.extra={r['sample_id']:r for r in pq.read_table(self.folder/'additional.parquet',
                        use_threads=False).to_pylist()}
            self.funds=storage.read(self.folder/'funds.json')
            self.lag={(self.p.day[i],self.asset[i]):i for i in np.flatnonzero(
                        self.p.sector==self.p.code[policy.PARENT])}

    def origin(self,s):
        return self.clocks[s] if s<len(self.clocks) else CUTOFF

    def windows(self):
        return [*self.starts,len(self.days)]

    def broad(self,name):
        p=self.p
        idx=np.flatnonzero(p.sector==p.code[name])
        names={'custom':plan.feature_names(name,'custom')}
        x={'custom':p.x['custom'][idx,:len(names['custom'])]}
        if name!=plan.SHORT:
            for k in ('base','enhanced','bridge'):
                x[k]=p.x[k][idx]
                names[k]=NAMES[k]
        return validate(SimpleNamespace(name=name,kind='sector',parent=name,target=name,
            names=names,x=x,idx=idx,ids=self.ids[idx],asset=self.asset[idx],rank=self.rank[idx],
            day=p.day[idx],trade=p.trade[idx],fit=np.ones(len(idx),bool),shadow=np.zeros(len(idx),bool),
            y=p.y[idx],mature=p.maturity[idx].astype(object),own=self.own[idx],own_mature=self.release[idx],
            entry=self.entry[idx],end=self.end[idx],decision=np.asarray(self.clocks,dtype=object)[p.day[idx]],
            reason=self.reason[idx],rs=self.rs[idx],source=idx))

    def leaf(self,name):
        theme=self.groups['mapping'][name]
        t=pq.read_table(self.folder/'members.parquet',filters=[('group','=',name)],use_threads=False)
        p=self.p
        ids=strings(t,'sample_id')
        idx=np.array([self.index.get(k,-1) for k in ids],dtype=int)
        shadow=np.asarray(t['shadow'],bool)
        if np.any((idx<0)!=shadow):
            raise ValueError('Changed industry parent')
        day,asset,rank,entry,end,own,release,trade=(a[idx].copy() for a in
            (p.day,self.asset,self.rank,self.entry,self.end,self.own,self.release,p.trade))
        for j in np.flatnonzero(shadow):
            r=self.extra[ids[j]]
            day[j]=self.clock_id[r['decision_at']]
            asset[j],rank[j],entry[j],end[j]=r['asset'],r['rank'],r['available_at'],r['end_at']
            own[j]=r['own_return'] if r['own_return'] is not None else np.nan
            release[j]=r['own_label_available_at'] or 'z'
            trade[j]=rank[j]<=RANK
        previous=np.array([self.lag.get((d-1,a),-1) if not o else -1
                           for d,a,o in zip(day,asset,shadow,strict=True)],dtype=int)
        ok=previous>=0
        if np.any(p.day[previous[ok]]+1!=day[ok]):
            raise ValueError('Nonconsecutive feature source')
        ref=[self.funds[theme][self.days[d]] for d in day]
        y=own-np.asarray([r['fund_return'] if r['fund_return'] is not None else np.nan for r in ref])
        mature=np.array([max(o,r['published_at'] or 'z') for o,r in zip(release,ref,strict=True)],dtype=object)
        v=matrix(t,'x',len(PEER))
        x={'peer':v,'stock':v[:,:5],'fund':v[:,:10]}
        for k in ('base','enhanced','bridge'):
            x[k]=extend(p.x[k],previous)
        return validate(SimpleNamespace(name=name,kind='leaf',parent=policy.PARENT,target=policy.ANCHORS[theme],
            names={k:NAMES[k] for k in x},x=x,idx=idx,ids=ids,asset=asset,rank=rank,
            day=day,trade=trade,fit=~shadow,shadow=shadow,y=y,mature=mature,
            own=own,own_mature=release,entry=entry,end=end,
            decision=np.asarray(self.clocks,dtype=object)[day],reason=strings(t,'reason'),rs=v[:,6],source=previous))

    def group(self,name):
        return self.broad(name) if name in plan.ACTIVE else self.leaf(name)


def eligibility(g,view):
    ok=g.ok[view].copy()
    if g.kind=='leaf':
        ok&=g.ok['peer']
    return ok


def training(g,start,origin,mask,*,own=False):
    value,release=(g.own,g.own_mature) if own else (g.y,g.mature)
    return np.flatnonzero(mask & g.fit & (g.day<start) & np.isfinite(value) & (release<origin))


def forward(g,start,n):
    if start==n:
        return np.array([],dtype=int)
    return np.flatnonzero(g.trade & (g.day>=start) & (g.day<start+plan.BLOCK))


def date_weights(days):
    return estimators.weights(days,np.zeros(len(days),dtype=np.int64))


def select(x,y,day,k):
    """Absolute date-weighted correlation of within-date deviations on the training fold only."""
    if not 0<k<=x.shape[1] or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Selection outside training support')
    _,ix,n=np.unique(day,return_inverse=True,return_counts=True)
    w=1./n[ix]
    sy=y-np.bincount(ix,weights=y)[ix]*w
    sx=x.copy()
    for col in sx.T:
        col-=np.bincount(ix,weights=col)[ix]*w
    num=np.abs(sx.T@(sy*w))
    den=np.sqrt(((sx*sx).T@w)*np.dot(sy,sy*w))
    value=np.divide(num,den,out=np.zeros_like(num),where=den>1e-14)
    return np.argsort(-value,kind='stable')[:k],value
