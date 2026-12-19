"""Cumulative Ridge by scenario, side and timing rule; share geometry only for identical observation masks."""
from collections import defaultdict
import numpy as np
from . import t4_v3_offer as model,t4_v3_costpaths as cost,t4_v3_learning as learn

DIMS=(model.N,3,2)
USE=(slice(0,len(model.EX)),slice(len(model.EX),model.H))

def grouping(targets,share):
    grouped=defaultdict(list)
    for j,z,s,y in targets:
        for q,(mask,v) in enumerate(model.blocks(y)):
            key=np.packbits(mask).tobytes() if share else (j,z,s,q)
            grouped[key].append(((j,z,s,q),mask,v))
    return grouped

class Pool:
    """One input matrix per full historical support, one right-hand side per response."""
    def __init__(self):
        self.key={}
        self.x={}
        self.xy=np.zeros((*DIMS,model.P,model.H))
        self.until=-1

    def ingest(self,b,targets,*,share=True):
        # Daily observations can span multiple batches, so update day counts with sets.
        x,o=model.components(b)
        groups=grouping(targets,share)
        changes={}
        new={}
        for token,pieces in groups.items():
            mask=pieces[0][1]
            if not all(mask.shape==a.shape for _,a,_ in pieces):
                raise ValueError('Unequal supports')
            if any(j[0]>=len(cost.FIXED) for j,_,_ in pieces):
                if self.until>=0 and b.day.min()<self.until:
                    raise ValueError('Reused earlier release label')
            concat=np.concatenate([z for _,_,z in pieces],axis=2)
            a,r=model.moments(x,o,mask,concat,True)
            days=np.unique(b.day[np.any(mask,axis=1)])
            cursor=0
            for key,_,y in pieces:
                edge=cursor+y.shape[2]
                self.xy[(*key[:3],slice(None),USE[key[3]])]+=r[:,cursor:edge]
                cursor=edge
                # If masks differ later, fork from exactly the accumulated matrix at that point.
                old=self.key.get(key)
                group=(old,token)
                if group not in changes:
                    index=len(new)
                    changes[group]=index
                    g,seen=self.x[old] if old is not None else (np.zeros_like(a),set())
                    new[index]=g+a,seen.union(days.tolist())
                self.key[key]=changes[group]
        if any(k[0]>=len(cost.FIXED) for k in self.key) and len(self.key)!=model.N*3*2*2:
            raise ValueError('Missing cost labels')
        self.x=new

    def fit(self,*,share=True):
        groups=defaultdict(list)
        w=np.full((*DIMS,model.P,model.H),np.nan)
        ready=np.zeros((*DIMS,2),dtype=bool)
        for key,ix in self.key.items():
            a,d=self.x[ix]
            if learn.ready(a[0,0],len(d)):
                groups[ix if share else key].append(key)
                ready[key]=True
        for keys in groups.values():
            a=self.x[self.key[keys[0]]][0]
            r=np.concatenate([self.xy[(*k[:3],slice(None),USE[k[3]])] for k in keys],axis=1)
            coef=model.solve(a,r)
            cursor=0
            for k in keys:
                sl=USE[k[3]]
                width=sl.stop-sl.start
                w[(*k[:3],slice(None),sl)]=coef[:,cursor:cursor+width]
                cursor+=width
        if not np.array_equal(ready.all(axis=-1),np.isfinite(w).all(axis=(-2,-1))):
            raise ValueError('Nonfinite estimate')
        return w,ready
