"""Bounded, batch-local lookup for exact historical capacity at each released child quantity."""
import numpy as np
from . import t4_v3_features as f,t4_v3_compact as compact
LOG=np.log1p(np.arange(1001,dtype='d')).astype('f')

class Capacity:
    def __init__(self,src,bk,b,reuse=True):
        self.src,self.bk,self.b=src,bk,b
        self.cached=reuse
        n=len(b.width)
        self.table=np.full((n,1001),-1,'i4')
        # A row can request only the child actually released. The lookup key includes its security day.
        self.n=0
        self.info=np.empty((n*24 if reuse else 0,355,5),'f')
        self.schedule=np.empty(self.info.shape[:2],'i2')
        if reuse:
            self.n=n*len(f.SIZES)
            self.info[:self.n]=b.info.reshape(-1,355,5)
            self.schedule[:self.n]=b.schedule.reshape(-1,355)
            self.table[:,f.SIZES]=np.arange(self.n,dtype='i4').reshape(n,-1)
    def index(self,row,qty):
        if (row.shape!=qty.shape or row.ndim!=1 or qty.dtype.kind not in 'iu' or row.dtype.kind not in 'iu'
                or (len(row) and (row.min()<0 or row.max()>=len(self.table) or qty.min()<1 or qty.max()>1000))):
            raise ValueError('Invalid release request')
        if not self.cached:
            self.table.fill(-1)
            self.n=0
        key=self.table[row,qty]
        new=key<0
        if not new.any():
            return key
        # Keep exactly one pair of arrays per requested (security-day, released shares).
        token=np.unique(row[new].astype('i8')*1001+qty[new])
        rows,sizes=np.divmod(token,1001)
        end=self.n+len(rows)
        if end>len(self.info):
            length=max(end,len(self.info)+len(self.table)*6)
            for name in ('info','schedule'):
                old=getattr(self,name)
                out=np.empty((length,*old.shape[1:]),old.dtype)
                out[:self.n]=old[:self.n]
                setattr(self,name,out)
        ids=self.b.ids[rows]
        for j,i,pos in self.bk.parts(ids):
            vol,prev=self.src.month(j)[-2:]
            for size in np.unique(sizes[i]):
                ix=np.flatnonzero(sizes[i]==size)
                r=i[ix]
                a,t=compact.history(vol,prev[pos[ix]],(int(size),),self.b.width[rows[r]])
                self.info[self.n+r]=a[:,0]
                self.schedule[self.n+r]=t[:,0]
        self.table[rows,sizes]=np.arange(self.n,end,dtype='i4')
        self.n=end
        key=self.table[row,qty]
        if np.any(key<0):
            raise ValueError('Unrecognized quantity')
        return key
