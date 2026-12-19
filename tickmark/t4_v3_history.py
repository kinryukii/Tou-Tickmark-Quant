"""Strictly matured V3 moments across overlapping horizons. Day summaries never enter predictors."""
from collections import deque
from dataclasses import dataclass
import numpy as np
from . import t4_v3_factor as kernel,t4_v3_features as f

HORIZONS=(252,504,756)
HALF=252.
def zero():
    return np.zeros((kernel.WIDTH,kernel.WIDTH))

def edges(bk):
    return np.unique([bk.day0,*[max(bk.day0,int(o)-length) for o in bk.folds() for length in (0,*HORIZONS)]])

@dataclass
class Block:
    low:int
    high:int
    g:np.ndarray
    dates:np.ndarray
    samples:int=0
    plans:int=0
    def add(self,gram,day,n):
        if np.any((day<self.low)|(day>=self.high)):
            raise ValueError('Bad historical interval')
        self.g+=gram
        self.dates[day-self.low]=True
        self.samples+=n
        self.plans+=int(round(gram[0,0]))

def new_block(low,high):
    return Block(int(low),int(high),zero(),np.zeros(high-low,bool))

def summarize(x,y,w,i,days,ids):
    """Exact daily means for day-only tree fitting with one weight per supported order."""
    if not len(i):
        return None
    a=np.r_[0,np.flatnonzero(i[1:]!=i[:-1])+1]
    idx=i[a]
    weight=np.add.reduceat(w,a)
    out=np.empty((len(idx),f.M+2))
    out[:,:f.M]=np.add.reduceat(x*w[:,None],a,axis=0)
    out[:,-2:]=np.add.reduceat(y*w[:,None],a,axis=0)
    out/=weight[:,None]
    return (ids[idx],days[idx],weight,out)

def concatenate(buffers):
    if not buffers:
        return (np.empty(0,'i8'),np.empty(0,'i2'),np.empty(0),np.empty((0,f.M+2)))
    return tuple(np.concatenate(x) for x in zip(*buffers,strict=True))

class History:
    def __init__(self,bk):
        self.bounds=edges(bk)
        self.start=self.at=int(bk.day0)
        self.g=zero()
        self.exp=zero()
        self.blocks=deque()
        self.plans=self.sessions=self.samples=0
        self.summary=[]
        self.day_inputs=[]
        self.previous=None
        self.inner=None
        self.scores=[]
        self.bounds.flags.writeable=False

    def ingest(self,blocks,low,high,*,reuse=True,consume=None):
        """Process only [low,high); make it available at the next origin after its last label has matured."""
        if low!=self.at or not low<high or low not in self.bounds or high not in self.bounds:
            raise ValueError('Out-of-order V3 history')
        cuts=self.bounds[(self.bounds>=low)&(self.bounds<=high)]
        bins=[new_block(a,b) for a,b in zip(cuts,cuts[1:])]
        if not reuse:
            independent=[{} for _ in HORIZONS]
            self.direct=[zero() for _ in HORIZONS]
        prior=low
        tmp=[]
        context=[]
        decay=zero()
        for batch in blocks:
            days=batch.day
            if days[0]<prior or days[-1]>=high or np.any(np.diff(days)<0):
                raise ValueError('History not released or unsorted')
            prior=int(days[-1])
            if consume is not None:
                consume(batch)
            x,y,weights,i,q,u=batch.samples()
            if not len(i):
                continue
            stats=summarize(x,y,weights,i,days,batch.ids)
            tmp.append(stats)
            context.append(batch.daily[np.r_[i[0],i[1:][np.diff(i)!=0]]].copy())
            d=days[i]
            limits=np.searchsorted(d,cuts)
            for b,left,right in zip(bins,limits[:-1],limits[1:],strict=True):
                if left==right:
                    continue
                sl=slice(left,right)
                def add():
                    return kernel.gram(x[sl],batch.daily,y[sl],weights[sl],i[sl])
                g=add()
                b.add(g,d[sl],right-left)
                if not reuse:
                    for j,h in enumerate(HORIZONS):
                        if b.low>=high-h:
                            if b.low not in independent[j]:
                                independent[j][b.low]=zero()
                            sub=add()
                            independent[j][b.low]+=sub
                            self.direct[j]+=sub
            decay+=kernel.gram(x,batch.daily,y,weights*np.exp2((d.astype(float)-high)/HALF),i)
            del x,y,i,weights,batch
        self.previous=(low,self.g.copy(),self.plans,self.sessions)
        self.inner=zero()
        for b in bins:
            self.blocks.append(b)
            self.g+=b.g
            self.inner+=b.g
            self.samples+=b.samples
            self.plans+=b.plans
            self.sessions+=int(b.dates.sum())
        while self.blocks and self.blocks[0].high<=high-HORIZONS[-1]:
            self.blocks.popleft()
        if tmp:
            self.summary.append(concatenate(tmp))
            self.day_inputs.append(np.concatenate(context))
        self.exp*=np.exp2((low-high)/HALF)
        self.exp+=decay
        self.at=int(high)
        if not reuse:
            return [sum(intervals.values(),start=zero()) for intervals in independent]

    def windows(self):
        result={}
        # Keep exact chronological addition for all horizons, including short historical segments.
        for h in HORIZONS:
            part=[b for b in self.blocks if b.low>=self.at-h]
            if not part or part[0].low!=max(self.start,self.at-h) or part[-1].high!=self.at:
                raise ValueError('Lost rolling boundary')
            g=zero()
            for b in part:
                g+=b.g
            result[h]=(g,sum(b.plans for b in part),sum(int(b.dates.sum()) for b in part))
        return result

    def table(self):
        ids,days,w,mean=concatenate(self.summary)
        matrix=np.concatenate(self.day_inputs) if self.day_inputs else np.empty((0,f.D))
        if (len(ids)!=len(matrix) or (len(ids)>0 and
            (np.any(np.diff(ids)<=0) or days[-1]>=self.at or int(round(w.sum()))!=self.plans))):
            raise ValueError('Broken day summaries')
        if len(self.summary)>12:
            self.summary=[(ids,days,w,mean)]
            self.day_inputs=[matrix]
        return ids,days,w,mean,matrix
