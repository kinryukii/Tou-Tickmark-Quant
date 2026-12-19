"""Scratch-only feature columns for post-fit execution evidence. Never supply a feature to a fit."""
from contextlib import contextmanager
import numpy as np
from . import (t4_v3_compact as compact,t4_v3_evidence as evidence,t4_v3_qty as qty,
               t4_v3_costpaths as cost,t4_v3_features as f)
from .t4_research_ten_hooks import temporary
from .t4_tech_scores import Proxy

def schedule(vol,previous,sizes,width):
    h=np.ascontiguousarray(vol,dtype='d')
    width=np.ascontiguousarray(width,dtype='i2')
    prev=np.ascontiguousarray(previous,dtype='i4')
    q=np.ascontiguousarray(sizes,dtype='i4')
    n=len(width)
    if (not 1<=n<=160 or h.ndim!=2 or h.shape[1]!=355 or not len(h) or np.isfinite(h[0]).any()
          or prev.shape!=(n,20) or width.shape!=(n,) or q.ndim!=1 or not 1<=len(q)<=len(f.SIZES)
          or q.min()<1 or q.max()>1000 or not np.array_equal(q,sizes)):
        raise ValueError('Unexpected historical capacity inputs')
    # Same signed capacity kernel and same 20 historical days. The log quantity
    # ratios are training features which cannot affect the reference schedule.
    scratch=np.empty((n,len(q),355,5),'f')
    slots=np.empty(scratch.shape[:3],'i2')
    means=np.empty((n,355))
    if compact.kernel().history_v3(n,len(h),len(q),q,h,prev,width,scratch,slots,means):
        raise ValueError('Wrong historical capacity reference')
    return np.empty((*slots.shape,0),'f'),slots

class Windows(evidence.Windows):
    def block(self,bk,ids):
        ids=np.asarray(ids,dtype='i8')
        n=len(ids)
        if not 1<=n<=160 or bk.common is not self.common:
            raise ValueError('Unrecognized evidence')
        width=bk.meta['width'][ids]
        slots=np.empty((n,len(f.SIZES),355),'i2')
        for j,ix,pos in bk.parts(ids):
            vol,prev=self.month(j)
            slots[ix]=schedule(vol,prev[pos],f.SIZES,width[ix])[1]
        return evidence.Evidence(bk.meta['day'][ids],ids,width,bk.raw(ids),
                                  np.empty((*slots.shape,0),'f'),slots)

class Slots(qty.Capacity):
    """Use the original dynamic child lookup, but retain only its schedule."""
    def __init__(self,src,bk,b,reuse=True):
        n=len(b.width)
        if (not reuse or not isinstance(src,Windows) or b.info.shape!=(n,len(f.SIZES),355,0)
            or b.schedule.shape!=(n,len(f.SIZES),355)):
            raise ValueError('Reference schedules can only be used in post-fit evidence')
        self.src,self.bk,self.b=src,bk,b
        self.cached=True
        self.n=n*len(f.SIZES)
        self.table=np.full((n,1001),-1,'i4')
        self.table[:,f.SIZES]=np.arange(self.n,dtype='i4').reshape(n,-1)
        self.info=np.empty((n*24,355,0),'f')
        self.schedule=np.empty(self.info.shape[:2],'i2')
        self.schedule[:self.n]=b.schedule.reshape(-1,355)
    def index(self,row,quantity):
        with temporary(qty,'compact',Proxy(compact,history=schedule)):
            return super().index(row,quantity)

@contextmanager
def enable():
    # The training source and the global history routine remain untouched.
    with temporary(evidence,'Windows',Windows),temporary(cost,'qty',Proxy(qty,Capacity=Slots)):
        yield
