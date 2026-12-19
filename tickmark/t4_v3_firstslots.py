"""Evaluation of the first reference schedule only, reusing the signed V3 history kernel."""
from types import SimpleNamespace
from functools import wraps
import numpy as np
from . import t4_v3 as v,t4_v3_compact as history

class Initial:
    """One single-release comparison. Reuse workspace and request only the eight admitted sizes."""
    def __init__(self,windows):
        if history.SIZES[:len(v.SHARES)]!=tuple(v.SHARES):
            raise ValueError('Unregistered size order')
        self.source=windows
        self.q=np.asarray(v.SHARES,dtype='i4')
        self.info=np.empty((64,len(self.q),355,5),'f')
        self.schedule=np.empty(self.info.shape[:3],'i2')
        self.means=np.empty((64,355))
        self.fn=history.kernel().history_v3

    def initial(self,volumes,previous,width):
        n=len(width)
        h=np.ascontiguousarray(volumes,dtype='d')
        prev=np.ascontiguousarray(previous,dtype='i4')
        width=np.ascontiguousarray(width,dtype='i2')
        if (not 1<=n<=len(self.info) or h.ndim!=2 or h.shape[1]!=355 or not len(h)
            or np.isfinite(h[0]).any() or prev.shape!=(n,20) or width.shape!=(n,)):
            raise ValueError('Mismatched prior volume windows')
        if self.fn(n,len(h),len(self.q),self.q,h,prev,width,self.info,self.schedule,self.means):
            raise ValueError('Invalid capacity input')
        return self.schedule[:n,:,0]

    def block(self,bk,ids):
        ids=np.asarray(ids,dtype='i8')
        if self.source.common is not bk.common or not 1<=len(ids)<=64:
            raise ValueError('Initial schedule called on unintended input')
        slots=np.full((len(ids),len(history.SIZES),1),-1,'i2')
        width=bk.meta['width'][ids]
        for j,ix,pos in bk.parts(ids):
            vol,previous=self.source.month(j)
            slots[ix,:len(self.q),0]=self.initial(vol,previous[pos],width[ix])
        if (slots[:,:len(self.q),0]<0).any() or (slots[:,:len(self.q),0]>=width[:,None]).any():
            raise ValueError('Missing initial time')
        return SimpleNamespace(schedule=slots)

def checked_fold(original):
    @wraps(original)
    def fold(bk,src,*args,**kw):
        return original(bk,Initial(src),*args,**kw)
    return fold
