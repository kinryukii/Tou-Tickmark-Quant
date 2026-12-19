"""Compact production of identical size-conditional targets and prior capacity features."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import t4_v3 as v,storage,t4_v3_labels as labels,t4_v3_feeds as feeds,t4_v3_project as project
from .t4_research_ten_hooks import temporary

SOURCE=Path(__file__).with_suffix('.cpp')
PARENT='15b799f3e47a2842faa73b28a4c47f6e20984caefba03863a22258a6f19fa037'
SIZES=(*v.SHARES,*v.SUPPLEMENT)

def binary(compile=False):
    if storage.file_hash(labels.SOURCE)!=PARENT:
        raise ValueError('Need revalidation against current participation rules')
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def kernel():
    lib=ct.CDLL(str(binary()[0]))
    i=ct.c_int
    def pointer(dtype):
        return np.ctypeslib.ndpointer(dtype,flags='C_CONTIGUOUS, ALIGNED')
    q,d,s,f=map(pointer,['i4','d','i2','f'])
    lib.selected_v3.argtypes=[i,i,i,i,q,d,s,d,d,d,s,d]
    lib.history_v3.argtypes=[i,i,i,q,d,q,s,f,s,d]
    lib.selected_v3.restype=lib.history_v3.restype=i
    return lib

def anchors(days,width):
    # Fixed 15-minute rotating training grid with open+29, +39 also included.
    t=np.arange(355,dtype='i2')
    support=(t<width[:,None]-1)&((t%15==days[:,None]%15)|(t==0)|(t==10))
    i,j=np.where(support)
    out=np.full((len(days),26),-1,'i2')
    out[i,np.cumsum(support,axis=1)[i,j]-1]=j
    return out

def positions(anchor,width):
    steps=np.stack([anchor,np.minimum(anchor+1,width[:,None]-1),np.minimum(anchor+10,width[:,None]-1)],axis=2)
    steps[anchor<0]=-1
    return np.column_stack((steps.reshape(len(width),-1),width-1)).astype('i2')

def gather(prices,pick,scenario):
    if not len(pick):
        raise ValueError('Nonempty order batch required')
    result=np.take_along_axis(prices[:,:,:,scenario],np.maximum(pick,0)[:,None,None,:,None],axis=3)
    np.copyto(result,np.nan,where=(pick<0)[:,None,None,:,None])
    return result

def selected(raw,width,sizes,pick,scenario=0,*,use=True,fallback=None):
    x=np.ascontiguousarray(raw,dtype='d')
    n=len(x)
    width=np.ascontiguousarray(width,dtype='i2')
    q=np.ascontiguousarray(sizes,dtype='i4')
    ix=np.ascontiguousarray(pick,dtype='i2')
    if (x.shape!=(n,390,5) or not n or width.shape!=(n,) or q.ndim!=1 or not len(q)
        or ix.ndim!=2 or ix.shape[0]!=n or not ix.shape[1] or scenario not in (0,1)
        or not np.isin(width,(175,355)).all() or q.min()<1 or q.max()>1000 or (ix < -1).any()
        or (ix>=width[:,None]).any() or not np.array_equal(ix,pick) or not np.array_equal(q,sizes)):
        raise ValueError('Invalid order projection')
    if not use:
        return gather(labels.paths(x,width,q,fallback=fallback),ix,scenario)
    ref,last=feeds.marks(x,width)
    if not np.all(np.isfinite(ref)&(ref>0)):
        raise ValueError('No initial mark')
    if ((x[:,:,0]*1.001>=1.999999999*ref[:,None])|(x[:,:,4]>=2**49)).any():
        return gather(labels.paths(x,width,q,fallback=fallback),ix,scenario)
    out=np.full((n,len(q),2,ix.shape[1],2),np.nan)
    if kernel().selected_v3(n,len(q),ix.shape[1],scenario,q,x,width,ref,last,labels.mark_changes(ref,last),ix,out):
        raise ValueError('Bad clock')
    return out

def history(vols,prev,sizes,width,*,use=True):
    if not use:
        return project.history(vols,prev,sizes,width)
    h=np.ascontiguousarray(vols,dtype='d')
    idx=np.ascontiguousarray(prev,dtype='i4')
    q=np.ascontiguousarray(sizes,dtype='i4')
    width=np.ascontiguousarray(width,dtype='i2')
    n=len(width)
    if (not n or h.ndim!=2 or h.shape[1]!=355 or not len(h) or np.isfinite(h[0]).any()
        or idx.shape!=(n,20) or width.shape!=(n,) or q.ndim!=1 or not len(q)
        or q.min()<=0 or q.max()>1000):
        raise ValueError('Unknown historical input')
    info=np.zeros((n,len(q),355,5),dtype='f')
    schedule=np.empty(info.shape[:3],dtype='i2')
    means=np.empty((n,355))
    if kernel().history_v3(n,len(h),len(q),q,h,idx,width,info,schedule,means):
        raise ValueError('Bad historical pointer')
    with np.errstate(divide='ignore'):
        logs=np.log(means)
    ratio=np.zeros_like(logs)
    valid=means>0
    for j,z in enumerate(q):
        np.logaddexp(0,np.log(float(z))-logs,out=ratio,where=valid)
        info[:,j,:,2]=ratio
    return info,schedule

def synthetic():
    rng=np.random.default_rng(1741)
    raw=rng.uniform(99,102,(64,390,5))
    raw[:,:,4]=rng.choice([0.,1.,50.,149.,999.,2300.,100000.],size=raw.shape[:2])
    raw[0,30:34]=np.nan
    raw[1,55]=np.nan
    raw[2,-1]=np.nan
    width=np.where(np.arange(64)%3==0,175,355).astype('i2')
    raw[width==175,210:]=np.nan
    take=positions(anchors(np.arange(len(width)),width),width)
    for scenario in (0,1):
        a=selected(raw,width,SIZES,take,scenario,use=False)
        b=selected(raw,width,SIZES,take,scenario)
        np.testing.assert_array_equal(a,b)
    h=np.vstack((np.full(355,np.nan),project.volumes(raw)))
    ix=rng.integers(0,len(h),(len(raw),20),dtype='i4')
    ix[:4]=0
    for a,b in zip(history(h,ix,SIZES,width,use=False),history(h,ix,SIZES,width),strict=True):
        np.testing.assert_array_equal(a,b)
    print('OK labels, missing evidence, 13 sizes, both scenarios, both market lengths, prior-only schedules')
if __name__=='__main__':
    binary(True)
    synthetic()
