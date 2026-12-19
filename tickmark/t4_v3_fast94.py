"""Exact gradient histograms on the current smaller child of a numeric split."""
from contextlib import contextmanager
from functools import lru_cache
import ctypes as ct
import numpy as np
from . import t4_v3_fast93 as root,t4_v3_fast7 as compiler,t4_wide_accel as accel,storage
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest')
GOAL='Reuse ordered gradients and four-column accumulation for a partitioned child only. Preserve the exact sample permutation, typed gradients and zero Hessian fields. The larger child continues to use sklearn subtraction.'
def compose():
    if storage.file_hash(root.SOURCE)!='ad2f2bee57a1796075cde3772a592265bcd959053434bcd8b3e5b02d0041da59':
        raise ValueError('Expected current histogram source')
    text=root.SOURCE.read_text(encoding='utf8')
    text=text.replace('build(int n,','build(int stride,const uint32_t* ix,int n,').replace('bins[j*n+i]','bins[j*stride+ix[i]]')
    return (text[:text.index('extern "C"')]+"""
extern "C" __declspec(dllexport) int children94(int n,int d,int size,const uint8_t* bins,const float* grad,
                                                  float* order,const uint32_t* ix,Hist* out) {
    if(!bins||!grad||!out||!order||!ix||size<1||size>=n||d<1||d>128||n>2000000)return -1;
    for(int i=0;i<size;++i){
        if(ix[i]>=n)return -2;
        order[i]=grad[ix[i]];
    }
    for(;d>=4;d-=4,bins+=4*n,out+=1024)build<4>(n,ix,size,bins,order,out);
    if(d>=2){build<2>(n,ix,size,bins,order,out);bins+=2*n;out+=512;d-=2;}
    if(d==1)build<1>(n,ix,size,bins,order,out);
    return 0;
}
""").encode()
def binary(compile=False):
    with temporary(compiler,'OPTIONS',accel.OPTIONS),temporary(compiler,'compose',compose):
        return compiler.binary(compile)
@lru_cache(maxsize=1)
def library():
    root.library()
    f=ct.CDLL(str(binary()[0])).children94
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
    f.restype=ct.c_int
    return f

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Wrong family')
    native=library()
    counts=dict(children=0,cells=0,fallback=0)
    original=root.grower.HistogramBuilder
    class Builder:
        def __init__(self,*args,**kw):
            self.base=original(*args,**kw)
        def __getattr__(self,key):
            return getattr(self.base,key)
        def compute_histograms_brute(self,sample_indices,allowed_features=None):
            b=self.base
            size=len(sample_indices)
            if (2048<=size<len(b.gradients)<=2000000 and b.hessians_are_constant and b.n_bins==256
                    and allowed_features is None and b.n_threads==1 and 1<=b.n_features<=128):
                x,g,order,indices=map(np.asarray,(b.X_binned,b.gradients,b.ordered_gradients,sample_indices))
                n,d=x.shape
                if (x.dtype==np.uint8 and x.flags.f_contiguous and g.dtype==order.dtype==np.float32
                    and indices.dtype==np.uint32 and g.shape==order.shape==(n,) and indices.shape==(size,)
                    and order.flags.writeable and all(a.flags.c_contiguous and a.flags.aligned for a in (g,order,indices))):
                    h=np.empty((d,256),dtype=root.HISTOGRAM_DTYPE)
                    if native(n,d,size,x.ctypes.data,g.ctypes.data,order.ctypes.data,indices.ctypes.data,h.ctypes.data):
                        raise ValueError('Wrong child permutation')
                    counts['children']+=1
                    counts['cells']+=size*d
                    return h
            counts['fallback']+=1
            return b.compute_histograms_brute(sample_indices,allowed_features)
    with temporary(root.grower,'HistogramBuilder',Builder):
        yield counts
