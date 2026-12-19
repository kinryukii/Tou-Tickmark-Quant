"""Use the existing exact child histogram kernel on two-stage intraday fits."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import storage,t4_v3_fast93 as root,t4_v3_fast94 as child
from .t4_research_ten_hooks import temporary

PHASES=('intraday',)
GOAL='Dispatch the existing ordered-gradient child kernel from the installed numeric root builder, only on large five- and fourteen-column intraday fits. Keep the same split partition and the parent subtraction.'
def binary(compile=False):
    if (storage.file_hash(child.__file__)!='7c967cd857ed5b0459e54f0c185deefb9eda5edab459c665399e1c4b732b91be' or
        storage.file_hash(root.__file__)!='8007a2f2ae000845a95f433035702db5cade131e96bd1818aba5b73e1eba664f'):
        raise ValueError('Revalidate the matching histogram pair')
    return child.binary(compile)

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Expected intraday')
    binary()
    native=child.library()
    owner=root.grower.HistogramBuilder
    old=owner.compute_histograms_brute
    counts=dict(cells=0,children=0)
    if getattr(old,'__module__',None)!=root.__name__:
        yield counts
        return

    @wraps(old)
    def dispatch(self,sample_indices,allowed_features=None):
        size=len(sample_indices)
        b=self.base
        # sklearn creates one builder per tree. Only the first invocation can assume
        # the original gradient buffer. A manually reused builder may have stale order.
        if size==len(b.gradients) and getattr(self,'_t4_child_visited',False):
            return b.compute_histograms_brute(sample_indices,allowed_features)
        if size!=len(b.gradients):
            self._t4_child_visited=True
        if (b.n_features in (5,14) and 4096<=size<len(b.gradients)<=700000
            and b.hessians_are_constant and b.n_bins==256 and b.n_threads==1 and allowed_features is None):
            x=np.asarray(b.X_binned)
            g=np.asarray(b.gradients)
            dst=np.asarray(b.ordered_gradients)
            ix=np.asarray(sample_indices)
            n,d=x.shape
            if (x.dtype==np.uint8 and x.flags.f_contiguous and d==b.n_features and ix.dtype==np.uint32
                and g.dtype==dst.dtype==np.float32 and g.shape==dst.shape==(n,) and ix.shape==(size,)
                and dst.flags.writeable and all(t.flags.c_contiguous and t.flags.aligned for t in (g,dst,ix))):
                h=np.empty((d,256),dtype=root.HISTOGRAM_DTYPE)
                if native(n,d,size,x.ctypes.data,g.ctypes.data,dst.ctypes.data,ix.ctypes.data,h.ctypes.data):
                    raise ValueError('Unexpected sample identity')
                counts['children']+=1
                counts['cells']+=size*d
                return h
        return old(self,sample_indices,allowed_features)

    with temporary(owner,'compute_histograms_brute',dispatch):
        yield counts
