"""Build four independent numeric feature histograms together at a full training root."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import sklearn
import numpy as np
from sklearn.ensemble._hist_gradient_boosting import grower
from sklearn.ensemble._hist_gradient_boosting.common import HISTOGRAM_DTYPE
from . import t4_v3_labels as labels
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest','candidates','intraday','pilot15')
GOAL='Load each row gradient once for four consecutive features, keep independent sums in original row order, retain constant-Hessian counts and delegate all partitioned, constrained or weighted nodes.'
SOURCE=Path(__file__).with_suffix('.cpp')
def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)
@lru_cache(maxsize=1)
def library():
    if (sklearn.__version__!='1.9.0' or
        HISTOGRAM_DTYPE!=np.dtype([('sum_gradients','<f8'),('sum_hessians','<f8'),('count','<u4')])):
        raise ValueError('Recheck histogram implementation')
    f=ct.CDLL(str(binary()[0])).histogram93
    f.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    f.restype=ct.c_int
    return f

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Wrong family')
    native=library()
    original=grower.HistogramBuilder
    counts=dict(roots=0,cells=0,other=0)
    class Builder:
        def __init__(self,*args,**kwargs):
            self.base=original(*args,**kwargs)
        def __getattr__(self,key):
            return getattr(self.base,key)
        def compute_histograms_brute(self,sample_indices,allowed_features=None):
            b=self.base
            if (b.hessians_are_constant and b.n_bins==256 and allowed_features is None
                and len(sample_indices)==len(b.gradients) and 4096<=len(sample_indices)<=2000000
                and b.n_threads==1 and 1<=b.n_features<=128):
                x=np.asarray(b.X_binned)
                gradient=np.asarray(b.gradients)
                n,d=x.shape
                if (x.dtype==np.uint8 and x.flags.f_contiguous and gradient.shape==(n,)
                     and gradient.dtype==np.float32 and gradient.flags.c_contiguous and gradient.flags.aligned):
                    h=np.empty((d,256),dtype=HISTOGRAM_DTYPE)
                    if native(n,d,x.ctypes.data,gradient.ctypes.data,h.ctypes.data):
                        raise ValueError('Unexpected root layout')
                    counts['roots']+=1
                    counts['cells']+=n*d
                    return h
            counts['other']+=1
            return b.compute_histograms_brute(sample_indices,allowed_features)
    with temporary(grower,'HistogramBuilder',Builder):
        yield counts
