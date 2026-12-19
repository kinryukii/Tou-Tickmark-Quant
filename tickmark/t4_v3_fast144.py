"""Vectorize only the checked numeric threshold-to-bin transform in intraday fits."""
from contextlib import contextmanager
from pathlib import Path
from functools import lru_cache
import ctypes as ct
import numpy as np
import sklearn
from sklearn.ensemble._hist_gradient_boosting import binning
from . import t4_v3_labels as labels
from .t4_research_ten_hooks import temporary

PHASES=('intraday','pilot15')
GOAL='Search the unchanged sklearn double thresholds across sixteen independent values. Preserve equality, missing bin, category fallback and ordered F output. Copy at most one strided input column per call.'
SOURCE=Path(__file__).with_suffix('.cpp')
def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def library():
    f=ct.CDLL(str(binary()[0])).rank144
    arg=lambda kind:np.ctypeslib.ndpointer(dtype=kind,ndim=1,flags='C_CONTIGUOUS, ALIGNED')
    f.argtypes=[ct.c_int,arg('d'),ct.c_int,arg('d'),arg('u1')]
    f.restype=ct.c_int
    return f

@contextmanager
def enable(k):
    if k not in PHASES or sklearn.__version__!='1.9.0':
        raise ValueError('Unexpected numeric mapper')
    original=binning._map_to_bins
    native=library()
    counts=dict(cells=0,columns=0,other=0)
    def apply(X,cuts,categorical,missing,threads,out):
        if (type(X) is np.ndarray and X.ndim==2 and X.dtype==np.float64
            and 4096<=len(X)<=700000 and 1<=X.shape[1]==len(cuts)<=14
            and threads==1 and missing==255 and type(categorical) is np.ndarray
            and categorical.shape==(len(cuts),) and not categorical.any()
            and type(out) is np.ndarray and out.dtype==np.uint8 and out.shape==X.shape
            and out.flags.f_contiguous and out.flags.writeable and not np.shares_memory(X,out)
            and all(type(c) is np.ndarray and c.ndim==1 and c.dtype==np.float64
                    and c.flags.c_contiguous and c.flags.aligned and len(c)<=254 for c in cuts)):
            for j,c in enumerate(cuts):
                if native(len(X),np.require(X[:,j],requirements=('A','C')),len(c),c,out[:,j]):
                    raise ValueError('Unexpected binning thresholds')
            counts['columns']+=len(cuts)
            counts['cells']+=X.size
            return
        counts['other']+=1
        return original(X,cuts,categorical,missing,threads,out)
    with temporary(binning,'_map_to_bins',apply):
        yield counts
