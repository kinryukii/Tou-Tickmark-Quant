"""Reuse the ordered numeric histogram predictor on context views, 8192 rows at a time."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import storage,t4_wide_context as family,t4_v3_fast103 as numeric
from .t4_research_ten_hooks import temporary

PHASES=('context',)
GOAL='Accelerate only context histogram scoring. Use the same ordered double traversal on at most 8192 by 60 numeric cells. Defer missing inputs to the estimator, preserve view selection, weighted training, ridge computation and all actions.'
CHUNK=8192

def binary(compile=False):
    if storage.file_hash(numeric.__file__)!='dfb57f56034b88d404a8bf45ae89e8a646f324bfd7377e4c4159429544749ba1':
        raise ValueError('Recheck numeric traversal')
    return numeric.binary(compile)

@contextmanager
def scoped(counts):
    H=numeric.H
    with numeric.active(counts):
        kernel=H._predict_iterations
        @wraps(kernel)
        def score(self,X,predictors,raw_predictions,is_binned,n_threads):
            out=raw_predictions
            if (not is_binned and type(self) is H and not getattr(self,'_in_fit',False)
                and type(X) is np.ndarray and X.ndim==2 and X.dtype==np.float64
                and CHUNK<len(X) and 1<=X.shape[1]<=60 and self._preprocessor is None
                and type(out) is np.ndarray and out.shape==(len(X),1) and out.dtype==np.float64
                and out.flags.c_contiguous and out.flags.writeable and out.flags.aligned
                and not np.shares_memory(X,out)):
                for pos in range(0,len(X),CHUNK):
                    ix=slice(pos,pos+CHUNK)
                    kernel(self,X[ix],predictors,out[ix],is_binned,n_threads)
                return
            return kernel(self,X,predictors,out,is_binned,n_threads)
        with temporary(H,'_predict_iterations',score):
            yield

@contextmanager
def enable(k):
    if k not in PHASES or family.WIDTH!=26:
        raise ValueError('Unexpected context design')
    binary()
    numeric.library()
    counts={'rows':0,'blocks':0,'fallback':0}
    original=family.predict
    @wraps(original)
    def predict(*a,**kw):
        with scoped(counts):
            return original(*a,**kw)
    with temporary(family,'predict',predict):
        yield counts
