"""Run the verified eight-lane numeric predictor on intraday GBDT only."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_v3_fast103 as numeric,t4_wide_two as two,storage
from .t4_research_ten_hooks import temporary

PHASES=('intraday','pilot15')
GOAL='Keep the original ridge input and the same matrix of ready rows. Split only the raw histogram tree traversal into independent runs of up to 65536 rows. Preserve intercept, leaf order, prediction precision, first trigger, and missing windows.'
def binary(compile=False):
    if storage.file_hash(numeric.__file__)!='dfb57f56034b88d404a8bf45ae89e8a646f324bfd7377e4c4159429544749ba1':
        raise ValueError('Revalidate tree traversal')
    return numeric.binary(compile)

@contextmanager
def apply(counts):
    H=numeric.H
    with numeric.active(counts):
        block=H._predict_iterations
        @wraps(block)
        def bounded(self,X,predictors,raw_predictions,is_binned,n_threads):
            out=raw_predictions
            if (type(self) is H and not is_binned and not getattr(self,'_in_fit',False)
                and type(X) is np.ndarray and X.ndim==2 and X.dtype==np.float64
                and 65536<len(X)<=192*2*two.b.WIDTH and X.shape[1] in (5,14)
                and type(out) is np.ndarray and out.dtype==np.float64 and out.shape==(len(X),1)
                and out.flags.c_contiguous and out.flags.writeable and out.flags.aligned):
                counts['split']+=1
                for pos in range(0,len(X),65536):
                    part=slice(pos,pos+65536)
                    block(self,X[part],predictors,out[part],is_binned,n_threads)
                return
            return block(self,X,predictors,out,is_binned,n_threads)
        with temporary(H,'_predict_iterations',bounded):
            yield

@contextmanager
def enable(k):
    if k not in PHASES or storage.file_hash(two.__file__)!='521c8701875a12276a278e83caf63c143e204e64af799f7c5746bd0d07aeff23':
        raise ValueError('Recheck forecast entry')
    binary()
    numeric.library()
    counts=dict(rows=0,blocks=0,fallback=0,split=0)
    old=two.predict
    @wraps(old)
    def forecast(*args,**kwargs):
        with apply(counts):
            return old(*args,**kwargs)
    with temporary(two,'predict',forecast):
        yield counts
