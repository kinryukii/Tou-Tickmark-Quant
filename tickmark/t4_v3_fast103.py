"""Process independent raw numeric HGB inputs in parallel while preserving tree order."""
from contextlib import contextmanager
from functools import lru_cache,wraps
from pathlib import Path
import ctypes as ct
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor as H
from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE as RAW
from . import t4_v3_labels as labels,t4_wide_candidates as family
from .t4_research_ten_hooks import temporary

PHASES=('candidates',)
GOAL='Use eight independent lanes for raw noncategorical HGB prediction on CPU. Preserve exact comparison, baseline, iteration order, float64 accumulation and all original training code.'
SOURCE=Path(__file__).with_suffix('.cpp')
def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def library():
    check=[('value','<f8'),('count','<u4'),('feature_idx','<i8'),('num_threshold','<f8'),
        ('missing_go_to_left','|u1'),('left','<u4'),('right','<u4'),('gain','<f8'),('depth','<u4'),
        ('is_leaf','|u1'),('bin_threshold','|u1'),('is_categorical','|u1'),('bitset_idx','<u4')]
    if sklearn.__version__!='1.9.0' or RAW!=np.dtype(check):
        raise ValueError('Recheck numeric tree storage')
    lib=ct.CDLL(str(binary()[0]))
    f=lib.predict103
    arg=lambda t:np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS, ALIGNED')
    f.argtypes=[ct.c_int,ct.c_int,arg('d'),ct.c_int,arg(np.uintp),arg('i4'),arg('d')]
    f.restype=ct.c_int
    return f

@contextmanager
def active(counts):
    original=H._predict_iterations
    f=library()
    cache={}
    @wraps(original)
    def run(self,X,predictors,raw_predictions,is_binned,n_threads):
        out=raw_predictions
        if (type(self) is H and self.is_categorical_ is None and not getattr(self,'_in_fit',False)
            and self.n_trees_per_iteration_==1 and self._preprocessor is None and not is_binned
            and predictors is self._predictors and 0<len(predictors)<4096
            and type(X) is np.ndarray and X.ndim==2 and X.dtype==np.float64 and 16<=len(X)<=65536
            and 0<X.shape[1]==self.n_features_in_<=4096 and type(out) is np.ndarray
            and out.dtype==np.float64 and out.shape==(len(X),1) and out.flags.c_contiguous
            and out.flags.writeable and out.flags.aligned and np.isfinite(X).all()):
            item=cache.get(self)
            if item is None:
                nodes=[p.nodes for p, in predictors]
                if all(t.dtype==RAW and t.ndim==1 and 0<len(t)<=1024 and t.flags.c_contiguous
                       and not t['is_categorical'].any() and t['depth'].max()<=32 for t in nodes):
                    item=(np.array([t.ctypes.data for t in nodes],dtype=np.uintp),
                          np.array([len(t) for t in nodes],dtype='i4'),nodes)
                    cache[self]=item
            if item is not None:
                rc=f(len(X),X.shape[1],np.require(X,requirements=('C','A')),len(predictors),item[0],item[1],out)
                if rc:
                    raise ValueError('Invalid candidate tree structure '+str(rc))
                counts['blocks']+=1
                counts['rows']+=len(X)
                return
        counts['fallback']+=1
        return original(self,X,predictors,raw_predictions,is_binned,n_threads)
    with temporary(H,'_predict_iterations',run):
        yield

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Wrong family')
    library()
    counts=dict(blocks=0,rows=0,fallback=0)
    original=family.predict
    @wraps(original)
    def predict(*args,**kwargs):
        with active(counts):
            return original(*args,**kwargs)
    with temporary(family,'predict',predict):
        yield counts
