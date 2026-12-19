"""Fuse row selection and the existing MARS term projection. Keep the original BLAS dot."""
from pathlib import Path
from contextlib import contextmanager
from functools import lru_cache
import ctypes as ct
import numpy as np
from . import t4_timing_models as tm,t4_v3_labels as labels
from .t4_research_ten_hooks import temporary

GOAL='Remove repeated x[rows] and per-term arrays in backward decisions. Write ordinary C-order float64 design of the same fitted columns, same FP operations and same final BLAS operation.'
PHASES=('backward',)
SOURCE=Path(__file__).with_suffix('.cpp')

def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def library():
    lib=ct.CDLL(str(binary()[0]))
    i=ct.c_int
    arr=lambda dtype:np.ctypeslib.ndpointer(dtype,flags='C_CONTIGUOUS, ALIGNED')
    d=arr('d')
    ids=arr('i8')
    lib.encode_terms.argtypes=[arr('f'),i,i,ids,i,ids,d,d,i,ids,i,d]
    lib.encode_terms.restype=i
    return lib.encode_terms

@lru_cache(maxsize=32)
def feature_ids(cols):
    return np.array(cols,dtype=np.int64)

class Index:
    __slots__=('x',)
    def __init__(self,x):
        self.x=x
    def __len__(self):
        return len(self.x)
    def __getitem__(self,which):
        if type(which) is np.ndarray and which.ndim==1 and which.dtype==np.int64:
            return self.x,np.ascontiguousarray(which)
        return self.x[which]

@contextmanager
def enable(k,audit=False):
    if k not in PHASES or tuple(tm.models.KNOTS)!=(-1.5,-.75,0.,.75,1.5):
        raise ValueError('Different backward features')
    callback=library()
    predict=tm._Head.predict
    old=tm._decisions
    count=dict(encoded=0,rows=0,other=0)
    def decisions(x,*args,**kwargs):
        if x.ndim==2 and x.dtype==np.float32 and len(x)<=2000000 and x.shape[1]==26:
            x=Index(np.ascontiguousarray(x))
        return old(x,*args,**kwargs)
    def score(self,view):
        if type(view) is not tuple:
            count['other']+=1
            return predict(self,view)
        x,rows=view
        terms=self.term
        basis=self.basis
        cols=feature_ids(self.columns)
        indices=np.ascontiguousarray(terms.columns,dtype=np.int64)
        out=np.empty((len(rows),len(indices)))
        status=callback(x,len(x),x.shape[1],rows,len(rows),cols,basis.location,basis.scale,len(cols),
                        indices,len(indices),out)
        if status:
            raise ValueError('Unexpected terms '+str(status))
        y=out@terms.coefficients
        count['encoded']+=1
        count['rows']+=len(rows)
        if audit and y.tobytes()!=predict(self,x[rows]).tobytes():
            raise ValueError('Different score')
        return y
    with temporary(tm,'_decisions',decisions),temporary(tm._Head,'predict',score):
        yield count

def check():
    from . import t4_tech_runtime as runtime,t4_sector_models as sm
    rng=np.random.default_rng(1741)
    with temporary(tm._Head,'predict',runtime.predict),enable('backward',True) as stats:
        for n in (5,96,112,1000,7000):
            x=rng.standard_normal((n,26),dtype='f')
            for arm in tm._ARMS:
                p=len(arm.features)
                for m in (1,7,17):
                    basis=sm._Basis(rng.standard_normal(p),rng.uniform(.001,1,p))
                    cols=np.r_[0,rng.integers(1,11*p+1,size=m-1)]
                    model=tm._Head(basis,sm._Terms(cols,rng.normal(size=m)),arm.features)
                    model.predict(Index(x)[np.arange(n)])
        print(stats)
if __name__=='__main__':
    binary(True)
    check()
