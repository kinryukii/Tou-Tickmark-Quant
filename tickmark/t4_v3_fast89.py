"""Project four selected terms at once without materializing repeated feature views."""
from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import t4_v3_fast9 as base,t4_v3_labels as labels,storage
from .t4_research_ten_hooks import temporary

GOAL='Predecode per-term standardization, gather 4 indices, use exact vector float64 subtract and division, and separately specialize linear terms. Reuse the verified row selection adapter with raw pointers only on checked arrays. Do not change the final NumPy matrix multiplication.'
PHASES=('backward',)
SOURCE=Path(__file__).with_suffix('.cpp')

def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def library():
    op=ct.CDLL(str(binary()[0])).projected89
    p,i=ct.c_void_p,ct.c_int
    op.restype=i
    op.argtypes=[p,i,p,i,p,p,p,i,p,i,p]
    return op

def project(f,x,rows,head):
    b=head.basis
    loc,sd=b.location,b.scale
    chosen=head.term.columns
    p=len(head.columns)
    if (type(x) is not np.ndarray or x.ndim!=2 or x.shape[1]!=26 or x.dtype!=np.float32
        or type(rows) is not np.ndarray or rows.ndim!=1 or rows.dtype!=np.int64
        or type(chosen) is not np.ndarray or chosen.ndim!=1 or chosen.dtype!=np.int64
        or type(loc) is not np.ndarray or type(sd) is not np.ndarray or loc.shape!=sd.shape or loc.shape!=(p,)
        or loc.dtype!=np.float64 or sd.dtype!=np.float64 or not (x.flags.carray and rows.flags.carray
        and chosen.flags.carray and loc.flags.carray and sd.flags.carray)
        or not (1<=p<=26 and 1<=len(chosen)<=128 and 0<len(rows)<=len(x)<=2000000)):
        return
    cols=base.feature_ids(head.columns)
    if cols.shape!=(p,) or not cols.flags.carray or cols.dtype!=np.int64:
        return
    result=np.empty((len(rows),len(chosen)))
    status=f(x.ctypes.data,len(x),rows.ctypes.data,len(rows),cols.ctypes.data,loc.ctypes.data,
        sd.ctypes.data,p,chosen.ctypes.data,len(chosen),result.ctypes.data)
    if status==0:return result

@contextmanager
def enable(k,audit=False):
    from numpy._core._multiarray_umath import __cpu_features__
    tm=base.tm
    if (k not in PHASES or tuple(tm.models.KNOTS)!=(-1.5,-.75,0.,.75,1.5) or not __cpu_features__.get('AVX2')
        or storage.file_hash(base.__file__)!='64c054fba24fbe328294d37fe6970ca37cbbf5ab4228c33ae166c9f62ee90269'):
        raise ValueError('Recheck backward term mapping')
    predict=tm._Head.predict
    original=tm._decisions
    counts=dict(rows=0,other=0)
    f=library()
    def decisions(x,*args,**kwargs):
        if (type(x) is np.ndarray and x.dtype==np.float32 and x.ndim==2 and x.shape[1]==26
            and 0<len(x)<=2000000 and x.flags.carray):
            x=base.Index(x)
        return original(x,*args,**kwargs)
    def score(head,data):
        if type(data) is tuple:
            x,rows=data
            d=project(f,x,rows,head)
            if d is not None:
                v=d@head.term.coefficients
                if audit and v.tobytes()!=predict(head,x[rows]).tobytes():
                    raise ValueError('Changed backward prediction')
                counts['rows']+=len(rows)
                return v
            data=x[rows]
        counts['other']+=1
        return predict(head,data)
    with temporary(tm,'_decisions',decisions),temporary(tm._Head,'predict',score):
        yield counts
