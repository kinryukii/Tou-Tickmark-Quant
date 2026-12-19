"""Project eligible rows from the local-window model in bounded blocks."""
from contextlib import contextmanager
import numpy as np
from . import t4_v3_fast89 as opt,t4_windowed_models as win
from .t4_research_ten_hooks import temporary

PHASES=('window',)
GOAL='Apply the verified four-term projector to the already filtered window blocks. Bound the reused identity index by the existing block size and keep NumPy coefficient products and scoring decisions unchanged.'

def binary(compile=False):
    if opt.storage.file_hash(opt.__file__)!='e0cd52729685cfcef15bb836d0ed2fce7021fe1bf889a4a7d6be6c59e75724ce':
        raise ValueError('Changed projection implementation')
    return opt.binary(compile)

@contextmanager
def enable(k,audit=False):
    from numpy._core._multiarray_umath import __cpu_features__
    if (k not in PHASES or tuple(win.models.KNOTS)!=(-1.5,-.75,0.,.75,1.5) or not __cpu_features__.get('AVX2')
        or opt.storage.file_hash(opt.base.__file__)!='64c054fba24fbe328294d37fe6970ca37cbbf5ab4228c33ae166c9f62ee90269'):
        raise ValueError('Changed basis parameters')
    binary()
    f=opt.library()
    predict=win.timing._Head.predict
    ids=np.arange(win._BLOCK_ROWS,dtype=np.int64)
    counts=dict(rows=0,other=0)
    def score(head,x):
        if type(x) is np.ndarray and x.ndim==2 and 0<len(x)<=len(ids):
            d=opt.project(f,x,ids[:len(x)],head)
            if d is not None:
                v=d@head.term.coefficients
                if audit and v.tobytes()!=predict(head,x).tobytes():
                    raise ValueError('Changed window prediction')
                counts['rows']+=len(x)
                return v
        counts['other']+=1
        return predict(head,x)
    with temporary(win.timing._Head,'predict',score):
        yield counts
