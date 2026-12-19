"""Let the checked term projector read eligible rows directly in local-window scoring."""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from . import t4_v3_fast126 as window,storage
from .t4_research_ten_hooks import temporary

PHASES=('window',)
GOAL='Pass the immutable input matrix and the original eligible indices directly to the verified local-window term projector. Avoid rereading all 26 input features before selecting terms. Preserve original block boundaries, eligibility masks, schedules, thresholds and NumPy coefficient products.'

def binary(compile=False):
    if (storage.file_hash(window.__file__)!='3406df823ad2138f53fe15f5ceda26955f4b3031aa4520ff4db62f1fc7460da7'
        or storage.file_hash(window.win.__file__)!='e5ca72a889b80438fd1ff2bce2918b1c637bbd0291160f7fe406568a60329a82'):
        raise ValueError('Recheck exact window row accesses')
    return window.binary(compile)

class Grid(np.ndarray):
    def reshape(self,*args,**kwargs):
        x=self.view(np.ndarray).reshape(*args,**kwargs)
        if (x.ndim==2 and x.shape[1]==26 and x.dtype==np.float32 and
            0<len(x)<=2000000 and x.flags.carray):
            return window.opt.base.Index(x)
        return x

@contextmanager
def enable(k,audit=False):
    from numpy._core._multiarray_umath import __cpu_features__
    win=window.win
    if (k not in PHASES or tuple(win.models.KNOTS)!=(-1.5,-.75,0.,.75,1.5)
        or not __cpu_features__.get('AVX2')
        or storage.file_hash(window.opt.base.__file__)!='64c054fba24fbe328294d37fe6970ca37cbbf5ab4228c33ae166c9f62ee90269'):
        raise ValueError('Recheck feature index and term convention')
    binary()
    f=window.opt.library()
    original=win._signals
    predict=win.timing._Head.predict
    current=win.timing._grid
    counts=dict(rows=0,other=0)
    def grid(block):
        g=current(block)
        if type(g) is np.ndarray and g.ndim==3 and g.dtype==np.float32 and g.shape[-1]==26:
            return g.view(Grid)
        return g
    def score(head,data):
        if type(data) is tuple:
            x,rows=data
            design=window.opt.project(f,x,rows,head)
            if design is not None:
                values=design@head.term.coefficients
                if audit and values.tobytes()!=predict(head,x[rows]).tobytes():
                    raise ValueError('Changed eligible block')
                counts['rows']+=len(rows)
                return values
            data=x[rows]
        counts['other']+=1
        return predict(head,data)
    @wraps(original)
    def signals(*args,**kwargs):
        with temporary(win.timing,'_grid',grid),temporary(win.timing._Head,'predict',score):
            return original(*args,**kwargs)
    with temporary(win,'_signals',signals):
        yield counts
