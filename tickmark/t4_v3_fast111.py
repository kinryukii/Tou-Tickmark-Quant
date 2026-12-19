"""Compute the frozen cubic GAM features in bounded dense blocks."""
import ctypes as ct
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import t4_research_models as tab,t4_v3_labels as labels
from .t4_research_ten_hooks import temporary

PHASES=('smooth',)
GOAL='Use the clamped cubic recurrence on the registered seven knots. Place only four nonzero coefficients per feature, preserving the omitted final basis and all BLAS matrix shapes.'
SOURCE=Path(__file__).with_suffix('.cpp')

def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def library():
    f=ct.CDLL(str(binary()[0])).cubic111
    arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS, ALIGNED')
    f.argtypes=[arr,ct.c_int,arr]
    f.restype=ct.c_int
    return f

@contextmanager
def enable(k):
    if k not in PHASES or tuple(tab.SPLINE_KNOTS)!=(-3,-2,-1,0,1,2,3) or tab.SPLINE_DEGREE!=3:
        raise ValueError('Different spline design')
    old=tab._Features.__call__
    f=library()
    counts=dict(blocks=0,features=0,other=0)
    def project(mapping,x):
        if (mapping.kind!='gam' or type(x) is not np.ndarray or x.ndim!=2 or not len(x)
            or x.dtype not in (np.float32,np.float64) or not 1<=x.shape[1]<=128
            or type(mapping.mean) is not np.ndarray or type(mapping.scale) is not np.ndarray
            or mapping.mean.shape!=mapping.scale.shape or mapping.mean.shape!=(x.shape[1],)
            or mapping.mean.dtype!=np.float64 or mapping.scale.dtype!=np.float64):
            counts['other']+=1
            return old(mapping,x)
        result=np.empty((len(x),8*x.shape[1]))
        for lo in range(0,len(x),1024):
            z=np.ascontiguousarray((x[lo:lo+1024]-mapping.mean)/mapping.scale)
            status=f(z,z.size,result[lo:lo+len(z)])
            if status==1:
                del result
                return old(mapping,x)
            if status:
                raise ValueError('Cubic input dimensions')
            counts['blocks']+=1
            counts['features']+=z.size
        return result
    with temporary(tab._Features,'__call__',project):
        yield counts
