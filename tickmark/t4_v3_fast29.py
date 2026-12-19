"""Expand fixed MARS splines in a single pass without 3-D intermediates."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
from . import t4_timing_models as tm,t4_tech_runtime as runtime,t4_v3_labels as labels
from .t4_research_ten_hooks import temporary

GOAL='Generate the full symmetric hinge basis in the original column and row order. Keep NumPy standardization, Gram, projections, tie rules and solver unchanged.'
PHASES=('backward',)
SOURCE=Path(__file__).with_suffix('.cpp')

def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def library():
    from numpy._core._multiarray_umath import __cpu_features__
    if not __cpu_features__.get('AVX2'):
        raise ValueError('Expected AVX2')
    fn=ct.CDLL(str(binary()[0])).t4_hinges
    p=np.ctypeslib.ndpointer(np.float64,ndim=2,flags='C_CONTIGUOUS, ALIGNED')
    fn.argtypes=[p,ct.c_int,ct.c_int,p]
    fn.restype=ct.c_int
    return fn

@contextmanager
def enable(phase):
    if (phase not in PHASES or tm._spline_design is not runtime.spline
        or tuple(tm.models.KNOTS)!=(-1.5,-.75,0.,.75,1.5)):
        raise ValueError('Revalidate standardization and hinges')
    stats=dict(rows=0,calls=0,fallback=0)
    draw=library()
    ref=tm._spline_design
    def design(basis,x):
        if (type(x) is not np.ndarray or x.dtype!=np.float64 or x.ndim!=2 or not 256<=len(x)<=2000000
             or not x.flags.c_contiguous or not x.flags.aligned or not 1<=x.shape[1]<=26
             or basis.linear_width!=1+x.shape[1] or not np.isfinite(x).all()):
            stats['fallback']+=1
            return ref(basis,x)
        out=np.empty((len(x),1+11*x.shape[1]))
        if draw(x,len(x),x.shape[1],out):
            raise ValueError('Hinge shape')
        stats['rows']+=len(x)
        stats['calls']+=1
        return out
    with temporary(tm,'_spline_design',design):
        yield stats

def test():
    from time import process_time,perf_counter
    binary(True)
    rng=np.random.default_rng(1741)
    with temporary(tm,'_spline_design',runtime.spline),enable('backward') as count:
        for d in (1,4,8,11,14,17,26):
            for n in (20,255,256,333,1024,1025,3761):
                z=rng.normal(size=(n,d))
                z[:10]=np.asarray([-1.5,-.75,0.,-0.,.75,1.5,-1.e-200,1.e-200,-1.e5,1.e5])[:,None]
                b=tm.models._Basis(np.zeros(d),np.ones(d))
                y=runtime.spline(b,z)
                a=tm._spline_design(b,z)
                if a.tobytes()!=y.tobytes() or (a.T@a).tobytes()!=(y.T@y).tobytes():
                    raise ValueError(('Unmatched basis or Gram',d,n,np.count_nonzero(a!=y)))
        z=rng.normal(size=(25600,17))
        b=tm.models._Basis(np.zeros(17),np.ones(17))
        for op in (runtime.spline,tm._spline_design,tm._spline_design,runtime.spline):
            t=perf_counter()
            c=process_time()
            for _ in range(10):
                out=op(b,z)
                del out
            print(op.__name__,round(perf_counter()-t,3),round(process_time()-c,3))
        print(count)
if __name__=='__main__':
    test()
