"""Small symmetric eigen problems within the registered MARS. No change of driver or tolerance."""
from contextlib import contextmanager,ExitStack
from types import ModuleType, SimpleNamespace
import numpy as np
from numpy.linalg import _umath_linalg as lu
from . import (t4_sector_models as sm,t4_tech_geometry as geo,t4_tech_r27 as grouped,t4_timing_models as tm)
from .t4_research_ten_hooks import temporary

GOAL='Use the same lower DSYEVD gufunc directly for small real Gram submatrices, reuse exact repeated eigenpairs within one maturity boundary, and slice remaining MARS pairs instead of general deletion.'
PHASES=('backward',)

def drop(a,k,axis=None):
    if axis==0 and type(k) is int and 0<=k<len(a) and a.ndim==2:
        return np.concatenate((a[:k],a[k+1:]))
    return np.delete(a,k,axis=axis)

def proxy(eigh):
    sub=ModuleType('numpy.linalg')
    sub.__dict__.update(vars(np.linalg))
    sub.eigh=eigh
    root=ModuleType('numpy')
    root.__dict__.update(vars(np))
    root.linalg=sub
    root.delete=drop
    return root

@contextmanager
def enable(k):
    if k not in PHASES or np.__version__!='2.4.4':
        raise ValueError('Different MARS representation')
    count=dict(calls=0,reuse=0,other=0)
    # Exact bytes include both triangle values and order. Eigensystems never depend on a response.
    cache={}
    def eigen(a):
        if type(a) is not np.ndarray or a.dtype!=np.float64 or a.ndim<2 or a.shape[-2]!=a.shape[-1]:
            count['other']+=1
            return np.linalg.eigh(a)
        count['calls']+=1
        if a.ndim!=2 or a.shape[0]>17:
            return lu.eigh_lo(a)
        key=a.tobytes()
        if key in cache:
            count['reuse']+=1
            return cache[key]
        result=lu.eigh_lo(a)
        if len(cache)<1400:
            cache[key]=result
        return result
    base=tm._fit_level
    def fit(*args,**kwargs):
        cache.clear()
        try:
            with np.errstate(invalid='raise'):
                return base(*args,**kwargs)
        finally:
            cache.clear()
    numerical=proxy(eigen)
    with ExitStack() as stack:
        for target in (sm,geo,grouped):
            stack.enter_context(temporary(target,'np',numerical))
        stack.enter_context(temporary(tm,'_fit_level',fit))
        yield count
