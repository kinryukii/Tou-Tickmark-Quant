"""Compute ordered ambiguity scores in the same call as the approved subset solver."""
import ctypes as ct
from pathlib import Path
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
from . import t4_v3_fast85 as parent,t4_v3_labels as labels
from .t4_research_ten_hooks import temporary

PHASES=('backward',)
GOAL='Use the verified batch solver, then the exact double GEMV and DOT on the same columns. Clamp negative SSE, preserve the first minimum and all subset caches. Retain NumPy handling of ties.'
SOURCE=Path(__file__).with_suffix('.cpp')
def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)
@lru_cache(maxsize=1)
def library():
    solve=parent.library()
    src=next(x['filepath'] for x in parent.threadpoolctl.threadpool_info() if x['internal_api']=='openblas'
             and Path(x['filepath']).parent.name=='numpy.libs')
    blas=ct.CDLL(src)
    lib=ct.CDLL(str(binary()[0]))
    i,p=ct.c_int,ct.c_void_p
    f=lib.select86
    f.argtypes=[p]*8+[i,p,i,i,ct.c_double,p]
    f.restype=i
    test=lib.scores86
    test.argtypes=[p,p,p,i,p,i,i,p,p]
    test.restype=i
    return f,(*solve,blas.scipy_cblas_dgemv64_,blas.scipy_cblas_ddot64_),test

@contextmanager
def enable(k):
    base=parent.pruning.Group.prime_subsets
    if k not in PHASES or base.__module__!=parent.__name__:
        raise ValueError('Need the checked batch solver')
    f,ops,_=library()
    counts=dict(scored=0,ties=0,other=0)
    def score(self,orders):
        geo,state=self.geometry,self.state
        g,c=state.gram,state.cross
        b=len(orders)
        if (not 4<=b<=16 or geo.gram is not g or self.audit is not None
            or type(g) is not np.ndarray or type(c) is not np.ndarray or g.ndim!=2
            or not 0<len(g)==g.shape[1]<=65536 or c.shape!=(len(g),3)
            or g.dtype!=np.float64 or c.dtype!=np.float64 or not g.flags.carray or not c.flags.carray
            or not np.isfinite(state.square)):
            counts['other']+=1
            return base(self,orders)
        keys=list(map(tuple,orders))
        if not geo._inverses.keys().isdisjoint(keys):
            return base(self,orders)
        cols=np.asarray(orders,dtype=np.intp)
        if cols.ndim!=2 or not 4<=cols.shape[1]<=16 or not cols.flags.carray:
            return base(self,orders)
        n=cols.shape[1]
        packed=np.empty((b*(2*n+1),n))
        index=f(*ops,g.ctypes.data,c.ctypes.data,len(g),cols.ctypes.data,b,n,state.square,packed.ctypes.data)
        if index<0:
            raise ValueError('Ordered scoring error '+str(index))
        if index>=16:
            counts['ties']+=1
            return base(self,orders)
        counts['scored']+=b
        u=packed[b:b+b*n].reshape(b,n,n)
        inv=packed[b+b*n:].reshape(b,n,n)
        geo._inverses.update(zip(keys,inv,strict=True))
        geo.spectral.update(zip(keys,zip(packed[:b],u,strict=True),strict=True))
        orders[:]=[orders[index]]
    with temporary(parent.pruning.Group,'prime_subsets',score):
        yield counts
