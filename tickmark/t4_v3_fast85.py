"""Batch only the linear algebra for uncached, ambiguous MARS pruning alternatives."""
import ctypes as ct
from pathlib import Path
from functools import lru_cache
from contextlib import contextmanager
import numpy as np
import threadpoolctl
from . import t4_v3_labels as labels,t4_tech_r27 as pruning
from .t4_research_ten_hooks import temporary

SOURCE=Path(__file__).with_suffix('.cpp')
PHASES=('backward',)
GOAL='Use one native call for all uncached ambiguity candidates, original DSYEVD and signed factors. Preserve NumPy order for exact ties, original vector scoring, first minimum and per-level matrix caches.'
def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)
@lru_cache(maxsize=1)
def library():
    sources=[x for x in threadpoolctl.threadpool_info() if x['internal_api']=='openblas'
        and x['version']=='0.3.31.188.0' and Path(x['filepath']).parent.name=='numpy.libs']
    if np.__version__!='2.4.4' or len(sources)!=1 or np.dtype(np.intp).itemsize!=8:
        raise ValueError('Different solver')
    lib=ct.CDLL(sources[0]['filepath'])
    f=ct.CDLL(str(binary()[0])).subsets85
    p=ct.c_void_p
    f.argtypes=[p,p,p,p,ct.c_int,p,ct.c_int,ct.c_int,p]
    f.restype=ct.c_int
    return f,lib.scipy_dsyevd_64_,lib.scipy_cblas_dgemm64_,pruning.kernel()

@contextmanager
def enable(k):
    if k not in PHASES:
        raise ValueError('Unapproved target')
    counts=dict(fused=0,ties=0,fallback=0)
    f,eigh,gemm,factors=library()
    original=pruning.Group.prime_subsets
    def prime(self,orders):
        state,geo=self.state,self.geometry
        g=state.gram
        b=len(orders)
        if (not 4<=b<=16 or self.audit is not None or geo.gram is not g or type(g) is not np.ndarray
            or g.ndim!=2 or not 0<len(g)==g.shape[1]<=65536 or g.dtype!=np.float64
            or not g.flags.c_contiguous or not g.flags.aligned):
            counts['fallback']+=1
            return original(self,orders)
        keys=list(map(tuple,orders))
        if any(key in geo._inverses for key in keys):
            return original(self,orders)
        cols=np.asarray(orders,dtype=np.intp)
        if (cols.ndim!=2 or not 4<=cols.shape[1]<=16 or not cols.flags.c_contiguous or not cols.flags.aligned):
            return original(self,orders)
        n=cols.shape[1]
        packed=np.empty((2*b*n+b,n))
        result=f(eigh,gemm,factors,g.ctypes.data,len(g),cols.ctypes.data,b,n,packed.ctypes.data)
        if result<0:
            raise ValueError('Subset solver error '+str(result))
        e=packed[:b]
        u=packed[b:b+b*n].reshape(b,n,n)
        if result:
            inv=pruning.factors(e,u)
            counts['ties']+=b
        else:
            inv=packed[b+b*n:].reshape(b,n,n)
            counts['fused']+=b
        geo._inverses.update(zip(keys,inv,strict=True))
        geo.spectral.update(zip(keys,zip(e,u,strict=True),strict=True))
        rhs=state.cross[cols,2]
        coef=(inv@rhs[:,:,None])[:,:,0]
        sse=state.square-np.vecdot(rhs,coef)
        if np.isfinite(sse).all():
            sse[sse<=0.]=0.
            orders[:]=[orders[int(sse.argmin())]]
    with temporary(pruning.Group,'prime_subsets',prime):
        yield counts
