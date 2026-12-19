"""Call the installed NumPy solver on one selected Gram, with an exact singular fallback."""
import ctypes as ct
from pathlib import Path
from functools import lru_cache
from contextlib import contextmanager
import numpy as np
import threadpoolctl
from . import t4_v3_labels as labels,t4_tech_geometry as geo,t4_tech_r21 as prior
from .t4_research_ten_hooks import temporary

SOURCE=Path(__file__).with_suffix('.cpp')
PHASES=('backward',)
GOAL='Fuse one selected Gram gather, same lower DSYEVD and full positive inverse into one native call. Preserve eigenpairs and fall back to original signed inverse whenever rank or ties require it.'
def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)
@lru_cache(maxsize=1)
def library():
    sources=[x for x in threadpoolctl.threadpool_info() if x['internal_api']=='openblas'
        and x['version']=='0.3.31.188.0' and Path(x['filepath']).parent.name=='numpy.libs']
    if np.__version__!='2.4.4' or len(sources)!=1 or np.dtype(np.intp).itemsize!=8:
        raise ValueError('Expected verified NumPy BLAS layout')
    lapack=ct.CDLL(sources[0]['filepath'])
    f=ct.CDLL(str(binary()[0])).inverse84
    p=ct.c_void_p
    f.argtypes=[p,p,p,ct.c_int,p,ct.c_int,p]
    f.restype=ct.c_int
    return f,lapack.scipy_dsyevd_64_,lapack.scipy_cblas_dgemm64_

@contextmanager
def enable(k):
    if k not in PHASES or geo.inverse is not prior.inverse:
        raise ValueError('Expected the original positive spectrum solver')
    counts=dict(fused=0,signed=0,other=0)
    f,eigh,gemm=library()
    original=geo.Geometry.inverse
    def inverse(self,order):
        key=tuple(order)
        result=self._inverses.get(key)
        if result is not None:
            return result
        g=self.gram
        n=len(key)
        if (not 3<=n<=17 or type(g) is not np.ndarray or g.ndim!=2 or not 0<len(g)==g.shape[1]<=65536
            or g.dtype!=np.float64 or not g.flags.c_contiguous or not g.flags.aligned):
            counts['other']+=1
            return original(self,order)
        cols=np.require(order,dtype=np.intp,requirements=('C','A'))
        if cols.shape!=(n,):
            return original(self,order)
        raw=np.empty((2*n+1,n))
        code=f(eigh,gemm,g.ctypes.data,len(g),cols.ctypes.data,n,raw.ctypes.data)
        if code<0:
            raise ValueError('Incompatible selected Gram '+str(code))
        e,u=raw[0],raw[1:n+1]
        if code==0:
            counts['fused']+=1
            result=raw[n+1:]
        else:
            counts['signed']+=1
            result=geo.inverse(e,u)
        self._inverses[key]=result
        self.spectral[key]=(e,u)
        return result
    with temporary(geo.Geometry,'inverse',inverse):
        yield counts
