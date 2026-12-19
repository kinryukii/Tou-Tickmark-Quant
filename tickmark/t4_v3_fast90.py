"""Prove well-separated pruning decisions using the same three NumPy BLAS operations."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
import threadpoolctl
from . import t4_v3_fast25 as previous,t4_v3_labels as labels,storage
from .t4_research_ten_hooks import temporary

PHASES=('backward',)
GOAL='On well-conditioned screens only, compute the exact diagonal, beta and increase via the installed GEMV. Prove uniqueness under a wider numerical envelope. Keep the complete original path for cached, tied, near-singular and ambiguous states.'
SOURCE=Path(__file__).with_suffix('.cpp')

def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def library():
    libs=[x for x in threadpoolctl.threadpool_info() if x['internal_api']=='openblas'
        and x['version']=='0.3.31.188.0' and Path(x['filepath']).parent.name=='numpy.libs']
    if len(libs)!=1 or np.__version__!='2.4.4' or np.dtype(np.intp).itemsize!=8:
        raise ValueError('Verify current BLAS and row layout')
    f=ct.CDLL(str(binary()[0])).proof90
    p,i=ct.c_void_p,ct.c_int
    f.argtypes=[p,p,p,i,p,i,p,ct.c_double,p]
    f.restype=i
    return f,ct.CDLL(libs[0]['filepath']).scipy_cblas_dgemv64_

def screen(f,gemv,e,u,c,key,square,trace=None):
    n=len(key)
    if (not 3<=n<=17 or c.ndim!=2 or not 1<=len(c)<=65536 or c.shape[1]!=3
        or e.shape!=(n,) or u.shape!=(n,n) or not (c.dtype==e.dtype==u.dtype==np.float64)
        or not (c.flags.carray and u.flags.carray and e.flags.carray)):
        return 0
    if trace is not None and (trace.shape!=(3,n) or trace.dtype!=np.float64 or not trace.flags.carray):
        raise ValueError('Invalid reference buffer')
    cols=np.asarray(key,dtype=np.intp)
    if cols.shape!=(n,) or not cols.flags.carray:
        return 0
    winner=f(gemv,e.ctypes.data,u.ctypes.data,n,c.ctypes.data,len(c),cols.ctypes.data,
             square,None if trace is None else trace.ctypes.data)
    if winner<0 or winner>=n:
        raise ValueError('Invalid pruning input')
    return winner

@contextmanager
def enable(k,audit=False):
    old=previous.tm._prune_mars
    if (k not in PHASES or old.__module__!=previous.__name__ or
        storage.file_hash(previous.__file__)!='c64e4d1308dff6c54070c5036b5c80ea03612e75f25c4a6da973a621507a770b'):
        raise ValueError('Expected the verified pruning screen')
    f,gemv=library()
    count=dict(unique=0,other=0)
    def prune(state,active,*,geometry=None,screens=None):
        n=len(active)
        if (3<=n<=17 and screens is not None and type(geometry) is previous.geo.Geometry
            and geometry.gram is state.gram):
            key=tuple(active)
            pair=geometry.spectral.get(key)
            if pair is not None and key not in screens:
                e,u=pair
                if e[0]>1.e-7*e[-1]:
                    j=screen(f,gemv,e,u,state.cross,key,state.square)
                    if j:
                        count['unique']+=1
                        result=active[:j]+active[j+1:]
                        if audit and result!=old(state,active,geometry=geometry,screens=screens):
                            raise ValueError('Changed deletion')
                        return result
        count['other']+=1
        return old(state,active,geometry=geometry,screens=screens)
    with temporary(previous.tm,'_prune_mars',prune):
        yield count
