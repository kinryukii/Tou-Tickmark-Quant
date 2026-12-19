"""Collapse the two-element rotation, masked division, and addition in forward MARS."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import CodeType,FunctionType
import ctypes as ct
import numpy as np
from . import t4_sector_models as sm,t4_v3_labels as labels,storage
from .t4_research_ten_hooks import temporary

PHASES=('backward',)
GOAL='Fuse the forward pair gain using the installed two-row GEMV second-term FMA. Keep model code, pair order, ranking, cutoffs and all pruning calls from the verified reference.'
SOURCE=Path(__file__).with_suffix('.cpp')

def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def library():
    f=ct.CDLL(str(binary()[0])).gain88
    i,p=ct.c_int,ct.c_void_p
    f.argtypes=[i,i,p,p,p,p,ct.c_double,p]
    f.restype=i
    return f

def scorer(counts):
    kernel=library()
    def gain(r,p,e,u,tol):
        n=len(p)
        if (6<=n<=65536 and r.dtype==e.dtype==u.dtype==np.float64 and p.dtype==np.intp
                and p.shape==(n,2) and e.shape==(n,2) and u.shape==(n,2,2)
                and r.ndim==1 and 0<len(r)<=65536 and r.flags.carray and p.flags.carray
                and e.flags.carray and u.flags.carray):
            out=np.empty(n)
            if kernel(n,len(r),r.ctypes.data,p.ctypes.data,e.ctypes.data,u.ctypes.data,tol,out.ctypes.data)==0:
                counts['pairs']+=n
                return out
        counts['other']+=1
        z=(u.swapaxes(1,2)@r[p,None]).squeeze(-1)
        return np.divide(np.square(z),e,out=np.zeros_like(e),where=e>tol).sum(axis=1)
    return gain

def specialize(base,fn):
    # Only substitute the numerical expression, never fork the selection algorithm.
    # Sole source is one immutable, hash-pinned repository function, no dynamic inputs.
    from hashlib import sha256
    source=Path(sm.__file__).read_bytes()
    if sha256(source).hexdigest()!='fbcfb09749f5744540defefd1bf8900839be3b3ca8851bc9505c40b01c10f920':
        raise ValueError('Reference must be verified before specialization')
    text=source.decode('utf-8').replace('\r\n','\n')
    whole=text[text.index('def _mars('):text.index('def _ridge(')]
    if base.__name__!='_mars' or base.__code__.co_filename!=sm.__file__:
        raise ValueError('Different MARS binding')
    start=whole.index('        rotated =')
    end=whole.index('        pick =',start)
    text=whole[:start]+'        gain = _gain88(residual,pairs,eigen,eigenvectors,state.gram[0,0]*1e-10)\n'+whole[end:]
    unit=compile(text,'<T4 gain88>','exec')
    code,=[v for v in unit.co_consts if type(v) is CodeType and v.co_name=='_mars']
    f=FunctionType(code,dict(vars(sm),_gain88=fn),base.__name__,base.__defaults__)
    f.__kwdefaults__=base.__kwdefaults__
    return f

@contextmanager
def enable(k):
    from numpy._core._multiarray_umath import __cpu_features__
    import threadpoolctl
    libs=[x for x in threadpoolctl.threadpool_info() if x['internal_api']=='openblas'
          and x['version']=='0.3.31.188.0' and Path(x['filepath']).parent.name=='numpy.libs']
    if (k not in PHASES or np.__version__!='2.4.4' or np.dtype(np.intp).itemsize!=8
        or not __cpu_features__.get('FMA3') or len(libs)!=1):
        raise ValueError('Different GEMV backend')
    counts=dict(pairs=0,other=0)
    with temporary(sm,'_mars',specialize(sm._mars,scorer(counts))):
        yield counts
