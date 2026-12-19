"""Use the original LAPACK two-row rotation directly for non-degenerate forward pairs."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
import threadpoolctl
from . import t4_v3_labels as labels,t4_v3_fast8 as parent,t4_sector_models as sm
from .t4_research_ten_hooks import temporary

GOAL='Fuse the calls for the order-two forward MARS candidates using the same loaded DLAEV2 and sort. Defer small offdiagonal, nonfinite or rescaled inputs to the installed lower-triangle solver. Keep every wider Gram solve and candidate order.'
PHASES=('backward',)
SOURCE=Path(__file__).with_suffix('.cpp')
def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)
@lru_cache(maxsize=1)
def library():
    if np.__version__!='2.4.4':
        raise ValueError('Different NumPy')
    candidates=[x for x in threadpoolctl.threadpool_info() if x['internal_api']=='openblas'
        and x['version']=='0.3.31.188.0' and Path(x['filepath']).parent.name=='numpy.libs']
    if len(candidates)!=1:
        raise ValueError('Different LAPACK')
    op=ct.CDLL(candidates[0]['filepath']).scipy_dlaev2_64_
    lib=ct.CDLL(str(binary()[0]))
    f=lib.pair_eigh
    f.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
    f.restype=ct.c_int
    return f,op

@contextmanager
def enable(k,*,audit=False):
    if k not in PHASES:
        raise ValueError('Wrong phase')
    f,op=library()
    base=sm.np.linalg.eigh
    stats=dict(pairs=0,rotations=0,fallback=0)
    def solve(a):
        if (type(a) is np.ndarray and a.ndim==3 and a.shape[1:]==(2,2) and a.dtype==np.float64
                and a.flags.c_contiguous and a.flags.aligned and 8<=len(a)<=65536):
            e=np.empty((len(a),2))
            u=np.empty_like(a)
            m=f(op,len(a),a.ctypes.data,e.ctypes.data,u.ctypes.data)
            if m>=0:
                if audit:
                    ref=base(a)
                    if e.tobytes()!=ref[0].tobytes() or u.tobytes()!=ref[1].tobytes():
                        raise ArithmeticError('Nonidentical rotation')
                stats['pairs']+=len(a)
                stats['rotations']+=m
                return e,u
            if m!=-1:
                raise ValueError('Invalid rotation arguments')
            stats['fallback']+=1
        return base(a)
    with temporary(sm,'np',parent.proxy(solve)):
        yield stats

def test():
    binary(True)
    rng=np.random.default_rng(1741)
    with enable('backward',audit=True) as hits:
        for k in range(120):
            a=rng.standard_normal((3000,2,2))
            if k%2==0:
                a=a@a.swapaxes(1,2)
            if k%3==0:
                a=np.round(a,2)
            if k%5==0:
                a[:,1,1]=a[:,0,0]
            if k%7==0:
                a[:,1,1]=-a[:,0,0]
            if k%11==0:
                a[:,1,0]=0.
            a*=10.**(k%81-40)
            sm.np.linalg.eigh(a)
        a[:,1,0]=1.e-130
        sm.np.linalg.eigh(a)
        if not hits['rotations'] or not hits['fallback']:
            raise ValueError('Did not exercise both paths')
        print(hits)
if __name__=='__main__':
    test()
