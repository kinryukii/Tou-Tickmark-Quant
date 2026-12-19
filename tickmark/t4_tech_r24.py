"""Directly fill the original double-precision C-order spline design, including signed zeros."""
import ctypes as ct
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import t4_timing_models as timing,t4_tech_runtime as old,t4_wide_accel as accel
from .t4_research_ten_hooks import temporary

PHASES=('window','backward')
PURPOSE='One-pass five-knot expansion into the input of the same BLAS operation. No offsets or hinge arrays.'
SOURCE=Path(__file__).with_suffix('.cpp')
SOURCE_HASH='464417e3814059d0f31c725d9fa3c504b710e1e816b7a18fd7172b5d1c9fc3f5'
BINARY_HASH='0fa4675407071f9e05da4c4fac6144fd2f278db98387ea0cdab7f236a23f295b'
KNOTS=np.asarray(timing.models.KNOTS,dtype=np.float64)


@lru_cache(maxsize=1)
def kernel():
    from numpy._core._multiarray_umath import __cpu_features__
    if not __cpu_features__.get('AVX2') or accel.storage.file_hash(SOURCE)!=SOURCE_HASH:
        raise ValueError('Revalidate the AVX2 spline implementation')
    with temporary(accel,'SOURCE',SOURCE):
        folder,key=accel.binary()
    receipt=accel.w.verify(folder,key)
    if receipt.get('source')!=SOURCE_HASH or receipt['files']['wide.dll']!=BINARY_HASH:
        raise ValueError('Spline implementation changed')
    func=ct.CDLL(str(folder/'wide.dll')).t4_basis
    arg=lambda n,flags:np.ctypeslib.ndpointer(np.float64,ndim=n,flags=flags)
    func.argtypes=[arg(2,'ALIGNED'),ct.c_int,ct.c_int,ct.c_int,arg(1,'C_CONTIGUOUS, ALIGNED'),
                   arg(2,'C_CONTIGUOUS, ALIGNED, WRITEABLE')]
    func.restype=ct.c_int
    return func


def expand(basis,z,original):
    if (type(z) is not np.ndarray or z.dtype!=np.float64 or z.ndim!=2 or not z.flags.aligned
        or not (z.flags.c_contiguous or z.flags.f_contiguous) or not 1<=len(z)<=16777216
        or not 1<=z.shape[1]<=2048 or KNOTS.shape!=(5,) or basis.linear_width!=1+z.shape[1]):
        return original(basis,z)
    n,m=z.shape
    result=np.empty((n,1+11*m),dtype=np.float64)
    status=kernel()(z,n,m,int(not z.flags.c_contiguous),KNOTS,result)
    if status==1:
        del result
        return original(basis,z)
    if status:
        raise ValueError('Unexpected spline dimensions')
    return result


@contextmanager
def enabled(use):
    if not use:
        yield
        return
    previous=timing._spline_design
    if previous is not old.spline and previous.__module__!=timing.__name__:
        raise ValueError('Unregistered basis expansion')
    if not np.array_equal(KNOTS,timing.models.KNOTS):
        raise ValueError('Changed knot locations')
    def fill(basis,z):
        return expand(basis,z,previous)
    with temporary(timing,'_spline_design',fill):
        yield


if __name__=='__main__':
    if accel.storage.file_hash(SOURCE)!=SOURCE_HASH:
        raise ValueError('Revalidate source')
    with temporary(accel,'SOURCE',SOURCE):
        accel.compile_if_needed()
    kernel()
