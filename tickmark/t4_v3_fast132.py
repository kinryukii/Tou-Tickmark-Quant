"""Reuse the checked one-pass expansion of positive/negative spline pairs for paired moments."""
from contextlib import contextmanager
import numpy as np
from . import t4_sector_models as paired,t4_tech_r24 as basis,storage
from .t4_research_ten_hooks import temporary

PHASES=('paired',)
GOAL='Materialize the existing five-knot double precision spline design directly into the matrix passed to the weighted Gram product. Skip temporary shift and hinge arrays. Keep signed zeros and row-major BLAS operands.'
def binary(compile=False):
    if (storage.file_hash(basis.__file__)!='f9236f7510b2dd5e53fca20fbe5b9cba30660f22638c810f7ef7aaed06fd2761' or
        storage.file_hash(paired.__file__)!='fbcfb09749f5744540defefd1bf8900839be3b3ca8851bc9505c40b01c10f920'):
        raise ValueError('Changed basis or matrix convention')
    basis.kernel()
    with temporary(basis.accel,'SOURCE',basis.SOURCE):
        root,key=basis.accel.binary()
    return root/'wide.dll',basis.accel.w.verify(root,key)

@contextmanager
def enable(k):
    if k not in PHASES or not np.array_equal(paired.KNOTS,basis.KNOTS):
        raise ValueError('Wrong target or knots')
    binary()
    original=paired._Basis.full
    counts=dict(rows=0,fallback=0)
    def other(b,z):
        counts['fallback']+=len(z)
        counts['rows']-=len(z)
        return original(b,z)
    def expand(b,z):
        counts['rows']+=len(z)
        return basis.expand(b,z,other)
    with temporary(paired._Basis,'full',expand):
        yield counts
