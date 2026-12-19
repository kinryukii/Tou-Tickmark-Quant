"""Vectorize the approved clamped cubic implementation by groups of four."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
from . import t4_v3_fast111 as base,storage
from .t4_research_ten_hooks import temporary

PHASES=('smooth',)
GOAL='Evaluate four clamped cubic recurrences together. Use the registered uniform knot intervals, unchanged recurrence order, original scalar tail, exact float64 design and existing ridge solver.'
SOURCE=Path(__file__).with_suffix('.cpp')

def binary(compile=False):
    if storage.file_hash(base.__file__)!='17c5d794bd37b9985c9fced041984527433671660a1c25a897e238765a583b41':
        raise ValueError('Changed scalar projector')
    with temporary(base.labels,'SOURCE',SOURCE):
        return base.labels.compiler(compile)

@lru_cache(maxsize=1)
def library():
    f=ct.CDLL(str(binary()[0])).cubic114
    arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS, ALIGNED')
    f.argtypes=[arr,ct.c_int,arr]
    f.restype=ct.c_int
    return f

@contextmanager
def enable(k):
    from numpy._core._multiarray_umath import __cpu_features__
    if k not in PHASES or not __cpu_features__.get('AVX2'):
        raise ValueError('Check vector support')
    vector,scalar=library(),base.library()
    def grouped(z,n,result):
        if not 0<n<=262144 or z.size!=n or result.size!=8*n:
            raise ValueError('Invalid cubic block')
        whole=n//4*4
        if whole:
            rc=vector(z,whole,result)
            if rc:return rc
        if whole<n:
            return scalar(z.reshape(-1)[whole:],n-whole,result.reshape(-1)[8*whole:])
        return 0
    with temporary(base,'library',lambda:grouped),base.enable(k) as counts:
        yield counts
