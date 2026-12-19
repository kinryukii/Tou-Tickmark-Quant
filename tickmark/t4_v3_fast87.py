"""Avoid batched Gram, pair projection, product and symmetrization arrays in MARS."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
from . import t4_v3_fast27 as rotations,t4_v3_fast85 as solver,t4_v3_labels as labels
from .t4_research_ten_hooks import temporary

PHASES=('backward',)
GOAL='Evaluate the ordered 2x2 GEMM, symmetrize, and use the checked rotation in one call per greedy step. For exceptional pairs use the original DSYEVD individually. Retain the NumPy full projection, eigenpair order and shared geometry.'
SOURCE=Path(__file__).with_suffix('.cpp')
def binary(compile=False):
    with temporary(labels,'SOURCE',SOURCE):
        return labels.compiler(compile)

@lru_cache(maxsize=1)
def library():
    if labels.storage.file_hash(rotations.SOURCE)!='a1320f90ba4141c3293803f1ff8ef6fba2c5ce0b1284e79c8f205376989cd663':
        raise ValueError('Changed pair solver')
    pair,op=rotations.library()
    _,eigh,gemm,_=solver.library()
    f=ct.CDLL(str(binary()[0])).forward87
    f.restype=ct.c_int
    f.argtypes=[ct.c_void_p]*4+[ct.c_int]*3+[ct.c_void_p]*5
    return f,(gemm,eigh,pair,op)

@contextmanager
def enable(k):
    if k not in PHASES or np.dtype(np.intp).itemsize!=8:
        raise ValueError('Unexpected MARS use')
    f,apis=library()
    target=rotations.sm
    old=target._forward_geometry
    counts=dict(pairs=0,exceptional=0,other=0)
    def calculate(gram,chosen,pairs,inverse):
        n,b=len(chosen),len(pairs)
        if (not 1<=n<=17 or not 6<=b<=65536 or type(gram) is not np.ndarray
            or not 1<=len(gram)<=65536 or gram.shape!=(len(gram),len(gram))
            or gram.dtype!=np.float64 or inverse.dtype!=np.float64 or inverse.shape!=(n,n)
            or chosen.shape!=(n,) or pairs.shape!=(b,2) or pairs.dtype!=np.intp or chosen.dtype!=np.intp
            or not gram.flags.carray or not chosen.flags.carray or not pairs.flags.carray):
            counts['other']+=1
            return old(gram,chosen,pairs,inverse)
        projection=gram[:,chosen]@inverse
        if not projection.flags.carray or projection.shape!=(len(gram),n):
            return old(gram,chosen,pairs,inverse)
        out=np.empty((b*3,2))
        r=f(*apis,len(gram),n,b,gram.ctypes.data,chosen.ctypes.data,pairs.ctypes.data,
            projection.ctypes.data,out.ctypes.data)
        if r<0:
            raise ValueError('Forward pair failure '+str(r))
        counts['pairs']+=b
        counts['exceptional']+=r
        return projection,out[:b],out[b:].reshape(b,2,2)
    with temporary(target,'_forward_geometry',calculate):
        yield counts
