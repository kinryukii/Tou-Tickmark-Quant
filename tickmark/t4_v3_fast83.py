"""Fuse the symmetric residual lookup with the checked two-row rotation used in step 27."""
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
import ctypes as ct
import numpy as np
from . import (t4_v3_fast7 as compiler,t4_v3_fast27 as reference,t4_wide_accel as acceleration,
               t4_sector_models as model)
from .t4_research_ten_hooks import temporary

PHASES=('backward',)
GOAL='Keep NumPy BLAS projections and subtraction order. Fuse 2x2 Gram lookup, residual symmetrization and the checked LAPACK rotation. Skip allocations of four temporary batched squares.'
def compose():
    if sha256(reference.SOURCE.read_bytes()).hexdigest()!='a1320f90ba4141c3293803f1ff8ef6fba2c5ce0b1284e79c8f205376989cd663':
        raise ValueError('Rotation reference must be rechecked')
    s=reference.SOURCE.read_text(encoding='utf-8')
    src='double x=a[0],y=a[2],z=a[3];'
    head='int n,const double *a'
    if s.count(src)!=1 or s.count(head)!=1:
        raise ValueError('Expected fixed order two input')
    return s.replace(head,'int n,int width,const double *gram,const long long *pairs,const double *a').replace(src,'''
        auto j=pairs[i*2],k=pairs[i*2+1];
        if (j<0 || k<0 || j>=width || k>=width) return -2;
        double x=gram[j*width+j]-a[0];
        double z=gram[k*width+k]-a[3];
        double y=((gram[k*width+j]-a[2])+(gram[j*width+k]-a[1]))*0.5;''').encode()
def binary(compile=False):
    with temporary(compiler,'OPTIONS',acceleration.OPTIONS),temporary(compiler,'compose',compose):
        return compiler.binary(compile)
@lru_cache(maxsize=1)
def library():
    op=reference.library()[1]
    f=ct.CDLL(str(binary()[0])).pair_eigh
    arg=lambda t:np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS,ALIGNED')
    f.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,arg('d'),arg(np.intp),arg('d'),arg('d'),arg('d')]
    f.restype=ct.c_int
    return f,op

@contextmanager
def enable(k):
    if k not in PHASES or np.dtype(np.intp).itemsize!=8:
        raise ValueError('Expected backward worker on x64')
    f,op=library()
    old=model._forward_geometry
    counts=dict(fused=0,rotations=0,small=0,fallback=0)
    def geometry(gram,chosen,pairs,inverse):
        if (len(pairs)<8 or gram.ndim!=2 or gram.shape[0]!=gram.shape[1] or len(gram)>100000
            or gram.dtype!=np.float64 or not gram.flags.c_contiguous or not gram.flags.aligned
            or pairs.shape!=(len(pairs),2) or pairs.dtype!=np.intp or not pairs.flags.c_contiguous
            or not pairs.flags.aligned or len(pairs)>65536):
            counts['small']+=1
            return old(gram,chosen,pairs,inverse)
        projection=gram[:,chosen]@inverse
        product=projection[pairs]@gram[chosen[None,:,None],pairs[:,None,:]]
        eigen=np.empty((len(pairs),2))
        vectors=np.empty_like(product)
        status=f(op,len(pairs),len(gram),gram,pairs,product,eigen,vectors)
        if status>=0:
            counts['fused']+=len(pairs)
            counts['rotations']+=status
            return projection,eigen,vectors
        if status!=-1:
            raise ValueError('Invalid order-two rotation')
        counts['fallback']+=1
        return old(gram,chosen,pairs,inverse)
    with temporary(model,'_forward_geometry',geometry):
        yield counts
