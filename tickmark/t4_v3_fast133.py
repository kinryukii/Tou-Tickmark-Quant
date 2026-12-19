"""Build the selected columns of the paired spline directly from the standardized double array."""
from contextlib import contextmanager
from functools import lru_cache
import ctypes as ct
import numpy as np
from . import (t4_sector_models as m,t4_v3_fast7 as compiler,t4_v3_fast9 as original,
               t4_wide_accel as accel,storage)
from .t4_research_ten_hooks import temporary

PHASES=('paired',)
GOAL='Avoid the temporary term grids and feature gathers in the checked 26-column paired model. Reuse the fixed hinge encoder on standardized doubles, and copy a leading linear layout directly. Retain the same BLAS multiplication.'
def compose():
    if storage.file_hash(original.SOURCE)!='650a616a697ede8d5587b7277dfe7805fb83c9e74cc70e09f0f2d93b9b128dd9':
        raise ValueError('Expected checked hinge encoder')
    s=original.SOURCE.read_text(encoding='utf-8')
    header=s.index('int encode_terms')
    knots=s.index('    constexpr double knots')
    s=s[:header]+"""int projected(const double* x,int n,int p,const int64_t* terms,int m,double* out) noexcept {
    if(!x||!terms||!out||n<1||n>2000000||p<1||p>64||m<1||m>128||terms[0]!=0)return -1;
"""+s[knots:]
    a=s.index('        if (cols[a]')
    b=s.index('        sign[j]',a)
    s=s[:a]+s[b:]
    a=s.index('        if(rows[i]')
    b=s.index('        out[0]',a)
    s=s[:a]+'        const double *r=x+size_t(i)*p;\n'+s[b:]
    # Float max instructions may keep a negative zero when both operands
    # compare equal. The original NumPy maximum explicitly returns positive zero.
    s='#include <cstring>\n'+s.replace('if (v<=0.) v=0.;',
        'uint64_t bits; std::memcpy(&bits,&v,8); if(bits>>63) bits=0; std::memcpy(&v,&bits,8);')
    return s.replace('double v=(double(r[col[j]])-mean[a])/scale[a];',
        'double v=r[a]; if(!std::isfinite(v)) return 1;').encode()

def binary(compile=False):
    with temporary(compiler,'OPTIONS',accel.OPTIONS),temporary(compiler,'compose',compose):
        return compiler.binary(compile)

@lru_cache(maxsize=1)
def library():
    f=ct.CDLL(str(binary()[0])).projected
    p,i=ct.c_void_p,ct.c_int
    f.argtypes=[p,i,i,p,i,p]
    f.restype=i
    return f

@contextmanager
def enable(k):
    if k not in PHASES or tuple(m.KNOTS)!=(-1.5,-.75,0.,.75,1.5):
        raise ValueError('Unexpected target model')
    f=library()
    ref=m._Basis.selected
    counts=dict(linear=0,knots=0,other=0)
    direct=np.arange(27,dtype=np.int64)
    def selected(b,z,ids):
        if (type(z) is np.ndarray and z.ndim==2 and z.dtype==np.float64 and z.flags.c_contiguous
            and z.flags.aligned and 16<=len(z)<=2000000 and z.shape[1]==26 and b.linear_width==27
            and type(ids) is np.ndarray and ids.dtype==np.int64 and ids.ndim==1 and len(ids)<=128
            and len(ids)>0 and ids[0]==0 and ids.flags.c_contiguous and ids.flags.aligned):
            out=np.empty((len(z),len(ids)))
            if len(ids)==27 and np.array_equal(ids,direct):
                out[:,0]=1.
                out[:,1:]=z
                counts['linear']+=len(z)
                return out
            r=f(z.ctypes.data,len(z),26,ids.ctypes.data,len(ids),out.ctypes.data)
            if not r:
                counts['knots']+=len(z)
                return out
        counts['other']+=1
        return ref(b,z,ids)
    with temporary(m._Basis,'selected',selected):
        yield counts
