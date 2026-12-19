"""Use the checked r20 builder unchanged except exact blocked in-place partition and final pass."""
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import ctypes as ct
import numpy as np
from . import t4_tech_r20 as tree,t4_wide_accel as accel,t4_v3 as v,t4_wide as w,storage
from .t4_research_ten_hooks import temporary

GOAL='AVX512 compress and expand only the out-of-place rows. Keep the exact r20 in-place permutation, squared losses, strict target accumulation order and all tree hyperparameters.'
PHASES=tree.PHASES
SOURCE=Path(__file__).with_name('t4_v3_simd.cpp')
OPTIONS=['/arch:AVX512' if x=='/arch:AVX2' else x for x in accel.OPTIONS]
def compose():
    if storage.file_hash(tree.SOURCE)!=tree.SOURCE_HASH:
        raise ValueError('Expected the checked r20 implementation')
    base=tree.SOURCE.read_text(encoding='utf-8')
    section=SOURCE.read_text(encoding='utf-8')
    if base.count('int rearrange(')!=1 or base.count('struct Builder {')!=1:
        raise ValueError('Unknown builder')
    base=base.replace('int rearrange(','int reference(').replace('struct Builder {',section+'\nstruct Builder {')
    base=base.replace('resize((n+31)/32)','resize(n+32)').replace('scratch((n+31)/32)','scratch(n+32)')
    start=base.index('            const float *src=x+size_t(best.col)')
    stop=base.index('            if (j!=k)',start)
    return (base[:start]+'''            float lo,hi;
            scan(best.col,s,n,lo,hi);
            int j=rearrange(s,tmp.data(),n,best.value,masks.data());
'''+base[stop:]).encode('utf-8')

def binary(compile=False):
    from numpy._core._multiarray_umath import __cpu_features__
    if not __cpu_features__.get('AVX512_SKX'):
        raise RuntimeError('Checked CPU required')
    src=compose()
    digest=sha256(src).hexdigest()
    f=v.path('training','perf','source',digest+'.cpp')
    if compile and not f.exists():
        f.parent.mkdir(exist_ok=True,parents=True)
        with f.open('xb') as file:
            file.write(src)
    if storage.file_hash(f)!=digest:
        raise ValueError('Unexpected tree kernel')
    with temporary(accel,'SOURCE',f),temporary(accel,'OPTIONS',OPTIONS):
        folder,key=accel.binary()
        if compile:
            accel.compile_if_needed()
        m=w.verify(folder,key)
    if m['source']!=digest or m['options']!=OPTIONS:
        raise ValueError('Incorrect vector kernel')
    return folder/'wide.dll',m

@lru_cache(maxsize=1)
def library():
    old=tree.load()
    path,m=binary()
    lib=ct.CDLL(str(path))
    for k in ('t4_build','t4_partition'):
        f=getattr(lib,k)
        f.argtypes=getattr(old,k).argtypes
        f.restype=ct.c_int
    return lib

@contextmanager
def enable(k,audit=False):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.tree import _classes
    if k not in PHASES:
        raise ValueError('Wrong worker')
    lib=library()
    stats=dict(trees=0,nodes=0,fallback=0)
    build=tree.factory(_classes.DepthFirstTreeBuilder,lib,stats,audit)
    standard=ExtraTreesRegressor(**tree.reference.EXTRA_TREES).get_params()
    original=tree.fast._fit_extra
    def fit(model,x,y,jobs):
        if (type(model) is not ExtraTreesRegressor or model.get_params()!=standard or jobs!=1
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            return original(model,x,y,jobs)
        with temporary(_classes,'DepthFirstTreeBuilder',build):
            model.fit(np.asfortranarray(x),y)
    with temporary(tree.fast,'_fit_extra',fit):
        yield stats

def check():
    from sklearn.ensemble import ExtraTreesRegressor
    base=tree.load()
    lib=library()
    rng=np.random.default_rng(1741)
    ntest=0
    for n in (1,31,64,129,383,384,385,398,399,400,401,504,777,5001,65535,65536):
        for p in (0,1,.5,.01,.99,.05,.125,.33,.66,.875,.95):
            a=rng.permutation(n).astype('i')
            b=a.copy()
            vals=rng.random(n,dtype='f')
            p=p+1.e-11
            k1=base.t4_partition(a,vals,n,p)
            k2=lib.t4_partition(b,vals,n,p)
            if k1!=k2 or not np.array_equal(a,b):
                raise ValueError((n,p,k1,k2))
            ntest+=1
    with enable('denseforest',audit=True) as counters:
        for n in (396,1317,4096,10192):
            x=rng.standard_normal((n,14),dtype=np.float32)
            x[:,2]=0
            x[:,4:7]=np.round(x[:,4:7])
            y=rng.standard_normal(n)
            tree.fast._fit_extra(ExtraTreesRegressor(**tree.reference.EXTRA_TREES),x,y,1)
    if counters['trees']!=128 or counters['fallback']:
        raise ValueError('Audit did not run')
    w.emit('v3_split_check',compares=ntest,**counters)

if __name__=='__main__':
    binary(True)
    check()
