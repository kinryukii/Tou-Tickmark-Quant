"""Retain the checked r20 tree semantics; optimize the extrema and winning partition."""
from contextlib import contextmanager
from functools import lru_cache
from time import perf_counter,process_time
import numpy as np
from . import t4_v3_fast7 as helper,t4_tech_r20 as tree,t4_wide_accel as accel,storage,t4_wide as w
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest')
GOAL='Use four independent AVX2 extrema accumulators. For long nodes use the same verified bit-mask permutation instead of an unpredictable last-column swap loop; retain the r20 scalar short path.'

def compose():
    if storage.file_hash(tree.SOURCE)!=tree.SOURCE_HASH:
        raise ValueError('Wrong tree source')
    s=tree.SOURCE.read_text(encoding='utf-8')
    old='''        int i=0;
        for (; i+8<=n; i+=8) {'''
    new='''        int i=0;
        if(n>=128) {
            __m256 a1=a,b1=b,a2=a,b2=b,a3=a,b3=b;
            for(;i+32<=n;i+=32) {
                const __m256i *p=reinterpret_cast<const __m256i*>(s+i);
                __m256 u=_mm256_i32gather_ps(src,_mm256_loadu_si256(p),4);
                __m256 r=_mm256_i32gather_ps(src,_mm256_loadu_si256(p+1),4);
                __m256 v=_mm256_i32gather_ps(src,_mm256_loadu_si256(p+2),4);
                __m256 z=_mm256_i32gather_ps(src,_mm256_loadu_si256(p+3),4);
                float *m=tmp.data()+i;
                _mm256_storeu_ps(m,u);_mm256_storeu_ps(m+8,r);
                _mm256_storeu_ps(m+16,v);_mm256_storeu_ps(m+24,z);
                a=_mm256_min_ps(a,u); b=_mm256_max_ps(b,u);
                a1=_mm256_min_ps(a1,r); b1=_mm256_max_ps(b1,r);
                a2=_mm256_min_ps(a2,v); b2=_mm256_max_ps(b2,v);
                a3=_mm256_min_ps(a3,z); b3=_mm256_max_ps(b3,z);
            }
            a=_mm256_min_ps(_mm256_min_ps(a,a1),_mm256_min_ps(a2,a3));
            b=_mm256_max_ps(_mm256_max_ps(b,b1),_mm256_max_ps(b2,b3));
        }
        for (; i+8<=n; i+=8) {'''
    if s.count(old)!=1:
        raise ValueError('Unknown gather implementation')
    s=s.replace(old,new)
    s=s.replace('if (last!=best.col) {','''if (last!=best.col && n>=384) {
            float lo,hi;
            scan(best.col,s,n,lo,hi);
            if(rearrange(s,tmp.data(),n,best.value,masks.data())!=k) throw 3;
        } else if (last!=best.col) {''')
    return s.encode()

builder=helper.binary
loader=helper.library.__wrapped__
def binary(compile=False):
    with temporary(helper,'OPTIONS',accel.OPTIONS),temporary(helper,'compose',compose):
        return builder(compile)

@lru_cache(maxsize=1)
def library():
    with temporary(helper,'binary',binary):
        return loader()

@contextmanager
def enable(k,audit=False):
    with temporary(helper,'library',library),helper.enable(k,audit) as stats:
        yield stats

def synthetic():
    from sklearn.tree import _tree
    base=tree.load()
    candidate=library()
    rng=np.random.default_rng(1741)
    trials=[]
    for n in (64,129,383,384,385,3800,32768,65536):
        x=rng.standard_normal((14,n)).astype('f')
        x[0]=rng.choice([2.,7.],n)
        x[1]=np.arange(n)%355
        x[2]=354-x[1]
        x[4]=20
        y=(x[8].astype('d')+.4*x[6]+rng.normal(size=n)).astype('d')
        trials.append((x.ravel(),y,n))
    def evaluate(lib):
        states=[]
        t=perf_counter()
        start=process_time()
        for x,y,n in trials:
            for seed in (1,716,1433,254813,8723,514,88135,729,4817,511,7615,164,415,12428,9498,81617):
                nodes=np.zeros(127,dtype=_tree.NODE_DTYPE)
                values=np.zeros(127,'d')
                depth=np.zeros(1,'i')
                used=lib.t4_build(x,y,n,14,seed,nodes,values,depth)
                if not 1<=used<=127:
                    raise ValueError('Unexpected tree size')
                states.append((nodes[:used].tobytes(),values[:used].tobytes(),int(depth[0])))
        return states,perf_counter()-t,process_time()-start
    ref=None
    for lib in [base,candidate,candidate,base]:
        items,wall,cpu=evaluate(lib)
        if ref is None:
            ref=items
        if items!=ref:
            raise ValueError('Different synthetic tree')
        w.emit('tree_audit',fast=lib is candidate,trees=len(items),elapsed=wall,cpu=cpu)

if __name__=='__main__':
    binary(True)
    synthetic()
