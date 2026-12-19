"""Build two exact 16-lane masks per rank partition, including the short final word."""
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
from . import t4_v3_fast96 as previous,t4_v3_fast7 as helper,storage,t4_wide as w
from .t4_research_ten_hooks import temporary

PHASES=('denseforest',)
GOAL='Produce the existing 32-bit split mask directly with two ordered AVX-512 comparisons. Mask only valid rows at the boundary. Reuse the exact saved pivot, 64-bit rotation and criterion order from 96.'
BASE=previous.previous.base.parent.parent
def compose():
    if storage.file_hash(previous.__file__)!='43b90c1b015f7d0e96893528acc1bb67e3aebf88349f2d0a29c5c916e13d837a':
        raise ValueError('Different rotation kernel')
    s=previous.compose().decode()
    a=s.index('    __m256 c = _mm256_set1_ps(cut);',s.index('int rearrange('))
    b=s.index('    return permute(s,n,k,mask);',a)
    loop=r"""
    const __m512 c=_mm512_set1_ps(cut);
    int k=0,pos=0;
    for(;pos+32<=n;pos+=32) {
        uint32_t bits=_mm512_cmp_ps_mask(_mm512_loadu_ps(v+pos),c,_CMP_LE_OQ);
        bits|=uint32_t(_mm512_cmp_ps_mask(_mm512_loadu_ps(v+pos+16),c,_CMP_LE_OQ))<<16;
        mask[pos/32]=bits;
        k+=int(__popcnt(bits));
    }
    if(pos<n){
        const uint32_t actual=(uint32_t(1)<<(n-pos))-1;
        __mmask16 lo=__mmask16(actual);
        uint32_t bits=_mm512_mask_cmp_ps_mask(lo,_mm512_maskz_loadu_ps(lo,v+pos),c,_CMP_LE_OQ);
        if(pos+16<n) {
            __mmask16 hi=__mmask16(actual>>16);
            bits|=uint32_t(_mm512_mask_cmp_ps_mask(hi,_mm512_maskz_loadu_ps(hi,v+pos+16),c,_CMP_LE_OQ))<<16;
        }
        mask[pos/32]=bits;
        k+=int(__popcnt(bits));
    }
"""
    return (s[:a]+loop+s[b:]).encode()

def binary(compile=False):
    with temporary(helper,'compose',compose):
        return BASE.builder(compile)

@lru_cache(maxsize=1)
def library():
    with temporary(helper,'binary',binary):
        out=BASE.loader()
    if out.bmi95()!=1:
        raise ValueError('Missing BMI2')
    return out

@contextmanager
def enable(k,audit=False):
    with temporary(helper,'library',library),helper.enable(k,audit) as counts:
        yield counts

def check():
    from . import t4_v3_fast91 as tests
    binary(True)
    rng=np.random.default_rng(99)
    before,after=previous.library(),library()
    cases=0
    for n in (*range(31,268),255,256,257,383,384,385,511,512,513,1025,4096,65535,65536):
        for mode in range(4):
            x=rng.normal(size=n).astype('f')
            if mode==1:x.sort()
            if mode==2:x=np.round(x,1)
            if mode==3:x=np.arange(n-1,-1,-1,dtype='f')
            cuts=(-5.,-1.,-0.,0.,.03,.125,1.,5.) if mode!=3 else (0,62,63,64,126,127,128,189,n-65,n-64,n-2,n-1)
            for threshold in cuts:
                p=rng.permutation(n).astype('i')
                q=p.copy()
                i=before.t4_partition(p,x,n,threshold)
                j=after.t4_partition(q,x,n,threshold)
                if i<0 or i!=j or p.tobytes()!=q.tobytes():
                    raise ValueError((n,mode,threshold,i,j))
                cases+=1
    w.emit('checked_permutations',partitions=cases)
    with temporary(tests,'binary',binary),temporary(tests,'library',library),temporary(tests,'base',previous):
        tests.check()

if __name__=='__main__':
    check()
