"""Double the bit mask scan width while preserving both ends of the exact tree partition."""
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
from . import t4_v3_fast30 as base,t4_v3_fast7 as helper,t4_wide as w,storage
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest')
GOAL='Use two adjacent 32-bit masks together for the exact left/right permutation already in use. Clear the high bit with BMI2 and advance two words per refill. Keep the scalar small partition, left sums, root cache, and threshold comparisons unchanged.'
ORIGINAL=base.compose
def compose():
    if storage.file_hash(base.__file__)!='d6f5d1036d0ebfd1af8ad823cfa2c8b9bcedeb5254d75d133976ebc938584271':
        raise ValueError('Different tree source')
    s=ORIGINAL().decode()
    a=s.index('    int place = k, a = 0, b = (n-1)/32;')
    b=s.index('    if (place != k) s[place] = saved;',a)
    body=r"""
    auto word=[&](int p) -> uint64_t {
        // The final half-word can be the last valid uint32 in the scratch array.
        if (64*p+32 >= n) return uint64_t(mask[2*p]);
        uint64_t bits;
        std::memcpy(&bits,mask+2*p,8);
        return bits;
    };
    int place=k,a=0,b=(n-1)/64;
    uint64_t lo=~word(a),hi=word(b);
    for (;;) {
        while(!lo && (a+1)*64<k)lo=~word(++a);
        if(!lo)break;
        unsigned long first,last;
        _BitScanForward64(&first,lo);
        int i=64*a+int(first);
        if(i>=k)break;
        lo&=lo-1;
        while(!hi && b*64>k)hi=word(--b);
        if(!_BitScanReverse64(&last,hi))return -1;
        int j=64*b+int(last);
        if(j<k || j>=n)return -1;
        hi=_bzhi_u64(hi,last);
        int take=j==k?saved:s[j];
        s[place]=s[i];
        s[i]=take;
        place=j;
    }
"""
    check=r"""
extern "C" __declspec(dllexport) int bmi95() {
    int flags[4];
    __cpuidex(flags,7,0);
    return (flags[1]>>8)&1;
}
"""
    return (s[:a]+body+s[b:]+check).encode()

def binary(compile=False):
    with temporary(base,'compose',compose):
        return base.binary(compile)

@lru_cache(maxsize=1)
def library():
    with temporary(helper,'binary',binary):
        lib=base.parent.parent.loader()
    if lib.bmi95()!=1:
        raise ValueError('BMI2 is required')
    return lib

@contextmanager
def enable(k,audit=False):
    with temporary(helper,'library',library),helper.enable(k,audit) as stats:
        yield stats

def check():
    from . import t4_v3_fast91 as tests
    binary(True)
    rng=np.random.default_rng(9595)
    before,after=base.library(),library()
    cases=0
    for n in (*range(60,260),319,320,321,383,384,385,1025,65535,65536):
        for mode in range(3):
            v=rng.normal(size=n).astype('f')
            if mode==1:v.sort()
            if mode==2:v=np.round(v,1)
            for threshold in (-5.,-1.,-0.,0.,.02,.125,1.,5.):
                s=rng.permutation(n).astype('i')
                t=s.copy()
                i=before.t4_partition(s,v,n,threshold)
                j=after.t4_partition(t,v,n,threshold)
                if i<0 or i!=j or s.tobytes()!=t.tobytes():
                    raise ValueError((n,mode,threshold,i,j))
                cases+=1
    w.emit('checked_permutations',partitions=cases)
    with temporary(tests,'binary',binary),temporary(tests,'library',library):
        tests.check()

if __name__=='__main__':
    check()
