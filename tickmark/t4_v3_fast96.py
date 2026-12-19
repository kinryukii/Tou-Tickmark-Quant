"""Scan complete left/right words without edge checks on each individual tree swap."""
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
from . import t4_v3_fast95 as previous,t4_v3_fast7 as helper,storage,t4_wide as w
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest')
GOAL='Use a uniform branch for complete mask words on opposite sides of the split. Retain the checked rotation of the boundary element, exact criterion order, and original scalar fallback.'
ORIGINAL=previous.compose

def compose():
    if storage.file_hash(previous.__file__)!='be834e881ba3a18fc645e3235acb980a85de2599bbaad146dbaa173ef3c54b08':
        raise ValueError('Different reference tree')
    s=ORIGINAL().decode()
    pos=s.index('    for (;;) {',s.index('    uint64_t lo=~word(a)'))
    inner=r"""
    // Word b can end in zeros from the final partial mask. No row beyond n is set.
    while ((a+1)*64<=k && b*64>k) {
        while (lo && hi) {
            unsigned long first,last;
            _BitScanForward64(&first,lo);
            _BitScanReverse64(&last,hi);
            lo&=lo-1;
            hi=_bzhi_u64(hi,last);
            int i=64*a+int(first),j=64*b+int(last);
            int take=s[j];
            s[place]=s[i];s[i]=take;place=j;
        }
        if(!lo && (a+1)*64<k)lo=~word(++a);
        else if(!lo)break;
        if(!hi && b*64>k)hi=word(--b);
    }
"""
    return (s[:pos]+inner+s[pos:]).encode()

def binary(compile=False):
    with temporary(previous,'compose',compose):
        return previous.binary(compile)

@lru_cache(maxsize=1)
def library():
    with temporary(helper,'binary',binary):
        out=previous.base.parent.parent.loader()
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
    rng=np.random.default_rng(96)
    before,after=previous.library(),library()
    cases=0
    for n in (*range(60,205),255,256,257,383,384,385,511,512,513,1025,4096,65535,65536):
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
