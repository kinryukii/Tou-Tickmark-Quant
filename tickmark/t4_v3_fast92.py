"""Decode the split mask in bytes, then move bad rows in the original two-ended traversal order."""
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
from . import t4_v3_fast30 as base,t4_v3_fast7 as helper,t4_v3_fast91 as oracle,t4_wide as w
from .t4_research_ten_hooks import temporary

PHASES=('denseforest','forest')
GOAL='Use an eight-bit lookup for moderately balanced, long partitions. Preserve every order within the two children, including saved pivot rotation. Scratch 128 KiB per builder thread.'
DECODE=r"""
struct Decoded {
    alignas(16) uint16_t values[256][8]{};
    Decoded() {
        for(unsigned int code=0;code<256;++code) {
            int k=0;
            for(int bit=0;bit<8;++bit)
                if(code&(1u<<bit))values[code][k++]=uint16_t(bit);
        }
    }
};
const Decoded offsets;
thread_local uint16_t wrong[65536+16];
inline int decode8(uint16_t* dest,int base,unsigned int bits) {
    const __m128i low=_mm_load_si128(reinterpret_cast<const __m128i*>(offsets.values[bits]));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dest),_mm_add_epi16(low,_mm_set1_epi16(short(base))));
    return __popcnt(bits);
}
inline int decoded_partition(int* s,int n,int k,const uint32_t* mask) {
    const unsigned char *bytes=reinterpret_cast<const unsigned char*>(mask);
    int d=0,mid=k>>3;
    for(int i=0;i<mid;++i)
        d+=decode8(wrong+d,8*i,255^bytes[i]);
    const unsigned int left=(1u<<(k&7))-1;
    d+=decode8(wrong+d,mid*8,(255^bytes[mid])&left);
    int r=d;
    r+=decode8(wrong+r,mid*8,bytes[mid]&~left);
    for(int j=mid+1;j<(n+7)/8;++j)
        r+=decode8(wrong+r,8*j,bytes[j]);
    if(r!=2*d)return -1;
    int saved=s[k],place=k;
    for(int i=0;i<d;++i) {
        int a=wrong[i],b=wrong[r-i-1];
        int take=b==k?saved:s[b];
        s[place]=s[a];
        s[a]=take;
        place=b;
    }
    if(place!=k)s[place]=saved;
    const int head=s[k];
    std::memmove(s+k,s+k+1,sizeof(int)*(n-k-1));
    s[n-1]=head;
    return k;
}
"""
PARENT=base.compose
def compose():
    s=PARENT().decode()
    tag='static inline int permute(int *s,int n,int k,uint32_t *mask){'
    if s.count(tag)!=1:
        raise ValueError('Unexpected split source')
    return s.replace(tag,DECODE+tag+'''
    if(n>=256 && n<=65536 && 9*k>=n && 9*(n-k)>=n)
        return decoded_partition(s,n,k,mask);
''').encode()
def binary(compile=False):
    with temporary(base,'compose',compose):
        return base.binary(compile)
@lru_cache(maxsize=1)
def library():
    with temporary(helper,'binary',binary):
        return base.parent.parent.loader()
@contextmanager
def enable(k,audit=False):
    with temporary(helper,'library',library),helper.enable(k,audit) as stats:
        yield stats

def check():
    binary(True)
    rng=np.random.default_rng(1112)
    count=0
    a,b=base.library(),library()
    for size in (*range(249,345),511,512,513,1531,3767,16384,65534,65535,65536):
        for q in (0.,.1,.125,.21,.36,.44,.5,.67,.8,.88,.9,1.):
            for mode in (0,1,2):
                values=rng.random(size,dtype='f')
                if mode:
                    values.sort()
                    if mode==2:values=values[::-1].copy()
                u=rng.permutation(size).astype('i4')
                z=u.copy()
                j=a.t4_partition(u,values,size,q)
                k=b.t4_partition(z,values,size,q)
                if j<0 or j!=k or not np.array_equal(u,z):raise ValueError((size,q,mode,j,k))
                count+=1
    w.emit('checked_permutations',partitions=count)
    with temporary(oracle,'binary',binary),temporary(oracle,'library',library):
        oracle.check()
if __name__=='__main__':
    check()
