"""Fused root and winning-feature masks on the prior verified exact split permutation."""
from contextlib import contextmanager
from functools import lru_cache
from . import t4_v3_fast23 as parent,t4_v3_fast7 as helper,t4_wide_accel as accel
from .t4_research_ten_hooks import temporary
PHASES=('denseforest','forest')
GOAL='Against #22 and #23, compute the winning feature mask directly and share root extrema only after exact full-column equality. Preserve signed-zero handling, original scan order on all nonroot candidates and the exact r20 row permutation.'
MASK=r"""
struct Root {
    int n=0,d=0;
    std::vector<float> copy;
    float low[64],high[64];
    void reset(const float *x,int rows,int cols){
        size_t size=size_t(rows)*cols;
        if(n==rows && d==cols && !std::memcmp(copy.data(),x,size*sizeof(float))) return;
        n=0;d=0;
        copy.assign(x,x+size);
        for(int j=0;j<cols;++j){
            const float *a=x+size_t(j)*rows;
            __m256 lo=_mm256_set1_ps(a[0]),hi=lo;
            int i=0;
            for(;i+8<=rows;i+=8){
                __m256 v=_mm256_loadu_ps(a+i);
                lo=_mm256_min_ps(lo,v); hi=_mm256_max_ps(hi,v);
            }
            float l[8],h[8];
            _mm256_storeu_ps(l,lo);_mm256_storeu_ps(h,hi);
            low[j]=*std::min_element(l,l+8);high[j]=*std::max_element(h,h+8);
            for(;i<rows;i++){
                low[j]=std::min(low[j],a[i]);high[j]=std::max(high[j],a[i]);
            }
        }
        n=rows;d=cols;
    }
};
thread_local Root root;

int gathered(int *s,const float *v,int n,double threshold,uint32_t *mask){
    const float cut=down(threshold);
    __m256 c=_mm256_set1_ps(cut);
    int k=0,pos=0;
    for(;pos+32<=n;pos+=32) {
        const __m256i *p=reinterpret_cast<const __m256i*>(s+pos);
        __m256 a=_mm256_i32gather_ps(v,_mm256_loadu_si256(p),4);
        __m256 b=_mm256_i32gather_ps(v,_mm256_loadu_si256(p+1),4);
        __m256 e=_mm256_i32gather_ps(v,_mm256_loadu_si256(p+2),4);
        __m256 f=_mm256_i32gather_ps(v,_mm256_loadu_si256(p+3),4);
        uint32_t bits=uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(a,c,_CMP_LE_OQ)))
               |(uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(b,c,_CMP_LE_OQ)))<<8)
               |(uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(e,c,_CMP_LE_OQ)))<<16)
               |(uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(f,c,_CMP_LE_OQ)))<<24);
        mask[pos/32]=bits;k+=int(__popcnt(bits));
    }
    if(pos<n){
        uint32_t bits=0;
        for(int i=pos;i<n;i++) bits|=uint32_t(v[s[i]]<=cut)<<(i-pos);
        mask[pos/32]=bits;k+=int(__popcnt(bits));
    }
    return permute(s,n,k,mask);
}
"""
def compose():
    s=parent.compose().decode()
    def edit(x,y):
        nonlocal s
        if s.count(x)!=1:
            raise ValueError('Unexpected native split')
        s=s.replace(x,y)
    begin=s.index('    if (k == n) return k;')
    end=s.index('struct Builder {',begin)
    fn='static inline int permute(int *s,int n,int k,uint32_t *mask){\n'+s[begin:end]
    s=s[:begin]+'    return permute(s,n,k,mask);\n}\n'+MASK+s[end:]
    edit('int rearrange(int *s,',fn+'int rearrange(int *s,')
    edit('        int top=cols, drawn=0, found=0, last=-1;', '''        if(!level && n>=384) root.reset(x,n,cols);
        int top=cols, drawn=0, found=0, last=-1;''')
    edit('            scan(col,s,n,lo,hi);','''            bool direct=(!level && n>=384 && root.low[col]!=0.f && root.high[col]!=0.f);
            if(direct){lo=root.low[col];hi=root.high[col];}
            else scan(col,s,n,lo,hi);''')
    edit('int k=rearrange(s,tmp.data(),n,cut,masks.data());',
      'int k=direct?gathered(s,x+size_t(col)*rows,n,cut,masks.data()):rearrange(s,tmp.data(),n,cut,masks.data());')
    edit('''            float lo,hi;
            scan(best.col,s,n,lo,hi);
            if(rearrange(s,tmp.data(),n,best.value,masks.data())!=k) throw 3;''',
      '            if(gathered(s,x+size_t(best.col)*rows,n,best.value,masks.data())!=k) throw 3;')
    return s.encode()

def binary(compile=False):
    with temporary(helper,'OPTIONS',accel.OPTIONS),temporary(helper,'compose',compose):
        return parent.builder(compile)

@lru_cache(maxsize=1)
def library():
    with temporary(helper,'binary',binary):
        return parent.loader()

@contextmanager
def enable(k,audit=False):
    with temporary(helper,'library',library),helper.enable(k,audit) as stats:
        yield stats
if __name__=='__main__':
    binary(True)
    with temporary(parent,'library',library):
        parent.synthetic()
