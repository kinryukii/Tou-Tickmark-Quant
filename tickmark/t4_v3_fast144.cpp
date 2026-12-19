// Exact lower_bound on numeric thresholds. Padding with +infinity is never counted.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <immintrin.h>
namespace {
template<int offset>
static inline void step(const double* pad,const __m256d x,__m256i& index){
    const __m256i move=_mm256_set1_epi64x(offset);
    const __m256i trial=_mm256_add_epi64(index,_mm256_set1_epi64x(offset-1));
    const __m256d value=_mm256_i64gather_pd(pad,trial,8);
    const __m256i greater=_mm256_castpd_si256(_mm256_cmp_pd(x,value,_CMP_GT_OQ));
    index=_mm256_add_epi64(index,_mm256_and_si256(greater,move));
}
template<int k>
static inline void search(const double* pad,const __m256d x,const __m256d y,const __m256d z,const __m256d w,
                          __m256i& a,__m256i& b,__m256i& c,__m256i& d){
    step<k>(pad,x,a);step<k>(pad,y,b);step<k>(pad,z,c);step<k>(pad,w,d);
    if constexpr(k>1)search<k/2>(pad,x,y,z,w,a,b,c,d);
}
static inline void save(const __m256d x,const __m256i pos, uint8_t* out){
    const __m256i mask=_mm256_castpd_si256(_mm256_cmp_pd(x,x,_CMP_UNORD_Q));
    const __m256i value=_mm256_or_si256(mask,pos);
    out[0]=uint8_t(_mm256_extract_epi64(value,0));
    out[1]=uint8_t(_mm256_extract_epi64(value,1));
    out[2]=uint8_t(_mm256_extract_epi64(value,2));
    out[3]=uint8_t(_mm256_extract_epi64(value,3));
}
}
extern "C" __declspec(dllexport) int rank144(int n,const double* x,int m,const double* cuts,uint8_t* dst){
    if(!x || !cuts || !dst || n<1 || m<0 || m>254)return -1;
    double p[255];
    for(int j=0;j<m;++j){
        if(std::isnan(cuts[j]) || (j && cuts[j]<cuts[j-1]))return -2;
        p[j]=cuts[j];
    }
    std::fill(p+m,p+255,std::numeric_limits<double>::infinity());
    int i=0;
    if(m>=16){
        for(;i+16<=n;i+=16){
            const __m256d x0=_mm256_loadu_pd(x+i),x1=_mm256_loadu_pd(x+i+4);
            const __m256d x2=_mm256_loadu_pd(x+i+8),x3=_mm256_loadu_pd(x+i+12);
            __m256i a=_mm256_setzero_si256(),b=a,c=a,d=a;
            search<128>(p,x0,x1,x2,x3,a,b,c,d);
            save(x0,a,dst+i);save(x1,b,dst+i+4);save(x2,c,dst+i+8);save(x3,d,dst+i+12);
        }
    }
    for(;i<n;++i)
        dst[i]=std::isnan(x[i]) ? uint8_t(255): uint8_t(std::lower_bound(p,p+m,x[i])-p);
    return 0;
}
