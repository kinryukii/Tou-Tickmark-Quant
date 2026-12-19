// Preserve the trained column sequence. Only branch on knots once per layout.
#include <cstdint>
#include <cmath>
#include <immintrin.h>
#pragma fp_contract(off)
extern "C" __declspec(dllexport) int projected89(
    const float* x,int height,const int64_t* rows,int n,const int64_t* cols,
    const double* mu,const double* sd,int p,const int64_t* term,int m,double* out) noexcept {
    if(!x||!rows||!cols||!mu||!sd||!term||!out||n<1||n>height||height>2000000||
        p<1||p>26||m<1||m>128||term[0]!=0)return -1;
    constexpr double knots[]={-1.5,-.75,0.,.75,1.5};
    int col[128];
    alignas(32) double shift[128],scale[128],cut[128],direction[128];
    const bool linear=m==p+1 && term[m-1]==p;
    bool plain=linear;
    for(int j=0;j<m-1;++j) {
        const int64_t v=term[j+1];
        if(v<1||v>11*p)return -2;
        const int h=int(v-1)-p,src=h<0?int(v-1):h/10;
        if(cols[src]<0||cols[src]>=26||!(sd[src]>0.))return -3;
        col[j]=int(cols[src]);shift[j]=mu[src];scale[j]=sd[src];
        cut[j]=h<0?0.:knots[(h>>1)%5];
        direction[j]=h<0?0.:((h&1)?-1.:1.);
        plain=plain&&h<0;
    }
    const auto zero=_mm256_setzero_pd();
    auto invalid=zero;
    for(int i=0;i<n;++i) {
        if(rows[i]<0||rows[i]>=height)return -4;
        const float* src=x+26*rows[i];
        out[0]=1.;
        int j=0;
        for(;j+4<=m-1;j+=4){
            const auto v=_mm_set_ps(src[col[j+3]],src[col[j+2]],src[col[j+1]],src[col[j]]);
            const auto z=_mm256_div_pd(_mm256_sub_pd(_mm256_cvtps_pd(v),_mm256_load_pd(shift+j)),_mm256_load_pd(scale+j));
            invalid=_mm256_or_pd(invalid,_mm256_cmp_pd(z,z,_CMP_UNORD_Q));
            auto r=z;
            if(!plain) {
                const auto sign=_mm256_load_pd(direction+j);
                const auto h=_mm256_mul_pd(_mm256_sub_pd(z,_mm256_load_pd(cut+j)),sign);
                r=_mm256_blendv_pd(_mm256_max_pd(h,zero),z,_mm256_cmp_pd(sign,zero,_CMP_EQ_OQ));
            }
            _mm256_storeu_pd(out+1+j,r);
        }
        for(;j<m-1;++j){
            double z=(double(src[col[j]])-shift[j])/scale[j];
            if(!std::isfinite(z))return 1;
            if(direction[j]) {
                z=(z-cut[j])*direction[j];
                z=_mm_cvtsd_f64(_mm_max_sd(_mm_set_sd(z),_mm_setzero_pd()));
            }
            out[j+1]=z;
        }
        out+=m;
    }
    return _mm256_movemask_pd(invalid)?1:0;
}
