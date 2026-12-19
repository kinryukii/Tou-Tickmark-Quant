// Four independent cubic basis recurrences. The active interval is [a, a+1]
// with repeated knots at -3 and +3. Preserve the original multiply/add order.
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#pragma fp_contract(off)

extern "C" __declspec(dllexport) int cubic114(const double* z,int n,double* out) noexcept {
    if(!z||!out||n<4||n>262144||n%4)return -1;
    const auto zero=_mm256_setzero_pd(),lo=_mm256_set1_pd(-3.),hi=_mm256_set1_pd(3.);
    const auto two=_mm256_set1_pd(2.),one=_mm256_set1_pd(1.);
    auto bad=zero;
    for(int q=0;q<n;q+=4){
        const auto v=_mm256_loadu_pd(z+q);
        const auto mag=_mm256_andnot_pd(_mm256_set1_pd(-0.),v);
        bad=_mm256_or_pd(bad,_mm256_cmp_pd(mag,_mm256_set1_pd(1.7976931348623157e308),_CMP_NLE_UQ));
        const auto x=_mm256_min_pd(_mm256_max_pd(v,lo),hi);
        const auto a=_mm256_min_pd(two,_mm256_floor_pd(x));
        const auto b=_mm256_add_pd(a,one);
        const auto c=_mm256_min_pd(hi,_mm256_add_pd(b,one));
        const auto d=_mm256_min_pd(hi,_mm256_add_pd(c,one));
        const auto l=_mm256_max_pd(lo,_mm256_sub_pd(a,one));
        const auto k=_mm256_max_pd(lo,_mm256_sub_pd(l,one));
        const auto s=_mm256_sub_pd(b,x),t=_mm256_sub_pd(x,a);
        const auto e=_mm256_sub_pd(c,x),f=_mm256_sub_pd(x,l);
        const auto p=_mm256_div_pd(s,_mm256_sub_pd(b,l));
        const auto r=_mm256_div_pd(t,_mm256_sub_pd(c,a));
        const auto m0=_mm256_mul_pd(p,s);
        const auto m1=_mm256_add_pd(_mm256_mul_pd(p,f),_mm256_mul_pd(r,e));
        const auto m2=_mm256_mul_pd(r,t);
        const auto u=_mm256_div_pd(m0,_mm256_sub_pd(b,k));
        const auto w=_mm256_div_pd(m1,_mm256_sub_pd(c,l));
        const auto h=_mm256_div_pd(m2,_mm256_sub_pd(d,a));
        const auto y0=_mm256_add_pd(zero,_mm256_mul_pd(u,s));
        const auto y1=_mm256_add_pd(_mm256_mul_pd(u,_mm256_sub_pd(x,k)),_mm256_mul_pd(w,e));
        const auto y2=_mm256_add_pd(_mm256_mul_pd(w,f),_mm256_mul_pd(h,_mm256_sub_pd(d,x)));
        const auto y3=_mm256_add_pd(zero,_mm256_mul_pd(h,t));
        const auto ab=_mm256_unpacklo_pd(y0,y1),ba=_mm256_unpackhi_pd(y0,y1);
        const auto cd=_mm256_unpacklo_pd(y2,y3),dc=_mm256_unpackhi_pd(y2,y3);
        const __m256d value[4]={_mm256_permute2f128_pd(ab,cd,0x20),_mm256_permute2f128_pd(ba,dc,0x20),
                                _mm256_permute2f128_pd(ab,cd,0x31),_mm256_permute2f128_pd(ba,dc,0x31)};
        alignas(16) int shift[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(shift),_mm256_cvttpd_epi32(_mm256_sub_pd(a,lo)));
        for(int j=0;j<4;++j){
            double* row=out+8*(q+j);
            _mm256_storeu_pd(row,zero);
            _mm256_storeu_pd(row+4,zero);
            // The last basis term is omitted for identifiability.
            const auto val=_mm256_add_pd(value[j],zero);
            if(static_cast<unsigned>(shift[j])>5u)return 1;
            if(shift[j]<5)_mm256_storeu_pd(row+shift[j],val);
            else _mm256_maskstore_pd(row+5,_mm256_set_epi64x(0,-1,-1,-1),val);
        }
    }
    return _mm256_movemask_pd(bad)?1:0;
}
