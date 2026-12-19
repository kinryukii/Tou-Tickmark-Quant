// Registered lower-order spline design. No changes to the NumPy Gram or RHS products.
#include <immintrin.h>
#include <cstdint>
#pragma fp_contract(off)

extern "C" __declspec(dllexport)
int t4_hinges(const double *z, int n, int d, double *out) noexcept {
    if (!z || !out || d < 1 || d > 26 || n < 1 || n > 2000000) return -1;
    const __m256d zero=_mm256_setzero_pd();
    const __m256d flip=_mm256_set1_pd(-0.0);
    const __m256d knots=_mm256_setr_pd(-1.5,-.75,0.,.75);
    const __m128d sign=_mm_setr_pd(0.,-0.0);
    const __m128d kz=_mm_setzero_pd();
    const __m128d end=_mm_set1_pd(1.5);
    for (int i=0;i<n;++i,z+=d,out+=11*d+1) {
        out[0]=1.;
        for (int j=0;j<d;++j) {
            out[1+j]=z[j];
            double* dst=out+1+d+10*j;
            __m256d x=_mm256_broadcast_sd(z+j);
            __m256d u=_mm256_sub_pd(x,knots);
            __m256d a=_mm256_max_pd(u,zero);
            __m256d b=_mm256_xor_pd(flip,_mm256_min_pd(u,zero));
            __m256d p=_mm256_unpacklo_pd(a,b);
            __m256d q=_mm256_unpackhi_pd(a,b);
            _mm256_storeu_pd(dst,   _mm256_permute2f128_pd(p,q,0x20));
            _mm256_storeu_pd(dst+4, _mm256_permute2f128_pd(p,q,0x31));
            __m128d v=_mm_sub_pd(_mm256_castpd256_pd128(x),end);
            __m128d ends=_mm_unpacklo_pd(_mm_max_pd(v,kz),_mm_min_pd(v,kz));
            _mm_storeu_pd(dst+8,_mm_xor_pd(ends,sign));
        }
    }
    return 0;
}
