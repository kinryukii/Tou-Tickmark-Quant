// Write the fixed five-knot expansion in (positive, negative) pairs.
// Separate subtraction and max/min preserve the NumPy signs of exact zeros.
#include <immintrin.h>
#include <cmath>
#include <cstdint>

#pragma fp_contract(off)

extern "C" __declspec(dllexport)
int t4_basis(const double *z, int rows, int cols, int order, const double *knots,
             double *out) noexcept {
    if (!z || !knots || !out || rows < 1 || cols < 1 || rows > 16777216 ||
        cols > 2048 || (order != 0 && order != 1)) return -1;
    const __m256d zero=_mm256_setzero_pd();
    const __m256d sign=_mm256_set1_pd(-0.);
    const __m256d k=_mm256_permute4x64_pd(_mm256_loadu_pd(knots),0xd8);
    const __m128d k5=_mm_set1_pd(knots[4]);
    const __m128d flip=_mm_set_pd(-0.,0.);
    const __m128d z2=_mm_setzero_pd();
    const int64_t di=order ? 1 : cols, dj=order ? rows : 1;
    for (int i=0;i<rows;++i) {
        const double *in=z+i*di;
        double *row=out+int64_t(i)*(1+11*cols);
        double *pairs=row+1+cols;
        row[0]=1.;
        for (int j=0;j<cols;++j) {
            const double x=in[j*dj];
            if (!std::isfinite(x)) return 1;
            row[1+j]=x;
            const __m256d dif=_mm256_sub_pd(_mm256_set1_pd(x),k);
            const __m256d pos=_mm256_max_pd(dif,zero);
            const __m256d neg=_mm256_xor_pd(_mm256_min_pd(dif,zero),sign);
            // Interleave lanes 0+2 and 1+3 after reordering knots as 0,2,1,3.
            _mm256_storeu_pd(pairs,_mm256_unpacklo_pd(pos,neg));
            _mm256_storeu_pd(pairs+4,_mm256_unpackhi_pd(pos,neg));
            const __m128d last=_mm_sub_pd(_mm_set1_pd(x),k5);
            const __m128d both=_mm_blend_pd(_mm_max_pd(last,z2),_mm_min_pd(last,z2),2);
            _mm_storeu_pd(pairs+8,_mm_xor_pd(both,flip));
            pairs+=10;
        }
    }
    return 0;
}
