// Normalize only the 30-bar slices selected by the existing T4 anchor policy.
// Input volume was already transformed by numpy, once per distinct requested bar.
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#pragma fp_contract(off)

extern "C" __declspec(dllexport)
int t4_windows(const double *bars, int64_t rows, const int64_t *begin, const int64_t *offset,
               const double *vol, int count, const int64_t *lookup, int unique, int total,
               float *dest) noexcept {
    if (!bars || !begin || !offset || !vol || !lookup || !dest || rows<30 ||
        unique<1 || unique>total || total>8192 || count<30 || count>30*unique) return -1;
    try {
        std::vector<int> saved(unique,-1);
        const __m256d unit=_mm256_set1_pd(1.);
        const __m256d scale=_mm256_set1_pd(100.);
        const __m256d bound=_mm256_set1_pd(INFINITY);
        const __m256d sign=_mm256_set1_pd(-0.);
        for (int i=0;i<total;++i) {
            const int64_t id=lookup[i];
            if (id<0 || id>=unique) return -2;
            float *out=dest+150*i;
            if (saved[id]>=0) {
                std::memcpy(out,dest+150*saved[id],150*sizeof(float));
                continue;
            }
            const int64_t t=begin[id], v=offset[id];
            if (t<0 || t>rows-30 || v<0 || v>count-30) return -3;
            const double *p=bars+5*t;
            if (!(p[0]>0.) || !std::isfinite(p[0])) return 1;
            saved[id]=i;
            const __m256d base=_mm256_set1_pd(p[0]);
            for (int j=0;j<30;++j) {
                const __m256d levels=_mm256_loadu_pd(p+5*j);
                const __m256d valid=_mm256_cmp_pd(_mm256_andnot_pd(sign,levels),bound,_CMP_LT_OQ);
                if (_mm256_movemask_pd(valid)!=15 || !std::isfinite(vol[v+j])) return 1;
                __m256d ratio=_mm256_div_pd(levels,base);
                __m256d diff=_mm256_sub_pd(ratio,unit);
                __m256d scaled=_mm256_mul_pd(diff,scale);
                _mm_storeu_ps(out+5*j,_mm256_cvtpd_ps(scaled));
                out[5*j+4]=static_cast<float>(vol[v+j]);
            }
        }
        return 0;
    } catch (...) { return -4; }
}
