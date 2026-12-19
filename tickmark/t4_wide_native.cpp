// Pinned CPU-only kernels for finite numeric scikit-learn depth-2 and depth-6 regressors.
// Reductions are float64 with the same tree order. No multiply-add contraction.
#include <immintrin.h>
#include <algorithm>
#include <cstdint>

extern "C" __declspec(dllexport)
int wide_hist(const float* x,int n,int width,const double* nodes,int count,
              double intercept,double* out) {
    if(!x || !nodes || !out || n<1 || width!=14 || count!=48) return -1;
    for(int t=0;t<count;++t) {
        const double* p=nodes+10*t;
        for(int k=0;k<6;k+=2) if(!(p[k]>=0 && p[k]<width && int(p[k])==p[k])) return -2;
    }
    for(int lo=0;lo<n;lo+=256) {
        const int end=std::min(n,lo+256);
        std::fill(out+lo,out+end,intercept);
        for(int t=0;t<count;++t) {
            const double* p=nodes+10*t;
            const float* a=x+n*int(p[0]);
            const float* b=x+n*int(p[2]);
            const float* c=x+n*int(p[4]);
            const __m256d ta=_mm256_set1_pd(p[1]),tb=_mm256_set1_pd(p[3]),tc=_mm256_set1_pd(p[5]);
            const __m256d ll=_mm256_set1_pd(p[6]),lr=_mm256_set1_pd(p[7]);
            const __m256d rl=_mm256_set1_pd(p[8]),rr=_mm256_set1_pd(p[9]);
            int i=lo;
            for(;i+4<=end;i+=4) {
                const __m256d root=_mm256_cmp_pd(_mm256_cvtps_pd(_mm_loadu_ps(a+i)),ta,_CMP_LE_OQ);
                const __m256d left=_mm256_cmp_pd(_mm256_cvtps_pd(_mm_loadu_ps(b+i)),tb,_CMP_LE_OQ);
                const __m256d right=_mm256_cmp_pd(_mm256_cvtps_pd(_mm_loadu_ps(c+i)),tc,_CMP_LE_OQ);
                const __m256d v=_mm256_blendv_pd(_mm256_blendv_pd(rr,rl,right),_mm256_blendv_pd(lr,ll,left),root);
                _mm256_storeu_pd(out+i,_mm256_add_pd(_mm256_loadu_pd(out+i),v));
            }
            for(;i<end;++i)
                out[i]+=(a[i]<=p[1]?(b[i]<=p[3]?p[6]:p[7]):(c[i]<=p[5]?p[8]:p[9]));
        }
    }
    return 0;
}

extern "C" __declspec(dllexport)
int wide_extra(const float* x,int n,int width,const int32_t* cols,const float* cuts,
               const double* leaves,int count,double* out) {
    if(!x || !cols || !cuts || !leaves || !out || n<1 || width!=14 || count!=32) return -1;
    for(int k=0;k<count*63;++k) if(cols[k]<0 || cols[k]>=width) return -2;
    const __m256i one=_mm256_set1_epi32(1);
    for(int lo=0;lo<n;lo+=256) {
        int end=std::min(n,lo+256);
        std::fill(out+lo,out+end,0.);
        for(int t=0;t<count;++t) {
            const int32_t* f=cols+63*t;
            const float* h=cuts+63*t;
            const double* v=leaves+64*t;
            int i=lo;
            for(;i+8<=end;i+=8) {
                const float* rows=x+i*width;
                const __m256i offset=_mm256_setr_epi32(0,14,28,42,56,70,84,98);
                const __m256 arg=_mm256_i32gather_ps(rows+f[0],offset,4);
                const __m256 first=_mm256_cmp_ps(arg,_mm256_set1_ps(h[0]),_CMP_GT_OQ);
                __m256i node=_mm256_sub_epi32(one,_mm256_castps_si256(first));
                for(int d=1;d<6;++d) {
                    const __m256i column=_mm256_i32gather_epi32(f,node,4);
                    const __m256 value=_mm256_i32gather_ps(rows,_mm256_add_epi32(column,offset),4);
                    const __m256 threshold=_mm256_i32gather_ps(h,node,4);
                    const __m256 branch=_mm256_cmp_ps(value,threshold,_CMP_GT_OQ);
                    node=_mm256_add_epi32(_mm256_add_epi32(node,node),
                                     _mm256_sub_epi32(one,_mm256_castps_si256(branch)));
                }
                node=_mm256_sub_epi32(node,_mm256_set1_epi32(63));
                const __m256d left=_mm256_i32gather_pd(v,_mm256_castsi256_si128(node),8);
                const __m256d right=_mm256_i32gather_pd(v,_mm256_extracti128_si256(node,1),8);
                _mm256_storeu_pd(out+i,_mm256_add_pd(_mm256_loadu_pd(out+i),left));
                _mm256_storeu_pd(out+i+4,_mm256_add_pd(_mm256_loadu_pd(out+i+4),right));
            }
            for(;i<end;++i) {
                int idx=0;
                for(int z=0;z<6;++z)
                    idx=2*idx+1+int(x[i*width+f[idx]]>h[idx]);
                out[i]+=v[idx-63];
            }
        }
    }
    return 0;
}

