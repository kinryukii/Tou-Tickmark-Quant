// Two order-2 products with the multiplication order of the pinned NumPy GEMV.
#include <cmath>
#include <cstdint>
#include <immintrin.h>
extern "C" __declspec(dllexport) int gain88(
    int n,int width,const double *r,const int64_t *p,const double *e,
    const double *u,double tol,double *a){
    if(n<1||width<1||!p||!r||!e||!u||!a)return -1;
    for(int j=0;j<n;++j,p+=2,e+=2,u+=4){
        if(p[0]<0||p[1]<0||p[0]>=width||p[1]>=width)return -2;
        const auto r0=_mm_set1_pd(r[p[0]]),r1=_mm_set1_pd(r[p[1]]);
        const auto first=_mm_mul_pd(_mm_loadu_pd(u),r0);
        const auto z=_mm_fmadd_pd(_mm_loadu_pd(u+2),r1,first);
        double sq[2];
        _mm_storeu_pd(sq,_mm_mul_pd(z,z));
        const double l=e[0]>tol?sq[0]/e[0]:0.;
        const double h=e[1]>tol?sq[1]/e[1]:0.;
        a[j]=l+h;
        if(!std::isfinite(a[j]))return 1;
    }
    return 0;
}
