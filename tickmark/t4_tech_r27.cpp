// Gather two ordered factors directly. Keep numpy's selected eigenpair order,
// exact threshold, round-to-double reciprocal, column sign and BLAS layout.
#include <cmath>
#include <cstdint>
#pragma fp_contract(off)
extern "C" __declspec(dllexport)
int t4_factors(const double *eigen, const double *vectors, const int64_t *order,
               int batch, int width, double *left, double *right) noexcept {
    if (!eigen || !vectors || !order || !left || !right || batch<1 || batch>32 ||
        width<1 || width>32) return -1;
    for (int b=0;b<batch;++b) {
        double sign[32], weight[32];
        if (order[0]<0 || order[0]>=width) return -2;
        double threshold=1.e-10*std::abs(eigen[order[0]]);
        for(int k=0;k<width;++k) {
            int64_t index=order[k];
            if(index<0 || index>=width) return -2;
            const double e=eigen[index];
            if (!std::isfinite(e)) return 1;
            const double s=std::abs(e);
            sign[k]=e>0. ? 1. : (e<0. ? -1. : 0.);
            weight[k]=s>threshold ? 1./s : 0.;
            if(!std::isfinite(weight[k])) return 1;
        }
        for(int i=0;i<width;++i) {
            for(int k=0;k<width;++k) {
                const double u=vectors[order[k]];
                left[k]=u*sign[k];
                right[k]=weight[k]*u;
            }
            vectors+=width;
            left+=width;
            right+=width;
        }
        eigen+=width;
        order+=width;
    }
    return 0;
}
