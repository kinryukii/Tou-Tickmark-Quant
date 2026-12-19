// Directly encode only selected terms of one proven row set. BLAS multiplication stays in NumPy.
#include <cstdint>
#include <cmath>
#include <algorithm>
#pragma fp_contract(off)
extern "C" __declspec(dllexport)
int encode_terms(const float *x,int height,int width,const int64_t *rows,int n,
            const int64_t *cols,const double *mean,const double *scale,int p,
            const int64_t *terms,int m,double *out) noexcept {
    if (!x||!rows||!cols||!mean||!scale||!terms||!out||n<1||height<n||width<1||width>128||
        p<1||p>64||m<1||m>128||terms[0]!=0) return -1;
    constexpr double knots[]={-1.5,-.75,0.,.75,1.5};
    int index[128], col[128], sign[128];
    double knot[128];
    for (int j=1;j<m;++j) {
        int64_t u=terms[j]-1;
        if (u<0||u>=11*p) return -2;
        int off=int(u)-p;
        int a=index[j]=off<0?int(u):off/10;
        if (cols[a]<0||cols[a]>=width||!(scale[a]>0.)) return -3;
        col[j]=int(cols[a]);
        sign[j]=off<0?0:((off&1)?-1:1);
        knot[j]=off<0?0.:knots[off/2%5];
    }
    for(int i=0;i<n;++i) {
        if(rows[i]<0||rows[i]>=height) return -4;
        const float *r=x+rows[i]*width;
        out[0]=1.;
        for(int j=1;j<m;++j) {
            int a=index[j];
            double v=(double(r[col[j]])-mean[a])/scale[a];
            if (sign[j]) {
                v=(v-knot[j])*sign[j];
                if (v<=0.) v=0.;
            }
            out[j]=v;
        }
        out+=m;
    }
    return 0;
}
