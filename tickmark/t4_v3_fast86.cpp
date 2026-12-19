// Preserve the original solver and CBLAS call order. Use one extra score block
// per call. Non-finite reductions and eigenvalue ties are decided by NumPy.
#include <cstdint>
#include <cmath>
using I=std::int64_t;
using Solve=int(*)(void*,void*,void*,const double*,int,const I*,int,int,double*);
using Gemv=void(*)(int,int,I,I,double,const double*,I,const double*,I,double,double*,I);
using Dot=double(*)(I,const double*,I,const double*,I);

extern "C" __declspec(dllexport) int scores86(Gemv gemv,Dot dot,const double* cross,int width,
    const I* cols,int b,int n,const double* inv,double* out){
    if(!gemv || !dot || !cross || !cols || !inv || !out || width<1 || width>65536 ||
            b<4 || b>16 || n<4 || n>16) return -1;
    double rhs[16],coef[16];
    for(int i=0;i<b;++i,cols+=n,inv+=n*n) {
        for(int j=0;j<n;++j){
            if(cols[j]<0 || cols[j]>=width) return -2;
            rhs[j]=cross[3*cols[j]+2];
        }
        gemv(101,111,n,n,1.,inv,n,rhs,1,0.,coef,1);
        out[i]=dot(n,rhs,1,coef,1);
    }
    return 0;
}
extern "C" __declspec(dllexport) int select86(Solve solver,void* eigh,void* gemm,void* factors,
     Gemv gemv,Dot dot,const double* g,const double* cross,int width,const I* cols,int b,int n,
     double square,double* packed){
    if(!solver || !cross || !packed || !std::isfinite(square))return -1;
    const int ok=solver(eigh,gemm,factors,g,width,cols,b,n,packed);
    if(ok<0) return -2;
    if(ok) return 16;
    double out[16];
    if(scores86(gemv,dot,cross,width,cols,b,n,packed+b*n*(1+n),out))return -3;
    int pick=0;
    for(int i=0;i<b;++i) {
        const double z=square-out[i];
        if(!std::isfinite(z))return 17;
        out[i]=z<=0.?0.:z;
        if(out[i]<out[pick])pick=i;
    }
    return pick;
}
