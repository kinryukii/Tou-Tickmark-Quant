// Certify only a unique deletion. Larger envelopes always defer ambiguous cases.
#include <cmath>
#include <cstdint>
#include <cfloat>
#pragma fp_contract(off)
using I=int64_t;
using Gemv=void(*)(int,int,I,I,double,const double*,I,const double*,I,double,double*,I);
extern "C" __declspec(dllexport) int proof90(
    Gemv gemv,const double* e,const double* u,int n,const double* cross,int width,
    const I* choice,double square,double* trace) noexcept {
    if(!gemv||!e||!u||!cross||!choice||n<3||n>17||width<1||width>65536)return -1;
    if(!(e[0]>1.e-7*e[n-1])||!std::isfinite(square))return 0;
    double rhs[17],diag[17],coef[17],c[17],recip[17],p[289],inc[17];
    for(int i=0;i<n;++i){
        if(choice[i]<0||choice[i]>=width||!std::isfinite(e[i])||e[i]<=0.)return -2;
        rhs[i]=cross[3*choice[i]+2];
        recip[i]=1./e[i];
    }
    for(int i=0;i<n*n;++i)p[i]=u[i]*u[i];
    gemv(101,111,n,n,1.,p,n,recip,1,0.,diag,1);
    gemv(101,112,n,n,1.,u,n,rhs,1,0.,c,1);
    for(int i=0;i<n;++i)c[i]/=e[i];
    gemv(101,111,n,n,1.,u,n,c,1,0.,coef,1);
    double maxp=0.;
    int k=1;
    for(int i=0;i<n;++i){
        if(!std::isfinite(coef[i])||!std::isfinite(diag[i])||!(diag[i]>0.))return 0;
        inc[i]=(coef[i]*coef[i])/diag[i];
        double term=std::abs(coef[i]*rhs[i]);
        if(!std::isfinite(inc[i])||!std::isfinite(term))return 0;
        if(i>1&&inc[i]<inc[k])k=i;
        if(term>maxp)maxp=term;
        if(trace){trace[i]=diag[i];trace[i+n]=coef[i];trace[i+2*n]=inc[i];}
    }
    // At most 17 nonnegative addends, each at most maxp. 32*maxp is
    // an exact binary upper bound even allowing for summation roundoff.
    const double scale=(128.*DBL_EPSILON*e[n-1])/e[0];
    const double upper=inc[k]+scale*(std::abs(square)+32.*maxp);
    if(!std::isfinite(upper))return 0;
    for(int i=1;i<n;++i)if(i!=k&&inc[i]<=upper)return 0;
    return k;
}
