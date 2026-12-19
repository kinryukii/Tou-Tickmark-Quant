// Batched subset decompositions. The original factor routine handles signed cutoffs.
#include <cmath>
#include <cstdint>
using I=int64_t;
using Decompose=void(*)(const char*,const char*,const I*,double*,const I*,double*,double*,const I*,I*,const I*,I*);
using Multiply=void(*)(int,int,int,I,I,I,double,const double*,I,const double*,I,double,double*,I);
using Factors=int(*)(const double*,const double*,const I*,int,int,double*,double*);
extern "C" __declspec(dllexport) int subsets85(Decompose eigh,Multiply gemm,Factors factors,
        const double* g,int width,const I* ids,int b,int size,double* raw){
    if(!eigh||!gemm||!factors||!g||!ids||!raw||width<1||width>65536||b<4||b>16||size<4||size>16)return -1;
    I n=size,info=0;
    const I lwork=4096,liwork=512;
    double a[256],work[4096],left[256],right[256];
    I iwork[512],order[16];
    bool ties=false;
    double *e=raw,*u=e+b*n,*inverse=u+b*n*n;
    for(int m=0;m<b;++m,ids+=n,e+=n,u+=n*n,inverse+=n*n){
        for(int j=0;j<n;++j)if(ids[j]<0||ids[j]>=width)return -2;
        for(int j=0;j<n;++j)for(int i=0;i<n;++i)a[j*n+i]=g[ids[i]*width+ids[j]];
        eigh("V","L",&n,a,&n,e,work,&lwork,iwork,&liwork,&info);
        if(info!=0)return -3;
        for(int j=0;j<n;++j)for(int i=0;i<n;++i)u[i*n+j]=a[j*n+i];
        if(ties)continue;
        // LAPACK returns ascending eigenvalues. Sort magnitudes by merging the two ends.
        int lo=0,hi=int(n)-1;
        for(int j=0;j<n;++j){
            if(lo!=hi && std::abs(e[lo])==std::abs(e[hi])){ties=true; break;}
            order[j]=std::abs(e[lo])>std::abs(e[hi]) ? lo++ : hi--;
            if(j>0 && std::abs(e[order[j-1]])==std::abs(e[order[j]])){ties=true; break;}
        }
        if(ties)continue;
        if(factors(e,u,order,1,int(n),left,right)!=0)return -4;
        gemm(101,111,112,n,n,n,1.,left,n,right,n,0.,inverse,n);
    }
    return ties?1:0;
}
