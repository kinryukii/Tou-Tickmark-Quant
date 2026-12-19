// Single Gram block, same lower DSYEVD and row-major CBLAS multiply as the NumPy path.
#include <cmath>
#include <cstdint>
#include <algorithm>
using I=int64_t;
using Decompose=void(*)(const char*,const char*,const I*,double*,const I*,double*,double*,const I*,I*,const I*,I*);
using Multiply=void(*)(int,int,int,I,I,I,double,const double*,I,const double*,I,double,double*,I);
extern "C" __declspec(dllexport) int inverse84(Decompose eigh,Multiply gemm,
             const double *gram,int width,const I *ids,int count,double *packed){
    if(!eigh||!gemm||!gram||!ids||!packed||width<=0||width>65536||count<3||count>17)return -1;
    const I n=count;
    I info=0;
    double a[17*17],left[17*17],right[17*17];
    double work[4096];
    I iwork[512];
    const I lwork=4096,liwork=512;
    for(int j=0;j<n;++j)if(ids[j]<0||ids[j]>=width)return -2;
    for(int j=0;j<n;++j)for(int i=0;i<n;++i)a[i+j*n]=gram[ids[i]*width+ids[j]];
    double *e=packed,*u=e+n,*inverse=u+n*n;
    eigh("V","L",&n,a,&n,e,work,&lwork,iwork,&liwork,&info);
    if(info!=0)return -3;
    for(int i=0;i<n;++i)for(int j=0;j<n;++j)u[i*n+j]=a[i+j*n];
    // Nonpositive spectra and exact ties keep the existing signed pseudoinverse and argsort.
    if(!(e[0]>1.e-10*e[n-1]))return 1;
    for(int j=1;j<n;++j)if(!(e[j-1]<e[j]))return 1;
    for(int j=0;j<n;++j){
        const double z=1./e[n-1-j];
        for(int i=0;i<n;++i){
            double x=a[i+(n-1-j)*n];
            left[i*n+j]=x;
            right[i*n+j]=x*z;
        }
    }
    gemm(101,111,112,n,n,n,1.,left,n,right,n,0.,inverse,n);
    return 0;
}
