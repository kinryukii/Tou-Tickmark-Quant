// Form one pair at a time, preserving the original ordered GEMM and LAPACK rotation.
#include <cmath>
#include <cstdint>
using I=int64_t;
using Multiply=void(*)(int,int,int,I,I,I,double,const double*,I,const double*,I,double,double*,I);
using Decompose=void(*)(const char*,const char*,const I*,double*,const I*,double*,double*,const I*,I*,const I*,I*);
using Rotate=void(*)(double*,double*,double*,double*,double*,double*,double*);
using Pair=int(*)(Rotate,int,const double*,double*,double*);
extern "C" __declspec(dllexport) int forward87(Multiply gemm,Decompose eigh,Pair pair,Rotate op,
    int width,int n,int count,const double* g,const I* chosen,const I* ids,const double* projection,double* packed){
    if(!gemm||!eigh||!pair||!op||!g||!chosen||!ids||!projection||!packed||
       width<1||width>65536||n<1||n>17||count<1||count>65536)return -2;
    double left[34],right[34],a[4],work[256];
    const I two=2,lwork=256,liwork=32;
    I iwork[32],info=0;
    double *e=packed,*u=packed+2*count;
    int fallback=0;
    for(int j=0;j<n;++j)if(chosen[j]<0||chosen[j]>=width)return -2;
    for(int b=0;b<count;++b,ids+=2,e+=2,u+=4){
        const I x=ids[0],y=ids[1];
        if(x<0||x>=width||y<0||y>=width)return -2;
        for(int i=0;i<n;++i){
            left[i]=projection[x*n+i];
            left[n+i]=projection[y*n+i];
            right[2*i]=g[chosen[i]*width+x];
            right[2*i+1]=g[chosen[i]*width+y];
        }
        if(n==1){
            for(int i=0;i<2;++i)for(int j=0;j<2;++j)a[2*i+j]=left[i]*right[j];
        }else{
            gemm(101,111,111,2,2,n,1.,left,n,right,2,0.,a,2);
        }
        double d=g[x*width+x]-a[0],h=g[y*width+y]-a[3];
        a[0]=(d+d)*0.5;
        a[3]=(h+h)*0.5;
        a[1]=a[2]=((g[y*width+x]-a[2])+(g[x*width+y]-a[1]))*0.5;
        if(pair(op,1,a,e,u)<0){
            ++fallback;
            eigh("V","L",&two,a,&two,e,work,&lwork,iwork,&liwork,&info);
            if(info!=0)return -4;
            u[0]=a[0];u[1]=a[2];u[2]=a[1];u[3]=a[3];
        }
    }
    return fallback;
}
