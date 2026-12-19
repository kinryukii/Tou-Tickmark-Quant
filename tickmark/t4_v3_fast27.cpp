// Optimize batched order-two symmetric solves only. All products remain in the original NumPy implementation.
#include <algorithm>
#include <cmath>
using rotation=void(*)(double*,double*,double*,double*,double*,double*,double*);
extern "C" __declspec(dllexport) int pair_eigh(rotation op,int n,const double *a,double *e,double *u) {
    if(!op || n<1 || !a || !e || !u) return -2;
    int count=0;
    for(int i=0;i<n;i++,a+=4,e+=2,u+=4){
        double x=a[0],y=a[2],z=a[3];
        if(!(std::abs(x)<=1e90 && std::abs(y)<=1e90 && std::abs(z)<=1e90)) return -1;
        if (y==0.) {
            bool swap=x>z;
            e[0]=swap?z:x;e[1]=swap?x:z;
            u[0]=u[3]=double(!swap);
            u[1]=u[2]=double(swap);
            continue;
        }
        // Stay away from either DSTEQR deflation boundary and the scaling paths.
        if(std::abs(y)<1e-95 || std::abs(y)<1e-14*std::sqrt(std::abs(x))*std::sqrt(std::abs(z))) return -1;
        double r,s,c,t;
        op(&x,&y,&z,&r,&s,&c,&t);
        if(r>s) {
            e[0]=s;e[1]=r;u[0]=-t;u[1]=c;u[2]=c;u[3]=t;
        } else {
            e[0]=r;e[1]=s;u[0]=c;u[1]=-t;u[2]=t;u[3]=c;
        }
        count++;
    }
    return count;
}
