#include <cmath>
extern "C" __declspec(dllexport) int t4_daily(int n,int k,int len,const int* day,
             const double* values,const double* base,const unsigned char* flags,
             double* count,double* raw,double* paired) {
    const int stride=len*k*9;
    for(int i=0;i<n;i++){
        if(day[i]<0 || day[i]>=len) return 1;
        auto valid=[](const double *q){
            return std::isfinite(q[0]) && std::isfinite(q[1]) && std::isfinite(q[10]) && std::isfinite(q[11]);
        };
        const double *b=base+i*60;
        const bool ref=valid(b) && valid(b+30);
        bool common=ref;
        for(int j=0;common && j<k;++j) common=valid(values+30*(i*k+j));
        for(int j=0;j<k;j++){
            const int u=i*k+j,v=day[i]*k+j;
            const double *p=values+30*u;
            for(int m=0;m<30;m++) if(std::isfinite(p[m])){
                count[v*30+m]+=1.;
                raw[v*30+m]+=p[m];
            }
            if(!ref || !valid(p)) continue;
            const bool direct=flags[u]==1 || flags[u]==2;
            double* h=paired+v*9;
            auto add=[=](int t,double val){
                h[t]+=val;
                if(common) h[t+stride]+=val;
                if(direct) h[t+stride*2]+=val;
            };
            add(0,1.);
            for(int r=0;r<2;r++){
                add(1+r*4,b[r*30]-p[0]);
                add(2+r*4,b[r*30+10]-p[10]);
                add(3+r*4,p[1]-b[r*30+1]);
                add(4+r*4,p[11]-b[r*30+11]);
            }
        }
    }
    return 0;
}
