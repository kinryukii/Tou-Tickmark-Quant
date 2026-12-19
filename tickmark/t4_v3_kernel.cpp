// Counterfactual bar-order labels only. No observed volume from this code reaches features.
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdint>
#include <array>
using ll = int64_t;
constexpr int W=355;
constexpr double nanv=std::numeric_limits<double>::quiet_NaN();
struct Window {
    int n;
    double buy[5], sell[5];
    ll cap[5];
};
static inline void load5(Window& b,const double* bars, int shift,double ref,double terminal,
                         double fee,double slip, ll rate) {
    b.n=0;
    for(int j=0;j<5;++j){
        const double* row=bars+(shift+j)*5;
        if(!std::isfinite(row[4])) break;
        b.cap[j]=static_cast<ll>(row[4])*rate;
        double px=b.cap[j]>0 ? row[0] : 0.;
        b.buy[j]=terminal-(px*(1.+slip))*(1.+fee);
        b.sell[j]=-(terminal-(px*(1.-slip))*(1.-fee));
        b.n++;
    }
}
static inline void price(const Window& b, ll qty, double ref,double terminal,double marked,
                         double* buy,double* sell) {
    double total=0.,v=0.,s=0.;
    ll remaining=qty;
    for(int j=0;j<b.n && remaining;++j){
        ll lots=std::min(b.cap[j],remaining);
        double f=double(lots)/double(qty);
        v+=f*b.buy[j]; s+=f*b.sell[j]; total+=f;
        remaining-=lots;
    }
    bool full=!remaining;
    bool proved=full || b.n==5;
    buy[1]=sell[1]=full ? 1. : (proved ? total : -1.-total);
    if(proved && std::isfinite(terminal)){
        buy[0]=marked-v/ref*10000.;
        sell[0]=-(s/ref*10000.+(terminal-ref)/ref*10000.);
    }else buy[0]=sell[0]=nanv;
}
// Out is row x quantity x side x scenario x minute x (cost, proof-adjusted fill).
extern "C" __declspec(dllexport) int paths3(int n, int count, const int* sizes,
      const double* x,const short* width,const double* refs,const double* terms,
      const double* marks,double* out,int share){
    for(int k=0;k<n;++k){
        if(width[k]!=W && width[k]!=175) return -1;
        for(int z=0;z<2;++z){
            for(int i=0;i<width[k];++i){
                Window b;
                for(int q=0;q<count;++q){
                    if(!share || q==0)
                        load5(b,x+k*390*5,30+z+i,refs[k],terms[k],.0001,z?.001:.0005,z?5000:10000);
                    double* a=out+(((ll(k)*count+q)*4+z)*W+i)*2;
                    price(b,ll(sizes[q])*1000000,refs[k],terms[k],marks[k],a,a+4*W);
                }
            }
        }
    }
    return 0;
}
