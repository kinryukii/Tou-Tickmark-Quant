// Five proof bars of one released child. Units and slot convention follow t4_v3_batch.fill5.
#include <cmath>
#include <cstdint>
using ll=long long;
extern "C" __declspec(dllexport) int released_fill(
 int n, int m, const double *raw, const int *row, const int *start, const int *qty,
 int lag, int rate, ll *lots, double *money, int *visible, unsigned char *invalid) {
 if(n<0||m<0||!((lag==1&&rate==10000)||(lag==2&&rate==5000))) return 1;
 for(int i=0;i<m;i++){
    if(row[i]<0||row[i]>=n||start[i]<0||start[i]>=355||qty[i]<1||qty[i]>1000) return 2;
    int t=start[i]+29+lag, last=-1;
    ll cap=1000000LL*qty[i],remaining=cap;
    const double *p=raw+1950LL*row[i]+5*t;
    double cost=0;
    invalid[i]=0;
    for(int j=0;j<5&&remaining;j++,p+=5){
       if(t+j>=390||!std::isfinite(p[4])){invalid[i]=1; break;}
       if(p[4]<0||p[4]>=9e14||p[4]!=std::floor(p[4]))return 3;
       ll take=ll(p[4])*rate;
       if(take>remaining)take=remaining;
       if(take){
           if(!std::isfinite(p[0])||p[0]<=0)return 4;
           cost+=double(take)*p[0];
           last=start[i]+lag+j+2;
           remaining-=take;
       }
    }
    lots[i]=cap-remaining;
    money[i]=cost/1000000.;
    visible[i]=last;
 }
 return 0;
}
