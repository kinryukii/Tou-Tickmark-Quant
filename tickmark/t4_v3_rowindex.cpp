// One reverse index per security-day. Rates, fills and economic formulas live in the V3 kernels.
#include <algorithm>
#include <cstring>
#include <limits>
#include <cstdint>
extern "C" __declspec(dllexport)
int t4_index(const int *slots,const int *width,int n,int k,int *row,int *time,int *pos) noexcept {
    if(!slots||!width||!row||!time||!pos||n<1||n>16384||k<1||k>512)return -1;
    int index[355];
    std::fill_n(index,355,-1);
    int count=0;
    for (int i=0;i<n;++i){
        if(width[i]!=175 && width[i]!=355)return -2;
        const int first=count;
        for (int j=0;j<k;++j){
            const int a=i*k+j;
            const int t=slots[a];
            if (t<0){
                if(t!=-1)return -3;
                pos[a]=-1;
                continue;
            }
            if(t>=width[i])return -4;
            int v=index[t];
            if(v<first){
                v=count++;
                row[v]=i;
                time[v]=t;
                index[t]=v;
            }
            pos[a]=v;
        }
    }
    return count;
}

extern "C" __declspec(dllexport)
int t4_scatter(const int *pos,int n,int m,const double *values,double *out,int scenario) noexcept {
    if(!pos||!values||!out||n<1||n>8388608||m<0||m>n||scenario<0||scenario>2)return -1;
    for(int i=0;i<n;++i){
        int k=pos[i];
        double *z=out+30*i+10*scenario;
        if(k==-1)std::fill_n(z,10,std::numeric_limits<double>::quiet_NaN());
        else if(k<0||k>=m)return -2;
        else std::memcpy(z,values+10*k,10*sizeof(double));
    }
    return 0;
}
