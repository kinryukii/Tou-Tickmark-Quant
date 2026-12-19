// Exact histogram on a dense numeric training root. No reassociation of gradient sums.
#include <cstdint>
#pragma pack(push,1)
struct Hist { double sum, hess; uint32_t count; };
#pragma pack(pop)
static_assert(sizeof(Hist)==20);
template<int D> static void build(int n,const uint8_t* bins,const float* grad,Hist* out){
    alignas(64) double sums[D][256]={};
    alignas(64) uint32_t counts[D][256]={};
    for(int i=0;i<n;++i){
        const double g=grad[i];
        for(int j=0;j<D;++j){
            uint32_t b=bins[j*n+i];
            sums[j][b]+=g;
            ++counts[j][b];
        }
    }
    for(int j=0;j<D;++j)for(int k=0;k<256;++k)
        out[j*256+k]=Hist{sums[j][k],0.,counts[j][k]};
}
extern "C" __declspec(dllexport) int histogram93(int n,int d,const uint8_t* bins,const float* grad,Hist* out){
    if(!bins || !grad || !out || n<1 || d<1 || d>128 || n>2000000)return -1;
    for(;d>=4;d-=4,bins+=4*n,out+=1024)build<4>(n,bins,grad,out);
    if(d>=2){build<2>(n,bins,grad,out);bins+=2*n;out+=512;d-=2;}
    if(d==1)build<1>(n,bins,grad,out);
    return 0;
}
