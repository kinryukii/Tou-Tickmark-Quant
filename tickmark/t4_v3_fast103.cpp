// Numeric HistGradientBoosting prediction. Read a validated sklearn 1.9.0 node layout.
#include <cstdint>
#include <algorithm>
#include <cmath>
#pragma pack(push,1)
struct Raw {
    double value;
    uint32_t count;
    int64_t feature;
    double threshold;
    uint8_t missing;
    uint32_t left,right;
    double gain;
    uint32_t depth;
    uint8_t leaf,bin,category;
    uint32_t bits;
};
#pragma pack(pop)
static_assert(sizeof(Raw)==56);
struct Node { double split; int col; uint16_t left,right; };
static_assert(sizeof(Node)==16);
static inline int descend(const Node* t, const double* x, int i) {
    const Node& p=t[i];
    return x[p.col]<=p.split ? int(p.left) : int(p.right);
}
extern "C" __declspec(dllexport) int predict103(int n,int width,const double *x,int ntree,
                     const Raw* const* trees,const int *counts,double* out) {
    if(!x||!out||!trees||!counts||n<=0||width<=0||ntree<=0)return -1;
    Node t[1024];
    for(int q=0;q<ntree;++q) {
        const Raw *r=trees[q];
        int count=counts[q],depth=0;
        if(!r||count<1||count>1024||r[0].depth!=0)return -2;
        for(int j=0;j<count;++j){
            const Raw& a=r[j];
            if(a.category || a.depth>32)return -3;
            if(a.leaf){
                t[j]={a.value,0,uint16_t(j),uint16_t(j)};
                depth=std::max(depth,int(a.depth));
            }else{
                if(a.feature<0||a.feature>=width||a.left<=j||a.right<=j||a.left>=count||a.right>=count||
                   r[a.left].depth!=a.depth+1||r[a.right].depth!=a.depth+1)return -4;
                t[j]={a.threshold,int(a.feature),uint16_t(a.left),uint16_t(a.right)};
            }
        }
        // Inputs have been checked for finiteness. A leaf maps to itself so lanes
        // may advance in lockstep without reading outside a shorter branch.
        int i=0;
        for(;i+8<=n;i+=8) {
            int a=0,b=0,c=0,d=0,e=0,f=0,g=0,h=0;
            const double* z=x+size_t(i)*width;
            for(int j=0;j<depth;++j) {
                a=descend(t,z,a);b=descend(t,z+width,b);
                c=descend(t,z+2*width,c);d=descend(t,z+3*width,d);
                e=descend(t,z+4*width,e);f=descend(t,z+5*width,f);
                g=descend(t,z+6*width,g);h=descend(t,z+7*width,h);
            }
            out[i]+=t[a].split;out[i+1]+=t[b].split;
            out[i+2]+=t[c].split;out[i+3]+=t[d].split;
            out[i+4]+=t[e].split;out[i+5]+=t[f].split;
            out[i+6]+=t[g].split;out[i+7]+=t[h].split;
        }
        for(;i<n;++i) {
            int a=0;
            while(t[a].left!=a)a=descend(t,x+size_t(i)*width,a);
            out[i]+=t[a].split;
        }
    }
    return 0;
}
