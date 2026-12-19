// Lossless row compression for a complete conditional policy slate.
// A bit at j means repeat the first or most recent triple, including its NaN and signed-zero bits.
#include <cstdint>
#include <cstring>
using U = std::uint64_t;
struct Triple { U a,b,c; };
static inline Triple get(const double* p,int stride){
    Triple t;
    std::memcpy(&t.a,p,8);
    std::memcpy(&t.b,p+stride,8);
    std::memcpy(&t.c,p+2*stride,8);
    return t;
}
static inline bool equal(Triple x,Triple y){
    return !((x.a^y.a)|(x.b^y.b)|(x.c^y.c));
}

extern "C" __declspec(dllexport)
int t4_store(const double* x,int n,int k,int step,U* data) noexcept {
    if (!x||!data||n<1||n>65536||k<1||k>64||(step!=1&&step!=10))return -1;
    U *dst=data;
    for (int i=0;i<n;++i){
        U firstmask=0,lastmask=0;
        U *head=dst;dst+=2;
        Triple first=get(x,step),last=first;
        for (int j=0;j<k;++j,x+=3*step){
            Triple t=get(x,step);
            bool f=(j!=0)&equal(first,t);
            bool l=(j!=0)&equal(last,t);
            firstmask|=U(f)<<j;
            lastmask|=U(l&&!f)<<j;
            dst[0]=t.a;dst[1]=t.b;dst[2]=t.c;
            dst+=3*int(!(f||l));
            last=t;
        }
        head[0]=firstmask;head[1]=lastmask;
    }
    return int(dst-data);
}

extern "C" __declspec(dllexport)
int t4_unpack(const U *src,int words,int n,int k,int total,int start,U* dst) noexcept {
    if (!src||!dst||n<1||n>65536||k<1||k>64||total<n||start<0||start>total-n
          ||words<5*n||words>(2+3*k)*n)return -1;
    const U *end=src+words;
    for (int i=0;i<n;++i){
        if (end-src<5)return -2;
        U f=src[0],l=src[1];src+=2;
        if ((f&l)||((f|l)&1)||((f|l)>>(k-1))>1)return -3;
        Triple first={src[0],src[1],src[2]},last=first;
        U *out=dst+(start+i);
        for (int j=0;j<k;++j){
            if(f&1)last=first;
            else if(!(l&1)){
                if(end-src<3)return -4;
                last=Triple{src[0],src[1],src[2]};
                src+=3;
            }
            f>>=1;l>>=1;
            out[0]=last.a;out[total]=last.b;out[2*total]=last.c;
            if (j+1<k)out+=3*total;
        }
    }
    return src==end?0:-5;
}
