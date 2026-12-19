// T4 V3 first crossing over an explicitly released order. No labels or future benchmark.
#include <cstdint>
#include <cmath>
#include <algorithm>
#pragma fp_contract(off)
extern "C" __declspec(dllexport) int first_v3(
   int n,int sizes,int width,int linear,int pairs,int arms,const int16_t *lengths,
   const float *logsize,const float *history,const double *base,const double *coef,
   const double *trees,const int32_t *mix,const int32_t *output,int16_t *start,
   float *initial,float *picked,uint8_t *reason) {
   const int features=2*(linear+1), model=linear+2, count=linear+2+pairs;
   if(n<1 || n>256 || sizes!=13 || width>355 || width<1 || linear<1 || arms<1 ||
       count>32 || count>arms || pairs<0) return -1;
   for(int j=0;j<count;++j) if(output[j]<0 || output[j]>=arms) return -2;
   for(int j=0;j<2*pairs;++j) if(mix[j]<0 || mix[j]>=model) return -3;
   for(int i=0;i<n;++i) {
       const int last=lengths[i]-1;
       if(last<0 || last>=width) return -4;
       for(int q=0;q<sizes;++q) {
           const int row=i*sizes+q;
           double x[64],offset[64];
           bool active[64];
           int open=2*count;
           for(int k=0;k<open;++k) active[k]=true;
           for(int k=0;k<features;++k) offset[k]=double(logsize[q])*coef[k];
           for(int j=0;j<=last && open>0;++j) {
               const float *h=history+(row*355+j)*5;
               const double *b=base+(i*width+j)*features;
               for(int k=0;k<features;++k) {
                   double z=double(h[0])*coef[features+k];
                   z+=double(h[1])*coef[2*features+k];
                   z+=double(h[2])*coef[3*features+k];
                   z+=double(h[3])*coef[4*features+k];
                   z+=double(h[4])*coef[5*features+k];
                   x[k]=(z+b[k])+offset[k];
               }
               for(int k=0;k<2;++k) {
                   double t=x[2*linear+k];
                   x[2*linear+k]=t+trees[2*i+k];
                   x[2*linear+2+k]=t+trees[2*(n+i)+k];
               }
               for(int k=0;k<pairs;++k) {
                   int a=2*mix[2*k], b2=2*mix[2*k+1];
                   for(int s=0;s<2;++s) x[2*(model+k)+s]=.5*(x[a+s]+x[b2+s]);
               }
               for(int k=0;k<2*count;++k) {
                   if(!active[k]) continue;
                   const int index=(2*row+(k&1))*arms+output[k/2];
                   const double p=x[k];
                   if(!std::isfinite(p)) return -5;
                   // Near a boundary use the original BLAS product to avoid a rounding-driven change.
                   if(j<last && std::abs(p)<1.e-10) return 1;
                   if(j==0) initial[index]=float(p);
                   if(p>=0. || j==last) {
                       start[index]=int16_t(j);
                       reason[index]=(j==last)?2:1;
                       picked[index]=float(p);
                       active[k]=false;
                       --open;
                   }
               }
           }
           if(open) return -6;
       }
   }
   return 0;
}
