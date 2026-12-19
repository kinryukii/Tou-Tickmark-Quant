#include <cmath>
// Offset 0 is open+29. The caller passes projections and already published confirmation state only.
extern "C" __declspec(dllexport) int state_hit(
 int n,int m,int h,const int *row,const int *release,const int *width,const int *index,
 const double *paid,const double *left,const double *base,const double *common,
 const double *bp,const float *info,const double *wc,const double *wv,int *slot,
 float *initial,float *final,unsigned char *reason){
 if(n<1||m<1||h<1) return 1;
 for(int i=0;i<m;i++){
    int r=row[i],u=release[i],w=width[i],q=index[i];
    if(r<0||r>=n||u<0||u>=w||(w!=175&&w!=355)||q<0||q>=h||paid[i]>u)return 2;
    for(int t=u;t<w;t++){
       const float *a=info+(355LL*q+t)*5;
       double value=common[355LL*r+t]+base[i];
       for(int j=0;j<5;j++) value+=wc[j]*double(a[j]);
       value+=wv[0]*(paid[i]<0 ? 0. : t-paid[i]);
       value+=wv[1]*(t-u);
       value+=wv[2]*(bp[355LL*r+t]*left[i]);
       if(!std::isfinite(value))return 3;
       if(t==u)initial[i]=float(value);
       if(value>=0.||t==w-1){
          slot[i]=t; final[i]=float(value);reason[i]=value>=0.?1:2;
          break;
       }
    }
 }
 return 0;
}
