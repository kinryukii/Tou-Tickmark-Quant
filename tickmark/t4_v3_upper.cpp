#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
extern "C" __declspec(dllexport) int upper_cost(int n,int m,const int *day,const double *e,
                                              int* counts,int* ndays,double* result){
 if(n<0||m<=0)return 1;
 for(int r=1;r<n;r++)if(day[r]<day[r-1])return 2;
 constexpr int B=16;
 std::vector<double> work(1LL*n*B);
 for(int low=0;low<m;low+=B){
   int width=std::min(B,m-low);
   int num[B]={},days[B]={},last[B]={};
   for(int i=0;i<n;i++){
      auto a=e+1LL*m*i+low;
      for(int p=0;p<width;p++){
         double val=a[p];
         if(std::isfinite(val)){
            if(num[p]==0||day[i]!=last[p]) {days[p]++;last[p]=day[i];}
            work[1LL*n*p+num[p]++]=val;
         }
      }
   }
   for(int j=0;j<width;j++){
      counts[j+low]=num[j];ndays[j+low]=days[j];
      if(num[j]<20||days[j]<10){result[low+j]=std::numeric_limits<double>::quiet_NaN();continue;}
      int rank=int((95LL*(num[j]-1)+99)/100);
      double *p=work.data()+1LL*j*n;
      std::nth_element(p,p+rank,p+num[j]);
      result[low+j]=p[rank];
   }
 }
 return 0;
}
