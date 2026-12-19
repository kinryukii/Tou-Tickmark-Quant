// Convert the same noncircular calendar block selections into weights with at most two writes per block.
#include <algorithm>
extern "C" __declspec(dllexport) int block_weights(const int *starts,int draws,int days,int length,int count,short *dest){
 if(draws<1||days<1||days>32000||length<1||length>days||count!=(days+length-1)/length)return 1;
 for(int b=0;b<draws;b++){
   short *a=dest+1LL*b*days;
   for(int j=0;j<count;j++){
     int i=starts[1LL*b*count+j];
     int end=i+std::min(length,days-j*length);
     if(i<0||i>days-length||end>days)return 2;
     ++a[i];
     if(end<days)--a[end];
   }
   int current=0;
   for(int i=0;i<days;i++){
      current+=a[i];
      a[i]=short(current);
   }
 }
 return 0;
}
