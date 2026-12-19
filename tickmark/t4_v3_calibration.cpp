#include <cmath>
extern "C" __declspec(dllexport) int calibrate(int n,int k,int days,const int *day,
                         const double *pred,const double *obs,const double *upper,double *sum) {
    for(int i=0;i<n;i++){
        if(day[i]<0 || day[i]>=days) return 1;
        double *v=sum+66*k*day[i];
        for(int j=0;j<k;j++,pred+=10,obs+=10,upper++,v+=66){
            bool classes=true;
            double brier=0.;
            for(int m=0;m<10;m++){
                bool p=std::isfinite(pred[m]),y=std::isfinite(obs[m]);
                v[m]+=p; v[m+10]+=y;
                if(!p || !y){
                    if(m>=7) classes=false;
                    continue;
                }
                double diff=pred[m]-obs[m];
                v[m+20]+=1.; v[m+30]+=pred[m]; v[m+40]+=obs[m]; v[m+50]+=std::abs(diff);
                if(m>=7) brier+=diff*diff;
            }
            if(classes){v[60]+=1.;v[61]+=brier;}
            if(std::isfinite(*upper)){
                v[62]+=1.;
                if(std::isfinite(obs[0]) && std::isfinite(pred[0])){
                    v[63]+=1.;
                    if(obs[0]<=*upper) v[64]+=1.;
                    else v[65]+=obs[0]-*upper;
                }
            }
        }
    }
    return 0;
}
