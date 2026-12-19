// Fixed cubic basis. Match the checked clamped knot sequence and the operation
// order of the de Boor recurrence, omitting the final reference coefficient.
#include <cmath>
#include <cstdint>
#include <algorithm>

extern "C" __declspec(dllexport) int cubic111(const double* z, int count, double* out){
    constexpr double t[] = {-3,-3,-3,-3,-2,-1,0,1,2,3,3,3,3};
    if(!z || !out || count<1 || count>262144) return -1;
    for(int q=0; q<count; ++q) {
        double x=z[q];
        if(!std::isfinite(x)) return 1;
        x=std::min(std::max(x,-3.),3.);
        const int m=3+(x>=-2)+(x>=-1)+(x>=0)+(x>=1)+(x>=2);
        double h[4]={1.,0.,0.,0.};
        for(int j=1;j<=3;++j){
            double acc=0.;
            for(int a=0;a<j;++a) {
                const double hi=t[m+a+1], lo=t[m+a+1-j];
                const double u=h[a]/(hi-lo);
                h[a]=acc+u*(hi-x);
                acc=u*(x-lo);
            }
            h[j]=acc;
        }
        double* row=out+8*q;
        std::fill_n(row,8,0.);
        // Accumulation against the public identity basis begins at positive zero.
        for(int a=0;a<4 && m-3+a<8;++a) row[m-3+a]=(h[a]==0.)?0.:h[a];
    }
    return 0;
}
