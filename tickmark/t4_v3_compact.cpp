// Include the verified V3 fill and proof kernel, changing only the index loop.
// Parent hash 15b799f3e47a2842faa73b28a4c47f6e20984caefba03863a22258a6f19fa037
#include "t4_v3_kernel.cpp"
extern "C" __declspec(dllexport)
int selected_v3(int n,int count,int m,int z,const int* sizes,const double* x,const short* width,
        const double* refs,const double* terms,const double* marks,const short* pick,double* out){
    if (n<1||count<1||m<1||z<0||z>1) return -1;
    for (int r=0;r<n;++r) {
        if (width[r]!=W && width[r]!=175) return -2;
        for (int t=0;t<m;++t) {
            int i=pick[ll(r)*m+t];
            if (i==-1) continue;
            if (i<0||i>=width[r]) return -3;
            Window b;
            load5(b,x+ll(r)*390*5,30+z+i,refs[r],terms[r],.0001,z?.001:.0005,z?5000:10000);
            for (int q=0;q<count;++q) {
                double *a=out+(((ll(r)*count+q)*2)*m+t)*2;
                price(b,ll(sizes[q])*1000000,refs[r],terms[r],marks[r],a,a+2*m);
            }
        }
    }
    return 0;
}

// Historical capacity, preserving the 20-session summation order. Use the
// complete sequence for tie-preserving right-to-left schedule selection.
extern "C" __declspec(dllexport)
int history_v3(int n,int rows,int count,const int* sizes,const double* h,const int* past,
               const short* width,float* info,short* schedule,double* means) {
    if (n<1||count<1||rows<1) return -1;
    for (int r=0;r<n;++r) {
        if (width[r]!=W && width[r]!=175) return -2;
        for (int j=0;j<20;++j) if (past[20*r+j]<0||past[20*r+j]>=rows) return -3;
        double base[20][W]={};
        double totals[W]={};
        int number[W]={};
        int depth=0;
        for(int j=0;j<20;++j){
            int row=past[20*r+j];
            if (!row) continue;
            for (int t=0;t<width[r];++t){
                double z=h[ll(row)*W+t]*.01;
                if (std::isfinite(z)) { base[depth][t]=z; totals[t]+=z; ++number[t]; }
            }
            ++depth;
        }
        for(int t=0;t<W;++t) means[ll(r)*W+t]=totals[t]/std::max(number[t],1);
        for(int q=0;q<count;++q) {
            double values[W]={};
            double size=sizes[q];
            for (int j=0;j<depth;++j)
                for(int t=0;t<width[r];++t)
                    values[t]+=std::min(base[j][t],size)/size;
            ll row=(ll(r)*count+q)*W;
            double best=-1.;
            int when=width[r]-1;
            for(int t=W-1;t>=0;--t) {
                if(t<width[r]){
                    double val=values[t]/std::max(1,number[t]);
                    if (val>=best) {best=val;when=t;}
                    float *dest=info+(row+t)*5;
                    dest[0]=float(val);
                    dest[1]=float(number[t]);
                    dest[3]=number[t]==0;
                    dest[4]=number[t] && totals[t]==0.;
                }
                schedule[row+t]=short(when);
            }
        }
    }
    return 0;
}
