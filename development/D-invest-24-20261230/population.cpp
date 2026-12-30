// Simultaneous unswitched and already switched masses. Input [policies,2,100].
#include <algorithm>
extern "C" void score(const unsigned char* all, int n, const double* pmf, double* out) {
    double F[128];
    for(int t=0;t<128;t++) F[t]=std::clamp(t-15,0,81);
    for(int i=0;i<n;++i){
        auto gap=all+200*i;
        double N[128][10]={},U[128][10]={};
        double value=0,closed=0;
        int first=gap[99]-1;
        if(first<128) {N[first][9]=1;U[first][9]=F[first];}
        for(int t=first;t<128;t++){
            for(int p=0;p<10;++p){
                double m=N[t][p],u=U[t][p];
                if(m==0 && u==0)continue;
                value+=3*u-(405-F[t])*m;
                for(int k=0;k<9;++k){
                    int j=t+gap[k*10+p];
                    if(j>=128)continue;
                    double w=m*pmf[k];
                    N[j][k]+=w;
                    U[j][k]+=u*pmf[k+9]+w*(F[j]-F[t]);
                }
            }
        }
        for(int t=gap[199]-1;t<128;t+=gap[199])closed+=4*F[t]-405;
        out[3*i]=(value+closed)/8100;
        out[3*i+1]=value/4050;
        out[3*i+2]=closed/4050;
    }
}
