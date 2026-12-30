// Event-time enumeration. No model evaluation on random episodes here.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <vector>
using namespace std;
struct Spec { int f,g,r,m,l,d,D; };
using Table=array<array<int,9>,10>;
using Flow=array<array<double,10>,162>;
double law[2][9],cdf[162];
constexpr int horizon=128;
Table waits(Spec a){
    Table w;
    for(int k=0;k<=9;k++)for(int x=0;x<9;x++){
        int s=a.r*x+(4-a.r)*k;
        w[k][x]= k==9 ? (a.g?a.g:(x<4?16:1)) : (s>=a.m?1:(s>=a.l?a.d:a.D));
    }
    return w;
}
// Compute noise flow and marginalize the random change time of training.
// sw carries mass already switched upon arrival at the next purchase.
// Noise flow is conditional on no switch so far.
double train(int f,const Table &w, Flow &noise,double &cnt){
    Flow sw{};
    noise[f][9]=1;sw[f][9]=cdf[f];
    double r=0;cnt=0;
    for(int t=f;t<horizon;t++){
        for(int k=0;k<10;k++){
            double p=noise[t][k],b=sw[t][k];
            if(p==0)continue;
            cnt+=p;
            r+=.3*b-.1*p*(1-cdf[t]);
            for(int x=0;x<9;x++){
                int j=t+w[k][x];
                double u=p*law[0][x];
                noise[j][x]+=u;
                sw[j][x]+=b*law[1][x]+u*(cdf[j]-cdf[t]);
            }
        }
    }
    return r;
}
double fixed(int f,const Table &w,int tau){
    Flow z{};z[f][9]=1;
    double v=0;
    for(int t=f;t<horizon;t++){
        const double* p=law[t>=tau];
        for(int k=0;k<10;k++){
            double mass=z[t][k];
            if(mass==0)continue;
            v+=mass*(t>=tau?.3:-.1);
            for(int x=0;x<9;x++)z[t+w[k][x]][x]+=mass*p[x];
        }
    }
    return v;
}
// Given a purchase at t with past value k, probability of >=12 buys in 104..127.
void suffix(Flow &prob,const Table &w,int mode){
    const double* p=law[mode];
    double tail[57][10][13]={};
    for(int t=127;t>=104;t--)for(int k=0;k<9;k++){
        double* row=tail[t-104][k];
        row[1]=1;
        for(int x=0;x<9;x++){
            const double* next=tail[t-104+w[k][x]][x];
            for(int c=2;c<=12;c++)row[c]+=p[x]*next[c-1];
        }
        prob[t][k]=row[12];
    }
    for(int t=103;t>=24;t--)for(int k=0;k<9;k++)
        for(int x=0;x<9;x++)prob[t][k]+=p[x]*prob[t+w[k][x]][x];
}
struct Pair {double hit=0,fp=0;};
// Propagate only the pre-change 16 steps. Earlier purchases can cross the left
// boundary. At the first event in [tau,tau+15] use the appropriate suffix law.
Pair cycle(int f,const Table &w,int tau,const Flow &noise,const Flow &p0,const Flow &p1){
    const int left=tau-16;
    double a[32][10][5]={};
    if(f>=left)a[f-left][9][0]=1;
    for(int t=max(f,left-33);t<left;t++)for(int k=0;k<10;k++){
        double mass=noise[t][k];if(mass==0)continue;
        for(int x=0;x<9;x++){
            int u=t+w[k][x]-left;
            if(u>=0&&u<32)a[u][x][0]+=mass*law[0][x];
        }
    }
    for(int j=0;j<16;j++)for(int k=0;k<10;k++){
        const double* m=a[j][k];
        if(m[0]+m[1]+m[2]+m[3]==0)continue;
        for(int x=0;x<9;x++){
            int u=j+w[k][x];if(u>=32)continue;
            for(int c=0;c<4;c++)a[u][x][c+1]+=m[c]*law[0][x];
        }
    }
    Pair out;
    for(int j=16;j<32;j++)for(int x=0;x<9;x++){
        double m=0;for(int c=0;c<=4;c++)m+=a[j][x][c];
        out.fp+=m*p0[j+left][x];out.hit+=m*p1[j+left][x];
    }
    return out;
}
using Result=array<double,13>;
Result solve(Spec a){
    auto w=waits(a);Flow noise{},p0{},p1{};
    double count;
    auto u=train(a.f,w,noise,count);
    suffix(p0,w,0);suffix(p1,w,1);
    Result ans{};ans[0]=u/2;ans[1]=count/128;ans[2]=-.1*count;
    ans[12]=.8*ans[2];
    for(int i=0;i<3;i++){
        int tau=24+32*i;
        ans[3+i]=fixed(a.f,w,tau);
        ans[12]+=ans[3+i]/15;
        auto pair=cycle(a.f,w,tau,noise,p0,p1);
        ans[6+i]=pair.hit;ans[9+i]=pair.fp;
    }
    return ans;
}
int main(){
    int bin[9]={1,8,28,56,70,56,28,8,1};
    for(int x=0;x<9;x++){
        law[0][x]=bin[x]/256.;
        law[1][x]=bin[x]*pow(7.,x)*pow(3.,8-x)/1.e8;
    }
    for(int j=0;j<162;j++)cdf[j]=clamp(j-15,0,81)/405.;
    vector<Spec> grid;
    for(int f:{7,15,19,23})for(int g:{1,8,16,24,32,0})for(int r:{1,2,3})
    for(int m=15;m<=22;m++)for(int l=11;l<m;l+=2)
    for(int d:{2,5,8,12,16})for(int D:{12,16,20,24,32,33})
        if(d<D)grid.push_back({f,g,r,m,l,d,D});
    vector<Result> results(grid.size());
    #pragma omp parallel for schedule(static)
    for(int i=0;i<(int)grid.size();i++)results[i]=solve(grid[i]);
    cout<<"id,f,g,r,M,L,d,D,train,noise_rate,G128,G24,G56,G88,C24,C56,C88,F24,F56,F88,exam\n"<<setprecision(17);
    for(size_t i=0;i<grid.size();i++){
        auto a=grid[i];cout<<i;
        for(auto j:{a.f,a.g,a.r,a.m,a.l,a.d,a.D})cout<<","<<j;
        for(auto v:results[i])cout<<","<<v;
        cout<<"\n";
    }
}
