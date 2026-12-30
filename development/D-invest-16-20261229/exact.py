"""Verification with integer probability mass. No selection, C++ imports or RNG."""
from math import comb
from fractions import Fraction as Q
import csv,gzip,json
import numpy as np
B=10**8
UNIT=B**128
P=[[comb(8,k)*a**k*(10-a)**(8-k) for k in range(9)] for a in (5,7)]
assert list(map(sum,P))==[B,B]
TAUS=(24,56,88)
def verify(key):
    with np.load(f'raw/{key}.npz') as u:
        v=u['params'];z=u['logits'];b=u['decisions']
        f,g,r,m,l,d,D=map(int,u['spec'])
    assert len(v)==65 and np.all(v*2==np.round(v*2))
    min_gate=10**9;min_out=10**9
    for ch in range(2):
        for h in range(100):
            i,j=divmod(h,10)
            score=i*r+j*(4-r)
            gap=f+1 if i==9 else ((g if g else (1 if i>=4 else 16)) if j==9 else
                    1 if score>=m else d if score>=l else D)
            for age in range(33):
                x32=[32*int(i<9),8*(i-4) if i<9 else 0,32*int(j<9),8*(j-4) if j<9 else 0,age,32-64*ch]
                # All weights are dyadic half-integers. Calculate 64 times preactivations exactly.
                w=[int(a*2) for a in v]
                a=[sum(x32[t]*w[8*t+k] for t in range(6))+32*w[48+k] for k in range(8)]
                ideal=w[64]+sum((1 if y>0 else -1)*w[56+k] for k,y in enumerate(a))
                min_gate=min(min_gate,min(map(abs,a)));min_out=min(min_out,abs(ideal))
                target=ch==0 and age+1>=gap
                assert target==(ideal>0)==b[ch,h,age]==(z[ch,h,age]>0)
                assert abs(z[ch,h,age]-ideal/2)<.00001
    # |tanh(a)-sign(a)| < 2 exp(-16) at |a|>=8. L1 of output coefficients = 5.
    assert min_gate>=8*64 and min_out>=1 and abs(v[56:64]).sum()==5
    assert b[0].any(1).all() and not b[1].any()
    assert 8<=f+1<=24
    return (np.argmax(b[0],axis=1)+1).tolist()
def events(gap,tau):
    # Every mass is a multiple of 10^(-1024). No unused observations have to be simulated.
    # Before each scheduled purchase only the most recent purchased K is needed.
    flow=[[0]*10 for _ in range(128)]
    flow[gap[99]-1][9]=UNIT
    prof=[];done=0
    for t,state in enumerate(flow):
        prof.append(sum(state))
        row=P[int(t>=tau)]
        for prev,mass in enumerate(state):
            if not mass:continue
            base,rem=divmod(mass,B);assert not rem
            for k,prob in enumerate(row):
                nxt=t+gap[10*k+prev]
                if nxt>=128:done+=base*prob
                else:flow[nxt][k]+=base*prob
    assert done==UNIT
    return prof,3*sum(prof[tau:])-sum(prof[:tau])
def cycle(gap,tau,window):
    # Forward path event counts, no reuse of backward suffix in search.cpp.
    q=[{} for _ in range(128)]
    q[gap[99]-1][(9,0,False,0)]=UNIT
    result=0
    for t,states in enumerate(q):
        law=P[int(t>=tau)]
        for (prev,pre,hit,end),mass in states.items():
            pre+=int(window-16<=t<window)
            if pre>4:continue
            hit=hit or window<=t<window+16
            if t>=window+16 and not hit:continue
            end+=int(t>=104)
            if end==12:
                assert hit
                result+=mass
                continue
            if end+127-t<12:continue
            base,rem=divmod(mass,B);assert not rem
            for k,p in enumerate(law):
                nxt=t+gap[10*k+prev]
                if nxt>=128:continue
                idx=(k,pre,hit,end)
                q[nxt][idx]=q[nxt].get(idx,0)+p*base
    return result
def ratio(x):return dict(numerator=str(x.numerator),denominator=str(x.denominator),decimal=float(x))
def main():
    with open('results/selection.json') as f:sel=json.load(f)['selected']
    summary=[];dates=[]
    for key in ('U','J','F'):
        gap=verify(key)
        profits={};profiles={}
        for tau in [128,*range(16,97)]:
            p,g=events(gap,tau)
            profiles[tau]=p;profits[tau]=Q(g,10*UNIT)
            dates.append(dict(net=key,tau=tau,gain=float(profits[tau]),buys=sum(p)/UNIT,
                        before=sum(p[:tau])/UNIT,after=sum(p[tau:])/UNIT))
        money=lambda times:(4*profits[128]+sum(profits[t] for t in times)/len(times))/5
        fit=money(range(16,97))/2;exam=money(TAUS);other=money((32,64,96))
        noise=Q(sum(profiles[128]),128*UNIT)
        hits=[Q(cycle(gap,t,t),UNIT) for t in TAUS]
        false=[Q(cycle(gap,128,t),UNIT) for t in TAUS]
        # Missing results cause a purchase every gap[99]>=8 rounds forever.
        assert max(sum((t+1)%gap[99]==0 for t in range(104,128)),0)<12
        full=(min(hits)>=Q(3,5) and max(false)<=Q(1,10) and noise<=Q(1,5))
        vals=[fit,noise,profits[128],*[profits[t] for t in TAUS],*hits,*false,exam]
        dec=list(map(float,vals))
        ref=sel[key]['row'][8:]
        diff=max(abs(v-u) for v,u in zip(ref,dec))
        assert diff<1e-9 and full==(min(ref[6:9])>=.6 and max(ref[9:12])<=.1 and ref[1]<=.2)
        assert (fit>0)==(ref[0]>0) and (exam>0)==(ref[-1]>0)
        cols=['train','noise','gain128','gain24','gain56','gain88','hit24','hit56','hit88','fp24','fp56','fp88','exam','other']
        obj={'key':key,'unit':str(UNIT),'gap':gap,'ratios':{k:ratio(x) for k,x in zip(cols,vals+[other])},
             'purchases':{t:[str(m) for m in p] for t,p in profiles.items()}}
        with gzip.open('raw/exact_'+key+'.json.gz','xt') as f:json.dump(obj,f)
        summary.append(dict(net=key,**dict(zip(cols,dec+[float(other)])),max_diff=diff,
                     profitable=fit>0 and exam>0,behavior=full,information=min(hits)>=Q(2,5),
                     joint=full and fit>0 and exam>0))
        print(summary[-1],flush=True)
    for name,lst in [('exact',summary),('dates',dates)]:
        with open('results/'+name+'.csv','x') as f:
            w=csv.DictWriter(f,fieldnames=lst[0]);w.writeheader();w.writerows(lst)
if __name__=='__main__':main()
