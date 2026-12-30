"""Exploratory checks after the primary result. No new episodes or fitting."""
from fractions import Fraction as F
from functools import lru_cache
from analyze import write
from exam import *
@lru_cache(None)
def exact(s,h,coupled):
    # Error odds: conditional likelihood of 0.1 relative to 0.5
    x,y,z,t=s
    u=F(9,5)**x*F(1,5)**y
    v=F(9,5)**z*F(1,5)**t
    post=(u/(u+v),v/(u+v)) if coupled else (u/(u+1),v/(v+1))
    out=[]
    for j in (0,1):
        p=F(1,2)-F(2,5)*post[j]
        val=p
        if h>1:
            for err in (0,1):
                child=list(s);child[j*2+err]+=1
                val+=(p if err else 1-p)*min(exact(tuple(child),h-1,coupled))
        out.append(val)
    return tuple(out)
def oracle():
    rows=[]
    for coupled in (False,True):
        for i in range(5):
            for h in range(1,9):
                q=exact((i,4-i,0,0),h,coupled)
                equal=exact((0,0,i,4-i),h,coupled)
                assert q==equal[::-1]
                rows.append(dict(prior='one_good' if coupled else 'independent',wins=i,h=h,
                        familiar=str(q[0]),untried=str(q[1]),delta=str(q[1]-q[0]),
                        delta_decimal=float(q[1]-q[0]),explore=int(q[1]<q[0])))
    write('exact_probe',rows)
def choices():
    d=load('exam')
    target=d['order']==d['damaged']; active=target&(np.arange(120)[:,None]//3>=d['start'])
    states,ix,kids=graph()
    report=[];details=[]
    for seed in SEEDS:
        values=plan(prediction(states,seed),kids)
        for k in ('B','C'):
            z=load(f'run_{seed}_{k}')
            pr,a,err,seen=decode(z['h8'])
            counts=np.zeros((2048,4),int)
            override=np.zeros(2048,int);fresh=np.zeros(2048,int);probes=np.zeros(2048,int)
            pref=np.zeros(2048,int)
            for t,ct in enumerate(target):
                fam=counts.sum(1)
                r=np.where(active[t]&(a[t]!=0)&(fam>0))[0]
                u=ix[tuple(counts[r].T)]
                chosen=a[t,r].astype(int)-1
                assert (values[-1][u].argmin(1)==chosen).all()
                delta=values[0][u,chosen]-values[0][u,1-chosen]
                unknown=(counts[r].reshape(-1,2,2).sum(2)[np.arange(len(r)),chosen]==0)
                override[r]+=(delta>0)
                pref[r]+=(pr[t,r]!=a[t,r])
                fresh[r]+=unknown
                probes[r]+=unknown&(delta>0)
                for rr,uu,dd in zip(r[unknown&(delta>0)],u[unknown&(delta>0)],delta[unknown&(delta>0)]):
                    details.append(dict(seed=seed,world=k,episode=rr,t=t,state=uu,choice=a[t,rr],extra_risk=dd,
                             B_success=counts[rr,0],B_error=counts[rr,1],C_success=counts[rr,2],C_error=counts[rr,3]))
                r=np.where(ct&(a[t]!=0))[0]
                counts[r,2*(a[t,r]-1)+seen[t,r]]+=1
            assert np.max(fresh)<=1
            report.append(dict(seed=seed,world=k,episodes=len(counts),override_gru_episodes=(pref>0).sum(),
                               against_short_term=(override>0).sum(),tried_second=fresh.sum(),
                               tried_second_at_higher_immediate_risk=probes.sum()))
    write('revealed_search',report)
    if details:write('revealed_examples',details)
if __name__=='__main__':oracle();choices()

def interpret():
    # Conditional on an individual B/C task with a constant post-shift law.
    # This is NOT a Bayes observer of the GRU's complete history.
    import csv,collections
    rows=[]
    with open('results/revealed_examples.csv') as f:
        samples=list(csv.DictReader(f))
    freq=collections.Counter()
    for r in samples:
        a=int(r['B_success'])+int(r['C_success'])
        b=int(r['B_error'])+int(r['C_error'])
        freq[(a,b)]+=1
    for (a,b),n in sorted(freq.items()):
        for coupled in (False,True):
            short=exact((a,b,0,0),1,coupled)
            long=exact((a,b,0,0),8,coupled)
            rows.append(dict(wins=a,errors=b,n=n,prior='one_good' if coupled else 'independent',
                     delta_1=float(short[1]-short[0]),delta_8=float(long[1]-long[0]),
                     reversal=int(short[1]>short[0] and long[1]<long[0])))
    write('exact_observed_states',rows)
if __name__=='__main__':interpret()
