"""Exact policy values for the discrete sign tables, never used in search."""
from operators17 import *
import hashlib,gzip,json
from math import comb
from fractions import Fraction as Q
from functools import lru_cache
B=10**8
UNIT=B**128
P=[[comb(8,k)*a**k*(10-a)**(8-k) for k in range(9)] for a in (5,7)]
assert list(map(sum,P))==[B,B]
ALL=range(16,97)
F=[min(81,max(t-15,0)) for t in range(H)]
KEYS=[a+str(s) for a in ARMS for s in S]
def dates():
    data=b''.join(read('final'+key)['params'].astype('<f8').tobytes() for key in KEYS)
    digest=hashlib.sha256(data).digest()
    out=[128]
    for j,(a,b) in enumerate([(16,40),(41,64),(65,88)]):
        pool=sorted(set(range(a,b+1))-{24,32,56,64,88})
        out.append(pool[int.from_bytes(digest[4*j:4*j+4],'big')%len(pool)])
    return digest.hex(),out
def intervals(logits):
    d=logits>0
    return np.where(d.any(-1),d.argmax(-1)+1,129)
@lru_cache(None)
def open_value(gap):
    # At scheduled time t unswitched histories have mass N*(405-F[t]).
    # Changed histories have mass U. Denominator is 405*UNIT.
    n=[[0]*10 for _ in range(H)];u=[[0]*10 for _ in range(H)]
    t=gap[99]-1
    if t>=H:return Q(0)
    n[t][9]=UNIT;u[t][9]=UNIT*F[t];total=0
    for t in range(H):
        total+=3*sum(u[t])-(405-F[t])*sum(n[t])
        for prev,m in enumerate(n[t]):
            if not m and not u[t][prev]:continue
            base,r=divmod(m,B);on,r1=divmod(u[t][prev],B)
            assert not r and not r1
            for k in range(9):
                j=t+gap[10*k+prev]
                if j>=H:continue
                q=base*P[0][k]
                n[j][k]+=q
                u[j][k]+=on*P[1][k]+q*(F[j]-F[t])
    return Q(total,10*405*UNIT)
def objective(g):
    op=open_value(tuple(map(int,g[0])))
    h=int(g[1,99])
    cl=Q(sum(4*F[t]-405 for t in range(h-1,H,h)),4050)
    return (op+cl)/2,op,cl
def events(gap,tau):
    if gap[99]>128:return [0]*128,0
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
def ratio(x):return [str(x.numerator),str(x.denominator)]
def run():
    digest,exam=dates()
    print(digest,exam,flush=True)
    with open('results/dates.json','x') as out:json.dump(dict(digest=digest,tau=exam),out)
    all_dates=[];table=[];init=[];details={};comparisons=[]
    for key in KEYS:
        model=read('final'+key)
        pop=read('learn'+key+'_0')
        on=pop['rank'][0,0]
        assert np.array_equal(pop['params'][0,on],model['initial'])
        starts=intervals(lut(pop['params'][0]))
        goals=[objective(g)[0] for g in starts]
        vals=[]
        for i,g in enumerate(starts):
            score,opened,sealed=objective(g)
            init.append(dict(key=key,index=i,train=float(score),opened=float(opened),sealed=float(sealed),
                        chosen=i==on,profitable=score>0,observed=pop['reward20'][0,i].sum()/3200))
            vals.append([ratio(y) for y in (score,opened,sealed)])
        details[key]=dict(start=vals,startwinner=int(on))
        for label in ('initial','mean','params'):
            if label not in model:continue
            z=lut(model[label][None])[0]
            if label=='params':assert np.array_equal(z>0,model['logits']>0)
            g=intervals(z)
            score,op,cl=objective(g)
            closed=int(g[1,99])
            tab={};pay={};pc={}
            for t in [128,*ALL]:
                m,w=events(g[0].tolist(),t)
                pay[t]=Q(w,10*UNIT)
                pc[t]=Q(sum(3 if j>=t else -1 for j in range(closed-1,H,closed)),10)
                all_dates.append(dict(key=key,network=label,tau=t,open=float(pay[t]),sealed=float(pc[t]),
                                    before=sum(m[:t])/UNIT,after=sum(m[t:])/UNIT))
                tab[t]=[ratio(pay[t]),ratio(pc[t])]
            def mix(y,ts):return (4*y[128]+sum(y[t] for t in ts)/len(ts))/5
            assert op==mix(pay,ALL) and cl==mix(pc,ALL)
            held=mix(pay,exam[1:])
            if label=='initial':assert score==goals[on]
            avg=sum(goals)/64
            d=dict(train=score,open=op,sealed=cl,exam=held,start_avg=avg,start_best=max(goals),
                   start_winner=goals[on],delta_avg=score-avg,delta_winner=score-goals[on])
            details[key][label]=dict(gaps=g.tolist(),by_date=tab,**{k:ratio(v) for k,v in d.items()})
            row=dict(key=key,network=label,**{k:float(v) for k,v in d.items()},profitable_starts=sum(y>0 for y in goals),
                     starting_rank=1+sum(y>score for y in goals),tied=sum(y==score for y in goals),
                     above_start=score>avg,above_winner=score>goals[on],exact_positive=min(score,op,held)>0,
                     first_open=int(g[0,99]),first_sealed=closed)
            table.append(row)
            if label=='params':print(row,flush=True)
    with gzip.open('raw/rational.json.gz','xt') as stream:json.dump(details,stream)
    write('exact',table);write('by_date',all_dates);write('start',init)
if __name__=='__main__':run()
