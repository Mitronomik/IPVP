"""Saved-data verification, no imports from the production pipeline or RNG draws."""
import numpy as np
from pathlib import Path
import math,csv,json,hashlib
from functools import lru_cache
from statistics import median
src=Path('../D-invest-02-20261228')
if not src.exists():src=Path('../unseen')
for f,h in json.load(open('inputs.json')).items():
    assert hashlib.sha256((src/f).read_bytes()).hexdigest()==h
def close(a,b,tol=2e-11):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)
def read(n):return list(csv.DictReader(open('results/'+n+'.csv')))
label=['direct','critic','early','shuffled']
rows={(int(r['seed']),int(r['world']),r['method'],int(r['rep']),int(r['k'])):r for r in read('progress')}
assert len(rows)==2040 and [r for r in rows.values() if r['k']=='16']==read('terminal')
sums={(int(r['seed']),int(r['world']),r['method']):r for r in read('medians')}
assert len(sums)==24
flags=json.load(open('results/decision.json'))
def expected(seed,r):
    # Independent recursive conditional costs, derived mixture from the displayed data
    with np.load(src/f'raw/full{seed}.npz') as raw:
        pars=[raw['final_'+str(i)] for i in range(6)]
    def logit(t,w,f,d):
        h=np.array([0,d*20,1,-1,-1/3,4/3,t/7,math.log(1+w),math.log(1+f)])
        for k in (0,2):h=np.tanh(np.dot(pars[k].T,h)+pars[k+1])
        return (pars[4].T@h+pars[5]).item()
    def lik(q,k):return q**k*(1-q)**(10-k)
    L=math.prod((lik(.1,k)+lik(.5,k))/(2*lik(.3,k)) for k in (0,2,7))
    A,B=np.zeros(2)
    for c in (.15,.94):
        for q,wt in [(.3,1),(.3-r,L/2),(.3+r,L/2)]:
            @lru_cache(None)
            def value(t,w,f):
                if t==8:return 0.
                p=1/(1+math.exp(-logit(t,w,f,0)))
                a=.27+c*value(t+1,w,f)
                b=q+c*((1-q)*value(t+1,w+1,f)+q*value(t+1,w,f+1))
                return p*b+(1-p)*a
            weight=wt/(1+L)*c**6/(.15**6+.94**6)
            A+=weight*(.27+c*value(1,0,0))
            B+=weight*(q+c*((1-q)*value(1,1,0)+q*value(1,0,1)))
    return A,B,lambda d:logit(0,0,0,d)
fees=np.arange(41)/500
learn=(np.arange(16)+.5)/200
I=np.indices((2,8,9))
units=100*I[2]-27*(I[1]+1)
def prob(z):return 1/(1+np.exp(-z))
tot=0
for seed in (11,23,37):
    env=np.load(f'raw/env{seed}.npz')
    for w,r in enumerate([.2,0.,.28]):
        A,B,fn=expected(seed,r)
        law=env['law'][w]
        close((law*I[2]).sum(axis=(1,2,3)),[A,B])
        close(law.sum((1,2,3)),[1,1])
        x=np.array([fn(d) for d in learn]);y=np.array([fn(d) for d in fees])
        close(env['base'],x);close(env['y'],y)
        t=np.load(f'raw/trace{seed}_{w}.npz')
        ev=np.load(f'raw/profiles{seed}_{w}.npz')
        h=t['counts'].astype(np.int64)
        obs=t['observed'].astype(np.int64)
        assert np.all(h.sum((3,4,5,6))==4096)
        assert (h[:,:,:, :,law.sum(0)==0]==0).all()
        tot+=int(h.sum())
        assert (obs.sum(2)==h.sum((2,3))).all()
        assert (obs[:15]==h[:15].sum(2)).all()
        assert (obs.sum((3,4,5))==h.sum((2,4,5,6))).all()
        score=(obs*units).sum((3,4,5))
        score[10:15]=(obs[10:15]*(100*I[0]-27)).sum((3,4,5))
        cumulative=score.cumsum(1)/100
        num=obs.sum((3,4,5)).cumsum(1)
        close(cumulative,t['memory'][:,1:,:,1],1e-8)
        close(num,t['memory'][:,1:,:,0])
        z=t['z']
        close(z[:,0],0)
        refcost=(A+prob(y)*(fees+B-A)).mean()
        pt=prob(x+z[:,:-1,None])
        meanvar=np.maximum(.005,(pt*(1-pt)).mean(2))
        centered=(h*units).sum(axis=(4,5,6))/100.
        centered[:,:,:,1]+=learn*h[:,:,:,1].sum((3,4,5))
        deriv=(centered[:,:,:,1]-pt*centered.sum(3)).sum(2)/65536
        pred=cumulative/num
        delta=pred[:,:,0]-pred[:,:,1]
        deriv[5:]=((learn-delta[5:,:,None])*pt[5:]*(1-pt[5:])).mean(2)
        close(deriv/meanvar,t['gradient'])
        close(np.clip(z[:,:-1]-400*deriv/meanvar/(np.arange(16)+2),-45,45),z[:,1:],5e-9)
        p=prob(y+z[:,:,None])
        cost=(1-p)*A+p*(B+fees)
        close(p,ev['p']);close(cost,ev['expected_cost'])
        close(cost-np.minimum(A,B+fees),ev['excess_cost'])
        extra=65536*((pt-prob(x))*(learn+B-A)).mean(2)
        close(extra,ev['learning_excess'],5e-10)
        for i in range(len(h)):
            m=label[i//5]
            for k in range(17):
                row=rows[seed,w,m,i%5,k]
                q=p[i,k]
                area=.001*(q[:-1]+q[1:]).sum()
                if k and i>=5:close(delta[i,k-1],float(row['estimate']))
                close([q[10],q[24],q[35],area,abs(area-np.clip(A-B,0,.08)),cost[i,k].mean(),refcost-cost[i,k].mean()],
                      [float(row[n]) for n in ('p020','p048','p070','area','area_error','cost','saved')])
                close(float(row['learning_excess']),extra[i,:k].sum(),5e-9)
        for m in label[:len(h)//5]:
            for key in ('p020','p048','p070','area','area_error','cost','saved','regret','learning_excess','estimate'):
                if key=='estimate' and m=='direct':continue
                close(float(sums[seed,w,m][key]),median(float(rows[seed,w,m,i,16][key]) for i in range(5)))
        if not w:initial_error=abs(float(rows[seed,w,'direct',0,0]['area_error']))
        print(seed,w,int(h.sum()),'episodes, recursive costs, gradients, trajectories, medians OK')
    for m in label[:2]:
        a,b,c=[{key:float(v) for key,v in sums[seed,w,m].items() if v and key!='method'} for w in range(3)]
        tests=[a['saved']>0,a['area_error']<initial_error,a['p048']<.5,a['p020']>.8,
            b['p020']<.2,b['saved']>0,c['p070']>.8,c['saved']>0]
        tests.extend(a['regret']<float(sums[seed,0,v]['regret']) for v in label[2:])
        if m=='critic':tests.append(.02<a['estimate']<.048)
        assert list(flags[m][str(seed)].values())==tests+[all(tests)]
for m in label[:2]:
    assert flags[m]['all']==all(flags[m][str(k)]['all'] for k in [11,23,37])
assert tot==125829120
print(tot,'total episodes, all verdicts verified')
