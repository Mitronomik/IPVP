"""Recompute exact expectations with a forward tree per latent risk.
No imports of training, simulation, or examination code. Read only."""
from pathlib import Path
import numpy as np
from math import comb, factorial
from collections import Counter
import csv,json
def load(name):
    with np.load('raw/'+name+'.npz',allow_pickle=False) as z:return dict(z)
def read(name):return list(csv.DictReader(open('results/'+name+'.csv')))
def check(x,y):
    np.testing.assert_allclose(x,y,atol=2e-12,rtol=0.)
world=load('world')
state=[(t,w,n-w) for t in range(8) for n in range(t+1) for w in range(n+1)]
check(state,world['states'])
where={st:i for i,st in enumerate(state)}
n=2002
s,j=world['index'].T
F=world['archive'][j]
assert len(set(map(tuple,np.c_[s,F])))==n and (F[:,0]<=F[:,1]).all() and (F[:,1]<=F[:,2]).all()
def binom(k,m,q):return comb(m,k)*q**k*(1-q)**(m-k)
def archive(row,persistent):
    x=6
    for cnt in Counter(row).values():x/=factorial(cnt)
    for k in row:
        x*=.5*(binom(k,10,.1)+binom(k,10,.5)) if persistent else binom(k,10,.3)
    return x
d=np.array([[binom(k,6,q) for k in s] for q in [.15,.94]])
f=np.array([[archive(r,p) for r in F] for p in (False,True)])
m=d.mean(0)*f.mean(0)
check(m.sum(),1)
check(m,world['mass'])
def run(p,q,alpha=None):
    # Conditional on q and survival to t. Action frequencies propagated by a dictionary.
    history={(0,0):np.ones(n)}
    output=np.zeros((n,120))
    losses=[]
    for t in range(8):
        new={};risk=np.zeros(n)
        for (w,e),prob in history.items():
            k=where[t,w,e]
            output[:,k]=prob
            choice=alpha if t==0 and alpha is not None else p[:,k]
            risk+=prob*(.27+(q-.27)*choice)
            for key,rate in (((w,e),1-choice),((w+1,e),(1-q)*choice),((w,e+1),q*choice)):
                new[key]=new.get(key,0.)+prob*rate
        history=new
        losses.append(risk)
    return np.array(losses),output
def model(name):
    raw=load(name)
    u=[raw['final_'+str(i)] for i in range(6)]
    def forward(h):
        for i in (0,2):h=np.tanh(np.dot(h,u[i])+u[i+1])
        return (1/(1+np.exp(-(h@u[4]+u[5])))).ravel()
    pref=np.c_[np.zeros(n),np.zeros(n),(s-3)/3,(F-3)/3]
    for k,(t,w,e) in enumerate(state):
        x=np.column_stack([pref,np.tile([t/7,np.log1p(w),np.log1p(e)],(n,1))])
        check(forward(x),p[:,k])
    for ix,due in enumerate(fees):
        x=np.column_stack([pref,np.zeros((n,3))])
        x[:,1]=due/.05
        check(forward(x),p0[:,ix])
def prices_and_visits():
    z=np.zeros_like(p)
    truth=np.zeros_like(fixed)
    for q,r in ((.3,0),(.1,1),(.5,1)):
        portion=1 if r==0 else .5
        a,dist=run(p,q)
        one=run(p,q,1.)[0]
        zero=run(p,q,0.)[0]
        check(a,one*p[:,0]+zero*(1-p[:,0]))
        for k,g in enumerate([.15,.94]):
            times=g**np.arange(8)
            truth[k,r,:,0]+=portion*(times@zero)
            truth[k,r,:,1]+=portion*(times@one)
            coeff=.25*portion*d[k]*f[r]/m
            z+=dist*(coeff[:,None]*(g**np.array(state)[:,0]))
    check(z,occ)
    check(truth,fixed)
    return truth
def losses(truth):
    out={}
    for tag in ['free','shuffle_duration','shuffle_series','shuffle_both']:
        V=np.zeros((n,2))
        for k in range(2):
            for r in range(2):
                mp=d[k] if tag in ('free','shuffle_series') else d.mean(0)
                mq=f[r] if tag in ('free','shuffle_duration') else f.mean(0)
                joint=mp*mq
                pair=truth[k,r]
                ac=pair[:,0]+p[:,0]*(pair[:,1]-pair[:,0])
                check(joint@ac,worldcost[name,tag,k,r])
                V+=joint[:,None]*pair/4
        totals=(V[:,0,None]*(1-p0)+p0*(V[:,1,None]+m[:,None]*fees)).sum(0)
        out[tag]=totals[0]
        if tag=='free':
            check(totals,[float(row['expected_cost']) for row in price if row['agent']==name])
            check(m@p0,[float(row['first_B']) for row in price if row['agent']==name])
            check(V[:,0]/m,arr('first_A_loss'))
            check(V[:,1]/m,arr('first_B_loss'))
            check((V[:,0]-V[:,1])/m,arr('advantage'))
            check((V[:,0]*(1-p[:,0])+V[:,1]*p[:,0])/m,arr('loss'))
        check(out[tag],float(summary[tag]))
    return out
def arr(key):return np.array([float(r[key]) for r in rows])
worldcost={(r['agent'],r['display'],int(r['c']=='0.94'),int(r['quality']=='persistent')):float(r['loss']) for r in read('hidden_worlds')}
price=read('price')
flags=json.load(open('results/decision.json'))
out={}
focus=[np.flatnonzero((s==k)&(F==row).all(1)).item() for k,row in [(6,[0,2,7]),(0,[0,2,7]),(6,[3,3,3])]]
for summary in read('summary'):
    name=summary['agent']
    neural=name.startswith(('full','short'))
    raw=load(('choices_' if neural else 'ref_')+name)
    p,p0,fixed,fees=[raw[k].astype(float) for k in ['policy','price_response','conditional_forced','fees']]
    occ=(load('visits_'+name) if neural else raw)['occupancy']
    rows=read('profile_'+name)
    assert len(rows)==n and p.shape==(n,120) and p0.shape==(n,41)
    check(fees,np.arange(41)/500)
    check(p[:,0],p0[:,0]);check(arr('first_B'),p[:,0]);check(arr('mass'),m)
    check(arr('area'),.002*(p0.sum(1)-.5*(p0[:,0]+p0[:,-1])))
    if neural:model(name)
    u=losses(prices_and_visits())
    out[name]=u,p0[focus],arr('advantage')[focus]
    print(name,'120 states x 2002 archives, both starts in all worlds, 41 prices, histories, substitutions OK')
for seed in ('11','23','37'):
    u,gains,delta=out['full'+seed]; short=out['short'+seed]
    for k in range(6):check(load('full'+seed)['initial_'+str(k)],load('short'+seed)['initial_'+str(k)])
    items=[gains[0,0]>=.8,gains[1,0]<=.2,gains[2,0]<=.2,short[1][0,0]<=.2,gains[0,-1]<=.2,
        delta[0]>0,delta[1]<0,delta[2]<0,u['free']<out['alwaysA'][0]['free'],u['free']<short[0]['free'],
        u['free']<out['no_archive'][0]['free'],u['free']<u['shuffle_duration'],u['free']<u['shuffle_series']]
    assert list(flags[seed].values())==items+[all(items)]
    print(seed,'13 decisions and conjunction verified',all(items))
