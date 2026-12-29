"""Finite task pools and coupled potential outcomes. No policy access to hidden fields."""
from pathlib import Path
import sys,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PREV=ROOT.parent/'B-20261229-36'
sys.path.insert(0,str(PREV/'src'))
from run36 import paired,controller,read,save,same

COHORT=list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
H=24
M=64
NAMES=['NN','RR','NR','RN','equal','noise']
FIELDS=['probe','old','checks','choices','prob']
def pool(a):
    # A row's eventual decision is inaccessible until discovery or review.
    n=len(a['old'])
    modes=np.arange(n)%6
    rejected=(~a['old'])&(a['choices'][:,0]==0)
    ids=np.arange(n)
    choice=a['choices'][ids,a['old'].astype(int)].copy()
    # Records in the R pool are STOPs; both N and R use disjoint mode filters
    # for rich sources, but the X/M sources can overlap. Keep both outcomes.
    choices=np.stack([choice,a['choices'][:,1]])
    checks=np.stack([a['checks'][ids,a['old'].astype(int)],a['checks'][:,1]])
    cue=np.take_along_axis(checks,choices[:,:,None],axis=2)[:,:,0]
    prob=a['prob'].mean(2)[ids,choices]
    streams=[]
    for rule in (modes<2,np.isin(modes,[4,5]),modes==4,
                 rejected&np.isin(modes,[2,3]),rejected&np.isin(modes,[4,5]),rejected&(modes==4)):
        streams.append(np.flatnonzero(rule))
    assert min(map(len,streams))>0
    return dict(streams=streams,choice=choices,cue=cue,prob=prob)

def parents(row):
    _,a=read(PREV/('artifacts/refusal_'+row['parent']+'.zip'))
    return tuple(pool({k:a[k][s] for k in FIELDS}) for s in (slice(192),slice(192,288)))

def fresh(row):
    net=controller(row)
    data=[paired(net,int(row['seed']),i) for i in range(192)]
    return {k:np.stack([r[k] for r in data]) for k in data[0] if k!='later'}

def offers(p,rate,draws,noise):
    # Shape [episodes, time, source]. Same uniforms for all paired conditions.
    u,v=draws
    offers=np.empty(rate.shape,dtype='int16')
    for s in range(2):
        rich,hard,null=p['streams'][s*3:s*3+3]
        def sample(ids):
            return ids[(v[:,:,s]*len(ids)).astype(int)]
        offers[:,:,s]=np.where(noise[:,None],sample(null),
                               np.where(u[:,:,s]<rate[:,:,s],sample(rich),sample(hard)))
    return offers

def train_tape(p,rng,batch):
    good=rng.integers(2,size=(batch,2))
    match=np.repeat(good,H//2,axis=1)[:,:,None]==np.arange(2)
    rate=np.where(match,.85,.15)
    jobs=offers(p,rate,rng.random((2,batch,H,2)),np.zeros(batch,bool))
    return dict(jobs=jobs,life=rng.choice([2,4],size=batch))

def coupling(p,rng,n):
    # Distribution of 2048 common uniforms at all possible probabilities.
    # Sequential conditional binomials yield the exact joint empirical CDF.
    ps,idx=np.unique(p['prob'].ravel(),return_inverse=True)
    tape=np.empty((n,H,len(ps)),np.int16)
    last=0.
    total=np.zeros((n,H),np.int16)
    for k,q in enumerate(ps):
        total+=rng.binomial(2048-total,(q-last)/(1.-last)).astype('int16')
        tape[:,:,k]=total
        last=q
    return tape,idx.reshape(p['prob'].shape)

def evaluation(p,rng,m=M,stress=True):
    names=NAMES if stress else NAMES[:4]
    regimes=np.repeat(np.arange(len(names)),m*2)
    life=np.tile(np.repeat([2,4],m),len(names))
    pair=np.tile(np.arange(m*2),len(names))
    good=np.array([[0,0],[1,1],[0,1],[1,0],[0,0],[0,0]])[regimes]
    match=np.repeat(good,H//2,axis=1)[:,:,None]==np.arange(2)
    rate=np.where(match,.85,.15)
    rate[regimes==4]=.5
    draws=rng.random((2,2*m,H,2))
    jobs=offers(p,rate,draws[:,pair],regimes==5)
    tape,key=coupling(p,rng,2*m)
    return dict(jobs=jobs,life=life,pair=pair,regime=regimes,tape=tape,key=key)
