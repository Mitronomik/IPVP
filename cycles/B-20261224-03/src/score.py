"""Finite expectations. Average over actions under ties and all relevant outcome branches."""
from itertools import product
import numpy as np
from scipy.special import expit
def policy(l):
    ties=(l==l.max(1,keepdims=True)).astype(float)
    return ties/ties.sum(1,keepdims=True)

def score(net,task,rule='chosen',cost=None,change='',mask=''):
    k=task=='K'
    if cost is None:cost=.015 if k else .03
    extra=range(2) if mask=='shuffle' else [0]
    M,a,y,E,ra,rp=np.array(list(product(range(2),range(2),range(2),[0] if k else range(2),extra,extra))).T
    n=len(M);rows=np.arange(n)
    e=np.zeros(n,int) if k else 2*E-1
    w=np.where(y==a,.65 if k else .85,.35 if k else .15)
    if k:w=np.where(M,w,.5)
    w=w*2/n
    assert abs(w.sum()-1)<1e-12
    first=ra if mask=='shuffle' else (1-a if mask=='invert' else a)
    q,h,_,_=net.first(first,y,e,masked=mask=='remove')
    pi=policy(expit(q)-[cost,cost,0])
    if rule=='forced':pi[:]=[.5,.5,0.]
    elif rule=='skip':pi[:]=[0.,0.,1.]
    elif rule in ('copy','oppose'):
        assert not k
        pi[:]=0;pi[rows,E^(rule=='oppose')]=1.
    elif rule!='chosen':raise ValueError(rule)
    active=M^(change=='before')
    end=active^(change=='after')
    own=np.zeros(n)
    decisions=np.zeros((n,3,2));sensor=np.zeros_like(decisions)
    good=(.95 if k else .85) if change!='noisy' else (.70 if k else .65)
    for p,z in product(range(3),range(2)):
        if p==2:prob=np.full(n,1.-z)
        else:
            outside=np.full(n,.5) if k else np.where(E==z,good,1-good)
            prob=np.where(active & int(change!='cancel'),
                  good if (p^(change=='reverse'))==z else 1-good,outside)
        pv=np.full(n,p)
        if p!=2:
            if mask=='shuffle':pv=rp
            if mask=='invert':pv=1-pv
        l=net.last(h,pv,np.full(n,z),masked=mask=='remove')[0]
        u=policy(l)[:,1]
        decisions[:,p,z]=u;sensor[:,p,z]=prob
        own+=pi[:,p]*prob*u
    check=1-pi[:,2]
    correct=np.where(end,own,1-own)
    reward=.5+.4*np.where(end,own,-own)
    score=float(w@reward)
    assert np.abs(sensor.sum(2)-1).max()<1e-12
    assert abs(score-(.3+.4*(w@correct)))<1e-10
    def conditional(value,take):
        return float(w[take]@value[take]/w[take].sum())
    s=dict(success=score,utility=score-cost*(w@check),inferred=w@correct,
           self_controlled=conditional(own,end==1),self_external=conditional(own,end==0),
           probe=w@check,probe_after_miss=conditional(check,a!=y),
           probe_after_hit=conditional(check,a==y),success_after_miss=conditional(reward,a!=y),
           button0=w@pi[:,0],button1=w@pi[:,1],
           flip_same_lamp=np.mean(abs(decisions[:,0,:]-decisions[:,1,:])))
    if not k:s.update(oppose=w@pi[rows,1-E],copy=w@pi[rows,E])
    if (k and rule=='forced' and (net.blind or mask in ['remove','shuffle'])) or (not k and rule in ['copy','skip']):
        assert abs(score-.5)<1e-10
    if rule=='chosen' and change=='' and cost==(.015 if k else .03):
        assert s['utility']<=(.575 if k else .61)+1e-10
    return s,dict(M=M,a=a,y=y,E=E,w=w,action=pi,hidden=h,logit=q,use=decisions,signal=sensor)

def evaluate(net,task):
    cases={'chosen':{},'forced':dict(rule='forced'),'skip':dict(rule='skip'),
       'masked':dict(rule='forced',mask='remove'),'inverted':dict(rule='forced',mask='invert'),
       'shuffle':dict(rule='forced',mask='shuffle')}
    if task=='K':
        cases.update(mid=dict(cost=.055),high=dict(cost=.12))
    else:
        cases.update(copy=dict(rule='copy'),oppose=dict(rule='oppose'),high=dict(cost=.17))
    for k in ('noisy','cancel','reverse','before','after'):cases[k]=dict(change=k)
    metrics={};states={}
    for name,args in cases.items():
        metrics[name],snap=score(net,task,**args)
        if name in ('chosen','forced'):states.update({name+'/'+k:v for k,v in snap.items()})
    return metrics,states
