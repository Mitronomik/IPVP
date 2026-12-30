"""Reconstruct forecasts, schedules, terminal choices and losses from saved records."""
import numpy as np
import csv,json,hashlib
from pathlib import Path
from math import comb
def read(n):
    with np.load(f'raw/{n}.npz') as u:return dict(u)
def equal(x,y):np.testing.assert_allclose(x,y,rtol=0,atol=2e-13)
def mlp(x,w):
    for k in (0,2,4):
        x=np.einsum('...i,ij->...j',x,w['final'+str(k)])+w['final'+str(k+1)]
        if k<4:x=np.tanh(x)
    return x
def rows(n):return list(csv.DictReader(open('results/'+n+'.csv')))
summary=rows('summary')
verdict=json.load(open('results/verdict.json'))
time=rows('timeline')
pairs=rows('pairs')
for name,h in json.load(open('inputs.json')).items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
def win(p):
    def term(i,v):return comb(64,i)*v**i*(1-v)**(64-i)
    return sum(term(i,.2)*sum(term(j,p) for j in range(i)) for i in range(65))
ref=(.7*win(.03)+.3*win(.37)+.03*win(.03)+.97*win(.37))/2
equal(ref,verdict['reference'])
def predict(t,latest,di,w):
    x=np.column_stack([t/48,di/12.8,np.where(latest>0,(t[:,None]-latest)/16.,0),latest>0])
    return 1/(1+np.exp(-mlp(x,w).ravel()))
def playback(z,w,actor,prior,sig,u):
    for which in ['own','periodic','D07']:
        route=z['route_'+which][:,:,0]
        times=np.zeros((512,4));diff=times.copy()
        count=np.zeros(512,int)
        if which!='periodic':due=np.zeros(512,int)
        for t in range(1,49):
            if which!='D07':
                key='prediction' if which=='own' else 'fixed_prediction'
                equal(predict(np.full(512,t),times,diff,w),z[key][:,t-1])
            if which!='periodic':
                i=np.where((due==t-1)&(count<12))[0]
                if len(i):
                    left=np.full(len(i),(49-t)/48)
                    if which=='D07':
                        x=np.c_[diff[i,:3]/12.8,times[i,:3]>0,left,1-count[i]/12]
                        scores=mlp(x,prior);suffix='07'
                    else:
                        fields=[predict(np.full(len(i),min(48,t-1+lag)),times[i],diff[i],w) for lag in (1,4,8)]
                        scores=mlp(np.column_stack(fields+[left,1-count[i]/12]),actor);suffix=''
                    p=np.exp(scores-scores.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
                    equal(p,z['probs'+suffix][i,count[i]])
                    draw=np.sum(p.cumsum(1)<=u[i,count[i],None],1)
                    equal(draw,z['delay'+suffix][i,count[i]])
                    due[i]+=np.array([1,2,4,8,16,49])[draw]
                equal(route[:,t-1],due==t)
            use=route[:,t-1]
            count+=use
            times[use,1:]=times[use,:3];times[use,0]=t
            diff[use,1:]=diff[use,:3];diff[use,0]=sig[use,t-1]
d=read('potential');q,h,a=d['q'],d['h'],d['a']
col=np.arange(1,49)
assert len(summary)==285 and len(time)==1584 and len(pairs)==63
for s,past,terminal in [(71,41,101),(83,53,202),(97,67,303)]:
    w=read('predict'+str(s));actor=read('actor'+str(s));u=read('uniform'+str(s))['u']
    prior=dict(np.load(f'../D-invest-07-20261229/raw/net{past}.npz'))
    end=dict(np.load(f'../D-invest-06-20261228/raw/net{terminal}_0.npz'))
    curves=[]
    for epoch in range(8):
        hist=read(f'history{s}_{epoch}')['log'].astype(int)
        assert hist.shape==(128,128,12,10)
        keep=hist[:,:,:,2]>0
        gain=np.where(keep,(.2-hist[:,:,:,9]/256-.025-.01*(hist[:,:,:,4]!=hist[:,:,:,8])),0.)
        curves.append(np.stack((gain.sum(2).mean(1),keep.sum(2).mean(1)),1))
    equal(np.concatenate(curves),actor['curve'][:,:2])
    costs={};long={}
    for world in ['stable','long9','long17','long25','t9_6','t9_12','t17_6','t17_12','t25_6','t25_12','stress']:
        z=read(f'exam{s}_{world}')
        if world=='stress':lo,hi=9,28
        elif world=='stable':lo,hi=49,48
        elif world.startswith('long'):lo,hi=int(world[4:]),48
        else:
            lo,L=map(int,world[1:].split('_'));hi=lo+L-1
        good=d['shock']<np.where((col>=lo)&(col<=hi),.70,.03)
        b=d['b'][good.astype(int),np.arange(512)[:,None],col-1]
        other=d['other'][good.astype(int),np.arange(512)[:,None],col-1]
        equal(z['target'],a>b)
        playback(z,w,actor,prior,a-b,u)
        xx=np.stack((2*q-1,(h/48-.4)*5,0*q,0*q,1+0*q,(np.where(q,b,a)/64-.4)*5,(np.where(q,a,b)/64-.4)*5),-1)
        finish=mlp(xx,end).argmin(-1)
        equal(z['terminal_change'],finish!=q)
        if world.startswith('long'):long[lo]=z
        elif hi<48:
            peer=long[lo]
            equal(peer['route_own'][:,:hi],z['route_own'][:,:hi])
            equal(peer['prediction'][:,:hi+1],z['prediction'][:,:hi+1])
            equal(peer['route_own'][:,:,0],z['route_sham'][:,:,0])
            for item in (t for t in pairs if int(t['seed'])==s and t['world']==world):
                sl=slice(int(item['first'])-1,int(item['last']))
                x,y=[t['prediction'][:,sl] for t in (peer,z)]
                eqp=[t['target'][:,sl] for t in (peer,z)]
                equal(x.mean()-y.mean(),float(item['difference']))
                equal(np.mean([(x-eqp[0])**2,(y-eqp[1])**2]),float(item['brier']))
                equal(((ref-np.array(eqp))**2).mean(),float(item['calendar']))
                equal(peer['route_own'][:,sl,0].mean()-z['route_own'][:,sl,0].mean(),float(item['check_difference']))
        own=z['route_own'][:,:,0]
        costs[world]={}
        for row in (r for r in summary if int(r['seed'])==s and r['world']==world):
            method=row['method'];r,changes=z['route_'+method].transpose(2,0,1)
            assert (r.sum(1)<=12).all()
            if method in ('randomK','evenK'):equal(r.sum(1),own.sum(1))
            if method=='reactive':
                for i in range(512):
                    t=3;dates=[]
                    while t<48 and len(dates)<12:
                        dates.append(t);t+=1 if a[i,t]>b[i,t] else 4
                    assert dates==list(np.flatnonzero(r[i]))
            if method=='oracle':equal(changes,good&(good.cumsum(1)<=12))
            else:equal(changes,r&(finish!=q))
            fee=.025*r+.01*changes
            risk=np.where(changes,np.where(good,.03,.37),.2)+fee
            actual=np.where(changes,other,d['fut'])/256+fee
            costs[world][method]=risk.mean()
            equal(risk.mean(),float(row['cost']));equal(actual.mean(),float(row['observed']))
            equal(r.sum(1).mean(),float(row['queries']))
    item=verdict['seeds'][str(s)];m=item['metrics']
    group=[r for r in pairs if int(r['seed'])==s and r['window']=='5-8' and r['world']!='stress']
    for k in ('difference','brier','calendar','check_difference'):
        equal(np.mean([float(r[k]) for r in group]),m[k])
    for key,prefix in [('temporary','t'),('sustained','long')]:
        for meth,v in m[key].items():equal(v,np.mean([u[meth] for k,u in costs.items() if k.startswith(prefix)]))
    equal(costs['stable']['own'],m['stable'])
    short=m['temporary'];persistent=m['sustained']
    ok=(m['difference']>=.1 and m['brier']<m['calendar'] and m['check_difference']>=.1 and
        m['stable']<=.205 and persistent['own']<persistent['reactive'] and
        short['own']<min(short[k] for k in ('sham','D07','reactive','evenK','randomK')))
    assert item['ok']==ok
    print(s,'forecasts, scheduler, prior, terminal, reactive, masks and costs reproduced. Verdict',ok,flush=True)
assert verdict['ok']==all(a['ok'] for a in verdict['seeds'].values())
print(len(summary),'cost rows and',len(pairs),'pairs/windows checked')
