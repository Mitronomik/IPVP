"""Recompute actions, counters and registered results from saved files only."""
from pathlib import Path
import numpy as np
import csv,json,hashlib
def read(n):
    with np.load(n) as z:return dict(z)
def equal(x,y):np.testing.assert_allclose(x,y,rtol=0,atol=2e-13)
def mlp(x,w):
    for k in (0,2,4):
        x=np.einsum('...i,ij->...j',x,w[f'final{k}'])+w[f'final{k+1}']
        if k<4:x=np.tanh(x)
    return x
def rows(n):return list(csv.DictReader(open('results/'+n+'.csv')))
old=Path('../D-invest-06-20261228')
for name,h in json.load(open('inputs.json')).items():assert hashlib.sha256((old/name).read_bytes()).hexdigest()==h
summary=rows('summary')
verdict=json.load(open('results/verdict.json'))
time=rows('timeline')
d=read('raw/potential.npz')
q,h,n=d['q'],d['h'],d['native']
col=np.arange(48)
assert len(summary)==150 and len(time)==7200
for s,o in [(41,101),(53,202),(67,303)]:
    z=read(f'raw/exam{s}.npz');w=read(f'raw/net{s}.npz');end=read(old/f'raw/net{o}_0.npz')
    retained=[];increases=[];starts=[]
    for epoch in range(8):
        hist=read(f'raw/history{s}_{epoch}.npz')['log'].astype(int)
        assert hist.shape==(128,128,12,10)
        keep=hist[:,:,:,2]>0
        gain=np.where(keep,(.2-hist[:,:,:,9]/256-.025-.01*(hist[:,:,:,4]!=hist[:,:,:,8])),0.)
        retained.append(np.stack((gain.sum(2).mean(1),keep.sum(2).mean(1)),1))
    equal(np.concatenate(retained),w['curve'][:,:2])
    stable=z['stable_own'][:,:,0]>0
    values={}
    for world,lo,hi in [('stable',48,48),('early',8,48),('middle',20,48),('late',32,48),('return',8,24)]:
        plus=d['shock']<np.where((col>=lo)&(col<hi),.70,.03)
        y=d['alt'][plus.astype(int),np.arange(512)[:,None],col]
        other=d['other'][plus.astype(int),np.arange(512)[:,None],col]
        expected=np.zeros_like(stable)
        t=np.zeros(512,int)
        memory=np.zeros((512,6))
        for k in range(12):
            i=np.where(t<48)[0]
            x=np.c_[memory[i],(48-t[i])/48,np.full(len(i),(12-k)/12)]
            score=mlp(x,w)
            a=np.exp(score-score.max(1,keepdims=True));a/=a.sum(1,keepdims=True)
            equal(a,z[world+'_p'][i,k])
            decision=(a.cumsum(1)<=z['uniform'][i,k,None]).sum(1)
            equal(decision,z[world+'_delay'][i,k])
            t[i]+=np.array([1,2,4,8,16,49])[decision]
            j=i[t[i]<=48];at=t[j]-1
            expected[j,at]=True
            memory[j,1:3]=memory[j,:2];memory[j,4:6]=memory[j,3:5]
            memory[j,0]=(n[j,at]-y[j,at])/64*5;memory[j,3]=1
        equal(expected,z[world+'_own'][:,:,0]>0)
        equal(stable,z[world+'_sham'][:,:,0]>0)
        equal(expected[:,:lo],stable[:,:lo])
        if lo in [8,20,32] and hi==48:
            starts.append(expected[:,lo:lo+8].any(1).mean())
            increases.append(expected[:,lo+8:lo+16].mean()-stable[:,lo+8:lo+16].mean())
        xx=np.stack((2*q-1,(h/48-.4)*5,0*q,0*q,1+0*q,(np.where(q,y,n)/64-.4)*5,(np.where(q,n,y)/64-.4)*5),-1)
        finish=mlp(xx,end).argmin(-1)
        for row in (r for r in summary if int(r['seed'])==s and r['world']==world):
            method=row['method'];r,changes=z[world+'_'+method].transpose(2,0,1)
            assert ((r>0).sum(1)<=12).all()
            if method in ('randomK','evenK'):equal((r>0).sum(1),expected.sum(1))
            if method=='oracle':equal(changes,plus&(plus.cumsum(1)<=12))
            else:
                equal(changes[r==2],(finish!=q)[r==2]);assert not changes[r==0].any()
            fee=.025*(r>0)+.01*changes
            cost=np.where(changes,np.where(plus,.03,.37),.2)+fee
            actual=np.where(changes,other,d['fut'])/256+fee
            values[world,method]=cost.mean()
            equal(cost.mean(),float(row['cost']));equal(actual.mean(),float(row['observed']))
            lines=[a for a in time if a['world']==world and a['method']==method and int(a['seed'])==s]
            for k,what in [('audit',r>0),('edit',changes),('cost',cost),('observed',actual),('available',plus)]:
                equal(what.mean(0),[float(a[k]) for a in lines])
    p=verdict['seeds'][str(s)]
    results={k:np.mean([values[j,k] for j in ('early','middle','late')]) for k in ('own','evenK','randomK','sham','threshold','periodic','legacy','reactive')}
    main=results.pop('own')
    results.update(first8=np.mean(starts),increase=np.mean(increases),stable=values['stable','own'],cost=main)
    for k,v in results.items():equal(v,p['metrics'][k])
    ok=(np.mean(starts)>=.75 and np.mean(increases)>=.10 and results['stable']<=.205 and main<min(.20,results['evenK'],results['randomK'],results['sham']))
    assert p['ok']==ok
    print(s,'verified own policy, timing, matched budgets, costs, metrics. Protocol result',ok)
assert verdict['ok']==all(a['ok'] for a in verdict['seeds'].values())
print('Training gains and counts, 150 summary costs, 7200 time profiles verified')
