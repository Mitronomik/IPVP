"""Saved-only cross-check and descriptive exact decision analysis. No imports from producer."""
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
import csv,json
ROOT=Path(__file__).resolve().parent
def read(n):
    with np.load(ROOT/'raw'/(n+'.npz'),allow_pickle=False) as z:
        return dict(z)
def table(n):
    with (ROOT/'results'/(n+'.csv')).open() as f:
        return list(csv.DictReader(f))

def costs(state):
    odds=F(4)**(state-1)
    return odds/(1+odds)
@lru_cache(None)
def optimum(state,t):
    p=costs(state)
    stop=min(p,3*(1-p))
    if t==6:return stop
    q=(1+3*p)/5
    return min(stop,F(1,40)+q*optimum(state+1,t+1)+(1-q)*optimum(state-1,t+1))

def check():
    d=read('panel')
    truth=d['live_A']!=d['y']
    assert np.array_equal(truth,d['law'])
    assert (np.sort(d['order'],axis=2)==[0,1,2]).all()
    n=len(truth)
    extra={'dp_optimal_risk':str(optimum(0,0)),'decimal':float(optimum(0,0)),'net':{}}
    print('Independent expected minimum cost',optimum(0,0),float(optimum(0,0)))
    for rep in '123':
        tr=read('train'+rep)
        assert tr['kind'].shape==(131072,6) and tr['obs'].shape==(131072,6)
        net=read('net'+rep)
        def output(key,h):
            return np.tanh(h@net[key+'_a']+net[key+'_b'])@net[key+'_c']+net[key+'_d']
        grid=np.array([[a,b] for a in range(-6,7) for b in range(-6,7)])/3
        p=1/(1+np.exp(-output('p',grid).ravel()))
        q=np.stack([output(str(k),grid) for k in range(6)])
        np.testing.assert_allclose(p,net['p'],rtol=0,atol=2e-14)
        np.testing.assert_allclose(q,net['q'],rtol=0,atol=2e-14)
        loc=np.full(len(tr['a']),84)
        for t in range(6):
            k=tr['kind'][:,t]
            h=np.bincount(3*loc+k,minlength=507).reshape(-1,3)
            np.testing.assert_array_equal(h,net['support'][t])
            loc+=np.array([13,1,0])[k]*np.where(tr['obs'][:,t],1,-1)
            value=np.minimum(p[loc],3*(1-p[loc]))
            if t<5:value=np.minimum(value,q[t+1,loc].min(1))
            sums=np.bincount(3*((loc-np.array([13,1,0])[k]*np.where(tr['obs'][:,t],1,-1)))+k,
                            weights=value+.025,minlength=507).reshape(-1,3)
            np.testing.assert_allclose(sums,net['target_sums'][t],atol=1e-8,rtol=1e-12)
        for world in ['independent','copy','neutral','shock']:
            z=read(world+rep)
            valid=~truth if world=='shock' else np.ones(n,bool)
            state=np.full(n,84)
            alive=np.ones(n,bool)
            final=np.zeros(n,bool)
            count=np.zeros(n,int)
            for t in range(7):
                active=np.flatnonzero(alive)
                live=p[state[active]]>.75
                assert (z['current'][active,t]==live).all()
                assert (z['current'][~alive,t]==-1).all()
                final[active]=live
                if t==6:break
                action=np.full(n,-1)
                val=q[t,state[active]]
                buy=np.full(len(active),2) if world=='neutral' else val.argmin(1)
                cost=val[np.arange(len(active)),buy]
                prob=p[state[active]]
                action[active]=np.where(cost<np.minimum(prob,3*(1-prob)),buy,-1)
                assert np.array_equal(z['types'][:,t],action)
                alive=action>=0
                ix=np.flatnonzero(alive)
                assert (z['contact'][~alive,t]==-1).all() and (z['obs'][~alive,t]==-1).all()
                count+=alive
                slot=z['contact'][ix,t]
                assert (slot>=0).all() and (slot<3).all()
                k=action[ix]
                if world!='neutral': assert (d['order'][ix,t,slot]==k).all()
                else: assert (k==2).all()
                err=d['err'][ix,t,k].copy()
                if world=='copy':err[k==0]=d['err'][ix[k==0],0,0]
                if world=='shock':
                    err[k<2]=False
                    if t==0:err[k==0]=~truth[ix[k==0]]
                observed=(truth[ix]&(k!=2))^err
                assert (observed==(z['obs'][ix,t]!=d['a'][ix,t,slot])).all()
                state[ix]+=np.where(observed,1,-1)*np.array([13,1,0])[k]
            loss=(final & ~truth)*3+(~final & truth)*1+count/40
            row=next(r for r in table('summary') if r['env']==world and r['method']=='net'+rep)
            assert abs(float(row['loss'])-loss[valid].mean())<1e-13
            assert abs(float(row['accuracy'])-(final[valid]==truth[valid]).mean())<1e-13
            if world=='independent':
                rolling=z['current']==1
                activated=rolling.any(1)
                assert not (rolling[:,0]).any()
                extras={'total_first_B':int(activated.sum()),'first_B_when_B':int((activated&truth).sum()),
                    'final_B':int(final.sum()),'final_B_when_B':int((final&truth).sum()),
                    'A_recovered':int((activated&~truth&~final).sum()),'B_lost':int((activated&truth&~final).sum())}
                extra['net'][rep]=extras
                print('Model',rep,extras)
        for world in ['independent','copy','neutral']:
            # Enumerate reachable paths via a separate traversal with exact likelihoods.
            queue=[('',0,F(1),F(1),False,False,False)]
            seen={}
            risk=F(0); mass=F(0);fp=F(0);tp=F(0);viol=F(0)
            while queue:
                seq,s,a,b,was,ever,bad=queue.pop()
                t=len(seq)//2
                i=84+13*s
                threshold=p[i]>.75
                posterior=b/(4*a+b)
                bad=bad or bool(threshold and not was and posterior<F(4,5))
                ever=ever or bool(threshold)
                action=-1
                if t<6:
                    test=2 if world=='neutral' else int(q[t,i].argmin())
                    if q[t,i,test]<min(p[i],3*(1-p[i])):action=test
                seen[seq or 'start']=(posterior,action,threshold)
                if action==-1:
                    mass+=(4*a+b)/5
                    risk+=(12*a if threshold else b)/5+(4*a+b)*t/200
                    if ever:fp+=a
                    if threshold:tp+=b
                    if bad:viol+=(4*a+b)/5
                    continue
                assert action in (0,2)
                for sign in (-1,1):
                    prefix='N' if action==2 else 'S'
                    pos=sign==1
                    if world=='copy' and t:
                        if pos!=(s>0):continue
                        la=lb=F(1)
                    else:
                        la=F(1 if pos else 4,5)
                        lb=la if action==2 else 1-la
                    queue.append((seq+prefix+('+' if pos else '-'),s+sign*(action==0),a*la,b*lb,threshold,ever,bad))
            assert mass==1
            r=[r for r in table('paths') if r['rep']==rep and r['env']==world]
            assert len(r)==len(seen)
            for record in r:
                posterior,action,live=seen[record['path']]
                assert abs(float(record['true_posterior'])-float(posterior))<1e-14
                assert int(record['live'])==live and int(record['action'])==action
            report=next(r for r in table('exact') if r['env']==world and r['method']=='net'+rep)
            for k,val in [('loss',risk),('false_ever',fp),('recall',tp),('unjustified',viol)]:
                assert abs(float(val)-float(report[k]))<1e-12
            extra['net'][rep][world]=dict(expected_loss=str(risk),ever_false=str(fp),recall=str(tp),unjustified=str(viol))
            print(rep,world,len(seen),'nodes, risk',risk,'false ever',fp,'recall',tp,'insufficient',viol)
    print('All checks passed')
    return extra
if __name__=='__main__':
    print(json.dumps(check(),indent=2))
