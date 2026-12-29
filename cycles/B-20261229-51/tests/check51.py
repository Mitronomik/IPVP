"""Integrity, public feedback, budget, sensitivity to unseen suffix and exact checks."""
from pathlib import Path
import hashlib,sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run51 import ROOT,MODES,COHORT,N,H,ai,archive,read,restore,digest,tape,public,unpack,parent
from score51 import OUT,true_gain,PRICE
from partial51 import SIZES,rewards

fit = (ROOT/'audit/fit.log').read_text()
assert fit.replace(' fit ',' replay ')==(ROOT/'audit/replay.log').read_text()
assert len(fit.splitlines())==len(COHORT)==24
lines = pd.read_csv(OUT/'lines.csv').set_index('seed')
policies = pd.read_csv(OUT/'policies.csv')
partial = pd.read_csv(OUT/'partial.csv')
assert len(partial)==24*6 and not partial.duplicated(['seed','n']).any()
assert (partial.net<=partial.optimal_net+1e-10).all()
assert (partial.blocks<=2).all() and (partial.valuable<=partial.blocks).all()
for row,line in zip(COHORT,fit.splitlines(),strict=True):
    seed = int(row['seed'])
    file = ROOT/f'artifacts/audit_{seed}.zip'
    assert line.split()[0]==row['seed'] and line.split()[-1]==hashlib.sha256(file.read_bytes()).hexdigest()
    h,d = read(file)
    p,actions,g,base = parent(seed)
    assert h['row']==row and h['base']==base and len(d)==40
    assert all(np.isfinite(a).all() for a in d.values())
    assert np.array_equal(d['p'],p) and np.array_equal(actions,d['actions'])
    assert np.array_equal(digest(*archive(seed)),d['train_hash'])
    t = tape(seed)
    assert np.array_equal(digest(*t.values()),d['test_hash'])
    nets = restore(d)
    gt = true_gain(seed)
    for mode in MODES:
        obs = public(t,actions,mode)
        old,new,k,n,horizon = obs
        assert np.all((k>=0)&(k<=n))
        buy,s = ai.purchase(nets,g,*obs)
        assert np.array_equal(buy,unpack(d[mode+'_buy'])) and buy.sum(1).max()<=2
        assert (s[buy]>0).all()
        key = mode+'_' if mode in ('half','near') else ''
        # Change only concealed feedback, all prospective outcomes and q.
        other = dict(t)
        other[key+'log'] = np.where(n==0,64-t[key+'log'],t[key+'log'])
        other[key+'answers'] = ai.M-t[key+'answers']
        other['q'] = 1-t['q']
        other[key+'future'] = horizon-t[key+'future']
        for left,right in zip(obs,public(other,actions,mode),strict=True):
            np.testing.assert_array_equal(left,right)
        def request(ix):
            assert np.array_equal(ix,buy)
            v = np.where(ix,t[key+'answers'],other[key+'answers'])[ix]
            np.testing.assert_array_equal(v,d[mode+'_paid_hits'])
            return v
        back = ai.settle(nets,g,*obs[:4],buy,request)
        assert np.array_equal(back,unpack(d[mode+'_revert']))
        assert not back[old==new].any()
        block = policies[(policies.seed==seed)&(policies['mode']==mode)]
        fair = block[block.policy.isin(['agent','uniform','refusal','dispute','long'])]
        assert fair.blocks.nunique()==1
        if mode=='paid':
            assert not n[new==0].any()
            assert np.all(n[new==1]==64)
            q = t['q']
            cash = (gt[0]*(1-q)+gt[1]*q)*horizon*back*(old-new)-PRICE*buy
            assert abs(cash.sum()/N-lines.loc[seed,'net'])<1e-12
            # Verify analytic reference separately using a sequential probability recursion.
            law = np.ones(1)
            for i in range(ai.M):
                prob = (np.arange(i+1)+1)/(i+2)
                law = np.r_[law*(1-prob),0.]+np.r_[0.,law*prob]
            mu = (np.arange(ai.M+1)+1)/(ai.M+2)
            v = law.dot(np.maximum(0,(1-mu)*gt[0]+mu*gt[1]))
            assert abs(np.sort(np.maximum(0,H*v-PRICE))[-2:].sum()-lines.loc[seed,'optimal'])<1e-12
        if mode=='mixed':
            assert (((old!=new)&(horizon>=128)&(n==0)).sum(1)==1).all()
    # Check every partial-history value by a Polya urn recurrence instead of beta-binomial PMF.
    for size in SIZES:
        k = np.arange(size+1)[:,None]
        law = np.ones((size+1,1))
        for i in range(ai.M):
            prob = (k+np.arange(i+1)+1)/(size+i+2)
            law = np.pad(law*(1-prob),((0,0),(0,1)))+np.pad(law*prob,((0,0),(1,0)))
        a = k+np.arange(ai.M+1)
        prob = (a+1)/(size+ai.M+2)
        value = 512*(gt[0]*(1-prob)+gt[1]*prob)
        use = ai.rollback(nets[0],g,np.ones_like(a),np.zeros_like(a),a,np.full_like(a,size+ai.M))
        before,oracle,delta,best = rewards(size,nets,g,gt)
        np.testing.assert_allclose((law*value*use).sum(1)-PRICE,before+delta,atol=2e-12,rtol=0)
        np.testing.assert_allclose((law*np.maximum(0,value)).sum(1)-PRICE,oracle+best,atol=2e-12,rtol=0)
    print(seed,'OK parents, replay, masked feedback, actions, budget, payoff, exact laws')
print('OK 24 agents, 960 arrays, 147456 paired mode episodes, 589824 partial episodes')
