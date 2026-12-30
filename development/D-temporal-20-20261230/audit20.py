"""Audit D-temporal-20 from Life trajectories, without importing analysis code."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy import stats

EQ = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-12,rtol=1.e-10,equal_nan=False)


def compare(expected,found,key='summary'):
    if isinstance(expected,dict):
        assert isinstance(found,dict) and expected.keys()==found.keys(),key
        return sum(compare(v,found[k],key+'.'+k) for k,v in expected.items())
    if isinstance(expected,list):
        assert isinstance(found,list) and len(expected)==len(found),key
        return sum(compare(v,found[i],key+'['+str(i)+']') for i,v in enumerate(expected))
    if type(expected) in (str,int,bool):
        assert type(found) is type(expected) and found==expected,key
    else:
        assert type(found) is float,key
        close(expected,found)
    return 1


def contrast(values,groups):
    mu = float(np.mean(values))
    if np.min(values)==np.max(values):
        low = high = mu
        p = float(mu==0.)
    else:
        low,high = stats.t.interval(.95,df=len(values)-1,loc=mu,scale=stats.sem(values))
        p = stats.ttest_1samp(values,0).pvalue
    means = [np.mean([v for v,s in zip(values,groups,strict=True) if s==g])
             for g in sorted(set(groups))]
    return dict(mean=mu,low=low,high=high,p=p,series=means,
                positive=int(np.count_nonzero(values>0)),
                negative=int(np.count_nonzero(values<0)),lines=len(values))


def adjust(table):
    seq = sorted(table,key=lambda k:table[k]['p'])
    scores = np.maximum.accumulate([table[k]['p']*(len(seq)-i) for i,k in enumerate(seq)])
    for name,q in zip(seq,scores):
        r = table[name]
        r['holm'] = min(1.,q)
        r['passed'] = bool(q<=.05 and r['low']>0 and np.count_nonzero(np.array(r['series'])>0)>=3)
    return all(r['passed'] for r in table.values())


POLICIES = ['full','stale','nohistory']
CHECKS = ['switch_acc','switch_J','return_acc','return_J','interaction_acc','interaction_J',
          'repeat_acc','repeat_J','switch_margin','return_margin']


def rebuild(z,seed):
    ids,y,n,tariff,mse = (z[k] for k in ('seeds','cause','width','tariff','loss'))
    m = list(z['modes'])
    cols = list(map(m.index,POLICIES))
    EQ(ids,[(seed+i//32,i%32) for i in range(128)])
    assert np.isin(n,[3,6]).all() and np.isin(y,[0,1,2]).all()
    assert y.shape==(128,3,4) and n.shape==(128,)
    assert tariff.shape==(128,4,4) and mse.shape==(128,3,4,9)
    assert np.isfinite(mse).all() and np.min(mse)>=0
    assert np.isfinite(tariff).all() and np.min(tariff)>=0
    EQ(tariff[:,:,0],0)
    # Start with raw posterior and determine actions independently.
    prob,route,node = z['prob'][...,cols,:],z['route'][...,cols],z['node'][...,cols]
    assert prob.shape==(128,3,4,3,3) and np.isfinite(prob).all() and np.min(prob)>=0
    close(prob.sum(-1),np.ones((128,3,4,3)))
    assert np.min(node)>=0 and (node<n[:,None,None,None]).all()
    assert np.isin(route,np.arange(4)).all()
    EQ(route[...,0],route[...,1])
    EQ(route[...,0],route[...,2])
    for t in range(4):
        EQ(prob[:,:,t,1],prob[:,:,max(t-1,0),0])
        EQ(node[:,:,t,1],node[:,:,max(t-1,0),0])
    guess = np.zeros_like(node)
    confidence = prob[...,0].copy()
    for c in (1,2):
        better = prob[...,c]>confidence
        guess[better] = c
        confidence[better] = prob[...,c][better]
    a = np.select([confidence<.60,guess==0,guess==1],[0,node+1,7],default=8)
    EQ(a,z['action'][...,cols])
    i,j,t = np.indices(y.shape)
    fee = tariff[i,t,route[...,0]]
    loss = np.stack([mse[i,j,t,pick] for pick in np.moveaxis(a,-1,0)],axis=-1)
    cost = loss+np.sign(a)*.00025+fee[...,None]
    right = (guess==y[...,None]).astype(int)
    # Reduce matched histories one lineage at a time and verify the actual transitions.
    indicator = np.zeros(128,dtype=int)
    gain = np.zeros((128,4,2))
    utility = np.zeros_like(gain)
    changed = np.zeros_like(gain,dtype=bool)
    for r,true in enumerate(y):
        for labels in true.T:
            assert set(labels)=={0,1,2}
        EQ(true[:,0],true[:,1])
        assert (true[:,2]!=true[:,1]).all()
        group = []
        for A,_,B,C in true:
            group.append(0 if C==A else 1 if C==B else 2)
        assert len(set(group))==1
        indicator[r] = group[0]
        for c in (1,2):
            gain[r,:,c-1] = (right[r,:,:,0]-right[r,:,:,c]).sum(0)/3
            utility[r,:,c-1] = (cost[r,:,:,c]-cost[r,:,:,0]).sum(0)/3
            changed[r,:,c-1] = (a[r,:,:,0]!=a[r,:,:,c]).any(0)
    for s in np.unique(ids[:,0]):
        EQ(np.bincount(indicator[ids[:,0]==s],minlength=3),[12,10,10])
    A = indicator==0
    samples = dict(switch_acc=gain[:,2,0],switch_J=utility[:,2,0],
                   return_acc=gain[A,3,0],return_J=utility[A,3,0],
                   interaction_acc=gain[:,2,0]-gain[:,1,0],
                   interaction_J=utility[:,2,0]-utility[:,1,0],
                   repeat_acc=gain[:,1,1],repeat_J=utility[:,1,1],
                   switch_margin=utility[:,2,1]+.00025,return_margin=utility[A,3,1]+.00025)
    primary,control = {},{}
    for k,x in samples.items():
        g = ids[:,0] if len(x)==128 else ids[A,0]
        (primary if k in CHECKS[:6] else control)[k] = contrast(x,g)
    exposure = dict(stale_switch=int(changed[:,2,0].sum()),stale_return=int(changed[A,3,0].sum()),
                    history_repeat=int(changed[:,1,1].sum()))
    p = adjust(primary) and all(exposure[k]>=12 for k in ('stale_switch','stale_return'))
    q = adjust(control) and p and exposure['history_repeat']>=12
    profile = {}
    groups = [np.arange(128)]*3+[np.flatnonzero(indicator==k) for k in range(3)]
    for k,(key,L) in enumerate(zip(['first','repeat','switch','return','keep','third'],groups)):
        t = min(k,3)
        info = {}
        for j,name in enumerate(POLICIES):
            picked = a[L,:,t,j]
            ok = right[L,:,t,j]
            info[name] = dict(accuracy=ok.mean(),J=cost[L,:,t,j].mean(),mse=loss[L,:,t,j].mean(),
                 confidence=confidence[L,:,t,j].mean(),declines=int(np.count_nonzero(picked==0)),
                 incorrect_accepted=int(np.count_nonzero((ok==0)&(picked>0))),
                 actions_changed=int(np.count_nonzero(picked!=a[L,:,t,0])))
        profile[key] = dict(lines=len(L),events=len(L)*3,modes=info)
    d = dict(ids=ids,kind=indicator,cause=y,route=route[...,0],action=a,guess=guess,confidence=confidence,
             mse=loss,J=cost,fee=fee,accuracy_gain=gain,cost_gain=utility)
    d.update({'contrast_'+k:v for k,v in samples.items()})
    return dict(main=primary,controls=control,coverage=exposure,profile=profile,primary=p,practical=q,
                unshifted_J=dict(switch=utility[:,2,1].mean(),returning=utility[A,3,1].mean())),d


def verify(root,out):
    expected = dict(modes=POLICIES,contrasts=CHECKS,inputs={},margin=.00025)
    keys = set()
    with np.load(out/'paired.npz',allow_pickle=False) as archive:
        for name,base in [('test',201101),('confirm',201201)]:
            p = root/(name+'.npz')
            expected['inputs'][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
            with np.load(p,allow_pickle=False) as z:
                table,arrays = rebuild(z,base)
            expected[name] = table
            for key,arr in arrays.items():
                label = name+'_'+key
                keys.add(label)
                EQ(archive[label],arr)
        assert keys==set(archive.files)
    for key in ('primary','practical'):
        expected[key] = expected['test'][key] and expected['confirm'][key]
    expected['passed'] = expected['practical']
    n = compare(expected,json.loads((out/'summary.json').read_text()))
    print('Both cohorts and 3072 events, 3 diagnostic modes, 20 paired contrasts and all gates verified.')
    print(n,'summary fields and',len(keys),'paired arrays verified.')


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit20.py LIFE_RESULTS OWN_RESULTS')
    verify(*map(Path,sys.argv[1:]))
