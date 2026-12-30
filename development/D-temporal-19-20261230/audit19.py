"""Audit D-temporal-19 from Life trajectories, without importing analysis code."""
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


POLICIES = ['full','blank','stale','shuffled','nod0','nograph']
LABELS = ['blank','shuffled','stale_change','interaction',
          'nod0','nograph','forecast_nod0','forecast_nograph']


def squared(a,b):
    x,y = np.moveaxis(a-b,-1,0)
    return x*x+y*y


def rebuild(data,moves,seed):
    ids,law,motor = data['seeds'],data['law'],data['motor']
    EQ(ids,[(seed+i//32,i%32) for i in range(128)])
    order = [list(moves['names']).index(k) for k in POLICIES]
    goal = moves['goal']
    p = moves['forecast'][:,:,order]
    y = moves['truth'][:,:,order]
    a = moves['action'][:,:,order]
    assert p.shape==y.shape==(128,4,6,4,4,5,2)
    assert a.shape==(128,4,6,4,4) and goal.shape==(128,4,4,2)
    assert motor.shape==law.shape==(128,4)
    for arr in (p,y,a,goal,moves['start'],moves['velocity']):
        assert np.isfinite(arr).all()
    assert np.isin(motor,[0,1,2,3]).all() and np.isin(law,[0,1]).all()
    EQ(y[:,:,:,:,0],np.repeat(y[:,:,:1,:,0],6,axis=2))
    EQ(p[:,0,0],p[:,0,2])
    EQ(y[:,0,0],y[:,0,2])
    reached,regret = np.empty(a.shape),np.empty(a.shape)
    # Work in the original coordinates and select the reported command's truth.
    at_goal = goal[:,:,None,:,None,:]
    best = np.full(a.shape,np.inf)
    possible = np.full(a.shape,np.inf)
    chosen = np.zeros(a.shape,int)
    for k in range(5):
        dst = squared(p[...,k,:],at_goal)
        better = dst<best
        best[better],chosen[better] = dst[better],k
        actual = squared(y[...,k,:],at_goal)
        reached[a==k] = actual[a==k]
        possible = np.minimum(possible,actual)
    EQ(chosen,a)
    regret[:] = reached-possible
    err = squared(p[:,:,:,:,0],y[:,:,:,:,0])
    diff = np.count_nonzero(a[...,0]!=a[:,:,:1,:,0],axis=3)
    loss = reached.reshape(128,4,6,16).mean(-1)
    first = reached[...,0].mean(-1)
    last = reached[...,3].mean(-1)
    forecast = err.reshape(128,4,6,20).mean(-1)
    waste = regret.reshape(128,4,6,16).mean(-1)
    gain = np.zeros((128,8))
    switched,same = np.empty((2,128,6))
    exposure = dict.fromkeys(LABELS[:3],0)
    kept = []
    transitions = 0
    for i,angles in enumerate(motor):
        flip = [t for t in (1,2,3) if angles[t]!=angles[t-1]]
        hold = [t for t in (1,2,3) if angles[t]==angles[t-1]]
        assert flip and hold
        transitions += len(flip)
        switched[i] = loss[i,flip].mean(0)
        same[i] = loss[i,hold].mean(0)
        for k,events in zip([1,3,2],[range(4),range(4),flip],strict=True):
            key = 'stale_change' if k==2 else POLICIES[k]
            if any(diff[i,t,k] for t in events):
                exposure[key] += 1
        for k,j in ((0,1),(1,3),(4,4),(5,5),(6,4),(7,5)):
            scores = loss if k<6 else forecast
            gain[i,k] = np.mean([scores[i,t,j]-scores[i,t,0] for t in range(4)])
        gain[i,2] = np.mean([loss[i,t,2]-loss[i,t,0] for t in flip])
        kept.append(np.mean([loss[i,t,2]-loss[i,t,0] for t in hold]))
        gain[i,3] = gain[i,2]-kept[-1]
    profile = {}
    for j,key in enumerate(POLICIES):
        profile[key] = dict(loss=loss[:,:,j].mean(),initial=first[:,:,j].mean(),
                            final=last[:,:,j].mean(),forecast=forecast[:,:,j].mean(),
                            regret=waste[:,:,j].mean(),different=int(diff[:,:,j].sum()),
                            change=switched[:,j].mean(),same=same[:,j].mean())
    main,controls = {},{}
    for k,name in enumerate(LABELS):
        (main if k<4 else controls)[name] = contrast(gain[:,k],ids[:,0])
    primary = adjust(main) and min(exposure.values())>=12
    practical = adjust(controls) and primary
    table = dict(main=main,controls=controls,profile=profile,coverage=exposure,changed=transitions,
                 unchanged=384-transitions,stale_same=np.mean(kept),primary=primary,practical=practical)
    return table,dict(ids=ids,law=law,motor=motor,loss=loss,initial=first,final=last,
                      forecast=forecast,regret=waste,different=diff,gain=gain)


def verify(root,out):
    expected = dict(modes=POLICIES,contrasts=LABELS,inputs={})
    keys = set()
    with np.load(out/'paired.npz',allow_pickle=False) as archive:
        for name,base in [('test',191101),('confirm',191201)]:
            paths = [root/(name+s) for s in ('.npz','-moves.npz')]
            for path in paths:
                expected['inputs'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(paths[0],allow_pickle=False) as d,np.load(paths[1],allow_pickle=False) as v:
                table,arrays = rebuild(d,v,base)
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
    print('Verified both cohorts, 98304 choices, all contrasts and gates.')
    print(n,'summary values and',len(keys),'paired arrays verified.')


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit19.py LIFE_RESULTS OWN_RESULTS')
    verify(*map(Path,sys.argv[1:]))
