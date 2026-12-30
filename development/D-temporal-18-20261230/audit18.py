"""Audit D-temporal-18 from Life trajectories, without importing analysis code."""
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


POLICIES = ['full','blank','shuffle','recent','direct','fixed']
TESTS = ['blank','shuffle','recent','mask','direct','fixed']


def evaluate(n,choices,data,fixed=False):
    route,grow = choices
    assert route in (0,1,2) and grow in (0,1) and (route==2 or route==grow)
    if n==9 or fixed:
        assert route==0
    fee = {3:180000,6:367920}[n] if route==2 else 0
    new = n+3*int(grow)
    unit = {3:32400,6:86400,9:162000}[new]
    total = 0.
    for step,(cur,old,mac,batches) in enumerate(data):
        assert min(cur,old)>=0 and np.isfinite(cur+old)
        charge = (fee+(0 if fixed else 12000)) if step==0 else 0
        q,unused = divmod(810000-charge,unit)
        assert mac==810000-unused and q==batches
        total += .8*cur+.2*old+5e-10*mac
    return total/4,new,fee


def totals(events):
    return {'events':len(events),'lines':len(set(events))}


def inspect(z,seed):
    ids,law = z['seeds'],z['law']
    EQ(ids,[(seed+i//32,i%32) for i in range(128)])
    order = [list(z['modes']).index(p) for p in POLICIES]
    log = z['log'][:,order]
    ledger = z['ledger'][:,order]
    executed = log[...,:2]
    panel = z['panel']
    choices,local,ok = z['local_action'],z['local'],z['local_valid']
    assert panel.shape==(128,4,2,2,4,4) and local.shape==(128,4,2,4,4)
    assert log.shape==(128,6,4,10) and ledger.shape==(128,6,4,4,4)
    assert choices.shape==(128,4,2,2) and ok.shape==(128,4)
    assert ok.dtype==np.bool_
    score = np.zeros((128,6,4))
    forks = np.zeros((128,4,2))
    age = np.zeros((128,4),int)
    names = ['eligible','capped','valid','two_records','1','2','3']+TESTS[:4]
    hits = {k:[] for k in names}
    profile = {}
    for j,key in enumerate(POLICIES):
        trials,expansions = [],[]
        for i in range(128):
            n = 3 if i%2==0 else 6
            last = None
            for d in range(4):
                r,g,n0,n1,_,price,ctrl = log[i,j,d,:7]
                assert n0==n and ctrl==(0 if key=='fixed' else 12000)
                assert key!='direct' or r!=2
                data = ledger[i,j,d]
                value,b,fee = evaluate(n,(r,g),data,key=='fixed')
                assert n1==b and price==fee
                score[i,j,d] = value
                if g:
                    expansions.append(i)
                if r==2:
                    trials.append(i)
                if j==0:
                    EQ(data,panel[i,d,int(r==2),int(g)])
                    assert ok[i,d]==(last is not None)
                    if d>=2:
                        hits['two_records'].append(i)
                    if last is None:
                        assert not choices[i,d].any() and not local[i,d].any()
                    else:
                        age[i,d] = d-last
                        hits[str(d-last)].append(i)
                        hits['valid'].append(i)
                        hits['eligible' if n<9 else 'capped'].append(i)
                        EQ(choices[i,d,0],(r,g))
                        for arm,(route,grow) in enumerate(choices[i,d]):
                            # Rebuild outcomes from the separate F/G x paid/unpaid panel.
                            path = panel[i,d,int(route==2),int(grow)]
                            EQ(path,local[i,d,arm])
                            forks[i,d,arm] = evaluate(n,(route,grow),path)[0]
                        if tuple(choices[i,d,1])!=(r,g):
                            hits['mask'].append(i)
                    if r==2:
                        last = d
                elif j<4:
                    if d==0 or (d==1 and j>1):
                        EQ(data,ledger[i,0,d])
                        EQ(executed[i,j,d],executed[i,0,d])
                    if tuple(executed[i,0,d])!=(r,g):
                        hits[key].append(i)
                n = b
        profile[key] = dict(loss=score[:,j].mean(),current=ledger[:,j,:,:,0].mean(),
                            old=ledger[:,j,:,:,1].mean(),mac=ledger[:,j,:,:,2].mean(),
                            final_old=ledger[:,j,3,3,1].mean(),trials=totals(trials),
                            growth=totals(expansions))

    delta = np.empty((128,6,4))
    main,controls = {},{}
    for t,name in enumerate(TESTS):
        if name=='mask':
            delta[:,t] = forks[...,1]-forks[...,0]
        else:
            delta[:,t] = score[:,POLICIES.index(name)]-score[:,0]
        stats_out = contrast(delta[:,t].sum(axis=1)/4.,ids[:,0])
        (main if t<4 else controls)[name] = stats_out
    main_ok,extra_ok = adjust(main),adjust(controls)
    exposure = {key:totals(hits[key]) for key in names[:4]}
    exposure['age'] = {key:totals(hits[key]) for key in ('1','2','3')}
    changed = {key:totals(hits[key]) for key in TESTS[:4]}
    coverage = min(len(set(hits[k])) for k in ['eligible']+TESTS[:4])>=12
    guard = bool(profile['full']['final_old']<=1.05*profile['fixed']['final_old'])
    primary = coverage and main_ok
    practical = primary and guard and extra_ok
    return dict(opportunity=exposure,changed=changed,main=main,controls=controls,profile=profile,
                coverage=coverage,guard=guard,primary=primary,practical=practical),dict(
                    ids=ids,law=law,action=executed,loss=score,age=age,local_action=choices,
                    local_loss=forks,gain=delta,paired=delta.sum(axis=2)/4.)


def verify(root,out):
    expected = dict(modes=POLICIES,contrasts=TESTS,inputs={})
    keys = set()
    with np.load(out/'paired.npz',allow_pickle=False) as a:
        for name,base in [('test',181101),('confirm',181201)]:
            path = root/(name+'.npz')
            expected['inputs'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path,allow_pickle=False) as z:
                table,arrays = inspect(z,base)
            expected[name] = table
            for key,arr in arrays.items():
                label = name+'_'+key
                keys.add(label)
                EQ(arr,a[label])
        assert keys==set(a.files)
    for k in ('primary','practical'):
        expected[k] = expected['test'][k] and expected['confirm'][k]
    expected['passed'] = expected['practical']
    n = compare(expected,json.loads((out/'summary.json').read_text()))
    print('Verified both cohorts, panel outcomes, local masks, budgets, statistics and gates.')
    print(n,'summary values and',len(keys),'paired arrays verified.')


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit18.py LIFE_RESULTS OWN_RESULTS')
    verify(*map(Path,sys.argv[1:]))
