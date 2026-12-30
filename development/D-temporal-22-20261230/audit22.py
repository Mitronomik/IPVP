"""Independent check of all readouts against original policy trajectories and shadows."""
import hashlib
from itertools import groupby
import json
from pathlib import Path
import sys
import numpy as np
from scipy import stats

EQ = np.testing.assert_array_equal
TRAJECTORIES = ['full','short','medium','legacy','paced','clock','reverse','threshold',
                'hold','seed1','seed2','seed3']
MODELS = ['full','seed1','seed2','seed3']
TESTS = ['four_zero','four_one','twelve_zero','twelve_one','twelve_four','twelve_legacy',
         'useful_short','useful_threshold','loss_short','loss_threshold']
METRICS = ['wrong_entry','tried','fell_back','returned_old','last_three','exact_three',
           'cheaper','useful','exact_useful']


def check(have, want):
    if isinstance(want,dict):
        assert have.keys() == want.keys()
        for k in want:
            check(have[k],want[k])
    elif isinstance(want,(float,np.floating)) or (
        isinstance(want,np.ndarray) and want.dtype.kind == 'f'
    ):
        np.testing.assert_allclose(have,want,rtol=3e-11,atol=2e-15)
    else:
        EQ(have,want)


def test_family(summary, vectors, names):
    p = []
    margins = []
    for v in vectors.T:
        if np.ptp(v):
            test = stats.ttest_1samp(v,0.)
            p.append(float(test.pvalue))
            margins.append(test.confidence_interval())
        else:
            p.append(float(v[0]==0.))
            margins.append((v[0],v[0]))
    order = np.argsort(p)
    adjusted = np.minimum(1,np.maximum.accumulate(np.sort(p)*np.arange(len(p),0,-1)))
    passed = []
    for key,v,raw,lim,adj in zip(names,vectors.T,p,margins,adjusted[order.argsort()]):
        means = v.reshape(4,32).mean(axis=-1)
        good = bool(adj<=.05 and lim[0]>0 and (means>0).sum()>=3)
        check(summary[key],dict(mean=v.mean(),series=means,low=lim[0],high=lim[1],p=raw,
                                holm=adj,lines=128,positive=(v>0).sum(),
                                negative=(v<0).sum(),passed=good))
        passed.append(good)
    return all(passed)


def after_switch(d):
    # Reconstruct the 12 policies jointly from recorded route choices.
    q = d['route'][:,0]
    applied = np.zeros_like(q)
    j = np.zeros(q.shape)
    ix = np.arange(len(q))[:,None]
    for t in range(q.shape[1]):
        carry = applied[:,t-1]
        proposed = d['proposal'][ix,0,t,q[:,t]]
        applied[:,t] = np.where(proposed==-1,carry,proposed)
        mse = d['loss'][ix,0,t,applied[:,t]]
        j[:,t] = mse + .0006*(q[:,t]>1) + .00025*(carry!=applied[:,t])
    EQ(applied,d['action'][:,0])
    check(d['J'][:,0],j)
    cls = np.array([-1,0,0,0,0,0,0,1,2])
    runs,flags,bills,hold,use,cost = [],[],[],[],[],[]
    for i,causes in enumerate(d['cause'][:,0]):
        entry = 0
        count = duration = 0
        earned = np.zeros(len(TRAJECTORIES))
        spent = np.zeros_like(earned)
        for new,events in groupby(causes):
            a = entry
            length = len(list(events))
            entry += length
            if a==0 or length<3:
                continue
            before = applied[i,a-1]
            rows = applied[i,a:entry]
            old = cls[before]
            hit = cls[rows]==new
            bad = old!=new
            ever = hit.sum(axis=0)>0
            first = hit.argmax(0)
            failed = ~hit & (np.arange(length)[:,None]>first) & ever
            back = ((cls[rows]==old)&failed).any(0)&(old==causes[a-1])
            late = hit[-3:].sum(0)==3
            if new==0:
                target = d['target'][i,0,entry-3:entry,None]+1
                exact = (rows[-3:]==target).all(0)
            else:
                exact = late
            actual = sum(j[i,a:entry])
            frozen = sum(d['loss'][i,0,t,before] for t in range(a,entry))
            cheaper = actual < frozen-1e-14
            good = bad & late & cheaper
            flags.append(np.column_stack((bad,ever,failed.any(0),back,late,exact,
                                           cheaper,good,bad & exact & cheaper)))
            runs.append([i,a,entry,causes[a-1],new])
            bills.append(actual)
            hold.append(frozen)
            earned += good
            spent += actual
            count += 1
            duration += length
        assert count>0
        use.append(earned/count)
        cost.append(spent/duration)
    return dict(runs=np.array(runs),flags=np.array(flags),bill=np.array(bills),
                frozen=np.array(hold),useful=np.array(use),J=np.array(cost))


def score(y,p,historical,mask):
    out = dict(events=mask.sum(),lines=mask.any(1).sum())
    if not mask.any():
        return out
    for j,h in enumerate((1,4,12)):
        obs = y[:,:,j][mask]
        model = p[:,:,j][mask]
        immediate = p[:,:,0][mask]
        signed = np.abs(obs)>1e-14
        mse = lambda prediction: np.square(obs-prediction).mean()
        out[str(h)] = dict(mse=mse(model),bias=(model-obs).mean(),zero=mse(0),
                           one=mse(immediate),repeated=mse(h*immediate),
                           four=mse(p[:,:,1][mask]),legacy=mse(historical[mask]),
                           nonzero=signed.sum(),right_sign=((np.sign(obs)==np.sign(model))&signed).sum())
    return out


def evaluate(d,shadow,z,report):
    check(d['modes'],TRAJECTORIES)
    a = after_switch(d)
    f = a['flags']
    check(report['segments'],len(f))
    check(report['ticks'],sum(row[2]-row[1] for row in a['runs']))
    for k,label in enumerate(TRAJECTORIES):
        group = f[:,k]
        record = dict(zip(METRICS,group.sum(0)))
        record.update(tried_wrong=(group[:,0]&group[:,1]).sum(),
                      last_three_wrong=(group[:,0]&group[:,4]).sum(),
                      mean_useful=a['useful'][:,k].mean(),J=a['J'][:,k].mean())
        check(report['retention'][label],record)

    t = np.arange(1,37)
    assert shadow['valid'][:,1:37,1].all()
    y = shadow['truth'][:,1:37,:,1]
    p = shadow['individual'][:,1:37,:,1,:]
    ensemble = shadow['pred'][:,1:37,:,1]
    check(ensemble,p.mean(axis=3))
    pred = np.concatenate([ensemble[...,None],p],axis=3)
    old = shadow['legacy'][:,1:37,1]
    lo = (t>=d['bounds'][:,0,None])&(t<d['bounds'][:,1,None])
    change = np.diff(d['cause'][:,0,:37],axis=1)!=0
    same = d['action'][:,0,:36,0]==d['proposal'][:,0,1:37,1]
    masks = dict(all=np.ones_like(lo),low=lo,high=~lo,repeat=~change,switch=change,
                 same=same,replace=~same)
    cols = []
    for k,label in enumerate(MODELS):
        r = report['models'][label]
        forecasts = pred[:,:,:,k]
        check(r['scores'],{name:score(y,forecasts,old,mask) for name,mask in masks.items()})
        h1,h4,h12 = np.moveaxis(forecasts,2,0)
        def gain(pos,reference):
            target = y[:,:,pos]
            return ((target-reference)**2-(target-forecasts[:,:,pos])**2).mean(1)
        j = TRAJECTORIES.index(label)
        values = np.column_stack((gain(1,0),gain(1,h1),gain(2,0),gain(2,h1),gain(2,h4),
                                  gain(2,old),a['useful'][:,j]-a['useful'][:,1],
                                  a['useful'][:,j]-a['useful'][:,7],a['J'][:,1]-a['J'][:,j],
                                  a['J'][:,7]-a['J'][:,j]))
        primary = test_family(r['main'],values[:,:6],TESTS[:6])
        practical = test_family(r['controls'],values[:,6:],TESTS[6:]) and primary
        assert primary==r['primary'] and practical==r['practical']
        if k==0:
            assert primary==report['primary'] and practical==report['practical']
        cols.append(values)
    a.update(seeds=d['seeds'],delta=y,forecast=pred,legacy=old,high=~lo,switched=change,
             unchanged_action=same,contrast=np.stack(cols,axis=1))
    check(z,a)
    print(len(a),'arrays,',len(f),'segments,',len(TESTS)*len(MODELS),'paired tests verified')


def audit(root,out):
    summary = json.loads((out/'summary.json').read_text())
    check(summary['horizons'],[1,4,12])
    check(summary['modes'],TRAJECTORIES)
    check(summary['versions'],MODELS)
    check(summary['fields'],METRICS)
    check(summary['contrasts'],TESTS)
    for name in ('test','confirm'):
        print(name)
        data = []
        for suffix in ('.npz','-shadow.npz'):
            filename = name+suffix
            path = root/filename
            assert hashlib.sha256(path.read_bytes()).hexdigest()==summary['inputs'][filename]
            with np.load(path,allow_pickle=False) as src:
                data.append(dict(src))
        with np.load(out/(name+'.npz'),allow_pickle=False) as saved:
            evaluate(*data,dict(saved),summary[name])
    for key in ('primary','practical'):
        assert summary[key]==(summary['test'][key] and summary['confirm'][key])
    assert summary['passed']==summary['practical']
    print('D-temporal forecasts',summary['primary'],'practical',summary['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit22.py LIFE_RESULTS OWN_RESULTS')
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
