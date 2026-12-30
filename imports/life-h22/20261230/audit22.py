"""Independent checks for H22 using only saved arrays. Does not import Life."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.stats import ttest_1samp

eq = np.testing.assert_array_equal
ORDER = 'full short medium legacy paced clock reverse threshold hold seed1 seed2 seed3'.split()


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-10,atol=2.e-14)


def loss12(shadow):
    legal = shadow['valid'][:,:37,1:]
    truth = shadow['truth'][:,:37,2,1:]
    assert legal.any(-1).all()
    return {str(h):np.nanmean(np.where(legal,(p-truth)**2,np.nan),axis=2).mean(1)
            for h,p in zip([1,4,12],shadow['pred'][:,:37,:,1:].transpose(2,0,1,3))}


def statistics(d,s,report):
    err = loss12(s)
    costs = dict(zip(ORDER,d['J'][:,0].mean(1).T))
    for k,j in costs.items():
        close(report['J'][k],j.mean())
        eq(np.bincount(d['route'][:,0,:,ORDER.index(k)].ravel(),minlength=5),report['counts'][k])
    for h,e in err.items():
        close(report['forecast_mse'][h],e.mean())
    diffs = {k:costs[k]-costs['full'] for k in ('short','legacy','threshold','paced','clock','reverse')}
    diffs['forecast'] = err['1']-err['12']
    tests = report['tests']
    assert set(diffs)==set(tests)
    adj,won = 0.,set()
    for i,(p,k) in enumerate(sorted((float(ttest_1samp(v,0).pvalue),k) for k,v in diffs.items())):
        delta = diffs[k]
        adj = min(1.,max(adj,(7-i)*p))
        a,b = ttest_1samp(delta,0).confidence_interval()
        series = np.mean(delta.reshape(4,32),axis=1)
        record = tests[k]
        close([delta.mean(),a,b,p,adj],[record[z] for z in ('mean','low','high','p','holm')])
        close(series,record['series'])
        eq(int((delta>0).sum()),record['positive'])
        if adj<.05 and a>0 and (series>0).sum()>=3:
            won.add(k)
        assert record['passed']==(k in won)
    wins = sum(int(costs[k].mean()<costs['paced'].mean()) for k in ORDER[-3:])
    assert wins==report['seed_wins']
    assert report['primary']==({'short','legacy','threshold','forecast'}<=won)
    assert report['practical']==(len(won)==7 and wins>=2)
    return report['practical']


def main(root):
    report = json.loads((root/'summary.json').read_text())
    with np.load(root/'models.npz') as m:
        eq(m['inits'],[220271,220272,220273])
        assert m['learning_curves'].shape==(3,16)
        assert all(np.isfinite(v).all() for v in m.values())
        assert m['threshold']==m['grid'][np.argmin(m['costs'])]
    with np.load(root/'train.npz') as t:
        ids = set(map(tuple,t['seeds']))
        assert len(ids)==832
        assert set(t['world'])==set(range(4))
        for mode in ('explore','paced'):
            q = t[mode+'_route']
            assert q.shape==(832,48) and not (q[:,0]==1).any()
            assert np.isin(q,range(5)).all()
            assert ((q>=2).sum(1)<=16).all()
            if mode=='explore':
                assert ((q>=2).sum(1)==16).all()
            else:
                assert ((q>=2).cumsum(1)<=1+np.arange(48)//3).all()
    passed = []
    for part,first in [('test',221101),('confirm',221201)]:
        with np.load(root/(part+'.npz')) as file, np.load(root/(part+'-shadow.npz')) as sh:
            d,s = dict(file),dict(sh)
        eq(d['seeds'],[(j,i) for j in range(first,first+4) for i in range(32)])
        assert not ids.intersection(map(tuple,d['seeds']))
        ids.update(map(tuple,d['seeds']))
        eq(d['modes'],ORDER)
        eq(d['worlds'],['main','null','last','false'])
        q = d['route'][:,0,:,0]
        used = (q>=2).cumsum(-1)-(q>=2)
        mask = np.ones((128,48,5),bool)
        mask[:,0,1] = False
        mask[:,:,2:] = used[...,None]<16
        eq(mask,s['valid'])
        eq(s['truth'][...,0],0.)
        eq(s['pred'][...,0],0.)
        close(s['pred'],s['individual'].mean(-1))
        assert np.isfinite(s['truth']).all() and np.isfinite(s['pred']).all()
        passed.append(statistics(d,s,report[part]))
        print(part,'7 paired tests, intervals, adjusted p, masks and 12 policy means verified')
    assert all(passed)==report['passed']
    print('Life-H22 practical criterion:',report['passed'])


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B audit22.py RESULTS')
    main(Path(sys.argv[1]))
