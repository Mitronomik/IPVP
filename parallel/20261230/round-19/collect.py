"""Cross-branch assertions and independent measurement of matched-twin outcomes."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent


def twins():
    root = HERE/'twins'
    s = json.loads((root/'summary.json').read_text())
    for name in ('test','confirm'):
        d = np.load(root/(name+'.npz'),allow_pickle=False)
        np.testing.assert_array_equal(d['world'][:,0],d['world'][:,1])
        np.testing.assert_array_equal(d['x'][:,0,0],d['x'][:,1,0])
        assert (d['weights'][:,0]!=d['weights'][:,1]).any(1).all()
        score = d['estimate'].mean(-1)
        np.testing.assert_array_equal(d['grow'],score>.5*d['estimate'].std(-1))
        dist = ((d['pred']-d['goal'][:,None,None,:,None,:])**2).sum(-1)
        np.testing.assert_array_equal(d['pick'],dist.argmin(-1))
        led = d['ledger']
        losses = (.8*led[...,0]+.2*led[...,1]+5e-10*led[...,2]).mean(-1)
        current = losses[:,:,0]-losses[:,:,1]
        indicators = dict(growth_error=(score-current[:,:,None])**2,
            cost=np.take_along_axis(losses,d['grow'],axis=2),
            movement_error=((d['pred']-d['truth'][:,None,None])**2).sum(-1).mean((-1,-2)))
        actual = ((d['truth']-d['goal'][:,:,None])**2).sum(-1)
        sel = np.take_along_axis(actual[:,None,None],d['pick'][...,None],axis=-1)[...,0]
        indicators['distance'] = sel.mean(3)
        pvals = {}
        for k,a in indicators.items():
            delta = a[:,:,1].mean(1)-a[:,:,0].mean(1)
            mean,se = delta.mean(),delta.std(ddof=1)/np.sqrt(128)
            pvals[k] = 2*student.sf(abs(mean)/se,127) if se else float(not mean)
            row = s[name]['tests'][k]
            np.testing.assert_allclose([row['mean'],row['p']],[mean,pvals[k]],atol=1.e-12)
        holm = 0.
        for i,k in enumerate(sorted(pvals,key=pvals.get)):
            holm = max(holm,min(1.,(4-i)*pvals[k]))
            row = s[name]['tests'][k]
            np.testing.assert_allclose(row['holm'],holm,atol=1.e-12)
            assert row['passed']==(holm<=.05 and row['low']>0 and sum(x>0 for x in row['series'])>=3)
        for k,field in [('pick','changed_movement'),('grow','changed_growth')]:
            assert (d[k][:,:,0]!=d[k][:,:,1]).sum()==s[name][field]
        assert s[name]['primary']==s[name]['tests']['growth_error']['passed']
        assert s[name]['practical']==all(v['passed'] for v in s[name]['tests'].values())
    return s


def collect(roots):
    parts = [json.loads((r/'results/summary.json').read_text()) for r in roots]
    passed = {k:d['passed'] for k,d in zip(('life','routing','temporal','depth'),parts)}
    out = dict(passed=all(passed.values()),studies=passed,cohorts={},supplement=twins())
    for name in ('test','confirm'):
        a,b,c,d = [p[name] for p in parts]
        ids = np.load(roots[0]/'results'/(name+'.npz'),allow_pickle=False)
        q = ids['log'][:,0]
        paid,grew = q[...,0]==2,q[...,1]==1
        panel = ids['panel']
        loss = (.8*panel[...,0]+.2*panel[...,1]+5e-10*panel[...,2]).mean(-1)
        same = np.where(paid,loss[:,:,1,0]-loss[:,:,1,1],loss[:,:,0,0]-loss[:,:,0,1])
        growth = d['by_width']['full']['all']
        assert a['eligible']==growth['eligible']==b['counts']['available']['events']
        assert a['probes']==b['counts']['paid']['events']==paid.sum()
        assert a['growth']==grew.sum()
        assert growth['chosen']==q[...,4].sum()
        assert growth['useful']==((loss[:,:,0,0]>loss[:,:,0,1])&(q[...,2]<9)).sum()
        assert c['primary']==all(r['passed'] for r in c['main'].values())
        out['cohorts'][name] = dict(life=a,routing=dict(counts=b['counts'],tests=b['main']),
           growth=growth,growth_beat_same_payment_F=int((grew&(same>0)).sum()),
           movement=dict(profile=c['profile'],main=c['main'],controls=c['controls'],
                         primary=c['primary'],practical=c['practical']))
    return out


if __name__=='__main__':
    print(json.dumps(collect(list(map(Path,sys.argv[1:]))),indent=2,allow_nan=False))
