"""Descriptive decomposition only, outside the confirmatory families."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from audit13 import M, P, a10


def descriptive(x):
    assert len(x)==13
    mu = float(np.mean(x))
    d = 2.1788128296634177*float(np.std(x,ddof=1))/np.sqrt(13)
    return dict(mean=mu,low=mu-d,high=mu+d,positive=int((np.array(x)>0).sum()))


def short_vs_baseline(x):
    # Decompose gain over a baseline with its own past into
    # a one-step change on the recipient's past and the remaining history effect.
    i,t = np.where(x['buy'])
    toss = x['coin'][i,t]
    low = x['confidence'][i,t]<.75
    truth = x['phase'][i,t]
    base = x['L'][i,t]
    lag = t-x['F'][i]
    post = (lag>=0)&(lag<76)
    data = {}
    for m,mode in enumerate(M):
        change = (t>=x['S'][i]) & ((lag<0) if m==1 else True)
        role = x['start'][i] ^ change
        null = (m==2)&(lag>=0)&(lag<16)
        a,b = (np.where(null,x[k][2,i,t],x[k][0,i,t]) for k in 'AB')
        def signal(address):
            return np.where(address==role,a,b)
        def points(address):
            return (np.where(low,signal(address),base)==truth).astype(int)
        act = x['action'][0,m,0,i,t]
        width = x['width'][0,m,i,t]
        obs = np.where(signal(act)==truth,1,-3)*np.where(low==(act==0),1,-1)
        features,rec = a10.windows(obs,i,toss)
        short,med,long = features[:,8:11].T
        rule = np.where((short*long<0)&(med*long<0),4,32)
        row = {}
        for tag,length in [('rule',rule),('w32',np.full_like(width,32))]:
            ref = rec[np.arange(len(i)),np.searchsorted([4,12,32],length)]
            full = x['action'][0,m,P.index(tag),i,t]
            immediate = points(act)-points(ref)
            history = points(ref)-points(full)
            row[tag+'_width_match'] = float((width==length)[post].mean())
            row[tag+'_address_match'] = float((act==ref)[post].mean())
            for key,contrast in [('immediate',immediate),('history',history),('total',immediate+history)]:
                row[tag+'_'+key] = float(contrast[post].mean()/2)
            for k in (4,12,32):
                row[f'{tag}_by_{k}'] = float((immediate*(width==k))[post].mean()/2)
            np.testing.assert_allclose(sum(row[f'{tag}_by_{k}'] for k in (4,12,32)),
                                       row[tag+'_immediate'],atol=1e-14)
        data[mode] = row
    return data


def aggregate(folder):
    with (folder/'blocks.csv').open() as f:
        strong = [r for r in csv.DictReader(f) if r['world']=='strong']
    est = json.loads((folder/'summary.json').read_text())['worlds']['strong']['estimates']
    lines = []
    for seed in range(1201301,1201314):
        with np.load(folder/f'line_{seed}.npz',allow_pickle=False) as z:
            arrays = {k:z[k] for k in z if not k.startswith('train_')}
        a,b = (short_vs_baseline({k:x[i] for k,x in arrays.items()}) for i in [0,1])
        lines.append({m:{k:(a[m][k]+b[m][k])/2 for k in a[m]} for m in M})
    result = {}
    for mode in M:
        rows = [r for r in strong if r['mode']==mode]
        assert len(rows)==26
        def total(k):
            return sum(int(x[k]) for x in rows)
        def mean(k):
            return sum(float(x[k]) for x in rows)/len(rows)
        diagnostic = {k:descriptive([r[mode][k] for r in lines]) for k in lines[0][mode]}
        for k in ('rule','w32'):
            np.testing.assert_allclose(diagnostic[k+'_total']['mean'],est[mode+'_vs_'+k]['mean'],atol=1e-14)
        counts = dict(unanimous=total('post_unanimous'))
        for t in ('post','during','after'):
            stats = dict(steps=total(t+'_steps'),paid=total(t+'_paid'),
                         width=mean(t+'_width'),accuracy=mean(t+'_net'))
            for p in P[1:]:
                pre = t+'_'+p
                gain = stats['accuracy']-mean(pre)
                stats[p] = dict(gain=gain)
                if p.startswith('from_'):
                    stats[p].update({k:total(pre+'_'+k) for k in ('fixed','spoiled','length_changed','address_changed')})
                    np.testing.assert_allclose(stats[p]['fixed']-stats[p]['spoiled'],stats['steps']*gain,atol=1e-8)
            counts[t] = stats
        for d in (4,12,24):
            prefix = f'd{d}_'
            counts['d'+str(d)] = {p:mean(prefix+'net')-mean(prefix+p) for p in P[1:]}
        result[mode] = dict(splits=counts,additional=diagnostic)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    aggregate(Path(sys.argv[1]))
