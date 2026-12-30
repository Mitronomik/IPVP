"""Audit D-routing-20 by direct enumeration of all permutations within each history."""
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_1samp

LABELS = ['skip','knockout','reverse','neutral','random','allocation','type','timing']
PERM = np.array(list(itertools.permutations(range(4))))


def close(a,b):
    if b is None:
        assert a is None
    else:
        np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-12)


def check_family(table,lines,labels):
    flags = []
    pvals = {}
    for key,x in zip(labels,lines.T,strict=True):
        if np.ptp(x):
            r = ttest_1samp(x,0.)
            lo,hi = r.confidence_interval()
            p = float(r.pvalue)
        else:
            lo = hi = x[0]
            p = float(x[0]==0)
        row = table[key]
        pvals[key] = p
        close([row[k] for k in ('mean','low','high','p')],[x.mean(),lo,hi,p])
        assert row['positive']==(x>0).sum() and row['negative']==(x<0).sum()
        close(row['series'],[a.mean() for a in np.split(x,4)])
    for key,p in pvals.items():
        adjusted = min(1.,max(q*sum(v>=q for v in pvals.values()) for q in pvals.values() if q<=p))
        row = table[key]
        close(row['holm'],adjusted)
        ok = adjusted<=.05 and row['low']>0 and sum(x>0 for x in row['series'])>=3
        assert ok==row['passed']
        flags.append(ok)
    return all(flags)


def randomize(cost,routes):
    """Mean cost over all 24 reorderings and those holding paid slots fixed."""
    permuted = routes[PERM]
    keep = ((permuted>0)==(routes>0)).all(axis=1)
    result = cost[np.arange(4),permuted]
    actual = result[0]
    uniform,within = result.mean(0),result[keep].mean(0)
    return np.stack((uniform-actual,within-actual,uniform-within),axis=1)


def counted(mask):
    return {'events':int(mask.sum()),'lines':int(np.count_nonzero(mask.reshape(128,-1).any(1)))}


def check_cases(z,data,s):
    modes = z['modes'].tolist()
    f = modes.index('full')
    b = modes.index('blind')
    choice = z['route'][...,f]
    action = z['action'][...,f]
    qa = z['qaction']
    tariff = z['tariff']
    err = z['loss']
    score = z['scores']
    before = z['action'][...,b]
    prob = z['qprob']
    node = z['qnode']
    width = z['width']
    for k in ['seeds','cause','width','tariff','qaction']:
        np.testing.assert_array_equal(z[k],data[k])
    np.testing.assert_array_equal(choice,data['route'])
    np.testing.assert_array_equal(before,qa[...,0])
    mse = np.zeros_like(qa,dtype=float)
    price = np.zeros_like(mse)
    repair = np.zeros_like(mse)
    alternative = np.zeros_like(choice)
    for i,r,d in np.ndindex(128,3,4):
        row = (i,r,d)
        q = int(choice[row])
        assert q==min(range(4),key=score[row].__getitem__)
        assert action[row]==qa[row][q]
        alternative[row] = min(range(4),key=lambda j:float(score[row][j]-tariff[i,d,j]))
        for j in range(4):
            pred = prob[row][j]
            diagnosis = max(range(3),key=pred.__getitem__)
            a = 0 if pred[diagnosis]<.60 else [int(node[row][j])+1,7,8][diagnosis]
            assert a==qa[row][j] and (0<=a<=width[i] or a in (7,8))
            mse[row][j] = err[row][a]
            price[row][j] = tariff[i,d,j]
            repair[row][j] = .00025 if a else 0.
    cost = mse+repair+price
    take = (*np.indices(choice.shape),choice)
    actual = cost[take]
    close(mse,data['mse'])
    close(cost,data['J'])
    close(actual,data['actual'])
    close(alternative,data['no_price'])
    close(cost[(*np.indices(choice.shape),alternative)]-actual,data['tariff_gain'])
    close(data['parts'],np.stack([v[...,0]-v[take] for v in (mse,repair,price)],axis=-1))
    close(data['parts'].sum(-1),data['gain'][...,0])
    direct = cost-actual[...,None]
    close(direct,data['gain'][...,:4])
    close(cost.mean(-1)-actual,data['gain'][...,4])
    perm = np.empty((128,3,4,3))
    price_perm = np.empty_like(perm)
    for i,r in np.ndindex(128,3):
        perm[i,r] = randomize(cost[i,r],choice[i,r])
        price_perm[i,r] = randomize(price[i,r],choice[i,r])
    close(perm,data['gain'][...,5:])
    close(data['gain'][...,6]+data['gain'][...,7],data['gain'][...,5])
    close(data['gain'].mean((1,2)),data['paired'])
    for j,key in enumerate(LABELS[:4]):
        close(cost[...,j].mean(),s['J'][key])
    close(cost.mean(),s['J']['random'])
    close(cost.min(-1).mean(),s['J']['oracle'])
    close(actual.mean(),s['J']['full'])
    assert s['best_fixed']==min(LABELS[:4],key=s['J'].__getitem__)
    paid = choice>0
    mixed = (paid.sum(2)>0)&(paid.sum(2)<4)
    variety = np.array([[len(set(x)-{0})>1 for x in rows] for rows in choice])
    counts = dict(paid=counted(paid),skip=counted(~paid),mixed=counted(mixed),diverse=counted(variety))
    assert counts==s['counts']
    enough = min(c['lines'] for c in counts.values())>=12
    assert enough==s['coverage']
    main = check_family(s['main'],data['paired'][:,:5],LABELS[:5])
    controls = check_family(s['controls'],data['paired'][:,5:],LABELS[5:])
    assert main==s['primary'] and (enough and main and controls)==s['practical']
    diag = s['diagnostic']
    for j,term in enumerate(('mse_gain','repair_gain','price')):
        close(diag[term],data['parts'][...,j].mean()*(1 if j<2 else -1))
    for j,label in [(1,'type'),(2,'timing')]:
        close(diag[label+'_price'],price_perm[...,j].mean())
        close(diag[label+'_error'],(perm[...,j]-price_perm[...,j]).mean())
    assert diag['changed_by_price']==counted(choice!=alternative)
    close(diag['gain_from_pricing'],data['tariff_gain'].mean())
    close(diag['uniform_paid_gain'],np.where(paid,cost[...,1:].mean(-1)-actual,0.).mean())
    assert diag['changes_by_q']==[int(((choice==q)&(action!=before)).sum()) for q in range(4)]
    gains = cost[...,0]-actual
    possible = cost[...,1:].min(-1)<cost[...,0]
    for key,mask in [('all',np.ones_like(paid))]+[(n,data['cause']==j) for j,n in enumerate(
            ('self','motor','world'))]+[(str(n),np.broadcast_to(width[:,None,None]==n,paid.shape)) for n in (3,6)]:
        group = s['groups'][key]
        for field,sub in [('n',np.ones_like(paid)),('paid',paid),('beneficial',paid&(gains>0)),
                          ('harmful',paid&(gains<0)),('tie',paid&(gains==0)),('changed',action!=before),
                          ('useful_skip_missed',~paid&possible),('paid_wrong_type',paid&(gains<=0)&possible)]:
            assert group[field]==counted(sub&mask)
        close(group['paid_gain'],gains[paid&mask].mean() if (paid&mask).any() else None)
        close(group['mean_gain'],gains[mask].mean() if mask.any() else None)
        close(group['regrets'],(actual-cost.min(-1))[mask].mean() if mask.any() else None)
        assert group['probe_counts']==np.bincount(choice[mask],minlength=4).tolist()


def audit(root,out):
    summary = json.loads((out/'summary.json').read_text())
    assert summary['contrasts']==LABELS
    with np.load(out/'paired.npz',allow_pickle=False) as raw:
        for part,first in [('test',201101),('confirm',201201)]:
            path = root/(part+'.npz')
            assert summary['inputs'][path.name]==sha256(path.read_bytes()).hexdigest()
            with np.load(path,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['seeds'],[(s,i) for s in range(first,first+4) for i in range(32)])
                data = {k[len(part)+1:]:raw[k] for k in raw.files if k.startswith(part+'_')}
                check_cases(z,data,summary[part])
            print(part,'1536 decisions, 6144 alternative outcomes, 9216 permutations, 8 corrected tests OK')
    for flag in ('primary','practical'):
        assert summary[flag]==all(summary[k][flag] for k in ('test','confirm'))
    assert summary['passed']==summary['practical']
    print('Independent audit passed, scientific criterion',summary['passed'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit20.py LIFE_RESULTS OWN_RESULTS')
    audit(*map(Path,sys.argv[1:]))
