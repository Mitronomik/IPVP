"""Independent paired statistics, eligibility and record checks. No simulator imports."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_1samp

eq = np.testing.assert_array_equal
ORDER = 'full h22 threshold calibrated rare clock nohistory hold seed1 seed2 seed3 paced'.split()


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=2.e-10,atol=2.e-14)


def read(p):
    with np.load(p,allow_pickle=False) as f:
        return dict(f)


def check_family(report,values):
    assert set(report)==set(values)
    ranks = []
    for key,v in values.items():
        assert v.shape==(128,) and np.isfinite(v).all()
        if np.ptp(v)==0:
            lo = hi = v[0]
            p = float(hi==0)
        else:
            c = ttest_1samp(v,0)
            p = c.pvalue
            lo,hi = c.confidence_interval()
        rec = report[key]
        close([v.mean(),lo,hi,p],[rec[k] for k in ('mean','low','high','p')])
        eq(rec['positive'],int((v>0).sum()))
        series = np.array([a.mean() for a in np.split(v,4)])
        close(series,rec['series'])
        ranks.append((p,key,lo>0 and (series>0).sum()>=3))
    last = 0.
    passed = set()
    for j,(p,key,direction) in enumerate(sorted(ranks)):
        last = min(1.,max(last,p*(len(ranks)-j)))
        close(report[key]['holm'],last)
        if last<=.05 and direction:
            passed.add(key)
        assert report[key]['passed']==(key in passed)
    return passed


def check_experiment(root,part,start,rep,cut):
    d = read(root/(part+'.npz'))
    p = read(root/(part+'-probe.npz'))
    v = read(root/(part+'-values.npz'))
    eq(d['modes'],ORDER)
    eq(d['seeds'],[(s,i) for s in range(start,start+4) for i in range(32)])
    q = d['route']
    assert q.shape==(128,10,48,12) and np.isin(q,range(5)).all()
    assert not (q[:,:,0]==1).any()
    payments = (q>=2).sum(2)
    assert (payments<=16).all()
    prior = np.zeros_like(q)
    prior[:,:,1:] = d['action'][:,:,:-1]
    proposal = np.take_along_axis(d['proposal'],q,axis=-1)
    final = np.where(proposal<0,prior,proposal)
    eq(d['action'],final)
    bill = np.take_along_axis(d['loss'],final,axis=-1)+.0006*(q>=2)+.00025*(final!=prior)
    close(bill,d['J'])
    used = (q[...,0]>=2).cumsum(2)-(q[...,0]>=2)
    eq(q[...,0],np.where((v['value'].mean(-1)>cut)&(used<16),v['paid'][...,0],v['free'][...,0]))
    eq(p['tokens'][:,0],p['tokens'][:,1])
    eq(p['tokens'][:,0],16-((d['switch']+8)//3))
    known = int((p['tokens'][:,0]>0).sum())
    assert known==rep['available']
    eq(p['buy'],(p['score'].mean(-1)>cut)&(p['tokens'][:,:,None,None]>0))
    close(rep['swapped'],p['buy'][...,0].mean((0,1)))
    eq(rep['order_flips'],np.count_nonzero(p['buy'][...,0]!=p['buy'][...,1]))
    costs = bill.mean(axis=2)
    for k,name in enumerate(ORDER):
        close(rep['J'][name],costs[:,:,k].mean())
        close(rep['means'][name],costs[:,:,k].mean(0))
        close(rep['purchases'][name],payments[:,:,k].mean(0))
    diffs = {ORDER[k]:(costs[:,:,k]-costs[:,:,0]).mean(1) for k in (1,2,3,4,6)}
    diffs['main'] = costs[:,0,1]+.0002-costs[:,0,0]
    diffs['null'] = payments[:,1,1]-payments[:,1,0]
    diffs['feedback'] = p['buy'][:,:,1,0].mean(1)-p['buy'][:,:,0,0].mean(1)
    passed = check_family(rep['tests'],diffs)
    wins = sum(costs[:,:,j].mean()<costs[:,:,3].mean() for j in (8,9,10))
    assert wins==rep['seed_wins']
    eq(rep['primary'],{'h22','threshold','calibrated','rare','null'}<=passed)
    eq(rep['practical'],len(passed)==8 and wins>=2 and known==128)
    print(part,q.size,'decisions validated, 8 contrasts, Holm,',known,'eligible lines')
    return rep['practical']


def main(root):
    original = json.loads((root.parent/'initial_checksums.json').read_text())
    for name,value in original.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
    print(len(original),'initial files identical after diagnostic fix')
    m = read(root/'models.npz')
    eq(m['inits'],[230821,230822,230823])
    assert np.isfinite(m['loss0']).all() and np.isfinite(m['loss1']).all()
    c = read(root/'calibration.npz')
    assert set(map(tuple,c['seeds']))=={(s,i) for s in range(230201,230205) for i in range(48)}
    for mode,key,g in [('full','cut','gate_grid'),('calibrated','price','price_grid')]:
        assert c[mode].shape==(len(c[g]),192,10)
        index = np.argmin([r.mean() for r in c[mode]])
        eq(c[g][index],m[key])
    t = read(root/'train.npz')
    assert set(map(tuple,t['seeds']))=={(s,i) for s in range(230101,230105) for i in range(160)}
    assert len(t['world'])==1280
    for mode in ('h22','explore','full'):
        q = t[mode+'_route']
        assert np.isfinite(t[mode+'_gain']).all()
        eq(t[mode+'_valid'],(q>=2).cumsum(1)-(q>=2)<16)
    report = json.loads((root/'summary.json').read_text())
    result = [check_experiment(root,k,s,report[k],float(m['cut'])) for k,s in [('test',231101),('confirm',231201)]]
    eq(all(result),report['passed'])
    print('H23 Life practical',report['passed'])


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B audit23.py RESULTS')
    main(Path(sys.argv[1]))
