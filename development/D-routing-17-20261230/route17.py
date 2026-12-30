"""D-routing-17. Evaluate changed routing from the consequences of chosen actions."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student


def estimate(diff):
    """One paired gain per lineage. Positive favours adaptive routing."""
    n = len(diff)
    if n<4 or n%4 or diff.shape!=(n,) or not np.isfinite(diff).all():
        raise ValueError('Expected four equal batches of finite paired differences')
    mean = float(diff.mean())
    se = float(diff.std(ddof=1)/np.sqrt(n)) if np.ptp(diff) else 0.
    half = float(student.ppf(.975,n-1)*se)
    p = float(2*student.sf(abs(mean)/se,n-1)) if se else float(mean==0.)
    return dict(mean=mean,low=mean-half,high=mean+half,p=p,
                series=diff.reshape(4,-1).mean(1).tolist(),
                wins=int((diff>0).sum()),losses=int((diff<0).sum()))


def holm(rows):
    prev = 0.
    for i,r in enumerate(sorted(rows.values(),key=lambda z:z['p'])):
        prev = max(prev,min(1.,(len(rows)-i)*r['p']))
        r['holm'] = prev
        r['passed'] = bool(prev<=.05 and r['low']>0 and sum(v>0 for v in r['series'])>=3)
    return bool(rows) and all(r['passed'] for r in rows.values())


def read(path):
    with np.load(path,allow_pickle=False) as archive:
        d = dict(archive)
        if len(archive.files)!=len(d) or not all(np.isfinite(a).all() for a in d.values()):
            raise ValueError('Invalid archive')
    return d


# Array indices fixed by Life-H17 before the experiment.
ID = dict(full=0,frozen=4,lag=5,direct=6,fixed=7,allT=8)
PRIMARY = ('frozen','lag')
EXTRA = ('frozen','lag','direct','fixed','allT')
PIN = 12


def validate(data):
    ids,law,gap,log,scores,prior = (data[k] for k in ('seeds','law','gap','log','scores','prior'))
    eq = np.testing.assert_array_equal
    eq(ids,[(j,k) for j in range(171101,171105) for k in range(32)])
    assert law.shape==gap.shape==(128,5)
    assert log.shape==(128,9,5,16) and scores.shape==prior.shape==(128,9,5,3)
    assert all(v.dtype==np.int64 for v in (ids,law,gap))
    assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in (log,scores,prior))
    assert np.isin(law,[0,1]).all() and (gap[:,0]==0).all()
    assert np.isin(gap[:,1:],[1,4]).all()
    pairs = (law[:,1:]!=law[:,:-1])+2*(gap[:,1:]==4)
    eq(np.sort(pairs,axis=1),np.broadcast_to(np.arange(4),pairs.shape))
    for name,i in ID.items():
        rec = log[:,i]
        n,after,arm,action,write,key,val = np.moveaxis(rec[...,:7],-1,0)
        eq(n[:,0],3+3*(ids[:,1]%2))
        eq(n[:,1:],after[:,:-1])
        eq(after,n+3*action)
        assert np.isin(after,[3,6,9,12]).all() and np.isin(arm,[0,1,2]).all()
        assert np.isin(action,[0,1]).all() and np.isin(write,[0,1]).all()
        assert (rec[...,9:]>=0).all() and (write[:,-1]==0).all()
        paid = arm==2
        eq(arm[~paid],action[~paid])
        eq(key,val)
        chosen = scores[:,i].argmax(axis=-1)
        if name=='direct':
            chosen = scores[:,i,:,:2].argmax(axis=-1)
        elif name=='fixed':
            chosen.fill(0)
        elif name=='allT':
            chosen.fill(2)
        else:
            chosen[:,0] = 2
        eq(arm,np.where(n==PIN,0,chosen))
        u = n*(n+6)
        unit = 1200*after*(after+6)
        fee = (1360*(u+(n+3)*(n+9))+240*u)*paid
        reserve = 0 if name=='fixed' else 12000
        steps = (810000-reserve-fee)//unit
        memory = 4000*(key>=0)+8000*write
        between = 1200*u*gap
        eq(rec[...,12],steps)
        eq(rec[...,13],fee)
        eq(rec[...,14],between)
        eq(rec[...,15],memory)
        eq(rec[...,11],120000+between+steps*unit+memory+fee)
    for i in [ID['frozen'],ID['lag']]:
        eq(prior[:,i,0],prior[:,0,0])
        eq(scores[:,i,0],scores[:,0,0])
        eq(log[:,i,0,:4],log[:,0,0,:4])


def gains(parts,section):
    target = parts[:,0,section].mean(axis=1)
    return {name:parts[:,ID[name],section].mean(axis=1)-target for name in EXTRA}


def coverage(full,prior,others):
    """Count only real opportunities after the common initial trial."""
    def measure(where):
        return dict(n=int(where.sum()),lines=int(where.any(axis=1).sum()))
    available = full[:,1:,0]<PIN
    paid = full[:,1:,2]==2
    prior_paid = prior[:,1:].argmax(axis=-1)==2
    counts = dict(T=measure(available&paid),D=measure(available&~paid),
                  add_T=measure(available&paid&~prior_paid),drop_T=measure(available&~paid&prior_paid),
                  revised=measure(available&(paid!=prior_paid)))
    for k,item in others.items():
        counts[k] = measure(available&(item[:,1:,0]<PIN)&(paid!=(item[:,1:,2]==2)))
    enough = min(counts[k]['n'] for k in ('T','D'))>=16 and all(
             counts[k]['lines']>=8 for k in ('T','D','revised','frozen','lag'))
    return counts,enough


def margins(full,other):
    first_diff = full[...,2]!=other[...,2]
    first = np.where(first_diff.any(axis=1),first_diff.argmax(axis=1)+1,0)
    return np.bincount(first,minlength=6).tolist()


def profile(rec):
    n,after,arm,action = np.moveaxis(rec[...,:4],-1,0)
    return dict(by_fork=[np.bincount(col.astype(int),minlength=3).tolist() for col in arm.T],
                forced=int((n==PIN).sum()),later_T=int((arm[:,1:]==2).sum()),
                free_F=int(((arm[:,1:]==0)&(n[:,1:]<PIN)).sum()),free_G=int((arm[:,1:]==1).sum()),
                after_T=np.bincount(action[arm==2].astype(int),minlength=2).tolist(),
                final_widths=[int((after[:,-1]==w).sum()) for w in (3,6,9,12)],
                mean_old_late=float(rec[:,-2:,10].mean()),
                mean_cost=float(rec[...,11].mean()),T_cost=float(rec[...,13].mean()))


def analyze(log,prior):
    parts = log[...,9:12]*np.array([.8,.2,5.e-10])
    gap = gains(parts,slice(-2,None))
    total = gains(parts,slice(None))
    names = [('late_'+k,gap[k]) for k in PRIMARY]+[('all_'+k,total[k]) for k in EXTRA]
    paired = {k:v.sum(-1) for k,v in names}
    main,controls = [{k:estimate(paired[window+k]) for k in keys}
                      for window,keys in [('late_',PRIMARY),('all_',EXTRA)]]
    good,more = holm(main),holm(controls)
    rivals = {k:log[:,ID[k]] for k in PRIMARY}
    counts,enough = coverage(log[:,0],prior[:,0],rivals)
    info = {k:profile(log[:,i]) for k,i in ID.items()}
    retention = info['full']['mean_old_late']<=1.05*info['frozen']['mean_old_late']
    primary = good and enough
    report = dict(primary=primary,practical=primary and more and retention,
                  main=main,controls=controls,coverage=counts,enough=enough,retention=retention,
                  first_difference={k:margins(log[:,0],r) for k,r in rivals.items()},
                  contributions={k:v.mean(0).tolist() for k,v in names},policies=info)
    return report,paired


def run(root,out):
    path = root/'test.npz'
    d = read(path)
    validate(d)
    report,paired = analyze(d['log'],d['prior'])
    out.mkdir(exist_ok=False)
    with (out/'paired.csv').open('x',newline='') as stream:
        w = csv.writer(stream,lineterminator='\n')
        w.writerow(['seed','line',*paired])
        w.writerows(zip(*d['seeds'].T,*paired.values(),strict=True))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('D-routing-17',len(d['seeds']),'lines',report['primary'],report['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B route17.py LIFE_RESULTS NEW_RESULTS')
    run(Path(sys.argv[1]),Path(sys.argv[2]))
