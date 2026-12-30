"""D-routing-18. Matched actions, probe timing and policy-level comparisons."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t

START = dict(test=181101, confirm=181201)
MODES = ('full','commit','direct')
LABELS = ('revision','purchase','timing','commit','direct')
eq = np.testing.assert_array_equal


def paired(gain, series):
    x = np.asarray(gain, dtype=float)
    assert np.isfinite(x).all() and len(x) == len(series) > 1
    n = len(x)
    mean = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(n)) if np.ptp(x) else 0.
    half = float(t.ppf(.975, n-1) * se)
    p = float(2*t.sf(abs(mean)/se,n-1)) if se else float(mean==0.)
    return dict(mean=mean, low=mean-half, high=mean+half, p=p,
                series=[float(x[series==s].mean()) for s in np.unique(series)],
                positive=int((x>0).sum()), negative=int((x<0).sum()))


def adjust(entries):
    bound = 0.
    for i, row in enumerate(sorted(entries.values(), key=lambda x:x['p'])):
        bound = min(1., max(bound, (len(entries)-i)*row['p']))
        row['holm'] = bound
        row['passed'] = bound<=.05 and row['low']>0 and sum(x>0 for x in row['series'])>=3
    return all(r['passed'] for r in entries.values())


def check_budget(n, act, bought, ledger):
    u, v = n*(n+6), (n+3)*(n+9)
    fee = bought*(1360*(u+v)+240*u+480*np.where(n==3,3,2)*u)
    lump = (fee[...,None]+12000)*np.array([1,0,0,0])
    w = n + 3*act
    unit = (1200*w*(w+6))[...,None]
    steps = (810000-lump)//unit
    eq(ledger[...,3],steps)
    eq(ledger[...,2],steps*unit+lump)
    return fee


def extract(path, first):
    with np.load(path,allow_pickle=False) as z:
        ids = z['seeds']
        eq(ids,[(s,i) for s in range(first,first+4) for i in range(32)])
        modes = z['modes'].tolist()
        assert len(set(modes))==len(modes)
        cols = [modes.index(m) for m in MODES]
        log,ledger = z['log'][:,cols],z['ledger'][:,cols]
        panel,post = z['panel'], z['panel_act']
        scores = z['scores'][:,cols]
    assert log.shape==(128,3,4,10) and ledger.shape==(128,3,4,4,4)
    assert panel.shape==(128,4,2,2,4,4) and post.shape==(128,4)
    assert scores.shape==(128,3,4,3)
    assert all(np.isfinite(x).all() for x in (log,ledger,panel,post))
    assert (ledger>=0).all() and (panel>=0).all()
    route,act,n,end,prior,fee,control = np.moveaxis(log[...,:7],-1,0)
    assert np.isin(n,[3,6,9]).all() and np.isin(route,[0,1,2]).all()
    assert np.isin(act,[0,1]).all() and np.isin(prior[n<9],[0,1]).all()
    eq(end,n+3*act)
    eq(n[:,:,1:],end[:,:,:-1])
    eq(n[:,:,0],np.broadcast_to(3+3*(ids[:,1:2]%2),(128,3)))
    eq(control,12000)
    eq(route[n==9],0)
    eq(route[route!=2],act[route!=2])
    eq(prior[n<9],scores[...,:2].argmax(-1)[n<9])
    eq(act[:,1:][n[:,1:]<9],prior[:,1:][n[:,1:]<9])
    assert not (route[:,2]==2).any()
    eq(check_budget(n,act,route==2,ledger),fee)
    # Check all counterfactual costs, including opportunities not taken.
    widths = n[:,0]
    available = widths<9
    eq(post[~available],-1)
    assert np.isin(post[available],[0,1]).all()
    for paid in range(2):
        for action in range(2):
            valid = available if paid or action else np.ones_like(available)
            choice = panel[:,:,paid,action]
            eq(choice[~valid],0)
            check_budget(widths[valid],action,paid,choice[valid])
    bought = route[:,0]==2
    eq(post[bought],act[:,0][bought])
    eq(prior[:,0][available & ~bought],act[:,0][available & ~bought])
    i,j = np.indices(bought.shape)
    eq(panel[i,j,bought.astype(int),act[:,0].astype(int)],ledger[:,0])
    return ids,log,ledger,panel,post


def loss(rows):
    return (.8*rows[...,0]+.2*rows[...,1]+5e-10*rows[...,2]).mean(axis=-1)


def count(mask):
    return dict(events=int(mask.sum()),lines=int(mask.any(axis=1).sum()))


def fraction(a,b):
    return int(a)/int(b) if b else None


def analyze(ids,log,ledger,panel,post):
    live, trials = loss(ledger),loss(panel)
    available = log[:,0,:,2]<9
    paid = log[:,0,:,0]==2
    skip = available & ~paid
    a = np.where(available,log[:,0,:,4],0).astype(int)
    b = np.where(available,post,0).astype(int)
    i,j = np.indices(paid.shape)
    unprobed = trials[i,j,0,a]
    held = trials[i,j,1,a]
    revised = trials[i,j,1,b]
    margin = np.where(available,unprobed-revised,0.)
    revision = np.where(paid,held-revised,0.)
    purchase = np.where(paid,margin,0.)
    rate = paid.sum(1)/np.maximum(1,available.sum(1))
    timing = (paid-rate[:,None])*margin
    diffs = np.stack((revision,purchase,timing,live[:,1]-live[:,0],live[:,2]-live[:,0]),axis=-1)
    by_line = diffs.mean(axis=1)
    family = {k:paired(by_line[:,q],ids[:,0]) for q,k in enumerate(LABELS)}
    significant = adjust(family)
    change = paid & (a!=b)
    mixed = int((paid.any(1)&skip.any(1)).sum())
    counts = dict(available=count(available),paid=count(paid),skip=count(skip),
                  capped=count(~available),changed=count(change),mixed_lines=mixed,
                  F_to_G=count(change & (a==0)),G_to_F=count(change & (a==1)),
                  better=count(change & (revision>0)),worse=count(change & (revision<0)),
                  equal=count(change & (revision==0)))
    coverage = mixed>=12 and all(counts[k]['lines']>=12 for k in ('paid','skip','changed'))
    useful = margin>0
    tp,fp,fn,tn = [int(x.sum()) for x in
                   (paid & useful,paid & ~useful,skip & useful,skip & ~useful)]
    decisions = dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=fraction(tp,tp+fp),
                     recall=fraction(tp,tp+fn),accuracy=fraction(tp+tn,tp+fp+fn+tn),
                     equal=int((available & (margin==0)).sum()),
                     revision_share=fraction(change.sum(),paid.sum()),
                     mean_changed=fractional_mean(revision,change),
                     mean_paid=fractional_mean(purchase,paid),
                     mean_held=float((purchase-revision).mean()))
    index = dict(coverage=coverage,passed=coverage and significant,
                 counts=counts,decisions=decisions,tests=family,
                 J={m:float(live[:,k].mean()) for k,m in enumerate(MODES)})
    raw = dict(ids=ids,available=available,paid=paid,prior=np.where(available,a,-1),
               post=post,live=live,panel=trials,margin=margin,gain=diffs,paired=by_line)
    return index,raw


def fractional_mean(x,mask):
    return float(x[mask].mean()) if mask.any() else None


def run(root,out):
    summary = dict(modes=MODES,contrasts=LABELS,inputs={})
    data = {}
    for part,first in START.items():
        path = root/(part+'.npz')
        summary['inputs'][path.name] = sha256(path.read_bytes()).hexdigest()
        summary[part],values = analyze(*extract(path,first))
        data.update({part+'_'+k:v for k,v in values.items()})
    summary['passed'] = all(summary[k]['passed'] for k in START)
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'paired.npz',**data)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-routing-18',summary['passed'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B route18.py LIFE_RESULTS NEW_RESULTS')
    run(*map(Path,sys.argv[1:]))
