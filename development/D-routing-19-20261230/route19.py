"""D-routing-19. Actionable value and calibrated forecasts of paid experiments."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t


def paired(gain,series):
    x = np.asarray(gain,dtype=float)
    assert x.ndim==1 and x.shape==series.shape and np.isfinite(x).all()
    n = len(x)
    mean = float(x.mean())
    se = float(x.std(ddof=1)/np.sqrt(n)) if np.ptp(x) else 0.
    half = float(t.ppf(.975,n-1)*se)
    p = float(2*t.sf(abs(mean)/se,n-1)) if se else float(mean==0.)
    return dict(mean=mean,low=mean-half,high=mean+half,p=p,
                series=[float(x[series==s].mean()) for s in np.unique(series)],
                positive=int((x>0).sum()),negative=int((x<0).sum()))


def adjust(entries):
    bound = 0.
    for i,r in enumerate(sorted(entries.values(), key=lambda row:row['p'])):
        bound = min(1.,max(bound,(len(entries)-i)*r['p']))
        r['holm'] = bound
        r['passed'] = bound<=.05 and r['low']>0 and sum(x>0 for x in r['series'])>=3
    return all(r['passed'] for r in entries.values())


def count(mask):
    return dict(events=int(mask.sum()),lines=int(mask.any(axis=1).sum()))


def fraction(a,b):
    return int(a)/int(b) if b else None


def avg(x,mask):
    return float(x[mask].mean()) if mask.any() else None


def classify(gain,eligible,paid):
    assert not (paid & ~eligible).any()
    good = gain>0
    skip = eligible & ~paid
    tp,fp,fn,tn = [int(x.sum()) for x in (paid & good,paid & ~good,skip & good,skip & ~good)]
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=fraction(tp,tp+fp),
                recall=fraction(tp,tp+fn),accuracy=fraction(tp+tn,tp+fp+fn+tn),
                paid_mean=avg(gain,paid),missed_mean=avg(gain,skip),
                all_mean=avg(gain,eligible))


def timing(gain,eligible,paid):
    assert not (paid & ~eligible).any()
    rate = paid.sum(1)/np.maximum(1,eligible.sum(1))
    return np.where(eligible,(paid-rate[:,None])*gain,0.)


def decompose(eligible,paid,a,b,no_trial,trial):
    """Costs are averaged over four generations before calling this function."""
    assert not (paid & ~eligible).any()
    assert np.isin(a[eligible],[0,1]).all() and np.isin(b[eligible],[0,1]).all()
    i,j = np.indices(paid.shape)
    aa,bb = (np.where(eligible,x,0).astype(int) for x in (a,b))
    u = no_trial[i,j,aa]
    p = trial[i,j,bb]
    held = trial[i,j,aa]
    v = np.where(eligible,u-p,0.)
    vf = np.where(eligible,no_trial[...,0]-p,0.)
    revision = np.where(eligible,held-p,0.)
    return v,vf,revision


SETS = dict(test=191101,confirm=191201)
MODES = ('full','direct','commit','charged','fixed')
LABELS = ('purchase','against_F','revision','carry','timing',*MODES[1:],'forecast')
eq = np.testing.assert_array_equal


def cost(n,act,paid,control,rows):
    fee = np.where(paid,np.where(n==3,180000,367920),0)
    width = n+3*act
    lump = (fee+control)[...,None]*np.array([1,0,0,0])
    unit = (1200*width*(width+6))[...,None]
    count = (810000-lump)//unit
    eq(rows[...,3],count)
    eq(rows[...,2],lump+count*unit)
    return fee


def loss(rows):
    return (.8*rows[...,0]+.2*rows[...,1]+5.e-10*rows[...,2]).mean(axis=-1)


def extract(path,first):
    with np.load(path,allow_pickle=False) as z:
        ids = z['seeds']
        eq(ids,[(s,i) for s in range(first,first+4) for i in range(32)])
        modes,variants = z['modes'].tolist(),z['variants'].tolist()
        assert len(set(modes))==len(modes) and len(set(variants))==len(variants)
        cols = [modes.index(k) for k in MODES]
        log,ledger = z['log'][:,cols],z['ledger'][:,cols]
        panel,post,reset = z['panel'],z['panel_act'],z['reset']
        pred = z['predictions'][:,:,variants.index('full')]
        scores = z['scores'][:,:,variants.index('full')]
    assert log.shape==(128,5,4,10) and ledger.shape==(128,5,4,4,4)
    assert panel.shape==(128,4,2,2,4,4) and post.shape==(128,4)
    assert pred.shape==(128,4,3,2) and reset.shape==(128,4,2,4,4)
    assert all(np.isfinite(x).all() for x in (log,ledger,panel,post,reset,pred,scores))
    assert (ledger>=0).all() and (panel>=0).all() and (reset>=0).all()
    route,act,n,end,prior,fee,control = np.moveaxis(log[...,:7],-1,0)
    assert np.isin(n,[3,6,9]).all() and np.isin(route,[0,1,2]).all()
    assert np.isin(act,[0,1]).all() and np.isin(prior,[0,1]).all()
    eq(end,n+3*act)
    eq(n[:,:,1:],end[:,:,:-1])
    eq(n[:,:,0],np.broadcast_to(3+3*(ids[:,1:2]%2),(128,len(MODES))))
    eq(control[:,:4],12000)
    eq(control[:,4],0)
    eq(route[n==9],0)
    eq(route[route!=2],act[route!=2])
    eq(act[:,1:3],prior[:,1:3])
    eq(route[:,3:],0)
    assert not (route[:,1]==2).any()
    eq(cost(n,act,route==2,control,ledger),fee)
    widths = n[:,0]
    eligible = widths<9
    eq(post[~eligible],-1)
    assert np.isin(post[eligible],[0,1]).all()
    for q in range(2):
        for a in range(2):
            ok = eligible if q or a else np.ones_like(eligible)
            block = panel[:,:,q,a]
            eq(block[~ok],0)
            cost(widths[ok],a,q,12000,block[ok])
        block = reset[:,:,q]
        eq(block[~eligible],0)
        cost(widths[eligible],q,True,12000,block[eligible])
    paid = route[:,0]==2
    eq(post[paid],act[:,0][paid])
    i,j = np.indices(paid.shape)
    eq(panel[i,j,paid.astype(int),act[:,0].astype(int)],ledger[:,0])
    eq(scores[...,0],0)
    robust = pred.mean(axis=2)-.5*pred.std(axis=2)
    np.testing.assert_allclose(scores[...,1:],robust,rtol=1e-6,atol=1e-10)
    eq(np.where(eligible,scores.argmax(-1),0),route[:,0])
    eq(np.where(eligible,scores[...,1]>0,0),prior[:,0])
    return ids,log,loss(ledger),loss(panel),loss(reset),post,pred,scores


def calibration(m,sd,robust,truth,mask):
    positive = mask & (robust>0)
    reversed_sign = mask & (m>0) & (robust<=0)
    return dict(total=count(mask),forecast=avg(m,mask),observed=avg(truth,mask),
                error=avg(m-truth,mask),rmse=float(np.sqrt(avg((m-truth)**2,mask))) if mask.any() else None,
                spread=avg(sd,mask),positive=count(positive),precision=avg(truth>0,positive),
                reversed=count(reversed_sign),mean_reversed=avg(truth,reversed_sign))


def analyze(ids,log,live,panel,reset,b,pred,scores):
    width = log[:,0,:,2]
    available = width<9
    paid = log[:,0,:,0]==2
    skip = available & ~paid
    a = log[:,0,:,4].astype(int)
    bb = np.where(available,b,0).astype(int)
    i,j = np.indices(a.shape)
    v,vf,revision = decompose(available,paid,a,b,panel[:,:,0],panel[:,:,1])
    carry = np.where(available,reset[i,j,bb]-panel[i,j,1,bb],0.)
    price = np.where(paid,panel[i,j,0,a]-reset[i,j,a],0.)
    held = np.where(paid,reset[i,j,a]-panel[i,j,1,a],0.)
    np.testing.assert_allclose(price+held+paid*revision,paid*v,atol=1e-14)
    mean = pred.mean(axis=2)
    m = mean[...,1]
    diagnostic = np.where(available,vf**2-(m-vf)**2,0.)
    raw = np.concatenate((np.zeros((*a.shape,1)),mean),axis=-1).argmax(-1)
    raw = np.where(available,raw,0)
    raw_loss = panel[i,j,(raw==2).astype(int),np.where(raw==2,bb,raw)]
    change = paid & (a!=b)
    mixed = int((paid.any(1)&skip.any(1)).sum())
    counts = dict(available=count(available),paid=count(paid),skip=count(skip),
                  capped=count(~available),changed=count(change),mixed_lines=mixed,
                  F_to_G=count(change & (a==0)),G_to_F=count(change & (a==1)),
                  better=count(change & (revision>0)),worse=count(change & (revision<0)),
                  equal=count(change & (revision==0)))
    coverage = mixed>=12 and all(counts[k]['lines']>=12 for k in ('paid','skip','changed'))
    gains = np.stack((paid*v,paid*vf,paid*revision,paid*carry,timing(v,available,paid),
                      *(live[:,q]-live[:,0] for q in range(1,len(MODES))),diagnostic),axis=-1)
    by_line = gains.mean(1)
    main,controls = {},{}
    for k,label in enumerate(LABELS):
        (main if k<5 else controls)[label] = paired(by_line[:,k],ids[:,0])
    primary = adjust(main) and coverage
    practical = adjust(controls) and primary
    composition = dict(price=float(price.mean()),held_inheritance=float(held.mean()),
                       revision=float((paid*revision).mean()),reserve=float((live[:,3]-live[:,4]).mean()),
                       average_revision_if_changed=avg(revision,change),
                       average_carry_if_paid=avg(carry,paid))
    diagnostics = {k:calibration(m,pred[...,1].std(axis=2),scores[...,2],vf,mask)
                   for k,mask in [('all',available),('3',width==3),('6',width==6)]}
    diagnostics['penalty'] = dict(changed=count(raw!=log[:,0,:,0]),
                                  gain=float((raw_loss-live[:,0]).mean()),
                                  conditional=avg(raw_loss-live[:,0],raw!=log[:,0,:,0]))
    groups = {}
    for k,mask in [('all',available),('F',available & (a==0)),('G',available & (a==1))]:
        groups[k] = dict(direct=classify(v,mask,paid & mask),F=classify(vf,mask,paid & mask),
                         both=classify(np.minimum(v,vf),mask,paid & mask))
    report = dict(coverage=coverage,primary=primary,practical=practical,counts=counts,
                  main=main,controls=controls,composition=composition,buy=groups,
                  calibration=diagnostics,J={k:float(live[:,j].mean()) for j,k in enumerate(MODES)})
    data = dict(ids=ids,width=width,available=available,paid=paid,prior=np.where(available,a,-1),
                post=b,live=live,panel=panel,reset=reset,predictions=pred,scores=scores,
                value=v,value_F=vf,revision=revision,carry=carry,price=price,held=held,
                raw=raw,penalty=raw_loss-live[:,0],gain=gains,paired=by_line)
    return report,data


def run(root,out):
    summary = dict(modes=MODES,contrasts=LABELS,inputs={})
    data = {}
    for part,first in SETS.items():
        path = root/(part+'.npz')
        summary['inputs'][path.name] = sha256(path.read_bytes()).hexdigest()
        summary[part],values = analyze(*extract(path,first))
        data.update({part+'_'+k:v for k,v in values.items()})
    for key in ('primary','practical'):
        summary[key] = all(summary[k][key] for k in SETS)
    summary['passed'] = summary['practical']
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'paired.npz',**data)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-routing-19',summary['primary'],summary['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B route19.py LIFE_RESULTS NEW_RESULTS')
    run(*map(Path,sys.argv[1:]))
