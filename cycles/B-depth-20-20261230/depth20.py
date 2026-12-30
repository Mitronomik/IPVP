"""B-depth-20. Do temporary inactivations identify the affected unit and improve repair?"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def family(rows):
    """Two-sided paired t-tests on line summaries, with Holm correction."""
    report = {}
    for key, delta in rows.items():
        assert delta.ndim == 1 and len(delta) >= 4 and len(delta) % 4 == 0
        assert np.isfinite(delta).all()
        df = len(delta) - 1
        series = delta.reshape(4, -1).mean(axis=1)
        if np.ptp(delta) == 0:
            effect, half, p = float(delta[0]), 0., float(delta[0] == 0.)
        else:
            effect = float(delta.mean())
            se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
            half = float(t.ppf(.975, df) * se)
            p = float(2 * t.sf(abs(effect) / se, df))
        report[key] = dict(mean=effect, low=effect-half, high=effect+half, p=p,
                           series=series.tolist(), positive=int((delta > 0).sum()))
    floor = 0.
    for i, row in enumerate(sorted(report.values(), key=lambda x: x['p'])):
        floor = max(floor, min(1., (len(rows)-i) * row['p']))
        row.update(holm=floor, passed=bool(floor <= .05 and row['low'] > 0
                                         and sum(x > 0 for x in row['series']) >= 3))
    return report


def table(path, rows):
    rows = list(rows)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)



SOURCES = {'test':201101, 'confirm':201201}
MODELS = ('full','nomap','shuffle')
PRICE = .00025
SHAPE = (128,3,4)
def eq(a,b):
    if np.ndim(a) and np.ndim(b) and np.asarray(a).dtype.kind=='f' and np.asarray(b).dtype.kind=='f':
        np.testing.assert_allclose(a,b,rtol=0.,atol=2e-7,equal_nan=False)
    else:
        np.testing.assert_array_equal(a,b)


def act(prob, node):
    """First maximal class, with an explicit option not to repair."""
    assert np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all()
    np.testing.assert_allclose(prob.sum(-1),1.,rtol=0.,atol=2e-6)
    best = prob.argmax(-1)
    return np.where(prob.max(-1)<.6,0,np.where(best==0,node+1,6+best))


def read(path, first):
    with np.load(path,allow_pickle=False) as z:
        ids,n,cause,tgt,price,loss,effect = (z[k] for k in
            ('seeds','width','cause','target','tariff','loss','effect'))
        dprob,dnode,dact = (z[k] for k in ('dprob','dnode','daction'))
        qprob,qnode,qact = (z[k] for k in ('qprob','qnode','qaction'))
        modes = z['modes'].tolist()
        assert len(set(modes))==len(modes)
        cols = [modes.index(k) for k in (*MODELS,'blind')]
        route,node,action = (z[k][...,cols] for k in ('route','node','action'))
        prob = z['prob'][...,cols,:]
        scores = z['scores']
    eq(ids,[(seed,i) for seed in range(first,first+4) for i in range(32)])
    eq(n,3+3*(ids[:,1]%2))
    assert tgt.shape==(128,4) and ((0<=tgt)&(tgt<n[:,None])).all()
    assert cause.shape==SHAPE and cause.dtype.kind in 'iu'
    eq(np.sort(cause,axis=1),np.broadcast_to(np.arange(3)[None,:,None],SHAPE))
    assert loss.shape==SHAPE+(9,) and np.isfinite(loss).all() and (loss>=0).all()
    assert price.shape==(128,4,4) and np.isfinite(price).all() and (price>=0).all()
    eq(price[...,0],0.)
    assert effect.shape==SHAPE+(6,2) and np.isfinite(effect).all()
    for j in range(6):
        blocked = n<=j
        eq(effect[blocked,:,:,j],0.)
        eq(loss[blocked,:,:,j+1],loss[blocked,:,:,0])
    for p,k,a,m in [(dprob,dnode,dact,3),(qprob,qnode,qact,4),(prob,node,action,4)]:
        assert k.dtype.kind in 'iu' and a.dtype.kind in 'iu'
        assert p.shape==SHAPE+(m,3) and k.shape==a.shape==SHAPE+(m,)
        assert ((k>=0)&(k<n[:,None,None,None])).all()
        eq(a,act(p,k))
    assert route.shape==scores.shape==SHAPE+(4,) and np.isfinite(scores).all()
    regular = route[...,0]
    eq(regular,scores.argmin(-1))
    eq(route[...,1],regular)
    eq(route[...,2],regular)
    eq(route[...,3],0)
    for probe in range(4):
        sel = regular==probe
        for obs,forced in [(prob,qprob),(action,qact),(node,qnode)]:
            eq(obs[sel][:,0],forced[sel][:,probe])
    for obs,forced,all_channels in [(prob,dprob,qprob),(action,dact,qact),(node,dnode,qnode)]:
        eq(obs[...,3,:] if obs.ndim==5 else obs[...,3],
           all_channels[...,0,:] if obs.ndim==5 else all_channels[...,0])
        eq(forced[...,0,:] if obs.ndim==5 else forced[...,0],
           all_channels[...,1,:] if obs.ndim==5 else all_channels[...,1])
        eq(obs[regular==1][:,:3],forced[regular==1])
    return dict(seeds=ids,width=n,cause=cause,target=tgt,price=price[:,:,1],loss=loss,
                effect=effect,prob=dprob,node=dnode,action=dact,route=regular,blind=action[...,3])


def effects(d):
    p,k,a = d['prob'],d['node'],d['action']
    cause,tgt,width = d['cause'],d['target'][:,None,:],d['width'][:,None,None]
    loc = k==tgt[...,None]
    true = cause==0
    natural = d['route']==1
    valid = np.arange(6)<width[...,None]
    norm = np.where(valid,(d['effect']**2).sum(-1),-np.inf).argmax(-1)
    selected = np.take_along_axis(d['loss'],a,axis=-1)
    j = selected+PRICE*(a!=0)+d['price'][:,None,:,None]
    b = d['blind']
    blind = np.take_along_axis(d['loss'],b[...,None],axis=-1)[...,0]+PRICE*(b!=0)
    decline = d['loss'][...,0]
    file = dict(seeds=d['seeds'],width=d['width'],cause=cause,target=d['target'],models=np.array(MODELS),
                natural=natural,diagnosis=p.argmax(-1),brier=(p[...,0]-true[...,None])**2,
                action=a,node=k,norm_node=norm,chosen_mse=selected,J=j,blind=blind,decline=decline)
    line = dict()
    for i,variant in enumerate(MODELS[1:],1):
        gap = loc[...,0].astype(int)-loc[...,i].astype(int)
        line['localize_'+variant] = (gap*true).sum((1,2))/4
        line['gain_'+variant] = (j[...,i]-j[...,0]).mean((1,2))
    line.update(vs_decline=(decline-j[...,0]).mean((1,2)),
                vs_blind=(blind-j[...,0]).mean((1,2)))
    return file,line


def group(f,mask):
    """All denominators are reported, even for an empty voluntary subset."""
    self = (f['cause']==0)&mask
    others = (f['cause']!=0)&mask
    tgt = f['target'][:,None,:]
    rows = {}
    def avg(a,sel):
        return float(a[sel].mean()) if sel.any() else None
    for i,m in enumerate(MODELS):
        guess = f['diagnosis'][...,i]
        fix = f['action'][...,i]
        loc = f['node'][...,i]==tgt
        exact = fix==tgt+1
        repair = (fix>0)&(fix<=6)
        price = f['J'][...,i]
        rows[m] = dict(diagnosis=int((mask&(guess==f['cause'])).sum()),
             brier=avg(f['brier'][...,i],mask),self_found=int((self&(guess==0)).sum()),
             proposed_correct=int((self&loc).sum()),applied=int((self&repair).sum()),
             applied_correct=int((self&exact).sum()),false_node=int((others&repair).sum()),
             decline=int((mask&(fix==0)).sum()),J=avg(price,mask),J_self=avg(price,self),
             J_other=avg(price,others),gain=avg(f['decline']-price,mask),
             successful_lines=int((self&exact).any((1,2)).sum()))
    return dict(events=int(mask.sum()),lines=int(mask.any((1,2)).sum()),self=int(self.sum()),
                other=int(others.sum()),norm_correct=int((self&(f['norm_node']==tgt)).sum()),
                chance=avg(np.broadcast_to(1/f['width'][:,None,None],mask.shape),self),
                decline=avg(f['decline'],mask),blind=avg(f['blind'],mask),modes=rows)


def summarize(f,line):
    main = family({k:v for k,v in line.items() if not k.startswith('vs_')})
    controls = family({k:v for k,v in line.items() if k.startswith('vs_')})
    every = np.ones_like(f['cause'],bool)
    masks = dict(all=every,voluntary=f['natural'],width3=every&(f['width'][:,None,None]==3),
                 width6=every&(f['width'][:,None,None]==6))
    groups = {k:group(f,v) for k,v in masks.items()}
    coverage = groups['voluntary']['modes']['full']['successful_lines']>=12
    safe = groups['all']['modes']['full']['false_node']<=.05*groups['all']['other']
    primary = all(v['passed'] for v in main.values())
    practical = primary and safe and coverage and all(v['passed'] for v in controls.values())
    return dict(primary=primary,practical=practical,coverage=coverage,safe=safe,
                main=main,controls=controls,groups=groups)


def run(root,out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    out.mkdir(exist_ok=False)
    summary = {}
    for part,first in SOURCES.items():
        src = root/(part+'.npz')
        d = read(src,first)
        f,line = effects(d)
        summary[part] = summarize(f,line)
        summary[part]['input_sha256'] = hashlib.sha256(src.read_bytes()).hexdigest()
        np.savez_compressed(out/(part+'.npz'),**f)
        table(out/(part+'.csv'),(dict(seed=s,line=j,**{k:v[i] for k,v in line.items()})
                                  for i,(s,j) in enumerate(d['seeds'])))
    summary['passed'] = all(r['practical'] for r in summary.values())
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('B-depth-20',summary['passed'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('life_results',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    run(args.life_results,args.output)
