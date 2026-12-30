"""D-routing-10. Confirm frozen Q and K filters on fresh trajectories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
NINTH = Path(os.environ.get('IPVP_ROUTING9', HERE.parent/'D-routing-09-20261229'))
if not NINTH.exists():
    NINTH = HERE.parent/'route9'
sys.path.insert(0,str(NINTH))
import route9 as nine
from route9 import (v, seven, RATES, RISK_LIMIT, MODES, OVER, WEIGHTS, RISK,
                    fit, assess, restore, risk, match, count, passes, EPS, KINDS, take)

SERIES = (30100001, 31100001, 32100001)
LIVES, BLOCK = 144, 8


def verify_sources():
    nine.verify_sources()
    for line in (HERE/'sources.sha256').read_text().splitlines():
        sha, name = line.split('  ')
        assert hashlib.sha256((NINTH/name).read_bytes()).hexdigest() == sha


def deploy(book,x,y,ranker,model,rate,method):
    """Only proposed changes from H can be blocked. No exam outcomes are accessible."""
    if x.shape != (48,4) or y.shape != (48,2):
        raise ValueError('Only 48 observed pairs are allowed')
    w = v.Window(book,x,y)
    ids,vec = v.suggestions(w,ranker)
    cost = v.prices(book,ids)
    h,_,old,p,g = seven.forecast(model,vec,ids)
    base = v.select(old,cost,rate)
    picked,alt = seven.challenge(base,ids,cost,rate,p*g)
    a,q,d0,_,_ = risk(model,h,p,base,alt)
    if method not in ('Q','K'):
        raise ValueError(method)
    probability = min(1.,2.*a) if method=='Q' else a
    choice = base if probability*q*d0>RISK_LIMIT else picked
    graph,_,_,computed = w.search(ids[choice].tolist())
    assert computed == cost[choice]
    return choice,alt,graph,computed


def life(s, i):
    seeds = [s+1000*i+j for j in (100,201,202,203,204,301,302,303,304,305,306)]
    books = [v.library(seed) for seed in seeds]
    rows, recipe = v.world(seeds[0], books[0])
    ranker, initial = v.train_joint(seeds[0],books[0],((x[:64],y) for _,_,x,y,_ in rows))
    vec, log = zip(*(v.train_pool(seeds[j],books[j],ranker) for j in range(1,5)))
    pool = v.stack(log)
    model = fit(seeds[1],vec,pool)
    exams = v.stack([assess(seeds[j],books[j],ranker,model) for j in range(5,11)])
    full = dict(seeds=seeds, books=np.array(books), joint_weights=ranker.w,
                **{k:getattr(model,k) for k in WEIGHTS}, **initial,
                **{'joint_'+k:y for k,y in recipe.items()},
                **{'pool_'+k:y for k,y in pool.items()}, **exams)
    return full


def repeated(full):
    # This field is constructed after all decisions and never returned to the model.
    prior = {tuple(sorted(entry.split('+'))) for key in ('joint_laws','pool_laws')
             for entry in full[key].ravel() if '+' in entry}
    return np.array([[tuple(sorted(entry.split('+'))) in prior for entry in row]
                     for row in full['laws']],dtype=bool) & (full['kind']==1)


def compact(full):
    out = nine.compact(full)
    out['repeated'] = repeated(full)
    return out


def reporter(n):
    assert n % 3 == 0
    m = n // 3
    draws = v.rng(SERIES[0], 1002).integers(m, size=(20000, 3, m))
    draws += m*np.arange(3)[None, :, None]
    def report(gain):
        paired = gain.reshape(n, -1).mean(1)
        means = paired.reshape(3, m).mean(1)
        ci = np.percentile(paired[draws].mean((1, 2)), [2.5, 97.5])
        return dict(mean=float(paired.mean()), by_series=means.tolist(),
                    wins=int((means > 0).sum()), ci95=ci.tolist())
    return report


def contrast(gap, mask, report):
    n = mask.sum((1,2))
    if np.any(n==0):
        raise ValueError('A trajectory has no eligible cases')
    return report((gap*mask).sum((1,2))/n)


def panel(z,t,report):
    rate = RATES[t]
    kind, mse, cost = (z[k] for k in ('kind','mse','cost'))
    pair = kind==1
    fresh = pair & ~z['repeated']
    picks = z['decision'][...,t,:]
    sel_q, h, base, sel_k = (picks[...,i] for i in (3,4,5,10))
    assert np.all((h==base)|(h==z['candidate'][...,t]))
    assert np.all((sel_q==base)|(sel_q==sel_k))
    assert np.all((sel_k==base)|(sel_k==h))
    if t==1:
        p,q,d = z['p'],z['q'],z['d0']
        np.testing.assert_array_equal(sel_q,np.where(np.minimum(1.,2.*p)*q*d>RISK_LIMIT,base,h))
        np.testing.assert_array_equal(sel_k,np.where(p*q*d>RISK_LIMIT,base,h))
    err = np.take_along_axis(mse, picks, axis=-1)
    price = (np.take_along_axis(cost, picks, axis=-1)+OVER)*rate/1.e6
    loss = err+price
    policies = {}
    for j, key in enumerate(MODES):
        policies[key] = dict(net_pair=float(loss[..., j][pair].mean()),
            net_all=float(loss[..., j].mean()),
            mse={name: float(err[..., j][kind == i].mean()) for i, name in enumerate(KINDS)},
            fee_pair=float(price[..., j][pair].mean()), overhead=int(OVER[j]),
            strict=int(take(z['strict'], picks[..., j])[pair].sum()),
            routes=np.bincount(picks[..., j][pair], minlength=3).tolist())

    results = {}
    for method,idx in (('Q',3),('K',10)):
        sel = picks[...,idx]
        fraction, best, groups = match(kind,cost,mse,base,h,sel)
        shift = err[...,5]-err[...,4]
        switched = (sel!=base) & pair
        veto = (sel!=h) & pair
        moved = switched & (fraction>0) & (fraction<1)
        assert np.all(switched.astype(int)+veto.astype(int)==((base!=h)&pair))
        current = err[...,5] + (take(cost,base)+OVER[idx])*rate/1.e6
        proposed = err[...,4] + (take(cost,h)+OVER[idx])*rate/1.e6
        matched = (1.-fraction)*current + fraction*proposed
        optimum = np.where(best, proposed,current)
        assert optimum[pair].mean() <= min(matched[pair].mean(),loss[...,idx][pair].mean())+1.e-14
        delta = err[...,4]-err[...,idx]
        fee = price[...,4]-price[...,idx]
        gains = {key:report((loss[...,j]-loss[...,idx])[pair]) for j,key in enumerate(MODES) if j!=idx}
        gains.update(permutation=report((matched-loss[...,idx])[pair]),
                     harm_reduction=report(delta.clip(min=0)[pair]),
                     missed_benefit=report((-delta).clip(min=0)[pair]),
                     fee_saved_vs_H=report(fee[pair]),
                     oracle_margin=report((loss[...,idx]-optimum)[pair]))
        effects = dict(H_switched=int(((h!=base)&pair).sum()),switched=int(switched.sum()),
                       vetoed=int(veto.sum()),vetoed_effective=int((veto&(np.abs(shift)>EPS)).sum()),
                       vetoed_H=count(shift[veto]),movable=int(moved.sum()),**groups,
                       moved_effective=int((moved&(np.abs(shift)>EPS)).sum()),
                       mse_switch=count(shift[switched]),mse_movable_switch=count(shift[moved]))
        results[method] = dict(gains=gains,effects=effects)
    disagree = (sel_q!=sel_k)&pair
    qk = err[...,10]-err[...,3]
    clean = {k:contrast(loss[...,j]-loss[...,i],fresh,report)
             for k,i,j in [('Q_H',3,4),('K_H',10,4),('Q_K',3,10)]}
    return dict(rate=rate, pairs=int(pair.sum()), policies=policies,
                different=int(disagree.sum()), effective=int((disagree&(np.abs(qk)>EPS)).sum()),
                Q_over_K=count(qk[disagree]), fresh_pairs=int(fresh.sum()), fresh=clean, **results)


def comparisons(p):
    def meets(record, changed, effective):
        return passes(record) and changed>=30 and effective>=10
    local, timing, practical, available = {}, {}, {}, {}
    for method in ('Q','K'):
        g,e = p[method]['gains'],p[method]['effects']
        local[method+'_H'] = meets(g['H'],e['vetoed'],e['vetoed_effective'])
        available[method] = e['movable']>=30 and e['moved_effective']>=10
        timing[method] = available[method] and passes(g['permutation'])
        practical[method] = {k:passes(g[k]) for k in ('U','V','R','J','S')}
        for label in KINDS:
            a = p['policies']
            practical[method]['mse_'+label] = a[method]['mse'][label] <= 1.05*a['R']['mse'][label]
    local['Q_K'] = meets(p['Q']['gains']['K'],p['different'],p['effective'])
    confirmed = {}
    for key in ('Q_H','K_H','Q_K'):
        confirmed[key] = all(confirmed.values()) and local[key]
    full = {k:confirmed[k+'_H'] and timing[k] and all(practical[k].values()) for k in ('Q','K')}
    return dict(primary=confirmed['Q_H'], doubling=confirmed['Q_K'], passed=full['Q'],
                local=local, confirmed=confirmed, timing=timing, sufficient=available,
                practical={k:all(x.values()) for k,x in practical.items()},full=full,
                criteria=practical, fresh_positive={k:v['ci95'][0]>0 for k,v in p['fresh'].items()})


def aggregate(z):
    n = len(z['kind'])
    assert z['kind'].shape==(n,6,72) and len(np.unique(z['seeds']))==11*n
    for a in z.values():
        if a.dtype.kind=='f':
            assert np.isfinite(a).all()
    assert all(((z['kind']==i).sum(-1)==cnt).all() for i,cnt in enumerate((24,24,12,12)))
    assert not (z['repeated']&(z['kind']!=1)).any()
    report = reporter(n)
    panels = [panel(z,t,report) for t in range(3)]
    return dict(**comparisons(panels[1]),panels=panels)


def files(folder):
    for series in SERIES:
        for i in range(0, LIVES, BLOCK):
            yield series, i, folder / f'{series}_{i:02d}.npz'


def read(folder):
    blocks = []
    for _, _, path in files(folder):
        with np.load(path, allow_pickle=False) as z:
            blocks.append(dict(z))
    return {k: np.concatenate([z[k] for z in blocks]) for k in blocks[0]}


def block_data(s, i):
    return v.stack([compact(life(s,j)) for j in range(i,i+BLOCK)])


def run(folder, verify, workers=3):
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_sources()
    if not verify:
        folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(s,i,p,pool.submit(block_data,s,i)) for s,i,p in files(folder)]
        for s,i,path,job in jobs:
            block = job.result()
            if verify:
                with np.load(path,allow_pickle=False) as stored:
                    assert set(block)==set(stored.files)
                    for k,a in block.items():
                        np.testing.assert_array_equal(a,stored[k],strict=True,err_msg=k)
            else:
                with path.open('xb') as f:
                    np.savez_compressed(f,**block)
            print(s,i,len(block),'arrays',flush=True)
    stats = aggregate(read(folder))
    body = json.dumps(stats,indent=2,allow_nan=False)+'\n'
    path = folder/'summary.json'
    if verify:
        assert path.read_text()==body
        print('Exact replay matched all arrays and summary.json')
    else:
        with path.open('x') as out:
            out.write(body)
    print(stats['criteria'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    run(args.folder,args.verify,args.workers)
