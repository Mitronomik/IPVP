"""D-routing-09. Estimate harm and missed benefit of overrides approved by H."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
EIGHTH = Path(os.environ.get('IPVP_ROUTING8', HERE.parent/'D-routing-08-20261229'))
if not EIGHTH.exists():
    EIGHTH = HERE.parent/'route8'
sys.path.insert(0,str(EIGHTH))
import route8 as eight
from score05 import match, passes, count, take, EPS, KINDS

prior, v, six, seven = eight.prior, eight.v, eight.six, eight.seven
SERIES = (20100001, 21100001, 22100001)
LIVES, BLOCK = 168, 8
RATES = (0., .003, .012)
RISK_LIMIT = .002
MODES = ('X','F','B','Q','H','V','U','R','J','S','K')
OVER = np.array([15364,15364,15265,15361,15259,14662,15062,0,12288,12288,15360])
WEIGHTS = ('center','scale','weights','split','sizes','gate','effect',
           'sign','sign_mean','size_mean')
RISK = ('p','q','d0','q0','b0')


def verify_sources():
    eight.verify_sources()
    for line in (HERE/'sources.sha256').read_text().splitlines():
        sha, name = line.split('  ')
        assert hashlib.sha256((EIGHTH/name).read_bytes()).hexdigest() == sha


def fit_risk(model,h,ids,y):
    # Positive delta means the right-hand search is worse than the left.
    valid = seven.distinct(ids)
    delta = y[:,seven.RIGHT]-y[:,seven.LEFT]
    model.sign = np.empty((h.shape[1],3))
    model.sign_mean = np.empty(3)
    model.size_mean = np.empty((3,2))
    for j in range(3):
        changed = valid[:,j] & (np.abs(delta[:,j])>EPS)
        model.sign[:,j], model.sign_mean[j] = eight.prediction_fit(
            h[changed], (delta[changed,j]>0).astype(float), .5)
        for k,direction in enumerate((1.,-1.)):
            harmed = changed & (direction*delta[:,j]>EPS)
            magnitudes = np.abs(delta[harmed,j]).clip(max=.1)
            model.size_mean[j,k] = magnitudes.mean() if len(magnitudes) else .05


def fit(seed,vectors,pool):
    model = seven.fit(seed,vectors,pool)
    del model.control,model.frequency
    fit_risk(model, model.embed(np.concatenate(vectors)),
             np.concatenate(pool['ids']),np.concatenate(pool['feedback']))
    return model


def risk(model,h,probs,base,alt):
    if base==alt:
        return (0.,)*5
    # Pair index for RJ=0, RS=1, JS=2.
    j = base+alt-1
    k = int(base>alt)
    q = float(np.clip(h[0] @ model.sign[:,j],0,1))
    q0 = model.sign_mean[j]
    return (probs[j], 1.-q if k else q, model.size_mean[j,k],
            1.-q0 if k else q0, model.size_mean[j,1-k])


def accept(base,chosen,c,p,q,d0,q0,b0):
    """X, F, B, Q and K are allowed to cancel but never introduce a switch."""
    harm, benefit = p*q*d0, p*(1.-q)*b0
    static_harm, static_benefit = p*q0*d0, p*(1.-q0)*b0
    vetoes = (harm+c > benefit, harm+c > static_benefit,
              static_harm+c > static_benefit,
              min(1.,2.*p)*q*d0 > RISK_LIMIT, harm > RISK_LIMIT)
    return tuple(base if veto else chosen for veto in vetoes)


def deploy(book,x,y,ranker,model,rate):
    """Only proposed changes from H can be blocked. No exam outcomes are accessible."""
    if x.shape != (48,4) or y.shape != (48,2):
        raise ValueError('Only 48 observed pairs are allowed')
    w = v.Window(book,x,y)
    ids,vec = v.suggestions(w,ranker)
    cost = v.prices(book,ids)
    h,_,old,p,g = seven.forecast(model,vec,ids)
    base = v.select(old,cost,rate)
    picked,alt = seven.challenge(base,ids,cost,rate,p*g)
    a,q,d0,_,b0 = risk(model,h,p,base,alt)
    c = rate*(cost[alt]-cost[base])/1.e6
    choice = base if a*q*d0+c > a*(1.-q)*b0 else picked
    graph,_,_,computed = w.search(ids[choice].tolist())
    assert computed == cost[choice]
    return choice,alt,graph,computed


def plans(model,vector,ids,cost):
    h,valid,old,p,g = seven.forecast(model,vector,ids)
    sign = (h @ model.split).reshape(2,2).clip(0,1)*valid[:2,None]
    sign /= np.maximum(1., sign.sum(1,keepdims=True))
    u = prior.gains(sign, model.sizes)
    choices,candidates,stored = [],[],{}
    for rate in RATES:
        base = v.select(old,cost,rate)
        choice,alt = seven.challenge(base,ids,cost,rate,p*g)
        vals = risk(model,h,p,base,alt)
        if rate==.003:
            stored = dict(zip(RISK,vals))
        c = rate*(cost[alt]-cost[base])/1.e6
        x,f,b,control,k = accept(base,choice,c,*vals)
        raw,gain = prior.challenge(u-rate*cost/1.e6,base,np.sort(ids,axis=1))
        choices.append([x,f,b,control,choice,base,raw if gain > prior.MARGIN else base,0,1,2,k])
        candidates.append(alt)
    return dict(decision=np.int8(choices),candidate=np.int8(candidates),**stored)


def assess(seed, book, ranker, model):
    stream, recipe = v.world(seed, book, True)
    tasks = []
    for _, truth, x, y, target in stream:
        w = v.Window(book, x[:48].copy(), y[:48].copy())
        ids, vec = v.suggestions(w,ranker)
        cost = v.prices(book, ids)
        before = plans(model,vec,ids,cost)
        cache = {}
        # No model or decision sees this scoring panel or any hidden information.
        for menu in ids:
            if tuple(menu) not in cache:
                cache[tuple(menu)] = v.panel(w,menu,truth,x[64:],target)
        details = v.stack([cache[tuple(menu)] for menu in ids])
        assert np.array_equal(cost,details['cost'])
        tasks.append(dict(ids=ids, **before, **details))
    return dict(**recipe, **v.stack(tasks))


def life(s, i):
    seeds = [s+1000*i+j for j in (100,201,202,203,204,301,302,303,304)]
    books = [v.library(seed) for seed in seeds]
    rows, recipe = v.world(seeds[0], books[0])
    ranker, initial = v.train_joint(seeds[0],books[0],((x[:64],y) for _,_,x,y,_ in rows))
    vec, log = zip(*(v.train_pool(seeds[j],books[j],ranker) for j in range(1,5)))
    pool = v.stack(log)
    model = fit(seeds[1],vec,pool)
    exams = v.stack([assess(seeds[j],books[j],ranker,model) for j in range(5,9)])
    full = dict(seeds=seeds, books=np.array(books), joint_weights=ranker.w,
                **{k:getattr(model,k) for k in WEIGHTS}, **initial,
                **{'joint_'+k:y for k,y in recipe.items()},
                **{'pool_'+k:y for k,y in pool.items()}, **exams)
    return full


def compact(full):
    fields = ('seeds','joint_weights',*WEIGHTS,'kind','mse','cost','ids','strict','active',
              'decision','candidate',*RISK)
    out = {k: full[k] for k in fields}
    out['full_digest'] = six.hash_full(full)
    hashes = [full['joint_hash'],*full['pool_hash'],*full['hash']]
    out['inputs'] = np.stack([np.frombuffer(bytes.fromhex(str(x)),np.uint8) for x in hashes])
    return out


def restore(z,i):
    ranker = prior.d.Ranker(int(z['seeds'][i,0]))
    ranker.w = z['joint_weights'][i].copy()
    model = prior.d.Heads(int(z['seeds'][i,1]))
    for key in WEIGHTS:
        setattr(model,key,z[key][i].copy())
    return ranker, model


def reporter(n):
    assert n % 3 == 0
    m = n // 3
    draws = v.rng(SERIES[0], 992).integers(m, size=(20000, 3, m))
    draws += m*np.arange(3)[None, :, None]
    def report(gain):
        paired = gain.reshape(n, -1).mean(1)
        means = paired.reshape(3, m).mean(1)
        ci = np.percentile(paired[draws].mean((1, 2)), [2.5, 97.5])
        return dict(mean=float(paired.mean()), by_series=means.tolist(),
                    wins=int((means > 0).sum()), ci95=ci.tolist())
    return report


def panel(z, t, report):
    rate = RATES[t]
    kind, mse, cost = (z[k] for k in ('kind', 'mse', 'cost'))
    pair = kind == 1
    picks = z['decision'][..., t, :]
    sel, base = picks[..., 0], picks[..., 5]
    full_alt = z['candidate'][..., t]
    alt = picks[...,4]
    assert np.all((alt == full_alt) | (alt == base))
    full_fraction, _, _ = match(kind, cost, mse, base, full_alt, sel)
    fraction, best, groups = match(kind, cost, mse, base, alt, sel)
    switched = (sel != base) & pair
    moved = switched & (fraction > 0) & (fraction < 1)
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
    net = mse+rate*(cost+OVER[0])/1e6
    current, proposed = take(net, base), take(net, alt)
    matched = (1.-fraction)*current + fraction*proposed
    optimal = np.where(best, proposed, current)
    assert optimal[pair].mean() <= min(matched[pair].mean(), loss[..., 0][pair].mean())+1.e-14
    def vs_X(x):
        return report((x-loss[..., 0])[pair])
    gains = {key: vs_X(loss[..., j]) for j, key in enumerate(MODES) if j}
    gains['permutation'] = vs_X(matched)
    gains['permutation_all'] = vs_X((1.-full_fraction)*current + full_fraction*take(net,full_alt))
    veto = (alt != base) & (sel == base) & pair
    delta = err[...,4]-err[...,5]
    avoided = delta.clip(min=0)*veto
    missed = (-delta).clip(min=0)*veto
    assert np.allclose(avoided-missed,(err[...,4]-err[...,0])*pair)
    gains['harm_reduction'] = report(avoided[pair])
    gains['missed_benefit'] = report(missed[pair])
    gains['fee_saved_vs_H'] = report((price[...,4]-price[...,0])[pair])
    diff = err[..., 5]-err[..., 0]
    saved = price[..., 5]-price[..., 0]
    effects = dict(pairs=int(pair.sum()), eligible=int(((base != full_alt) & pair).sum()),
            H_switched=int(((base != alt) & pair).sum()), vetoed=int(veto.sum()),
            vetoed_effective=int(((np.abs(delta)>EPS)&veto).sum()),
            vetoed_H=count(-delta[veto]),
            switched=int(switched.sum()), movable=int(moved.sum()), **groups,
            moved_effective=int(((np.abs(diff) > EPS) & moved).sum()),
            mse_switch=count(diff[switched]), mse_movable_switch=count(diff[moved]),
            mse_gain_vs_V=report(diff[pair]), fee_saved_vs_V=report(saved[pair]),
            net_switch=count((loss[..., 5]-loss[..., 0])[switched]))
    bounds = {}
    for key, x in [('permutation',matched), ('fixed_budget',optimal),
                   ('one_candidate',np.minimum(current, proposed)), ('all_routes',net.min(-1))]:
        bounds[key] = dict(net=float(x[pair].mean()), gain_vs_V=report((loss[..., 5]-x)[pair]))
    return dict(rate=rate, policies=policies, gains=gains, effects=effects, bounds=bounds)



def scores(z,report):
    pair = z['kind']==1
    base = z['decision'][...,1,5]
    alt = z['decision'][...,1,4]
    proposal = (base!=alt) & pair
    shift = take(z['mse'],base)-take(z['mse'],alt)
    assert all((z[k][base==z['candidate'][...,1]]==0).all() for k in RISK)
    p,q,d0,q0,b0 = [z[k] for k in RISK]
    assert all(((a>=0)&(a<=1)).all() for a in (p,q,q0))
    assert all(((a>=0)&(a<=.1+1e-14)).all() for a in (d0,b0))
    benefit, static_benefit = p*(1.-q)*b0, p*(1.-q0)*b0
    harm, static_harm = p*q*d0, p*q0*d0
    def compare(mask,target,pred,control):
        e, e0 = (pred-target)**2,(control-target)**2
        diff = (e0-e)*mask
        def avg(x):
            return float(x[mask].mean()) if mask.any() else None
        return dict(n=int(mask.sum()), observed=avg(target), forecast=avg(pred),
                    reference=avg(control), error=avg(e), baseline_error=avg(e0),
                    gain=report(diff[pair]))
    return dict(outcomes=count(shift[proposal]),
                benefit=compare(proposal,shift.clip(0,.1),benefit,static_benefit),
                net=compare(proposal,shift.clip(-.1,.1),benefit-harm,static_benefit-static_harm))


def aggregate(z):
    n = len(z['kind'])
    assert len(np.unique(z['seeds'])) == 9*n
    for a in z.values():
        if a.dtype.kind == 'f':
            assert np.isfinite(a).all()
    assert all(((z['kind']==i).sum(-1)==cnt).all() for i,cnt in enumerate((24,24,12,12)))
    report = reporter(n)
    diagnostics = scores(z,report)
    prediction = {k:passes(diagnostics[k]['gain']) for k in ('benefit','net')}
    prediction.update(improvements_at_least_50=diagnostics['outcomes']['better']>=50,
                      harms_at_least_50=diagnostics['outcomes']['worse']>=50)
    panels = [panel(z,t,report) for t in range(3)]
    p = panels[1]
    decision = {k:passes(p['gains'][k]) for k in ('H','Q','F')}
    decision.update(vetoes_at_least_30=p['effects']['vetoed']>=30,
                   effective_at_least_10=p['effects']['vetoed_effective']>=10)
    timing = dict(net_vs_permutation=passes(p['gains']['permutation']),
                  movable_at_least_30=p['effects']['movable']>=30,
                  effective_at_least_10=p['effects']['moved_effective']>=10)
    practical = {k:passes(p['gains'][k]) for k in ('U','V','R','J','S')}
    for label in KINDS:
        a = p['policies']
        practical['mse_'+label] = a['X']['mse'][label] <= 1.05*a['R']['mse'][label]
    checks = dict(prediction=prediction,decision=decision,timing=timing,practical=practical)
    verdict = {k:all(r.values()) for k,r in checks.items()}
    return dict(**verdict,passed=all(verdict.values()),criteria=checks,
                scores=diagnostics,panels=panels)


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
