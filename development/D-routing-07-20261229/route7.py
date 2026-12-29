"""D-routing-07. Estimate disagreement before the conditional benefit of an override."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if (HERE.parent/'route6'/'route6.py').exists() and not (HERE.parent/'D-routing-06-20261229').exists():
    os.environ.setdefault('IPVP_DEVELOPMENT', str(HERE.parents[1]/'D-open'/'development'))
    for suffix in ('','2','3','4','5','6'):
        os.environ.setdefault('IPVP_ROUTING'+suffix, str(HERE.parent/('route'+suffix)))
SIXTH = Path(os.environ.get('IPVP_ROUTING6', HERE.parent/'D-routing-06-20261229'))
sys.path.insert(0, str(SIXTH))
import route6 as six
from score05 import match, passes, count, take, EPS, KINDS

prior, v = six.prior, six.v
SERIES = (9100001, 9200001, 9300001)
LIVES, BLOCK = 56, 8
RATES = (0., .003, .012)
MODES = ('H','N','F','P','U','V','R','J','S')
OVER = np.array([15259,14959,14962,15259,15062,14662,0,12288,12288])
LEFT, RIGHT = [0,0,1], [1,2,2]
WEIGHTS = ('center','scale','weights','split','sizes','gate','control','effect','frequency')


def verify_sources():
    six.verify_sources()
    for line in (HERE/'sources.sha256').read_text().splitlines():
        sha, name = line.split('  ')
        assert hashlib.sha256((SIXTH/name).read_bytes()).hexdigest() == sha


def distinct(ids):
    ordered = np.sort(ids, axis=-1)
    return (ordered[...,LEFT,:] != ordered[...,RIGHT,:]).any(axis=-1)


def ridge(x, y, penalty):
    if not len(x):
        return np.zeros((x.shape[1],)+y.shape[1:])
    reg = penalty*np.eye(x.shape[1])
    reg[0,0] = 0.
    return np.linalg.solve(x.T@x + reg, x.T@y)


def train_pairwise(model, seed, h, ids, y):
    valid = distinct(ids)
    delta = y[:,LEFT]-y[:,RIGHT]
    n = h.shape[1]
    model.gate = np.empty((n,3))
    model.control = np.empty((n,3))
    model.effect = np.empty((n,3))
    model.frequency = np.zeros(3)
    for j in range(3):
        x, diff = h[valid[:,j]], delta[valid[:,j],j]
        flag = np.abs(diff) > EPS
        rnd = np.random.default_rng([seed,971,j])
        labels = np.column_stack([flag, rnd.permutation(flag)]).astype(float)
        w = ridge(x, labels, 200.)
        model.gate[:,j], model.control[:,j] = w.T
        model.frequency[j] = flag.mean() if len(flag) else 0.
        model.effect[:,j] = ridge(x[flag], np.clip(diff[flag], -.1, .1), 20.)


def fit(seed, vectors, pool):
    x = np.concatenate(vectors)
    y, ids = (np.concatenate(pool[key]) for key in ('feedback','ids'))
    model = prior.d.Heads(seed)
    perm = (pool['perm'] + 120*np.arange(4)[:,None]).ravel()
    model.train(x, y, ids, perm)
    model.weights = model.weights[:,:2].copy()
    # Only the uncalibrated sign readouts and mean magnitudes are used by U.
    model.split = model.split[:,[2,3,6,7]].copy()
    labels = prior.d.labels(y[:,:1]-y[:,1:])
    model.sizes, _ = prior.calibration(labels, prior.d.changed(ids), np.zeros((len(x),2,2)))
    train_pairwise(model, seed, model.embed(x), ids, y)
    return model


def forecast(model, vector, ids):
    h = model.embed(vector[None])
    valid = distinct(ids)
    old = (h @ model.weights).ravel()*valid[:2]
    p = (h @ model.gate).ravel().clip(0,1)*valid
    g = (h @ model.effect).ravel().clip(-.1,.1)*valid
    return h, valid, np.r_[0.,old], p, g


def challenge(base, ids, cost, rate, pairwise):
    # RJ, RS and JS are signed gains for the left-to-right direction.
    rj, rs, js = pairwise
    score = np.array(((0.,rj,rs),(-rj,0.,js),(-rs,-js,0.)))[base]
    alt, gain = prior.challenge(score-rate*cost/1.e6, base, np.sort(ids, axis=1))
    return (alt if gain > prior.MARGIN else base), alt


def deploy(book, x, y, ranker, model, rate):
    """Inference with H alone. Neither labels nor other policies are accessible."""
    if x.shape != (48,4) or y.shape != (48,2):
        raise ValueError('Only 48 observed pairs are allowed')
    w = v.Window(book, x, y)
    ids, vector = v.suggestions(w, ranker)
    cost = v.prices(book, ids)
    _, _, old, p, g = forecast(model, vector, ids)
    base = v.select(old, cost, rate)
    choice, alt = challenge(base, ids, cost, rate, p*g)
    graph, _, _, computed = w.search(ids[choice].tolist())
    assert computed == cost[choice]
    return choice, alt, graph, computed


def plans(model, vector, ids, cost):
    h, valid, old, p, g = forecast(model, vector, ids)
    freq = model.frequency*valid
    placebo = (h @ model.control).ravel().clip(0,1)*valid
    q = (h @ model.split).reshape(2,2).clip(0,1)*valid[:2,None]
    q /= np.maximum(1., q.sum(1,keepdims=True))
    u = prior.gains(q, model.sizes)
    choices, candidates = [], []
    for rate in RATES:
        base = v.select(old, cost, rate)
        proposed = [challenge(base, ids, cost, rate, w) for w in (p*g,g,freq*g,placebo*g)]
        raw, gain = prior.challenge(u-rate*cost/1.e6, base, np.sort(ids,axis=1))
        choices.append([*[a for a,_ in proposed],raw if gain > prior.MARGIN else base,
                        base,0,1,2])
        candidates.append(proposed[0][1])
    return dict(decision=np.int8(choices),candidate=np.int8(candidates),prob=p,
                prior=freq,placebo=placebo,conditional=g)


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
              'decision','candidate','prob','prior','placebo','conditional')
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
    draws = v.rng(SERIES[0], 972).integers(m, size=(20000, 3, m))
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
    alt = z['candidate'][..., t]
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
    def vs_H(x):
        return report((x-loss[..., 0])[pair])
    gains = {key: vs_H(loss[..., j]) for j, key in enumerate(MODES) if j}
    gains['permutation'] = vs_H(matched)
    diff = err[..., 5]-err[..., 0]
    saved = price[..., 5]-price[..., 0]
    effects = dict(pairs=int(pair.sum()), eligible=int(((base != alt) & pair).sum()),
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



def aggregate(z):
    n = len(z['kind'])
    assert len(np.unique(z['seeds'])) == 9*n
    for a in z.values():
        if a.dtype.kind == 'f':
            assert np.isfinite(a).all()
    assert all(((z['kind']==i).sum(-1)==cnt).all() for i,cnt in enumerate((24,24,12,12)))
    report = reporter(n)
    pairs = z['kind']==1
    errors = z['mse'][pairs]
    y = np.abs(errors[:,LEFT]-errors[:,RIGHT]) > EPS
    active = distinct(z['ids'][pairs])
    baseline = {'H':z['prob'][pairs],'F':z['prior'][pairs],'P':z['placebo'][pairs]}
    assert all(np.all((p>=0) & (p<=1)) and np.all(p[~active]==0) for p in baseline.values())
    squared = {k:(p-y)**2 for k,p in baseline.items()}
    gains = {k:report(squared[k]-squared['H']) for k in ('F','P')}
    changes = int(y.any(1).sum())
    discrimination = {k:passes(r) for k,r in gains.items()}
    discrimination['events_at_least_100'] = changes >= 100
    scores = dict(changed_windows=changes,events=int(y.sum()),by_column=y.sum(0).tolist(),
                  eligible=active.sum(0).tolist(),total=int(y.size),
                  observed_frequency=float(y.mean()),gains=gains,
                  brier={k:float(e.mean()) for k,e in squared.items()},
                  predicted={k:float(q.mean()) for k,q in baseline.items()})
    panels = [panel(z,t,report) for t in range(3)]
    p = panels[1]
    contribution = {k:passes(p['gains'][k]) for k in ('N','F','P')}
    timing = dict(net_vs_permutation=passes(p['gains']['permutation']),
                  movable_at_least_30=p['effects']['movable']>=30,
                  effective_at_least_10=p['effects']['moved_effective']>=10)
    practical = {k:passes(p['gains'][k]) for k in ('U','V','R','J','S')}
    for label in KINDS:
        a = p['policies']
        practical['mse_'+label] = a['H']['mse'][label] <= 1.05*a['R']['mse'][label]
    checks = dict(discrimination=discrimination,contribution=contribution,timing=timing,
                  practical=practical)
    verdict = {k:all(r.values()) for k,r in checks.items()}
    return dict(**verdict,passed=all(verdict.values()),criteria=checks,
                scores=scores,panels=panels)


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
