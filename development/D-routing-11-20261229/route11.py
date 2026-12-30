"""D-routing-11. Forecast change, direction and magnitude before choosing a search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
TENTH = Path(os.environ.get('IPVP_ROUTING10', HERE.parent/'D-routing-10-20261229'))
if not TENTH.exists():
    TENTH = HERE.parent/'route10'
sys.path.insert(0,str(TENTH))
import route10 as ten
from route10 import (v, seven, nine, match, count, passes, EPS, KINDS, take)
eight, prior, six = nine.eight, nine.prior, nine.six
SERIES = (40100001, 41100001, 42100001)
LIVES, BLOCK = 112, 8
RATE = .003
MODES = ('A','noP','noQ','noM','P','Q','M','static','H','V','U','R','J','S','Q10','K10')
OVER = np.array([15562]*8+[15259,14662,15062,0,12288,12288,15361,15360])
WEIGHTS = (*nine.WEIGHTS,'severity','frequency')
RISK = ('p','q','d','b','p0','q0','d0','b0')


def verify_sources():
    ten.verify_sources()
    for line in (HERE/'sources.sha256').read_text().splitlines():
        sha,name = line.split('  ')
        assert hashlib.sha256((TENTH/name).read_bytes()).hexdigest()==sha


def fit(seed,vectors,pool):
    model = seven.fit(seed,vectors,pool)
    del model.control
    eight.fit_risk(model,model.embed(np.concatenate(vectors)),
                   np.concatenate(pool['ids']),np.concatenate(pool['feedback']))
    return model


def factors(model,h,prob,base,chosen):
    if base==chosen:
        return (0.,)*8
    j = base+chosen-1
    k = int(base>chosen)
    p,q,d0,q0,b0 = nine.risk(model,h,prob,base,chosen)
    size = (h[0] @ model.severity[:,j]).clip(0.,.1)
    return p,q,size[k],size[1-k],model.frequency[j],q0,d0,b0


def keep(p,q,d,b,c):
    return p*((1.-q)*b-q*d)-c > .00025


def proposals(model,vector,ids,cost):
    h,valid,old,p,g = seven.forecast(model,vector,ids)
    base = v.select(old,cost,RATE)
    chosen,candidate = seven.challenge(base,ids,cost,RATE,p*g)
    c = RATE*(cost[chosen]-cost[base])/1.e6
    return base,chosen,candidate,c,factors(model,h,p,base,chosen),h,valid


def deploy(book,x,y,ranker,model):
    if x.shape != (48,4) or y.shape != (48,2):
        raise ValueError('Only 48 observed pairs are allowed')
    w = v.Window(book,x,y)
    ids,vec = v.suggestions(w,ranker)
    cost = v.prices(book,ids)
    base,chosen,_,c,vals,_,_ = proposals(model,vec,ids,cost)
    choice = chosen if keep(*vals[:4],c) else base
    graph,_,_,computed = w.search(ids[choice].tolist())
    assert computed == cost[choice]
    return choice,graph,computed


def plans(model,vector,ids,cost):
    base,choice,alt,c,vals,h,valid = proposals(model,vector,ids,cost)
    p,q,d,b,p0,q0,d0,b0 = vals
    variants = [(p,q,d,b),(p0,q,d,b),(p,q0,d,b),(p,q,d0,b0),
                (p,q0,d0,b0),(p0,q,d0,b0),(p0,q0,d,b),(p0,q0,d0,b0)]
    new = [choice if keep(*args,c) else base for args in variants]
    sign = (h @ model.split).reshape(2,2).clip(0,1)*valid[:2,None]
    sign /= np.maximum(1., sign.sum(1,keepdims=True))
    u = prior.gains(sign, model.sizes)
    raw,gain = prior.challenge(u-RATE*cost/1.e6,base,np.sort(ids,axis=1))
    q10 = base if min(1.,2.*p)*q*d0>.002 else choice
    k10 = base if p*q*d0>.002 else choice
    choices = [*new,choice,base,raw if gain > prior.MARGIN else base,0,1,2,q10,k10]
    return dict(decision=np.int8(choices),candidate=np.int8(alt),**dict(zip(RISK,vals)))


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
    out['repeated'] = ten.repeated(full)
    return out


def restore(z,i):
    ranker = prior.d.Ranker(int(z['seeds'][i,0]))
    ranker.w = z['joint_weights'][i].copy()
    model = prior.d.Heads(int(z['seeds'][i,1]))
    for key in WEIGHTS:
        setattr(model,key,z[key][i].copy())
    return ranker, model


def reporter(n):
    assert n%3==0
    m = n//3
    draws = v.rng(SERIES[0],1102).integers(m,size=(20000,3,m))
    draws += m*np.arange(3)[None,:,None]
    def report(gain):
        paired = gain.reshape(n,-1).mean(1)
        means = paired.reshape(3,m).mean(1)
        bootstrap = np.concatenate([paired[chunk].mean((1,2))
                                    for chunk in np.array_split(draws,10)])
        lo,hi,adj_lo,adj_hi = np.percentile(bootstrap,[2.5,97.5,2.5/3,100.-2.5/3])
        return dict(mean=float(paired.mean()),by_series=means.tolist(),
                    wins=int((means>0).sum()),ci95=[float(lo),float(hi)],
                    corrected=[float(adj_lo),float(adj_hi)])
    return report


def adjusted(r):
    return bool(r['corrected'][0]>0 and r['wins']>=2)


def aggregate(z):
    n = len(z['kind'])
    assert z['kind'].shape==(n,4,72) and len(np.unique(z['seeds']))==9*n
    for a in z.values():
        if a.dtype.kind=='f':
            assert np.isfinite(a).all()
    assert all(((z['kind']==i).sum(-1)==cnt).all() for i,cnt in enumerate((24,24,12,12)))
    kind, mse, cost = (z[k] for k in ('kind','mse','cost'))
    pair = kind==1
    report = reporter(n)
    methods = z['decision']
    a,h,base = (methods[...,i] for i in (0,8,9))
    assert np.all((methods[...,:8]==h[...,None])|(methods[...,:8]==base[...,None]))
    p,q,d,b,p0,q0,d0,b0 = (z[k] for k in RISK)
    err = np.take_along_axis(mse,methods,axis=-1)
    price = (np.take_along_axis(cost,methods,axis=-1)+OVER)*RATE/1.e6
    loss = err+price
    c = RATE*(take(cost,h)-take(cost,base))/1.e6
    assert np.array_equal(a,np.where(keep(p,q,d,b,c),h,base))
    delta = err[...,8]-err[...,9]
    allowed = (h!=base)&pair
    changed = (abs(delta)>EPS)&allowed
    harm = (delta>EPS)&allowed
    size = abs(delta).clip(max=.1)
    outcomes = count(-delta[allowed])
    support = min(outcomes[k] for k in ('better','worse','tied'))>=50
    scores,forecast,choice,transfer = {},{},{},{}
    for key,mask,y,x,ref in [('P',allowed,changed,p,p0),('Q',changed,harm,q,q0),
                             ('M',changed,size,np.where(harm,d,b),np.where(harm,d0,b0))]:
        e,e0 = (x-y)**2,(ref-y)**2
        gain = report(((e0-e)*mask)[pair])
        scores[key] = dict(n=int(mask.sum()),gain=gain,
                           error=float(e[mask].mean()) if mask.any() else None,
                           baseline_error=float(e0[mask].mean()) if mask.any() else None)
        forecast[key] = support and adjusted(gain)
    policies,gains,effects,fresh = {},{},{},{}
    for i,k in enumerate(MODES):
        policies[k] = dict(net_pair=float(loss[...,i][pair].mean()),
                           fee_pair=float(price[...,i][pair].mean()),
                           mse={name:float(err[...,i][kind==j].mean()) for j,name in enumerate(KINDS)})
        if i:
            diff = (methods[...,i]!=a)&pair
            effects[k] = dict(different=int(diff.sum()),effective=int((diff&changed).sum()) if i<8
                              else int((diff&(abs(err[...,i]-err[...,0])>EPS)).sum()))
            gains[k] = report((loss[...,i]-loss[...,0])[pair])
            fresh[k] = ten.contrast(loss[...,i]-loss[...,0],pair&~z['repeated'],report)
    for key in ('P','Q','M'):
        r = effects['no'+key]
        choice[key] = r['different']>=30 and r['effective']>=10 and adjusted(gains['no'+key])
        transfer[key] = forecast[key] and choice[key]
    fraction,_,groups = match(kind,cost,mse,base,h,a)
    moved = (fraction>0)&(fraction<1)&pair&(a!=base)
    gains['permutation'] = report(((err[...,9]-err[...,0])+fraction*delta)[pair])
    effects['permutation'] = dict(movable=int(moved.sum()),moved_effective=int((moved&changed).sum()),**groups)
    checks = {k:passes(gains[k]) for k in ('H','V','U','R','J','S','Q10','K10','static','permutation')}
    checks['sufficient'] = int(moved.sum())>=30 and int((moved&changed).sum())>=10
    for label in KINDS:
        checks['mse_'+label] = policies['A']['mse'][label]<=1.05*policies['R']['mse'][label]
    # The next three choices use unavailable test outcomes for diagnostics only.
    diagnostic = {}
    for key,args in [('P',(changed.astype(float),q,d,b)),
                     ('Q',(p,np.where(changed,harm,q),d,b)),
                     ('M',(p,q,np.where(harm,size,d),np.where(changed&~harm,size,b)))]:
        pick = np.where(keep(*args,c),h,base)
        hidden = take(mse,pick)+(take(cost,pick)+OVER[0])*RATE/1.e6
        diagnostic[key] = report((loss[...,0]-hidden)[pair])
    primary = all(forecast.values())
    practical = all(checks.values())
    return dict(primary=primary,practical=practical,passed=all(transfer.values()) and practical,
                support=support,forecast=forecast,choice=choice,transfer=transfer,checks=checks,
                outcomes=outcomes,pairs=int(pair.sum()),fresh_pairs=int((pair&~z['repeated']).sum()),
                scores=scores,gains=gains,effects=effects,policies=policies,fresh=fresh,diagnostic=diagnostic)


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
    print({k:stats[k] for k in ('primary','practical','passed','forecast','choice')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    run(args.folder,args.verify,args.workers)
