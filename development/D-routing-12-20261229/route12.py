"""D-routing-12. Conditional risk before and after the same candidate filter."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = Path(os.environ.get('IPVP_ROUTING11', HERE.parent/'D-routing-11-20261229'))
if not OLD.exists():
    OLD = HERE.parent/'route11'
sys.path.insert(0,str(OLD))
import route11 as old
from route11 import v, seven, match, count, EPS, KINDS, take, RATE, WEIGHTS, RISK

CAL = 48100001
SERIES = (50100001, 51100001, 52100001)
NCAL, LIVES, BLOCK = 32, 112, 8
MODES = ('A','half','cal','train','H','V','R','J','S','X')
OVER = np.array([15562]*4 + [15259,14662,0,12288,12288,15562])
HALF = np.full((3,3),0.5)
DOMAINS = ('all','accepted','rejected')


def verify_sources():
    old.verify_sources()
    for line in (HERE/'sources.sha256').read_text().splitlines():
        sha,name = line.split('  ')
        assert hashlib.sha256((OLD/name).read_bytes()).hexdigest() == sha


def plans(model, vector, ids, cost, table, remaining):
    """No clean outcomes, task labels, or counterfactual searches are accessible."""
    h,_,scores,p_vec,g = seven.forecast(model,vector,ids)
    base = v.select(scores,cost,RATE)
    h_pick,alt = seven.challenge(base,ids,cost,RATE,p_vec*g)
    allowed = h_pick != base
    vals = old.factors(model,h,p_vec,base,alt)
    p,q,d,b,p0,q0,d0,b0 = vals
    if base != alt:
        # Diagnostic only. Check direction before any outcome is revealed.
        backwards = old.factors(model,h,p_vec,alt,base)
        mirror = (p,1.-q,b,d,p0,1.-q0,b0,d0)
        assert all(abs(a-e)<1e-14 for a,e in zip(backwards,mirror))
    qc = table[base,alt] if base!=alt else 0.
    c = RATE*(cost[alt]-cost[base])/1.e6
    keep = old.keep(p,q,d,b,c)
    add = bool(not allowed and base!=alt and remaining>0 and keep)
    choices = [h_pick if old.keep(p,x,d,b,c) else base for x in (q,.5,qc,q0)]
    choices.extend([h_pick,base,0,1,2,alt if add else choices[0]])
    return dict(decision=np.int8(choices),candidate=np.int8(alt),base=np.int8(base),
                allowed=bool(allowed),qcal=qc,**dict(zip(RISK,vals)))


def observe(book,x,y,ranker,model,table,remaining):
    if x.shape != (48,4) or y.shape != (48,2):
        raise ValueError('Only 48 observed pairs are allowed')
    w = v.Window(book,x,y)
    ids,vec = v.suggestions(w,ranker)
    cost = v.prices(book,ids)
    return w,ids,cost,plans(model,vec,ids,cost,table,remaining)


def deploy(book,x,y,ranker,model,table,remaining,mode='A'):
    """One real search. Extra allowance is reset to three per library for X."""
    w,ids,cost,before = observe(book,x,y,ranker,model,table,remaining)
    choice = int(before['decision'][MODES.index(mode)])
    graph,_,_,computed = w.search(ids[choice].tolist())
    assert computed == cost[choice]
    debit = int(mode=='X' and not before['allowed'] and choice!=before['base'])
    return choice,graph,computed,remaining-debit


def assess(seed,book,ranker,model,table):
    stream,recipe = v.world(seed,book,True)
    tasks = []
    left = 3
    for _,truth,x,y,target in stream:
        w,ids,cost,before = observe(book,x[:48].copy(),y[:48].copy(),ranker,model,table,left)
        left -= int(before['decision'][-1] != before['decision'][0])
        assert left>=0
        cache = {}
        for menu in ids:
            if tuple(menu) not in cache:
                cache[tuple(menu)] = v.panel(w,menu,truth,x[64:],target)
        details = v.stack([cache[tuple(menu)] for menu in ids])
        assert np.array_equal(cost,details['cost'])
        tasks.append(dict(ids=ids,**before,**details))
    return dict(**recipe,**v.stack(tasks))


def life(s,i,table):
    seeds = [s+1000*i+j for j in (100,201,202,203,204,301,302,303,304)]
    books = [v.library(seed) for seed in seeds]
    rows, recipe = v.world(seeds[0], books[0])
    ranker, initial = v.train_joint(seeds[0],books[0],((x[:64],y) for _,_,x,y,_ in rows))
    vec, log = zip(*(v.train_pool(seeds[j],books[j],ranker) for j in range(1,5)))
    pool = v.stack(log)
    model = old.fit(seeds[1],vec,pool)
    exams = v.stack([assess(seeds[j],books[j],ranker,model,table) for j in range(5,9)])
    return dict(seeds=seeds, books=np.array(books), joint_weights=ranker.w,
                **{k:getattr(model,k) for k in WEIGHTS}, **initial,
                **{'joint_'+k:y for k,y in recipe.items()},
                **{'pool_'+k:y for k,y in pool.items()}, **exams)


def compact(full):
    z = old.compact(full)
    for k in ('base','allowed','qcal'):
        z[k] = full[k]
    return z


def domains(z):
    pair = z['kind']==1
    eligible = pair & (z['base']!=z['candidate'])
    return dict(all=eligible,accepted=eligible & z['allowed'],rejected=eligible & ~z['allowed'])


def difference(z):
    return take(z['mse'],z['candidate'])-take(z['mse'],z['base'])


def calibration(z):
    delta = difference(z)
    stats = {}
    for key,mask in domains(z).items():
        changes = mask & (abs(delta)>EPS)
        ids = z['base'][changes]*3+z['candidate'][changes]
        n = np.bincount(ids,minlength=9).reshape(3,3)
        bad = np.bincount(ids[delta[changes]>EPS],minlength=9).reshape(3,3)
        stats[key] = dict(n=n.tolist(),worse=bad.tolist(),prob=((bad+1)/(n+2)).tolist())
    return stats


def validate(z, table):
    n = len(z['kind'])
    assert z['kind'].shape==(n,4,72) and len(np.unique(z['seeds']))==9*n
    assert all(np.isfinite(a).all() for a in z.values() if a.dtype.kind=='f')
    assert all(((z['kind']==i).sum(-1)==cnt).all() for i,cnt in enumerate((24,24,12,12)))
    methods = z['decision']
    base,alt,h = z['base'],z['candidate'],z['allowed']
    assert np.all((methods>=0)&(methods<3)) and np.all((alt>=0)&(alt<3))
    assert np.array_equal(methods[...,5],base)
    assert np.array_equal(methods[...,4],np.where(h,alt,base))
    assert np.all(methods[...,6:9]==np.arange(3))
    exists = alt!=base
    ids = np.sort(z['ids'],axis=-1)
    original = np.take_along_axis(ids,base[...,None,None],axis=-2)
    assert np.array_equal(exists,(ids!=original).any((-1,-2)))
    other = np.take_along_axis(ids,alt[...,None,None],axis=-2)
    assert np.array_equal(exists,(original!=other).any((-1,-2)))
    assert not (h & ~exists).any()
    assert np.array_equal(z['qcal'],np.where(exists,table[base,alt],0.))
    for k in (*RISK,'qcal'):
        assert np.all((0<=z[k])&(z[k]<=(.1 if k in ('b','d','b0','d0') else 1.)))
        assert (z[k][~exists]==0).all()
    c = RATE*(take(z['cost'],alt)-take(z['cost'],base))/1.e6
    def permit(q):
        return old.keep(z['p'],q,z['d'],z['b'],c)
    for i,q in enumerate((z['q'],.5,z['qcal'],z['q0'])):
        np.testing.assert_array_equal(methods[...,i],np.where(h & permit(q),alt,base))
    requests = exists & ~h & permit(z['q'])
    apply = requests & (np.cumsum(requests,axis=-1)<=3)
    np.testing.assert_array_equal(methods[...,-1],np.where(apply,alt,methods[...,0]))
    delta = difference(z)
    assert np.array_equal(delta,-(take(z['mse'],base)-take(z['mse'],alt)))
    q = z['q'][exists & (abs(delta)>EPS)]
    np.testing.assert_allclose((q*q+(1-q)**2)/2,.25+(q-.5)**2,atol=1e-15,rtol=0)


def reporter(n):
    assert n%3==0
    m = n//3
    draws = np.random.default_rng([SERIES[0],1202]).integers(m,size=(20000,3,m))
    draws += m*np.arange(3)[None,:,None]
    def report(gain):
        paired = gain.reshape(n,-1).mean(1)
        means = paired.reshape(3,m).mean(1)
        boots = np.concatenate([paired[idx].mean((1,2)) for idx in np.array_split(draws,10)])
        p = min(1.,2*(1+min(int((boots<=0).sum()),int((boots>=0).sum())))/(len(boots)+1))
        return dict(mean=float(paired.mean()),by_series=means.tolist(),
                    wins=int((means>0).sum()),ci95=np.percentile(boots,[2.5,97.5]).tolist(),
                    p=p)
    return report


def holm(reports):
    running = 0.
    for i,k in enumerate(sorted(reports,key=lambda key:reports[key]['p'])):
        r = reports[k]
        running = max(running,min(1.,r['p']*(len(reports)-i)))
        r.update(holm=running,significant=bool(running<=.05 and r['ci95'][0]>0 and r['wins']>=2))


def conditional(z,cal,report):
    pair = z['kind']==1
    delta = difference(z)
    bad = delta>EPS
    q = z['q']
    scores = {}
    for label,valid in domains(z).items():
        changed = valid & (abs(delta)>EPS)
        fixed = np.array(cal[label]['prob'])[z['base'],z['candidate']]
        estimates = dict(model=q,half=np.full(q.shape,.5),cal=fixed,train=z['q0'])
        errors = {k:(x-bad)**2 for k,x in estimates.items()}
        gains = {k:report(((loss-errors['model'])*changed)[pair])
                 for k,loss in errors.items() if k!='model'}
        def average(y):
            return float(y[changed].mean()) if changed.any() else None
        scores[label] = dict(n=int(valid.sum()),changed=int(changed.sum()),
            repeats=int((valid & z['repeated']).sum()),outcomes=count(-delta[valid]),
            worse_rate=average(bad),predicted={k:average(x) for k,x in estimates.items()},
            brier={k:average(e) for k,e in errors.items()},gains=gains,
            negative_control=average(.25+(q-.5)**2))
    return scores


def impact(chosen,delta,fee):
    # Consequence of turning the candidate ON for exactly the selected windows.
    d = delta[chosen]
    return dict(n=int(chosen.sum()),outcomes=count(-d),
                benefit=float(-d[d< -EPS].sum()),harm=float(d[d>EPS].sum()),
                extra_price=float(fee[chosen].sum()),net=float(-d.sum()-fee[chosen].sum()))


def permutation(z,which,report):
    # Conditional randomization over decisions, holding the *total* fee fixed.
    pair = z['kind']==1
    base = z['base']
    if which=='A':
        possible = z['allowed']
        selected = z['decision'][...,0]
    else:
        possible = (z['candidate']!=base) & ~z['allowed']
        selected = np.where(possible,z['decision'][...,-1],base)
    candidate = np.where(possible,z['candidate'],base)
    fraction,_,groups = match(z['kind'],z['cost'],z['mse'],base,candidate,selected)
    switched = selected!=base
    moved = (fraction>0)&(fraction<1)&pair&switched
    delta = difference(z)
    effect = ((fraction-switched)*delta)[pair]
    return dict(gain=report(effect),movable=int(moved.sum()),
                effective=int((moved & (abs(delta)>EPS)).sum()),**groups)


def aggregate(z,cal):
    n = len(z['kind'])
    validate(z,np.array(cal['accepted']['prob']))
    report = reporter(n)
    scores = conditional(z,cal,report)
    pair = z['kind']==1
    choices = z['decision']
    a = choices[...,0]
    delta = difference(z)
    dc = RATE*(take(z['cost'],z['candidate'])-take(z['cost'],z['base']))/1.e6
    err = np.take_along_axis(z['mse'],choices,axis=-1)
    price = (np.take_along_axis(z['cost'],choices,axis=-1)+OVER)*RATE/1.e6
    loss = err+price
    policies,gains,effects = {},{},{}
    for i,k in enumerate(MODES):
        policies[k] = dict(loss=float(loss[...,i][pair].mean()),fee=float(price[...,i][pair].mean()),
                           mse={name:float(err[...,i][z['kind']==j].mean()) for j,name in enumerate(KINDS)})
        if i:
            gains[k] = report((loss[...,i]-loss[...,0])[pair])
            different = (choices[...,i]!=a)&pair
            effects[k] = dict(different=int(different.sum()),
                              effective=int((different&(abs(err[...,i]-err[...,0])>EPS)).sum()))
    perm = permutation(z,'A',report)
    gains['permutation'] = perm['gain']
    support = min(scores['accepted']['outcomes'].values())>=50
    main = {'forecast_'+k:scores['accepted']['gains'][k] for k in ('half','cal')}
    main.update({'action_'+k:gains[k] for k in ('half','cal')})
    practical = {k:gains[k] for k in ('H','V','R','J','S','permutation')}
    holm(main)
    holm(practical)
    coverage = dict(accepted=support,permutation=perm['movable']>=30 and perm['effective']>=10)
    for k in ('half','cal'):
        coverage[k] = effects[k]['different']>=30 and effects[k]['effective']>=10
    forecast = support and all(main['forecast_'+k]['significant'] for k in ('half','cal'))
    choice = support and all(coverage[k] and main['action_'+k]['significant'] for k in ('half','cal'))
    checks = {k:r['significant'] for k,r in practical.items()}
    for label in KINDS:
        checks['mse_'+label] = policies['A']['mse'][label]<=1.05*policies['R']['mse'][label]
    extra = dict(
        vetoed=impact(pair & z['allowed'] & (a==z['base']),delta,dc),
        bypass=impact(pair & (choices[...,-1]!=a),delta,dc),
        bypass_vs_A=report((loss[...,0]-loss[...,-1])[pair]),
        bypass_permutation=permutation(z,'X',report))
    practical_pass = all(checks.values()) and coverage['permutation']
    return dict(primary=forecast and choice, forecast=forecast, choice=choice,
                practical=practical_pass, passed=forecast and choice and practical_pass,
                coverage=coverage, checks=checks, pairs=int(pair.sum()),
                repeated_pairs=int((pair&z['repeated']).sum()), scores=scores,
                policies=policies, gains=gains, effects=effects, permutation=perm, extra=extra)


def files(folder,calibration_set=False):
    for series in ((CAL,) if calibration_set else SERIES):
        for i in range(0,NCAL if calibration_set else LIVES,BLOCK):
            yield series,i,folder/f'{series}_{i:02d}.npz'


def read(folder,calibration_set=False):
    blocks = []
    for _,_,path in files(folder,calibration_set):
        with np.load(path,allow_pickle=False) as z:
            blocks.append(dict(z))
    return {k:np.concatenate([z[k] for z in blocks]) for k in blocks[0]}


def block_data(s,i,table):
    return v.stack([compact(life(s,j,table)) for j in range(i,i+BLOCK)])


def save_json(path,stats,verify):
    body = json.dumps(stats,indent=2,allow_nan=False)+'\n'
    if verify:
        assert path.read_text()==body
    else:
        with path.open('x') as out:
            out.write(body)


def run(folder,verify=False,workers=3):
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_sources()
    if not verify:
        folder.mkdir(exist_ok=False)
    table = HALF
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cal_set in (True,False):
            jobs = [(s,i,p,pool.submit(block_data,s,i,table)) for s,i,p in files(folder,cal_set)]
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
            data = read(folder,cal_set)
            if cal_set:
                validate(data,HALF)
                cal_seeds = data['seeds']
                cal = calibration(data)
                save_json(folder/'calibration.json',cal,verify)
                table = np.array(cal['accepted']['prob'])
            else:
                assert not np.intersect1d(data['seeds'],cal_seeds).size
                stats = aggregate(data,cal)
                save_json(folder/'summary.json',stats,verify)
                print({k:stats[k] for k in ('primary','practical','passed','forecast','choice')})
    if verify:
        print('Exact replay matched all arrays and JSON reports')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    run(args.folder,args.verify,args.workers)
