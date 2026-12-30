"""D-routing-13. Learn a post-selection risk correction, keeping the previous search fixed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'D-routing-12-20261229'
if not OLD.exists():
    OLD = HERE.parent/'route12'
sys.path.insert(0,str(OLD))
import route12 as archive
from route12 import v, seven, old, holm, EPS, KINDS, RATE, WEIGHTS, RISK, take

MANIFEST = 'dcb5587534a4450e0247bc4317b8266d4e7515b28b6942f83958c113694d4d5b'
SERIES = (53100001,54100001,55100001)
MODEL_SEED = 53013001
LIVES, BLOCK = 48, 8
LABELS = ('P','Q','D','B')
CAP = np.array([1.,1.,.5,.5])
MODES = ('N','noQ','noM','static','A','H','V','R','J','S','one')
OVER = np.array([16090]*4 + [15562,15259,14662,0,12288,12288,16090])
DIR = np.array([[-1,0,1],[2,-1,3],[4,5,-1]])
PRIMARY = ('noQ','noM','permutation')
PRACTICAL = ('static','A','H','V','R','J','S')
BASIS = np.eye(6)


def verify_sources():
    manifest = (OLD/'SHA256SUMS').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError('Wrong archive')
    for line in manifest.decode().splitlines():
        sha,name = line.split('  ',1)
        if name in ('route12.py','sources.sha256') or name.endswith('.npz'):
            if hashlib.sha256((OLD/name).read_bytes()).hexdigest() != sha:
                raise ValueError('Changed '+name)
    archive.verify_sources()


def compose(direction,allowed,overlap,width,delta,risk):
    return np.concatenate([BASIS[direction],
        np.stack([allowed,overlap,width,delta],axis=-1),risk],axis=-1)


def archive_sample(z):
    valid = (z['kind']==1) & (z['base']!=z['candidate'])
    a,b = z['base'][valid],z['candidate'][valid]
    d = DIR[a,b]
    h = z['allowed'][valid]
    ids = z['ids'][valid]
    i = np.arange(len(a))
    overlap = (ids[i,a,:,None]==ids[i,b,None,:]).any(axis=-1).sum(axis=-1)
    width = 1+seven.distinct(ids).all(axis=-1)
    y = archive.difference(z)[valid]
    dc = (take(z['cost'],z['candidate'])-take(z['cost'],z['base']))[valid]
    x = compose(d,h,overlap,width,dc,np.stack([z[k][valid] for k in RISK],axis=1))
    return x,2*d+h,y


def train(x,group,delta):
    if x.shape!=(len(delta),18) or not np.isfinite(x).all():
        raise ValueError('Invalid design')
    center = x.mean(axis=0)
    scale = np.maximum(1e-8,x.std(axis=0))
    hidden = np.random.default_rng(MODEL_SEED).normal(0,1/np.sqrt(18),(18,24))
    activation = np.tanh(((x-center)/scale)@hidden)
    table,weights,size = [],[],[]
    signs = abs(delta)>EPS
    for keep,y in ((np.ones(len(x),bool),signs),(signs,delta>EPS),
                   (delta>EPS,delta.clip(0,.5)),(delta< -EPS,(-delta).clip(0,.5))):
        g = group[keep]
        target = np.float64(y[keep])
        if not len(g):
            raise ValueError('Empty training stratum')
        z = activation[keep]
        n = np.bincount(g,minlength=12)
        avg = (np.bincount(g,weights=target,minlength=12)+10*target.mean())/(n+10.)
        table.append(avg)
        size.append(n)
        weights.append(np.linalg.solve(z.T@z+50*np.eye(24),z.T@(target-avg[g])))
    return dict(center=center,scale=scale,hidden=hidden,heads=np.stack(weights,axis=1),
                table=np.stack(table,axis=1),sizes=np.stack(size,axis=1))


def fit_archive():
    verify_sources()
    z = archive.read(OLD/'results')
    assert z['kind'].shape==(336,4,72)
    x,g,y = archive_sample(z)
    assert len(y)==15843
    net = train(x,g,y)
    net['training_seeds'] = z['seeds']
    net['training_inputs'] = z['inputs']
    net['sample_hash'] = old.six.hash_full(dict(inputs=x,group=g,delta=y))
    return net


def predict(net,base,alt,admit,overlap,width,dc,risk):
    if alt==base:
        return np.zeros(4),np.zeros(4)
    d = DIR[base,alt]
    x = np.empty(18)
    x[:6] = BASIS[d]
    x[6:10] = admit,overlap,width,dc
    x[10:] = risk
    prior = net['table'][2*d+int(admit)]
    act = np.tanh(((x-net['center'])/net['scale']) @ net['hidden'])
    return np.clip(prior+act@net['heads'],0,CAP),prior


def choose(base,alt,dc,p,q,d,b):
    return alt if old.keep(p,q,d,b,.003*dc/1.e6) else base


def plans(model,vec,ids,cost,net,number):
    hidden,valid,original,pair_prob,g = seven.forecast(model,vec,ids)
    base = v.select(original,cost,RATE)
    h_pick,alt = seven.challenge(base,ids,cost,RATE,pair_prob*g)
    allowed = base!=h_pick
    width = 0 if alt==base else 1+int(valid.all())

    def consider(c,h,n):
        risk = old.factors(model,hidden,pair_prob,base,c)
        dc = int(cost[c])-int(cost[base])
        overlap = len(set(ids[base]).intersection(ids[c]))
        f,t = predict(net,base,c,h,overlap,n,dc,risk)
        return dc,np.asarray(risk),f,t

    dc,risk,f,t = consider(alt,allowed,width)
    p,q,d,b = f
    a = choose(base,alt,dc,*risk[:4]) if allowed else base
    new = choose(base,alt,dc,*f)
    choices = [new,choose(base,alt,dc,p,t[1],d,b),choose(base,alt,dc,p,q,t[2],t[3]),
               choose(base,alt,dc,*t),a,h_pick,base,0,1,2]
    single,permit,old_risk,single_f,one = alt,allowed,risk,f,new
    if width==2 and number is not None:
        single = [j for j in range(3) if j!=base][number%2]
        j = single+base-1
        benefit = pair_prob[j]*g[j]*(1 if base<single else -1)
        permit = bool((benefit-RATE*cost[single]/1.e6)-(-RATE*cost[base]/1.e6)>.00025)
        diff,old_risk,single_f,_ = consider(single,permit,1)
        one = choose(base,single,diff,*single_f)
    return dict(base=np.int8(base),candidate=np.int8(alt),allowed=allowed,width=np.int8(width),
                risk=risk,forecast=f,prior=t,single=np.int8(single),single_allowed=permit,
                single_risk=old_risk,single_forecast=single_f,decision=np.int8([*choices,one]))


def observe(book,x,y,ranker,model,net,number):
    if x.shape!=(48,4) or y.shape!=(48,2):
        raise ValueError('Exactly 48 observed pairs required')
    w = v.Window(book,x,y)
    ids,vec = v.suggestions(w,ranker)
    cost = v.prices(book,ids)
    return w,ids,cost,plans(model,vec,ids,cost,net,number)


def deploy(book,x,y,ranker,model,net):
    # N alone. Skip the counterfactual single-candidate arm during deployment.
    w,ids,cost,before = observe(book,x,y,ranker,model,net,None)
    choice = int(before['decision'][0])
    graph,_,_,charge = w.search(ids[choice].tolist())
    assert charge==cost[choice]
    return choice,graph,charge


def assess(seed,book,ranker,model,net):
    stream,recipe = v.world(seed,book,True)
    windows = []
    for i,(_,truth,x,y,target) in enumerate(stream):
        w,ids,cost,before = observe(book,x[:48].copy(),y[:48].copy(),ranker,model,net,i)
        cache = {}
        for menu in ids:
            if tuple(menu) not in cache:
                cache[tuple(menu)] = v.panel(w,menu,truth,x[64:],target)
        details = v.stack([cache[tuple(menu)] for menu in ids])
        assert np.array_equal(cost,details['cost'])
        windows.append(dict(ids=ids,**before,**details))
    return dict(**recipe,**v.stack(windows))


def life(s,i,net):
    seeds = [s+1000*i+j for j in (100,201,202,203,204,301,302,303,304)]
    books = [v.library(seed) for seed in seeds]
    rows,recipe = v.world(seeds[0],books[0])
    ranker,initial = v.train_joint(seeds[0],books[0],((x[:64],y) for _,_,x,y,_ in rows))
    vec,log = zip(*(v.train_pool(seeds[j],books[j],ranker) for j in range(1,5)))
    pool = v.stack(log)
    model = old.fit(seeds[1],vec,pool)
    exams = v.stack([assess(seeds[j],books[j],ranker,model,net) for j in range(5,9)])
    full = dict(seeds=seeds, books=np.array(books), joint_weights=ranker.w,
                **{k:getattr(model,k) for k in WEIGHTS}, **initial,
                **{'joint_'+k:y for k,y in recipe.items()},
                **{'pool_'+k:y for k,y in pool.items()}, **exams)
    keys = ('seeds','joint_weights',*WEIGHTS,'kind','mse','cost','ids','strict','active',
            'base','candidate','allowed','width','risk','forecast','prior','single',
            'single_allowed','single_risk','single_forecast','decision')
    out = {k:full[k] for k in keys}
    out['full_digest'] = old.six.hash_full(full)
    hashes = [full['joint_hash'],*full['pool_hash'],*full['hash']]
    out['inputs'] = np.stack([np.frombuffer(bytes.fromhex(str(x)),np.uint8) for x in hashes])
    out['repeated'] = old.ten.repeated(full)
    return out


def validate(z,net):
    n = len(z['kind'])
    assert z['kind'].shape==(n,4,72)
    assert len(np.unique(z['seeds']))==9*n
    assert not np.intersect1d(z['seeds'],net['training_seeds']).size
    assert all(np.isfinite(a).all() for a in z.values() if a.dtype.kind=='f')
    assert all(((z['kind']==i).sum(-1)==cnt).all() for i,cnt in enumerate((24,24,12,12)))
    base,alt,h,dec = (z[k] for k in ('base','candidate','allowed','decision'))
    exists = base!=alt
    assert ((dec>=0)&(dec<3)).all()
    assert not np.any(h&~exists)
    distinct = seven.distinct(z['ids'])
    assert np.array_equal(exists,distinct.any(-1))
    assert np.array_equal(z['width'],exists.astype(int)+distinct.all(-1))
    assert (z['cost']>0).all() and (z['mse']>=0).all()
    f,t = z['forecast'],z['prior']
    for name in ('forecast','prior','single_forecast'):
        assert ((z[name]>=0)&(z[name]<=CAP)).all()
        assert not z[name][~exists].any()
    assert (z['risk'][...,0:4]<=[1,1,.1,.1]).all()
    multi = z['width']==2
    parity = np.broadcast_to(np.arange(72)%2,base.shape)
    single = z['single']
    np.testing.assert_array_equal(single,np.where(multi,parity+(parity>=base),alt))
    for sm in (False,True):
        c = single if sm else alt
        a = z['single_allowed'] if sm else h
        r = z['single_risk'] if sm else z['risk']
        w = np.minimum(1,z['width']) if sm else z['width']
        ix = np.where(exists)
        ids = z['ids'][ix]
        b1,b2 = base[ix],c[ix]
        i = np.arange(len(b1))
        overlap = (ids[i,b1,:,None]==ids[i,b2,None,:]).any(axis=-1).sum(axis=-1)
        assert np.all(overlap<3)
        dc = take(z['cost'],c)-take(z['cost'],base)
        d = DIR[b1,b2]
        x = compose(d,a[ix],overlap,w[ix],dc[ix],r[ix])
        prior = net['table'][2*d+a[ix]]
        act = np.tanh(((x-net['center'])/net['scale'])@net['hidden'])
        pred = np.clip(prior+act@net['heads'],0,CAP)
        np.testing.assert_allclose((z['single_forecast'] if sm else f)[ix],pred,rtol=0,atol=1.e-12)
        if not sm:
            np.testing.assert_array_equal(t[ix],prior)
    dc = .003*(take(z['cost'],alt)-take(z['cost'],base))/1.e6
    def action(p,q,d,b):
        return np.where(old.keep(p,q,d,b,dc),alt,base)
    p,q,d,b = np.moveaxis(f,-1,0)
    choices = [action(p,q,d,b),action(p,t[...,1],d,b),action(p,q,t[...,2],t[...,3]),
               action(*np.moveaxis(t,-1,0)),np.where(h,action(*np.moveaxis(z['risk'][...,:4],-1,0)),base),
               np.where(h,alt,base),base,*[np.full_like(base,i) for i in range(3)]]
    fee = .003*(take(z['cost'],single)-take(z['cost'],base))/1.e6
    choices.append(np.where(old.keep(*np.moveaxis(z['single_forecast'],-1,0),fee),single,base))
    np.testing.assert_array_equal(dec,np.stack(choices,axis=-1))
    np.testing.assert_array_equal(dec[...,0][~multi],dec[...,-1][~multi])


def reporter(n):
    assert n%3==0
    m = n//3
    draws = np.random.default_rng([SERIES[0],1302]).integers(m,size=(20000,3,m))
    draws += m*np.arange(3)[None,:,None]
    def report(gain):
        paired = gain.reshape(n,96).mean(1)
        means = paired.reshape(3,m).mean(1)
        boots = paired[draws].mean((1,2))
        p = min(1.,2.*(1+min(int((boots<=0).sum()),int((boots>=0).sum())))/(len(boots)+1))
        return dict(mean=float(paired.mean()),by_series=means.tolist(),
                    wins=int((means>0).sum()),ci95=np.percentile(boots,[2.5,97.5]).tolist(),
                    p=p)
    return report


def shuffle(z):
    base,cand = z['base'],z['candidate']
    chosen = z['decision'][...,0]!=base
    dc = take(z['cost'],cand)-take(z['cost'],base)
    delta = archive.difference(z)
    ids = np.broadcast_to(np.arange(len(base))[:,None,None],base.shape)
    keys = np.stack([ids,z['kind'],base,cand,dc,z['allowed']],axis=-1).reshape(-1,6)
    _,g = np.unique(keys,axis=0,return_inverse=True)
    g = g.ravel()
    total = np.bincount(g)
    n = np.bincount(g,weights=chosen.ravel())
    rho = (n/total)[g].reshape(base.shape)
    for fixed in (dc,np.ones_like(dc)):
        np.testing.assert_allclose(np.bincount(g,weights=((rho-chosen)*fixed).ravel()),0,atol=1e-7)
    mixed = (rho>0)&(rho<1)&(z['kind']==1)
    return (rho-chosen)*delta,dict(groups=len(np.unique(g[mixed.ravel()])),
        members=int(mixed.sum()),different=int((mixed&chosen).sum()),
        effective=int((mixed&chosen&(abs(delta)>EPS)).sum()))


def counts(y):
    return dict(n=len(y),better=int((y< -EPS).sum()),worse=int((y>EPS).sum()),
                same=int((abs(y)<=EPS).sum()),benefit=float(-y[y< -EPS].sum()),
                harm=float(y[y>EPS].sum()),severe=int((y>.1).sum()),
                severe_harm=float(y[y>.1].sum()))


def diagnose(z):
    delta = archive.difference(z)
    changed = abs(delta)>EPS
    chosen = z['decision'][...,0]!=z['base']
    conditions = ((np.ones_like(changed),changed),(changed,delta>EPS),
                  (delta>EPS,delta), (delta< -EPS,-delta))
    tables = {}
    for key,mask in archive.domains(z).items():
        errors = {}
        for i,(use,y) in enumerate(conditions):
            subset = mask&use
            # Magnitude errors on uncapped outcomes. Capping applies to training only.
            errors[LABELS[i]] = {k:float(np.mean((z[k][...,i][subset]-y[subset])**2))
                                 if subset.any() else None for k in ('forecast','prior')}
        tables[key] = dict(total=counts(delta[mask]),taken=counts(delta[mask&chosen]),
                           declined=counts(delta[mask&~chosen]),errors=errors)
    return tables


def aggregate(z,net):
    validate(z,net)
    report = reporter(len(z['kind']))
    pair = z['kind']==1
    choices = z['decision']
    mse = np.take_along_axis(z['mse'],choices,axis=-1)
    fee = (np.take_along_axis(z['cost'],choices,axis=-1)+OVER)*RATE/1.e6
    loss = mse+fee
    policies,gains,effects = {},{},{}
    for i,k in enumerate(MODES):
        policies[k] = dict(loss=float(loss[...,i][pair].mean()),fee=float(fee[...,i][pair].mean()),
                           mse={name:float(mse[...,i][z['kind']==j].mean()) for j,name in enumerate(KINDS)})
        if i:
            gains[k] = report((loss[...,i]-loss[...,0])[pair])
            different = (choices[...,i]!=choices[...,0])&pair
            effects[k] = dict(different=int(different.sum()),
                              effective=int((different&(abs(mse[...,i]-mse[...,0])>EPS)).sum()))
            np.testing.assert_array_equal(mse[...,i][pair&~different],mse[...,0][pair&~different])
    extra,effects['permutation'] = shuffle(z)
    gains['permutation'] = report(extra[pair])
    for keys in (PRIMARY,PRACTICAL):
        holm({key:gains[key] for key in keys})
    coverage = {k:effects[k]['different']>=30 and effects[k]['effective']>=10 for k in PRIMARY}
    safety = {k:policies['N']['mse'][k]<=1.05*policies['R']['mse'][k] for k in KINDS}
    primary = all(coverage.values()) and all(gains[k]['significant'] for k in PRIMARY)
    practical = primary and all(safety.values()) and all(gains[k]['significant'] for k in PRACTICAL)
    two = pair&(z['width']==2)
    return dict(primary=primary,practical=practical,coverage=coverage,safety=safety,
                policies=policies,gains=gains,effects=effects,domains=diagnose(z),
                pairs=int(pair.sum()),repeated=int((pair&z['repeated']).sum()),
                alternatives=dict(available=int(two.sum()),candidate_changed=int((two&(z['candidate']!=z['single'])).sum()),
                    gain_per_two=float((loss[...,-1]-loss[...,0])[two].mean()) if two.any() else None))


def files(folder):
    for series in SERIES:
        for i in range(0,LIVES,BLOCK):
            yield series,i,folder/f'{series}_{i:02d}.npz'


def read(folder):
    blocks = []
    for _,_,path in files(folder):
        with np.load(path,allow_pickle=False) as z:
            blocks.append(dict(z))
    return {k:np.concatenate([z[k] for z in blocks]) for k in blocks[0]}


def block_data(s,i,net):
    return v.stack([life(s,j,net) for j in range(i,i+BLOCK)])


def save(path,data,verify):
    if verify:
        with np.load(path,allow_pickle=False) as stored:
            assert set(data)==set(stored.files)
            for k,a in data.items():
                np.testing.assert_array_equal(a,stored[k],strict=True,err_msg=k)
    else:
        with path.open('xb') as f:
            np.savez_compressed(f,**data)


def run(folder,verify=False,workers=3):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not verify:
        folder.mkdir(exist_ok=False)
    net = fit_archive()
    save(folder/'network.npz',net,verify)
    print('Archived training samples',net['sizes'].sum(axis=0).tolist(),flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(s,i,p,pool.submit(block_data,s,i,net)) for s,i,p in files(folder)]
        for s,i,path,job in jobs:
            block = job.result()
            save(path,block,verify)
            print(s,i,len(block),'arrays',flush=True)
    data = read(folder)
    stats = aggregate(data,net)
    archive.save_json(folder/'summary.json',stats,verify)
    print({k:stats[k] for k in ('primary','practical','coverage','safety')})
    if verify:
        print('Exact replay matched all arrays and summary')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    run(args.folder,args.verify,args.workers)
