"""Paired offers with partial labels. No exam response before both decisions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'D-routing-13-20261230'
if not OLD.exists():
    OLD = HERE.parent/'route13'
sys.path.insert(0,str(OLD))
import route13 as prev
from route13 import v, seven, old, holm, EPS, KINDS, RATE, WEIGHTS, take, save

MANIFEST = '85dfb7e9af7afeeb11ee78f685f19a8333f43416760b34d6e71866201078adf5'
SERIES = (56100001,57100001,58100001)
LIVES, BLOCK = 48, 8
MODES = ('T','F','K','H','N','V')
OVER = np.array([16522,16522,15259,15259,16090,14662])
PRICE = np.array([.001,0.])
PRIMARY = ('stop','resume','hold')
PRACTICAL = ('V','K','H','N','permutation')


def earlier():
    manifest = (OLD/'SHA256SUMS').read_bytes()
    if hashlib.sha256(manifest).hexdigest()!=MANIFEST:
        raise ValueError('Wrong previous manifest')
    files = {path:sha for sha,path in (line.split('  ') for line in manifest.decode().splitlines())}
    for path in ('route13.py','results/network.npz'):
        if hashlib.sha256((OLD/path).read_bytes()).hexdigest()!=files[path]:
            raise ValueError('Changed '+path)
    prev.verify_sources()
    with np.load(OLD/'results/network.npz',allow_pickle=False) as z:
        return dict(z)


def learn(x,delta):
    if not len(x) or x.shape!=(len(delta),18) or not np.isfinite(x).all():
        raise ValueError('Invalid data')
    fee = np.tile(PRICE,len(delta))
    paired = np.column_stack((x.repeat(2,axis=0),fee))
    y = (-delta-.003*x[:,9]/1.e6).repeat(2)-fee>1.e-10
    center = paired.mean(axis=0)
    scale = np.maximum(1.e-8,paired.std(axis=0))
    hidden = np.random.default_rng(56014002).normal(0,1/np.sqrt(19),(19,48))
    out = np.tanh(((paired-center)/scale) @ hidden)
    a = np.column_stack((out,np.ones(len(y))))
    mat = a.T @ a
    mat[:48,:48] += 10.*np.eye(48)
    coef = np.linalg.solve(mat,a.T @ y.astype(float))
    return dict(center=center,scale=scale,hidden=hidden,coef=coef,
                positives=y.reshape(-1,2).sum(0))


def fit():
    n = earlier()
    z = prev.archive.read(prev.OLD/'results')
    x,_,delta = prev.archive_sample(z)
    assert len(x)==15843
    mask = np.random.default_rng(56014001).random(len(x))<.5
    new = learn(x[mask],delta[mask])
    full = learn(x,delta)
    return dict(**new,**{'full_'+k:x for k,x in full.items()},mask=mask,
                **{'old_'+k:x for k,x in n.items()})


def probability(net,x,fee=PRICE,prefix=''):
    scaled = (np.asarray(x)-net[prefix+'center'][:18])/net[prefix+'scale'][:18]
    fees = (np.asarray(fee)-net[prefix+'center'][18])/net[prefix+'scale'][18]
    hidden = net[prefix+'hidden']
    z = np.tanh((scaled @ hidden[:18])[...,None,:]+fees[...,None]*hidden[18])
    coef = net[prefix+'coef']
    return np.clip(z @ coef[:48]+coef[48],0.,1.)


def encode(model,h,prob,ids,cost,base,cand,allowed,width):
    feature = np.zeros(18)
    if base!=cand:
        feature[prev.DIR[base,cand]]=1
        feature[6:10] = allowed,len(set(ids[base]).intersection(ids[cand])),width,int(cost[cand])-int(cost[base])
        feature[10:] = old.factors(model,h,prob,base,cand)
    return feature


def propose(model,vec,ids,cost):
    h,valid,original,pair_prob,g = seven.forecast(model,vec,ids)
    base = int(v.select(original,cost,RATE))
    pick,alt = seven.challenge(base,ids,cost,RATE,pair_prob*g)
    width = 0 if alt==base else 1+int(valid.all())
    x = encode(model,h,pair_prob,ids,cost,base,alt,pick!=base,width)
    return base,alt,width,x,h,pair_prob,g


def plans(model,vec,ids,cost,net,number):
    base,alt,width,x,h,p,g = propose(model,vec,ids,cost)
    t = probability(net,x) if width else np.zeros(2)
    f = probability(net,x,prefix='full_') if width else np.zeros(2)
    allowed = bool(x[6])
    if width:
        d = prev.DIR[base,alt]
        prior = net['old_table'][2*d+int(allowed)]
        hidden = np.tanh(((x-net['old_center'])/net['old_scale']) @ net['old_hidden'])
        risk = np.clip(prior+hidden @ net['old_heads'],0,prev.CAP)
    else:
        risk = np.zeros(4)
    prob,q,harm,benefit = risk
    extra = x[9]*.003/1.e6+PRICE
    prefer = np.stack([t>.5,f>.5,extra< -1.e-10,np.full(2,allowed),
                       prob*((1-q)*benefit-q*harm)-extra>.00025,np.zeros(2,bool)])
    dec = np.where(prefer,alt,base).astype(np.int8)
    single = second = alt
    narrow = wide = dec[0].copy()
    menu = np.zeros((2,2))
    if width==2:
        single,second = [j for j in range(3) if j!=base][::1-2*(number%2)]
        for row,j in enumerate((single,second)):
            k = j+base-1
            advantage = p[k]*g[k]*(1 if base<j else -1)
            permit = bool((advantage-RATE*cost[j]/1.e6)-(-RATE*cost[base]/1.e6)>.00025)
            item = encode(model,h,p,ids,cost,base,j,permit,1)
            menu[row] = probability(net,item)
        narrow = np.where(menu[0]>.5,single,base).astype('int8')
        wide = np.where((menu[1]>.5)&(menu[1]>menu[0]),second,narrow).astype('int8')
    return dict(base=np.int8(base),candidate=np.int8(alt),allowed=allowed,width=np.int8(width),
                features=x,forecast=risk,score=t,full_score=f,single=np.int8(single),second=np.int8(second),
                menu=menu,narrow=narrow,wide=wide,decision=dec)


def deploy(book,x,y,ranker,model,net,fee):
    if x.shape!=(48,4) or y.shape!=(48,2) or not np.isfinite(fee):
        raise ValueError('48 observations and a known price required')
    w = v.Window(book,x,y)
    ids,vec = v.suggestions(w,ranker)
    price = v.prices(book,ids)
    base,alt,width,item,*_ = propose(model,vec,ids,price)
    pick = alt if width and probability(net,item,fee)>.5 else base
    graph,_,_,charge = w.search(ids[pick].tolist())
    assert charge==price[pick]
    return int(pick),graph,charge


def assess(seed,book,ranker,model,net):
    stream,recipe = v.world(seed,book,True)
    windows = []
    for i,(_,truth,x,y,target) in enumerate(stream):
        w = v.Window(book,x[:48].copy(),y[:48].copy())
        ids,vec = v.suggestions(w,ranker)
        cost = v.prices(book,ids)
        before = plans(model,vec,ids,cost,net,i)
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
            'base','candidate','allowed','width','features','forecast','score','full_score',
            'single','second','menu','narrow','wide','decision')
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
    assert not np.intersect1d(z['seeds'],net['old_training_seeds']).size
    assert all(np.isfinite(a).all() for a in z.values() if a.dtype.kind=='f')
    assert all(((z['kind']==i).sum(-1)==cnt).all() for i,cnt in enumerate((24,24,12,12)))
    base,alt,h,dec = (z[k] for k in ('base','candidate','allowed','decision'))
    exists = base!=alt
    assert dec.shape==base.shape+(6,2) and ((dec==base[...,None,None])|(dec==alt[...,None,None])).all()
    assert not np.any(h&~exists)
    distinct = seven.distinct(z['ids'])
    assert np.array_equal(exists,distinct.any(-1))
    assert np.array_equal(z['width'],exists.astype(int)+distinct.all(-1))
    assert (z['cost']>0).all() and (z['mse']>=0).all()
    for tag in ('score','full_score','menu'):
        assert ((z[tag]>=0)&(z[tag]<=1)).all()
    x = z['features']
    assert np.array_equal(h,x[...,6].astype(bool))
    dc = take(z['cost'],alt)-take(z['cost'],base)
    np.testing.assert_array_equal(x[...,9],dc)
    np.testing.assert_array_equal(x[...,8],z['width'])
    assert not x[~exists].any()
    for tag,prefix in [('score',''),('full_score','full_')]:
        pred = probability(net,x[exists],prefix=prefix)
        assert not z[tag][~exists].any()
        np.testing.assert_allclose(z[tag][exists],pred,atol=1.e-12,rtol=0)
        np.testing.assert_array_equal(z[tag][exists]>.5,pred>.5)
    p,q,d,b = np.moveaxis(z['forecast'],-1,0)
    fee = dc[...,None]*.003/1.e6+PRICE
    choices = np.stack([z['score']>.5,z['full_score']>.5,fee< -1.e-10,
                        np.broadcast_to(h[...,None],fee.shape),
                        (p*((1-q)*b-q*d))[...,None]-fee>.00025,
                        np.zeros_like(fee,bool)],axis=-2)
    np.testing.assert_array_equal(np.where(choices,alt[...,None,None],base[...,None,None]),dec)
    multi = z['width']==2
    parity = np.broadcast_to(np.arange(72)%2,base.shape)
    single = z['single']
    np.testing.assert_array_equal(single,np.where(multi,parity+(parity>=base),alt))
    np.testing.assert_array_equal(z['second'],np.where(multi,3-base-single,alt))
    q1,q2 = z['menu'][multi].transpose(1,0,2)
    narrow = np.where(q1>.5,single[multi,None],base[multi,None])
    np.testing.assert_array_equal(narrow,z['narrow'][multi])
    np.testing.assert_array_equal(np.where((q2>.5)&(q2>q1),z['second'][multi,None],narrow),z['wide'][multi])


def shuffle(z):
    base,cand = z['base'],z['candidate']
    chosen = z['decision'][...,0,:]!=base[...,None]
    dc = take(z['cost'],cand)-take(z['cost'],base)
    delta = prev.archive.difference(z)
    ids = np.broadcast_to(np.arange(len(base))[:,None,None],base.shape)
    keys = np.stack([ids,z['kind'],base,cand,dc,chosen[...,0]],axis=-1).reshape(-1,6)
    _,g = np.unique(keys,axis=0,return_inverse=True)
    g = g.ravel()
    total = np.bincount(g)
    n = np.bincount(g,weights=chosen[...,1].ravel())
    rho = (n/total)[g].reshape(base.shape)
    for fixed in (dc,np.ones_like(dc)):
        np.testing.assert_allclose(np.bincount(g,weights=((rho-chosen[...,1])*fixed).ravel()),0,atol=1e-7)
    mixed = (rho>0)&(rho<1)&(z['kind']==1)
    return (rho-chosen[...,1])*delta/2,dict(groups=len(np.unique(g[mixed.ravel()])),
        members=int(mixed.sum()),different=int((mixed&chosen[...,1]).sum()),
        effective=int((mixed&chosen[...,1]&(abs(delta)>EPS)).sum()))


def reporter(n):
    assert n%3==0
    m = n//3
    draws = np.random.default_rng([SERIES[0],1402]).integers(m,size=(20000,3,m))
    draws += m*np.arange(3)[None,:,None]
    def report(gain,eligible=None):
        target = 0. if eligible is None else .5
        a = gain.reshape(n,96).sum(-1).astype(float)
        b = np.full(n,96) if eligible is None else eligible.reshape(n,96).sum(-1)
        means = a.reshape(3,m).sum(1)/b.reshape(3,m).sum(1).clip(min=1)
        boots = a[draws].sum((1,2))/b[draws].sum((1,2)).clip(min=1)
        p = min(1.,2.*(1+min(int((boots<=target).sum()),int((boots>=target).sum())))/(len(boots)+1))
        return dict(mean=float(a.sum()/max(1,b.sum())),by_series=means.tolist(),
                    wins=int((means>target).sum()),ci95=np.percentile(boots,[2.5,97.5]).tolist(),
                    target=target,p=p)
    return report


def cases(offered,gain,act):
    bad = offered&(gain-.001< -1.e-10)
    resume = bad&(gain>1.e-10)
    hold = offered&(gain< -1.e-10)
    stop = ~act[...,0]
    return dict(stop=(bad,bad&stop),resume=(resume,resume&stop&act[...,1]),hold=(hold,hold&stop&~act[...,1]))


def report_cases(offered,gain,act):
    return {k:dict(n=int(group.sum()),success=int(success.sum()),second=int((group&act[...,1]).sum()))
            for k,(group,success) in cases(offered,gain,act).items()}


def extension(z):
    # At zero fee, start with a single offer, then widen to both. Separately test fee cuts.
    multi = (z['kind']==1)&(z['width']==2)
    v1 = z['base']
    def gain(c):
        return take(z['mse'],v1)-take(z['mse'],c)+(take(z['cost'],v1)-take(z['cost'],c))*.003/1.e6
    g1 = gain(z['single'])
    g2 = gain(z['second'])
    first = z['narrow'][...,1]==v1
    second = z['wide'][...,1]
    add = multi&(g1< -1.e-10)&(g2>1.e-10)
    none = multi&(g1< -1.e-10)&(g2< -1.e-10)
    best = np.maximum(g1,g2)
    change = multi&(best-.001< -1.e-10)&(best>1.e-10)
    useful = (z['wide'][...,0]==v1)&(gain(second)>1.e-10)
    return dict(total=int(multi.sum()),new_useful=int(add.sum()),reopened=int((add&first&(second==z['second'])).sum()),
                both_bad=int(none.sum()),stayed=int((none&first&(second==v1)).sum()),
                price_opportunities=int(change.sum()),price_reopened=int((change&useful).sum()),
                incremental=float(((gain(second)-gain(z['narrow'][...,1])-.003*960/1.e6)*multi).sum()/max(1,multi.sum())))


def aggregate(z,net):
    validate(z,net)
    report = reporter(len(z['kind']))
    pair = z['kind']==1
    base = z['base']
    offered = base!=z['candidate']
    actions = z['decision']
    mse = np.take_along_axis(z['mse'][...,None,:],actions,axis=-1)
    counts = np.take_along_axis(z['cost'][...,None,:],actions,axis=-1)
    act = actions!=base[...,None,None]
    loss = mse+.003*(counts+OVER[:,None])/1.e6+act*PRICE
    delta = prev.archive.difference(z)
    gain = -delta+.003*(take(z['cost'],base)-take(z['cost'],z['candidate']))/1.e6
    policies,tests,coverage = {},{},{}
    for i,k in enumerate(MODES):
        picks = act[...,i,:]
        policies[k] = dict(loss=float(loss[...,i,:][pair].mean()),mse={name:float(mse[...,i,:][z['kind']==j].mean()) for j,name in enumerate(KINDS)},
                           overall=report_cases(pair&offered,gain,picks),
                           changed=report_cases(pair&offered&(abs(delta)>1.e-10),gain,picks))
        if i:
            tests[k] = report((loss[...,i,:]-loss[...,0,:])[pair].mean(-1))
    for label,(group,success) in cases(pair&offered,gain,act[...,0,:]).items():
        tests[label] = report(success[pair],group[pair])
        cover = group.reshape(3,-1).sum(1)
        coverage[label] = bool(cover.min()>=20 and group.sum()>=100)
    perm,effects = shuffle(z)
    tests['permutation'] = report(perm[pair])
    for names in (PRIMARY,PRACTICAL):
        holm({key:tests[key] for key in names})
        for key in names:
            r = tests[key]
            r['significant'] = bool(r['holm']<=.05 and r['ci95'][0]>r['target'] and r['wins']>=2)
    safety = {k:policies['T']['mse'][k]<=1.05*policies['V']['mse'][k] for k in KINDS}
    primary = all(coverage.values()) and all(tests[k]['significant'] for k in PRIMARY)
    practical = primary and all(safety.values()) and all(tests[k]['significant'] for k in PRACTICAL)
    practical &= effects['different']>=30 and effects['effective']>=10
    severe = [pair&act[...,0,i]&(delta>.1) for i in range(2)]
    return dict(primary=primary,practical=practical,tests=tests,coverage=coverage,safety=safety,
                policies=policies,effects=effects,offered=int((pair&offered).sum()),
                high_ties=int((pair&offered&(abs(gain-.001)<=1.e-10)).sum()),
                low_ties=int((pair&offered&(abs(gain)<=1.e-10)).sum()),
                severe=[dict(n=int(a.sum()),harm=float(delta[a].sum())) for a in severe],
                extension=extension(z))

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
    net = fit()
    save(folder/'network.npz',net,verify)
    print('Archived training samples',int(net['mask'].sum()),flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(s,i,p,pool.submit(block_data,s,i,net)) for s,i,p in files(folder)]
        for s,i,path,job in jobs:
            block = job.result()
            save(path,block,verify)
            print(s,i,len(block),'arrays',flush=True)
    data = read(folder)
    stats = aggregate(data,net)
    prev.archive.save_json(folder/'summary.json',stats,verify)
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
