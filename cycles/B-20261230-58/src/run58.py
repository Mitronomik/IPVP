"""Prepare the environment and freeze decisions. Truth tables are for score58 only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,sys,hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B57 = ROOT.parent/'B-20261230-57'
sys.path.insert(0,str(B57/'src'))
from run57 import B55,A,g,ag,a,save,read,same,hidden,profile,test
import agent58 as policy

D = g.DOMAIN
COHORT = {int(r['seed']):r['split'] for r in csv.DictReader((ROOT/'audit/cohort.csv').open())}


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(seed,start):
    rng = np.random.default_rng([seed,580])
    pool = start+10**rng.uniform(-2.2,.5,(8192,1))*rng.normal(size=(8192,len(start)))
    ok = np.ones(len(pool),bool)
    n = np.zeros(len(pool),int)
    target = np.full(len(pool),-1)
    for m in [*ag.OLD,*D]:
        idx = np.flatnonzero(ok)
        z = ag.logits(pool[idx],m)>0
        bad = (~z.any(1).all(1))|z.all(2).any(1)
        if m in ag.OLD:
            ok[idx[bad]] = False
        else:
            n[idx[bad]] += 1
            target[idx[bad]] = m
            ok[n>1] = False
    ids = np.sort(np.r_[np.flatnonzero(ok&(n==0))[:40],np.flatnonzero(ok&(n==1))[:40]])
    return ids,pool[ids],target[ids]


def environment(rng,target):
    distance = rng.choice(np.intersect1d(np.arange(2,11),abs(D-target)))
    first = rng.choice(D[abs(D-target)==distance])
    old = np.sort(np.r_[first,rng.choice(D[(abs(D-target)>=distance)&(D!=first)],20,replace=False)])
    radius = rng.integers(1,13)
    near = abs(D[:,None]-old).min(1)<=radius
    seen = np.isin(D,old)|(near&(rng.random(len(D))<.5))
    return old,radius,seen


def viewed(seed,k,old,risk,expected):
    # Log each valid proposal without changing its score or the selected parents.
    seen = set(old)
    original = g.fitness
    def track(options,src,values):
        scores = original(options,src,values)
        seen.update(options[scores[:,0]>=0].ravel())
        return scores
    try:
        g.fitness = track
        trace = g.evolve(old,risk,seed,k)
        np.testing.assert_array_equal(trace[-1],expected)
    finally:
        g.fitness = original
    return np.isin(D,list(seen))


def job(arg):
    seed,archive = arg
    train = COHORT[seed]=='train'
    path = B55/f'artifacts/recovery_{seed}.zip'
    _,base = read(path)
    h = hidden(seed)
    rng = np.random.default_rng([seed,581])
    explore = np.random.default_rng([seed,583])
    meta = dict(seed=seed,base=filehash(path),archive=archive,train=train)
    if archive:
        assert not train
        source = A/f'artifacts/generator_{seed}.zip'
        info,data = read(source)
        assert info['base']==meta['base']
        meta['origin'] = filehash(source)
        ids = data['indices']
        weights = base['pool'][ids]
    else:
        ids,weights,targets = panel(seed,base['current'])
        damaged = targets[targets>0]
    rows = []
    for i,(k,z) in enumerate(zip(ids,weights)):
        signal = profile(z)
        linear = policy.predict(signal,h,linear=True)
        full = policy.predict(signal,h)
        if archive:
            if data['learned_requests'][i,0,0]>=0:
                continue
            table = g.predict(signal,h,False)[0]
            np.testing.assert_allclose(full,table[D][:,[0,2]],atol=1.e-12)
            old = data['old'][i]
            radius = 8
            seen = viewed(seed,k,old,table[:,2],data['learned_trace'][i])
        for rep in range(1 if archive else 16):
            keep = np.full(8,-1)
            n = full
            if not archive:
                goal = targets[i] if targets[i]>0 else rng.choice(damaged if len(damaged) else D)
                old,radius,seen = environment(rng,goal)
                if rng.random()<.5:
                    keep = np.sort(rng.choice(72,8,replace=False))
                    n = policy.predict(signal,h,keep)
            silent = (n[seen,1]<=0).all()
            assert not archive or silent
            x,req,risk = policy.plan(old,radius,seen,n,linear)
            row = dict(index=k,rep=rep,keep=keep,old=old,radius=radius,seen=np.packbits(seen),
                       x=x,requests=req,risk=risk,silent=silent)
            if train:
                action,y = -1,-1
                if silent:
                    action = explore.choice(np.flatnonzero(req[:,0]>=0))
                    y = int(test(z,*req[action])[0]>0)
                row.update(explore=action,feedback=y)
            rows.append(row)
    arrays = {key:np.stack([r[key] for r in rows]) for key in rows[0]}
    arrays.update(ids=ids,weights=weights)
    return meta,arrays


def store(name,meta,d,mode):
    file = ROOT/'artifacts'/(name+'.zip')
    if mode=='fit':
        save(file,meta,d)
    h,data = read(file)
    assert h==meta
    same(data,d)
    print(name,len(d),filehash(file),flush=True)


def run(mode):
    jobs = [(s,False) for s in COHORT]+[(s,True) for s in COHORT if COHORT[s]=='test']
    with ProcessPoolExecutor(5) as pool:
        datasets = list(pool.map(job,jobs))
    train = [d for meta,d in datasets if meta['train']]
    x,a0,y = [np.concatenate([d[k][d['silent']] for d in train]) for k in ('x','explore','feedback')]
    models = {tag:policy.fit(x,a0,y,tag=='shuffled') for tag in ('learned','shuffled')}
    store('policy',dict(episodes=len(x)),{tag+'_'+k:v for tag,net in models.items() for k,v in net.items()},mode)
    for meta,d in datasets:
        seed = meta['seed']
        if not meta['train']:
            for tag,net in models.items():
                p,action = policy.decide(d['x'],d['requests'],net)
                d[tag+'_prob'] = p
                d[tag] = np.where(d['silent'],action,-1)
            rng = np.random.default_rng([seed,584,int(meta['archive'])])
            avail = d['requests'][:,:,0]>=0
            d['random'] = np.where(avail,rng.random(avail.shape),-1).argmax(1)
            d['greedy'] = np.where(d['risk'].max(1)>0,d['risk'].argmax(1),3)
        store(('archive_' if meta['archive'] else 'fresh_')+str(seed),meta,d,mode)


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    run(sys.argv[1])
