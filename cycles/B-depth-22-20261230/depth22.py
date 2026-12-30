"""IPVP B-depth-22: virtual D0 offspring, predictive selection and exact checkpoint restoration."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

ACTIONS = ('K','F','G','P')
MODES = ('full','nogrow','norollback','immediate','threshold','challenge','blocked')
WORLDS = np.array([[0,0,1,0,0,0],[0,0,1,1,1,1],[0,0,1,1,1,0]])
FEE = .00025
GRID = np.array([0.,.00025,.001,.0025,.005,.01,.02])
SEEDS = (222001,222002,222003)
PARTS = dict(train=223001,test=223101,confirm=223201)
SOURCE = '057ba537996403df388aae0e173026518d95babb'
PREVIOUS = 'e018600cca12ba3b0824abab0d42633f82b45a4d'
PIN = {'depth21.py':'65cdea399d6a5174a2d44c5e5771ca58bb43e700bc34ceec30fda8f6adcc3423',
       'results/training.npz':'0a70d3092c2eee664804e5b0276965f109935a643e9f365c65478740012c3cb1'}


def setup(choice,previous):
    global PREV,ENV,ENC,PRIOR
    for p,digest in PIN.items():
        if sha256((previous/p).read_bytes()).hexdigest()!=digest:
            raise ValueError(p)
    sys.path.insert(0,str(previous))
    import depth21 as prev
    PREV = prev
    ENV,ENC,_ = prev.source(choice)
    with np.load(previous/'results/training.npz',allow_pickle=False) as data:
        PRIOR = {k[5:]:data[k] for k in data if k.startswith('full_')}


def packed(net):
    # Width at most 9, so 146 doubles suffice, including b and c.
    return ENV.h.pack(net)[:146]


def fingerprint(net):
    return np.frombuffer(sha256(packed(net).astype('<f8').tobytes()).digest(),dtype='u1')


def weighted(v):
    return .8*v[...,0]+.2*v[...,1]


def best(a,valid):
    return np.argmax(np.where(valid,a,-np.inf),axis=-1)


def build(e,t,model):
    # All information read here is available BEFORE deployment in the current world.
    d,old = e.sample(t,11,24),e.sample(t,12,16,True)
    packet = e.sample(t,300,40)
    node,edge = ENV.graph(model,d)
    graph = ENV.encode(node,edge,ENC,'full')
    observed = e.observe(model,t,0.)
    trials = [model,deepcopy(model),None,None]
    if model.n<9:
        trials[2] = model.grow(3,e.rng(t,30),cap=9)
        np.testing.assert_allclose(model.forward(d[0])[0],trials[2].forward(d[0])[0],atol=1.e-12,rtol=0.)
    mac = np.zeros(2,dtype=int)
    steps = np.zeros(2,dtype=int)
    for i,net in enumerate(trials[1:3]):
        if net is not None:
            mac[i],steps[i] = ENV.h.work(net,packet,0,0)
    small = np.full((4,2),np.nan)
    for i,net in enumerate(trials[:3]):
        if net is not None:
            small[i] = [net.loss(d),net.loss(old)]
    return trials,small,mac,steps,observed,graph


def feature(t,codes,history,trial):
    last,ancestor,stamp = history
    nets,small,mac,steps,obs,graph = trial
    nets = list(nets)
    small = small.copy()
    if ancestor is not None:
        nets[3] = ancestor[0]
        small[3] = ancestor[1]
    ctx = codes[t]
    old = codes[last] if last>=0 else np.zeros(12)
    z = PREV.feature(obs,ctx,old,np.array([float(last>=0)]),graph)
    prior = PREV.predict(z,PRIOR,True)
    valid = np.array([u is not None for u in nets])
    widths = np.array([u.n if u is not None else 0 for u in nets])
    # No target, clock, future observation, true law, other policy or next probe.
    common = np.r_[small[0],prior,nets[0].n/9,float(last>=0),float(stamp>=0),
                   np.linalg.norm(old-ctx),np.linalg.norm(codes[stamp]-ctx) if stamp>=0 else 0.,
                   np.linalg.norm(ctx),np.linalg.norm(ctx[:4])]
    features = np.concatenate((small-small[0],widths[:,None]/9,np.eye(4)[:,1:],
                               np.broadcast_to(common,(4,len(common)))),axis=1)
    return nets,features,small,valid,widths,prior


def design(x,w):
    norm = np.clip((x-w['center'])/w['scale'],-6,6)
    return np.concatenate([np.ones((*x.shape[:-1],1)),norm,np.tanh(norm@w['hidden'])],axis=-1)


def fit(x,y,seed):
    w = dict(center=x.mean(0),scale=np.maximum(x.std(0),1e-8))
    w['hidden'] = np.random.default_rng(seed).normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],48))
    phi = design(x,w)
    weights = []
    for h in range(3):
        keep = np.isfinite(y[:,h])
        f = phi[keep]
        beta = np.linalg.solve(f.T@f+2*np.eye(f.shape[1]),f.T@y[keep,h])
        weights.append(beta)
    w['head'] = np.stack(weights,axis=-1)
    return w


def predict(x,models):
    v = np.stack([design(x,w)@w['head'] for w in models])
    v[:,0] = 0.
    return v.mean(0)


def choose(mode,t,pred,small,valid,threshold):
    legal = valid.copy()
    if mode=='nogrow':
        legal[2] = False
    if mode in ('norollback','blocked'):
        legal[3] = False
    if mode in ('challenge','blocked') and t<=2:
        forced = 1 if t<2 else 2
        assert legal[forced]
        return forced
    h = 1 if mode=='immediate' else min(3,6-t)
    if mode=='threshold':
        raw = weighted(small)
        return int(best(raw[0]-raw-threshold*(np.arange(4)>0),legal))
    return int(best(pred[:,:h].sum(1)-FEE*(np.arange(4)>0),legal))


def step_state(active,last,checkpoint,offers,action,t):
    if action==0:
        return active,last,checkpoint
    if action==3:
        if checkpoint is None:
            raise ValueError('Missing checkpoint')
        return checkpoint[0],checkpoint[1],(active,last)
    return offers[action],t,(active,last)


def mask_loss(data):
    v = weighted(data['test_loss'])
    return v+FEE*(data['action']!=0)


def line(args):
    ids,models,threshold = args
    train = models is None
    e = ENV.Env(ids)
    r = e.rng(0,2230)
    law = int(r.integers(2))
    motor = int(r.integers(4))
    turns = np.array([motor,(motor+int(r.integers(1,4)))%4])
    worlds = [WORLDS[int(r.integers(3))]] if train else WORLDS
    # Caches implement common random numbers, never reduce charged quota.
    cache,checks,branches = {},{},[]
    for world in worlds:
        e.law = world^law
        e.motor = turns[world]
        e.sample.cache_clear()
        codes = np.stack([ENV.world_code(e.calibration(t)) for t in range(6)])
        mode_names = ('explore',) if train else MODES
        states = [(e.start,-1,None)]*len(mode_names)
        steps = []
        for t in range(6):
            records,actors = [],[]
            for mode,(net,last,saved) in zip(mode_names,states):
                parent = fingerprint(net)
                key = (t,int(world[t]),parent.tobytes())
                if key not in cache:
                    cache[key] = build(e,t,net)
                body = cache[key]
                ancestor,stamp = None,-1
                if saved is not None:
                    snap,stamp = saved
                    ancestor = (snap,[snap.loss(e.sample(t,11,24)),snap.loss(e.sample(t,12,16,True))])
                copies,x,small,valid,widths,prior = feature(t,codes,(last,ancestor,stamp),body)
                if train:
                    pred = np.zeros((4,3))
                    probs = np.array([.15,.45,.25,.15])*valid
                    a = int(r.choice(4,p=probs/probs.sum()))
                else:
                    pred = predict(x,models)
                    a = choose(mode,t,pred,small,valid,threshold)
                chosen = step_state(net,last,saved,copies,a,t)
                assert valid[a] and np.array_equal(parent,fingerprint(net))
                records.append(dict(valid=valid,small=small,width=widths,prior=prior,action=a,
                    pred=pred,mac=body[2],updates=body[3],after=fingerprint(chosen[0]),
                    archive=last,previous=stamp,features=x))
                actors.append((chosen,copies))
            # All actions at t were committed before any measurement on withheld data.
            for j,(chosen,copies) in enumerate(actors):
                states[j] = chosen
                key = (t,int(world[t]),records[j]['after'].tobytes())
                if key not in checks:
                    checks[key] = [chosen[0].loss(e.sample(t,400,96)),chosen[0].loss(e.sample(t,500,96,True))]
                records[j]['test_loss'] = checks[key]
            steps.append((ENV.stack(records),actors[0][1]))
        # Assess Full or exploratory alternatives after the entire trajectory.
        results = ENV.stack([s[0] for s in steps])
        truth = np.full((6,4,3,2),np.nan)
        ends = np.full((6,4,146),np.nan)
        for t,(_,copies) in enumerate(steps):
            for a,net in enumerate(copies):
                if net is None:
                    continue
                ends[t,a] = packed(net)
                for j in range(t,min(6,t+3)):
                    key = (j,int(world[j]),fingerprint(net).tobytes())
                    if key not in checks:
                        checks[key] = [net.loss(e.sample(j,400,96)),net.loss(e.sample(j,500,96,True))]
                    truth[t,a,j-t] = checks[key]
        branches.append(dict(law=e.law,motor=e.motor,code=codes,truth=truth,weights=ends,**results))
    return dict(seeds=ids,warm=e.warm,start=packed(e.start),**ENV.stack(branches))


def train_model(d):
    # Forecast reductions relative to holding each current parent.
    y = weighted(d['truth'])
    delta = y[...,:1,:]-y
    x = d['features'][...,0,:,:]
    eligible = d['valid'][...,0,:].copy()
    eligible[...,0] = False
    models = [fit(x[eligible],delta[eligible],s) for s in SEEDS]
    small = weighted(d['small'][...,0,:,:])
    trial = small[...,:1]-small
    costs = []
    for price in GRID:
        act = best(trial-price*(np.arange(4)>0),d['valid'][...,0,:])
        current = np.take_along_axis(y[...,0],act[...,None],axis=-1)[...,0]
        costs.append((current+FEE*(act!=0)).mean())
    return models,float(GRID[np.argmin(costs)]),np.array(costs)

def analyze(d,env):
    actual = weighted(d['truth'])
    delta = actual[...,:1,:]-actual
    guess = d['pred'][...,0,:,:]
    small = weighted(d['small'][...,0,:,:])
    now = small[...,:1]-small
    def loss(x,h):
        return np.nanmean((x[...,1:]-delta[...,1:,h])**2,axis=(1,2,3))
    diff,rmse = {},{}
    for h in (1,2):
        learned = loss(guess[...,h],h)
        direct = loss(now,h)
        zero = loss(np.zeros_like(now),h)
        diff['direct'+str(h)] = direct-learned
        diff['zero'+str(h)] = zero-learned
        rmse[str(h)] = dict(learned=np.sqrt(learned.mean()),direct=np.sqrt(direct.mean()),zero=np.sqrt(zero.mean()))
    j = mask_loss(d)
    path = j.mean((1,2))
    for k in range(1,5):
        diff[MODES[k]] = path[:,k]-path[:,0]
    tests = env.h.family(diff)
    primary = all(tests[k+str(h)]['passed'] for k in ('direct','zero') for h in (1,2))
    chosen = d['action'][...,0]
    grow,rollback = chosen==2,chosen==3
    coverage = dict(growth=int(grow.any((1,2)).sum()),rollback=int(rollback.any((1,2)).sum()))
    old = d['test_loss'][...,1].mean((0,1,2))
    safe = bool(old[0]-old[1]<=.002)
    practical = bool(min(coverage.values())>=12 and safe and all(v['passed'] for v in tests.values()))
    gain = actual[...,1,0]-actual[...,2,0]
    current = actual[...,0]-FEE*(np.arange(4)==0)
    optimal = np.nanargmin(current,axis=-1)
    roll_gain = actual[...,0,0]-actual[...,3,0]-FEE
    restored = rollback[...,:4]
    # Two subsequent deployments without re-installing the rejected state.
    rejected = d['weights'][:,:,:4,0,:]
    after = np.take_along_axis(d['weights'],chosen[...,None,None],axis=3)[...,0,:]
    repeat = ((rejected==after[:,:,1:5]).all(-1)|(rejected==after[:,:,2:6]).all(-1))
    challenge = d['action'][...,5]
    retention = (d['after'][:,:,3:,5,:]==d['after'][:,:,1:2,5,:]).all(-1)
    challenge_effect = j[:,:,3:,6]-j[:,:,3:,5]
    paired = dict(first_return=challenge_effect[:,0].mean(),persistent=challenge_effect[:,1].mean(),
                  last_return=challenge_effect[:,2].mean(),mean=challenge_effect.mean(),
                  ever=retention.any(2).sum(0).tolist(),all_three=retention.all(2).sum(0).tolist(),
                  last=retention[:,:,2].sum(0).tolist(),
                  access=(challenge[:,:,3:]==3).any(2).sum(0).tolist())
    waste = ((d['action'][...,None]!=np.array([1,2]))*d['mac']).sum((0,1,2,4))
    total = d['mac'].sum((0,1,2,4))
    return dict(primary=primary,practical=practical,coverage=coverage,safe=safe,tests=tests,rmse=rmse,
                J=dict(zip(MODES,path.mean(0))),old=dict(zip(MODES,old)),
                counts={m:np.bincount(d['action'][...,k].ravel(),minlength=4).tolist() for k,m in enumerate(MODES)},
                growth=dict(chosen=int(grow.sum()),helped=int((grow&(gain>0)).sum()),
                            hurt=int((grow&(gain<0)).sum()),optimal=int((optimal==2).sum()),
                            missed=int(((optimal==2)&~grow).sum())),
                rollback=dict(chosen=int(rollback.sum()),helped=int((rollback&(roll_gain>0)).sum()),
                              hurt=int((rollback&(roll_gain<0)).sum()),eligible=int(restored.sum()),
                              sustained=int((restored&~repeat).sum())),challenge=paired,
                train_mac=dict(zip(MODES,total.tolist())),discarded_mac=dict(zip(MODES,waste.tolist())))


def main(choice,previous,out):
    out.mkdir(exist_ok=False)
    setup(choice,previous)
    report = dict(source=SOURCE,previous=PREVIOUS,pin=PIN,actions=ACTIONS,modes=MODES,worlds=WORLDS.tolist(),
                  seeds=SEEDS,training_quota=2*810000,other_reserve=600000)
    models,threshold = None,None
    with ProcessPoolExecutor(max_workers=3,initializer=setup,initargs=(choice,previous)) as pool:
        for name,base in PARTS.items():
            blocks = []
            for s in range(base,base+4):
                args = [((s,i),models,threshold) for i in range(32)]
                data = ENV.stack(list(pool.map(line,args,chunksize=2)))
                np.savez_compressed(out/(str(s)+'.npz'),**data)
                blocks.append(data)
                print(name,s,len(args),'lines',flush=True)
            d = {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
            if name=='train':
                models,threshold,costs = train_model(d)
                np.savez_compressed(out/'models.npz',threshold=threshold,costs=costs,grid=GRID,
                                    **{f'{i}_{k}':v for i,m in enumerate(models) for k,v in m.items()})
                print('Three initializations and threshold frozen',flush=True)
            else:
                report[name] = analyze(d,ENV)
    report['passed'] = all(report[name]['practical'] for name in ('test','confirm'))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B depth22.py CHOICE_DIR DEPTH21_DIR NEW_RESULTS')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
