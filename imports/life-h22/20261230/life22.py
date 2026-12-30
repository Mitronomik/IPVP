"""IPVP Life-H22. Multi-horizon action values from simulated copies, closed-loop evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

T, CAP = 48, 16
HORIZONS = (1,4,12)
PANEL = dict(test=(221101,4,11),confirm=(221201,2,7))
MODES = ('full','short','medium','legacy','paced','clock','reverse','threshold',
         'hold','seed1','seed2','seed3')
WORLDS = ('main','null','last','false')
INITS = (220271,220272,220273)
GRID = (0.,.0004,.0008,.0012,.0016,.002,.003,.004,.006,.008,.01,.015,.020,1.e6)
TRAJECTORY = ('alarm','sigma','loc','cue','diag','proposal','loss','cause','target')


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def source(choice,legacy):
    for rel,sha in [('life21.py','f55657b86a5c7914e7ddec873e114c9dac34de7029e21221785351c78e8c6256'),
                    ('results/models.npz','c5899b7723153459f9b754589a1978a6060ce3d4009b90583cab988661280979')]:
        if hashlib.sha256((legacy/rel).read_bytes()).hexdigest()!=sha:
            raise ValueError('H21 changed: '+rel)
    sys.path.insert(0,str(legacy))
    import life21 as prev
    ds = prev.source(choice)
    old = {k[6:]:v for k,v in read(legacy/'results/models.npz').items() if k.startswith('final_')}
    w = {}
    for key,value in ds.arrays(ds.H20,'models').items():
        name,p = key.rsplit('_',1)
        w.setdefault(name,{})[p] = value
    return prev,ds,old,w


def physical(args):
    legacy,path,seed,i,start = args
    sys.path.insert(0,str(legacy))
    sys.path.insert(0,str(path))
    import life20 as m
    if start is None:
        import life21 as prev
        return prev.generate((path,seed,i))
    model = m.state(3+3*(i%2),start)
    cases = [m.case(model,m.h.stream(seed,i,t,2215)) for t in range(T)]
    data = {k:np.asarray([c[k] for c in cases]) for k in
            ('alarm','target','contrib','reading','effect','sigma','loss','delayed','initial','loss_gain','drift')}
    for k in ('reading','effect','loss','delayed'):
        data[k] = data[k].swapaxes(0,1)
    return dict(data,seeds=(seed,i),width=model.n,start=start)


def construct(prev,m,w,raw,seed,lo,hi):
    base = prev.assemble(m,w,raw,seed,lo,hi)
    n = len(raw['seeds'])
    d = {k:base[k] for k in ('seeds','width','bounds','witness','high','honest')}
    for key in ('honest','high'):
        d[key] = d[key][:,0]
    for key in TRAJECTORY:
        v = base[key][:,0] if key in ('cue','proposal') else base[key]
        d[key] = np.repeat(v[:,None],4,axis=1)
    # Three synthetic controls share a healthy physical outcome until the last opportunity.
    # Healthy error is the exact restoration of the would-be weak unit in the SELF copy.
    healthy = raw['loss'][np.arange(n)[:,None],0,np.arange(T),raw['target']+1]
    d['cause'][:,1:] = -1
    d['loss'][:,1:] = healthy[:,None,:,None]
    d['proposal'][:,1:,:,2:] = -1
    d['diag'][:,1:] = -1
    d['alarm'][:,1:] *= .03
    d['alarm'][:,2:,-1] = raw['alarm'][:,None,-1]
    d['cause'][:,2,-1] = 2
    d['loss'][:,2,-1] = raw['loss'][:,2,-1]
    # The future opportunity is an actual WORLD intervention on the same initial conditions.
    last = prev.decode(m,w,{k:raw[k][:,:,-1:] if k in ('reading','effect','delayed','loss')
                   else raw[k][:,-1:] if k in ('target','alarm','contrib','sigma') else raw[k]
                   for k in ('reading','effect','delayed','loss','target','alarm','contrib','sigma','width')})
    d['proposal'][:,2,-1,2:] = last['probe'][:,2,0]
    d['diag'][:,2,-1] = last['diag'][:,2,0]
    return d


def one_world(d,index):
    i = np.arange(len(d['width']))
    return dict(width=d['width'],**{k:d[k][i,index] for k in TRAJECTORY})


def rows(d):
    return dict(width=np.repeat(d['width'],4),
                **{k:d[k].reshape((-1,)+d[k].shape[2:]) for k in TRAJECTORY})


def gather(arr,index):
    return np.take_along_axis(arr,index[...,None],axis=-1)[...,0]


def prior(old,alarm,sigma,loc,width,cue,active,trace):
    # All arrays have the same batch shape followed by a feature axis where applicable.
    kind = np.where(active==0,-1,np.where(active<=6,0,active-6))
    x = np.concatenate([alarm*5,np.linalg.norm(alarm,axis=-1,keepdims=True)*8,
         sigma*10,width[...,None]/6,kind[...,None]==np.arange(3),cue[...,None]==np.arange(3),
         (kind==cue)[...,None],(active==loc+1)[...,None],trace],axis=-1)
    z = np.tanh(x@old['a']+old['b'])@old['c']+old['e']
    return x,np.concatenate([np.zeros_like(z[...,:1]),z/100],axis=-1)


def observe(trace,q,measurement,cue,mse,prev):
    match = np.where(measurement==cue,1.,-1.)
    stable = np.where(cue==prev,1.,-1.)*(prev>=0)
    error = np.clip(10*mse,0,3)
    return np.stack((np.where((q>=2)&(cue>=0),.45*trace[...,0]+.55*match,.94*trace[...,0]),
            .65*trace[...,1]+.35*stable,.85*trace[...,2]+.15*error,
            error-trace[...,2],stable,q>=2),axis=-1)


def step(d,i,t,q,a,z):
    pick = lambda key: d[key][i,t,q] if key=='proposal' else d[key][i,t]
    candidate = pick('proposal')
    action = np.where(candidate<0,a,candidate)
    mse = d['loss'][i,t,action]
    obs = np.where(q>=2,d['diag'][i,t,np.maximum(0,q-2)],-1)
    cue = pick('cue')
    prev = np.where(t==0,-1,d['cue'][i,t-1])
    nz = observe(z,q,obs,cue,mse,prev)
    return action,nz,mse+.0006*(q>=2)+.00025*(action!=a)


def encode(x,scores,t,spent):
    left = CAP-spent
    extra = np.stack((left/CAP,np.full_like(left,(T-t)/T,dtype=float),
                      np.minimum(2.,left/(T-t)),(left-(T-t)/3)/CAP),axis=-1)
    return np.concatenate([x,100*scores[...,1:],extra],axis=-1)


def predict(model,x):
    feature = (x-model['mu'])/model['scale']
    h = np.tanh(feature@model['A']+model['b'])
    z = np.tanh(h@model['C']+model['e'])@model['F']+model['g']
    ans = z.reshape(x.shape[:-1]+(3,4))/100
    return np.concatenate([np.zeros_like(ans[...,:1]),ans],axis=-1)


def select(mode,s,t,spent,threshold,forecast=None):
    cost = s.copy()
    if mode in ('full','short','medium') or mode.startswith('seed'):
        idx = dict(full=2,short=0,medium=1)
        cost = (forecast.mean(-1)[:,idx[mode]] if mode in idx else forecast[:,2,:,int(mode[-1])-1]).copy()
    if t==0:
        cost[:,1] = np.inf
    if mode=='hold':
        return np.zeros_like(spent)
    if mode in ('clock','reverse'):
        if t%3==0:
            return 2+cost[:,2:].argmin(1) if mode=='clock' else np.full_like(spent,3)
        return cost[:,:2].argmin(1)
    if mode=='threshold':
        cost[:,2:] += threshold
    cap = 1+t//3 if mode=='paced' else CAP
    cost[spent>=cap,2:] = np.inf
    return cost.argmin(-1)


def path(d,old,mode,models=None,threshold=0.,random_seed=220307):
    n = len(d['width'])
    i = np.arange(n)
    spent = np.zeros(n,int)
    active = np.zeros(n,int)
    trace = np.zeros((n,6))
    out = []
    rng = np.random.default_rng(random_seed)
    random = rng.random((n,T)).argsort(axis=1)<CAP
    for t in range(T):
        x,s = prior(old,d['alarm'][:,t],d['sigma'][:,t],d['loc'][:,t],d['width'],
                    d['cue'][:,t],active,trace)
        inp = encode(x,s,t,spent)
        forecast = None
        if models is not None:
            forecast = np.stack([predict(w,inp) for w in models],axis=-1)
        q = select(mode,s,t,spent,threshold,forecast)
        if mode=='explore':
            free = rng.integers(1+int(t>0),size=n)
            q = np.where(random[:,t],rng.integers(2,5,n),free)
        a,z,bill = step(d,i,t,q,active,trace)
        record = dict(current=active,trace=trace,spent=spent,x=inp,legacy=s,route=q,action=a,J=bill)
        if mode=='full':
            record['individual'] = forecast
        out.append(record)
        active,trace,spent = a,z,spent+(q>=2)
        assert np.all(spent<=CAP) and (t>0 or not (q==1).any())
    return {k:np.stack([r[k] for r in out],axis=1) for k in out[0]}


def counterfactuals(d,r,old):
    # Replay every first route from a copy, then use H21-P at absolute ticks.
    # Read outcomes only after the actual policy has completed its own path.
    n = len(d['width'])
    shape = (n,T,5)
    i = np.broadcast_to(np.arange(n)[:,None,None],shape)
    start = np.broadcast_to(np.arange(T)[None,:,None],shape)
    action = np.broadcast_to(r['current'][...,None],shape)
    spent = np.broadcast_to(r['spent'][...,None],shape)
    trace = np.broadcast_to(r['trace'][:,:,None,:],shape+(6,))
    valid = np.ones(shape,dtype=bool)
    valid[:,0,1] = False
    valid[...,2:] = (spent[...,2:]<CAP)
    running = np.zeros(shape)
    result = []
    for offset in range(12):
        t = np.minimum(start+offset,T-1)
        if not offset:
            q = np.broadcast_to(np.arange(5),shape)
        else:
            _,s = prior(old,d['alarm'][i,t],d['sigma'][i,t],d['loc'][i,t],
                        d['width'][i],d['cue'][i,t],action,trace)
            s[...,2:] = np.where((spent<1+t//3)[...,None],s[...,2:],np.inf)
            q = s.argmin(-1)
        action,trace,bill = step(d,i,t,q,action,trace)
        spent = spent+(q>=2)
        running += np.where(start+offset<T,bill,0.)
        if offset+1 in HORIZONS:
            result.append(running-running[...,:1])
    return np.stack(result,axis=2),valid


def fit(x,y,valid,seed):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mu = x.mean(axis=(0,1))
    scale = np.maximum(.05,x.std(axis=(0,1)))
    xx = torch.tensor(((x-mu)/scale).reshape(-1,29),dtype=torch.float32)
    yy = torch.tensor((100*y[...,1:]).reshape(-1,12),dtype=torch.float32)
    mask = np.broadcast_to(valid[:,:,None,1:],y[...,1:].shape)
    vv = torch.tensor(mask.reshape(-1,12),dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(29,48),torch.nn.Tanh(),
                              torch.nn.Linear(48,32),torch.nn.Tanh(),torch.nn.Linear(32,12))
    optimizer = torch.optim.AdamW(net.parameters(),lr=.005)
    log = []
    for _ in range(16):
        total = 0.
        for ix in torch.randperm(len(xx)).split(1024):
            optimizer.zero_grad()
            error = ((net(xx[ix])-yy[ix]).square()*vv[ix]).sum()
            (error/vv[ix].sum()).backward()
            optimizer.step()
            total += error.item()
        log.append(total/vv.sum().item())
    model = dict(mu=mu,scale=scale)
    for layer,a,b in zip(net[::2],'ACF','beg'):
        model[a] = layer.weight.detach().numpy().T.astype(float)
        model[b] = layer.bias.detach().numpy().astype(float)
    return model,log


def join(blocks):
    return {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def train(pool,legacy,prev,ds,old,w,out):
    m = ds.diagnosis
    items = []
    for part,base,num in [('diagnosis',220101,160),('routing',220201,48)]:
        starts = ds.arrays(ds.H20,part+'-raw')['start']
        assert len(starts)==4*num
        items.extend((legacy,ds.H20,base+j,i,starts[j*num+i]) for j in range(4) for i in range(num))
    assert len({a[-1].tobytes() for a in items})==832
    rng = np.random.default_rng(220302)
    blocks,data,labels = [],[],[]
    for b in range(13):
        raw = m.prev.stack(list(pool.map(physical,items[b*64:b*64+64],chunksize=2)))
        d = construct(prev,m,w,raw,220501+b,3,9)
        index = rng.choice(4,64,p=[.82,.08,.05,.05])
        lines = one_world(d,index)
        data.append(lines)
        archive = dict(seeds=d['seeds'],world=index,cue=lines['cue'],cause=lines['cause'],width=d['width'])
        for mode in ('paced','explore'):
            r = path(lines,old,mode,random_seed=220307+b)
            y,v = counterfactuals(lines,r,old)
            labels.append(dict(x=r['x'],y=y,valid=v))
            archive.update({mode+'_'+k:r[k] for k in ('route','action','J')})
            for k,value in labels[-1].items():
                archive[mode+'_'+k+'_sha256'] = np.array([hashlib.sha256(row.tobytes()).digest()
                                                            for row in value],dtype='S32')
        blocks.append(archive)
        print('training lives',64*(b+1),flush=True)
    np.savez_compressed(out/'train.npz',**join(blocks))
    sample = join(labels)
    fits = [fit(**sample,seed=s) for s in INITS]
    models = [a for a,_ in fits]
    lines = join(data)
    costs = [path(lines,old,'threshold',threshold=u)['J'].mean() for u in GRID]
    threshold = GRID[np.argmin(costs)]
    np.savez_compressed(out/'models.npz',inits=INITS,threshold=threshold,grid=GRID,costs=costs,
                        learning_curves=[loss for _,loss in fits],
                        **{f'm{i}_{k}':v for i,model in enumerate(models) for k,v in model.items()})
    print('frozen three networks, threshold',threshold,flush=True)
    return models,threshold


def analyze(m,d,shadow):
    costs = {k:d['J'][:,0,:,i].mean(1) for i,k in enumerate(MODES)}
    v = shadow['valid'][:,:37,1:]
    y = shadow['truth'][:,:37,2,1:]
    assert (v.sum(-1)>0).all()
    errors = {}
    for idx,h in enumerate(HORIZONS):
        e = (shadow['pred'][:,:37,idx,1:]-y)**2
        errors[str(h)] = ((e*v).sum(-1)/v.sum(-1)).mean(1)
    contrasts = {k:costs[k]-costs['full'] for k in ('short','legacy','threshold','paced','clock','reverse')}
    tests = m.h.family(dict(contrasts,forecast=errors['1']-errors['12']))
    primary = all(tests[k]['passed'] for k in ('short','legacy','threshold','forecast'))
    wins = sum(int(costs['seed'+str(i)].mean()<costs['paced'].mean()) for i in range(1,4))
    return dict(primary=primary,practical=all(t['passed'] for t in tests.values()) and wins>=2,
                tests=tests,seed_wins=wins,J={k:float(v.mean()) for k,v in costs.items()},
                forecast_mse={k:float(v.mean()) for k,v in errors.items()},
                counts={k:np.bincount(d['route'][:,0,:,i].ravel(),minlength=5).tolist()
                        for i,k in enumerate(MODES)})


def exam(d,models,threshold,old):
    flat = rows(d)
    played = []
    for mode in MODES:
        active = mode in ('full','short','medium') or mode.startswith('seed')
        r = path(flat,old,mode,models if active else None,threshold)
        if mode=='full':
            main = {k:v[::4].copy() for k,v in r.items()}
        played.append({k:r[k].reshape(-1,4,T) for k in ('route','action','J')})
    for k in played[0]:
        d[k] = np.stack([r[k] for r in played],axis=-1)
    assert np.array_equal(d['route'][:,2],d['route'][:,3])
    d.update(modes=np.array(MODES),worlds=np.array(WORLDS))
    y,v = counterfactuals(one_world(d,0),main,old)
    return dict(truth=y,valid=v,pred=main['individual'].mean(-1),individual=main['individual'],
                legacy=main['legacy'])


def main(choice,legacy,out,workers):
    out.mkdir(exist_ok=False)
    prev,ds,old,w = source(choice,legacy)
    m = ds.diagnosis
    summary = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        models,threshold = train(pool,legacy,prev,ds,old,w,out)
        for part,(seed,lo,hi) in PANEL.items():
            items = [(legacy,ds.H20,s,i,None) for s in range(seed,seed+4) for i in range(32)]
            raw = m.prev.stack(list(pool.map(physical,items,chunksize=2)))
            d = construct(prev,m,w,raw,seed,lo,hi)
            shadow = exam(d,models,threshold,old)
            summary[part] = analyze(m,d,shadow)
            ix = (np.arange(128)[:,None],d['cause'][:,0],np.arange(T))
            for k in ('reading','effect','delayed'):
                raw[k] = raw[k][ix]
            np.savez_compressed(out/(part+'-physical.npz'),
                     **{k:raw[k] for k in ('start','initial','loss_gain','drift','contrib','reading','effect','delayed')})
            np.savez_compressed(out/(part+'.npz'),**d)
            np.savez_compressed(out/(part+'-shadow.npz'),**shadow)
            print(part,'128 lines x 4 worlds x 48 decisions, practical',summary[part]['practical'],flush=True)
    summary['passed'] = all(s['practical'] for s in summary.values())
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('choice',type=Path)
    parser.add_argument('legacy',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    if not __debug__ or not 1<=args.workers<=8:
        parser.error('Enable assertions and select 1 to 8 processes')
    main(args.choice.resolve(),args.legacy.resolve(),args.out.resolve(),args.workers)
