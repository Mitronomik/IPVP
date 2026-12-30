"""H23. Learn whether to measure while keeping H22's within-group choices fixed."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

PANEL = dict(test=(231101,4,11,18,30),confirm=(231201,2,7,29,40))
MODES = 'full h22 threshold calibrated rare clock nohistory hold seed1 seed2 seed3 paced'.split()
WORLDS = 'main null last false visible decoy high low quiet hidden'.split()
INITS = (230821,230822,230823)
GATE_GRID = np.array([-.65,-.45,-.3,-.2,-.1,-.05,0.,.05,.1,.2,.3,.45,.65,1.1])
PRICE_GRID = np.array([0.,.0004,.0008,.0012,.0016,.002,.003,.004,.006,.008,.01,.015,.020,.030,.05,1.e6])
T,CAP = 48,16


def setup(choice,past,prior):
    global A,OLD,FROZEN
    for name,digest in [('life22.py','52862ad47f7ba000a74226041f590a4f884376b3b5c2a890400176ccac61434e'),
                        ('results/models.npz','878d39c0a3e12d1067b0bbbe21feaf201a8eeb039f8e2c51db90a62c3fa7018c')]:
        if hashlib.sha256((prior/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    sys.path.insert(0,str(prior))
    import life22 as a
    A = a
    prev,ds,OLD,w = a.source(choice,past)
    old = a.read(prior/'results/models.npz')
    assert float(old['threshold'])==.008
    FROZEN = [{k[3:]:v for k,v in old.items() if k.startswith(f'm{i}_')} for i in range(3)]
    return prev,ds,w


def worlds(prev,m,w,raw,seed,lo,hi,first,last):
    base = A.construct(prev,m,w,raw,seed,lo,hi)
    n = len(raw['seeds'])
    s = np.random.default_rng(seed+3700).integers(first,last+1,n)
    d = {k:v for k,v in base.items() if k not in A.TRAJECTORY}
    d['switch'] = s
    ix = np.tile([0,1,2,3,1,1,0,0,1,1],(n,T,1)).transpose(0,2,1)
    after = np.arange(T)>=s[:,None]
    ix[:,4] = ix[:,9] = np.where(after,0,1)
    for k in A.TRAJECTORY:
        d[k] = base[k][np.arange(n)[:,None,None],ix,np.arange(T)]
    d['alarm'][:,5] = d['alarm'][:,4]
    d['alarm'][:,8:] = base['alarm'][:,0:1]
    h = prev.history(n,seed,lo,hi,False)
    alt = (np.roll(d['witness'],1,1)[:,None]+h['rotate']*(~h['honest']))%3
    alt[:,:,0] = -1
    d['cue'][:,6:8] = alt[:,[2,1]]
    c = d['cue']
    d['proposal'][...,1] = np.select((c<0,c==0),(-1,d['loc']+1),default=c+6)
    return d


def flatten(d):
    return dict(width=np.repeat(d['width'],len(WORLDS)),
                **{k:d[k].reshape((-1,)+d[k].shape[2:]) for k in A.TRAJECTORY})


def features(base,history):
    # History stores selected feedback up to t-1; no output of the current probe.
    windows = [history[:,-k:].mean(1) for k in (1,3,12)]
    return np.concatenate([base,*windows],axis=1)


def predict(net,x):
    h = (x-net['mu'])/net['scale']
    for w,b in [('A','b'),('C','d')]:
        h = np.tanh(h@net[w]+net[b])
    return np.tanh((h@net['F']+net['g'])[:,0]/2)


def ensemble(nets,x):
    return np.stack([predict(w,x) for w in nets],axis=1)


def proposal(d,t,a,z,spent):
    cue = d['cue'][:,t]
    x,s = A.prior(OLD,d['alarm'][:,t],d['sigma'][:,t],d['loc'][:,t],d['width'],cue,a,z)
    inp = A.encode(x,s,t,spent)
    score = np.stack([A.predict(w,inp)[:,2] for w in FROZEN],axis=-1).mean(-1)
    free = np.where((t>0)&(score[:,1]<0),1,0)
    paid = 2+score[:,2:].argmin(1)
    gain = A.gather(score,free)-A.gather(score,paid)
    alarm = np.linalg.norm(d['alarm'][:,t],axis=1)
    base = np.column_stack((inp,100*score[:,1:],100*gain,np.log1p(100*alarm)))
    return base,s,free,paid,gain


def choose(mode,s,t,spent,free,paid,gain,value,cut,price):
    if mode=='hold':
        return np.zeros_like(free)
    if mode in ('threshold','paced'):
        return A.select(mode,s,t,spent,.008)
    if mode in ('h22','rare','calibrated','clock'):
        buy = gain>(0 if mode=='h22' else price)
        if mode=='clock':
            buy = t%3==0
        if mode=='rare' and t%8==0:
            buy = True
    else:
        buy = (value[:,int(mode[-1])-1] if mode.startswith('seed') else value.mean(1))>cut
    return np.where((spent<CAP)&buy,paid,free)


def play(d,mode,nets=(),cut=0.,price=0.,train=False,random_seed=0,observe_at=None):
    n = len(d['width'])
    idx = np.arange(n)
    z = np.zeros((n,6))
    history = np.zeros((n,12,7))
    active = np.zeros(n,int)
    spent = np.zeros(n,int)
    rng = np.random.default_rng(random_seed)
    paid_at = rng.random((n,T)).argsort(axis=1)<CAP if mode=='explore' else None
    records = []
    for t in range(T):
        base,s,free,paid,gain = proposal(d,t,active,z,spent)
        x = features(base,np.zeros_like(history) if mode=='nohistory' else history)
        value = ensemble(nets,x) if nets else None
        if mode=='explore':
            q = np.where(paid_at[:,t],rng.integers(2,5,n),rng.integers(1+int(t>0),size=n))
        else:
            q = choose(mode,s,t,spent,free,paid,gain,value,cut,price)
        rec = dict(route=q)
        if train:
            rec.update(current=active,trace=z,spent=spent,x=x,free=free,paid=paid)
        if value is not None and mode=='full' and not train:
            rec.update(value=value,free=free,paid=paid)
        if observe_at is not None:
            rows = np.where(observe_at['ticks']==t)[0]
            observe_at['base'][rows] = base[rows]
            observe_at['history'][rows] = history[rows]
            observe_at['tokens'][rows] = CAP-spent[rows]
        # Only now read the environment feedback.
        a,new_z,bill = A.step(d,idx,t,q,active,z)
        rec.update(action=a,J=bill)
        records.append(rec)
        bought = q>=2
        readable = d['diag'][idx,t,np.maximum(0,q-2)]
        known = bought&(readable>=0)
        cue = d['cue'][:,t]
        mismatch = known&(cue>=0)&(cue!=readable)
        alarm = np.linalg.norm(d['alarm'][:,t],axis=1)
        history = np.roll(history,-1,axis=1)
        history[:,-1] = np.column_stack((bought,known,mismatch,
                           np.minimum(3.,10*d['loss'][idx,t,a]),np.log1p(100*alarm),
                           (a!=active),new_z[:,4]))
        active,z,spent = a,new_z,spent+bought
        assert (spent<=CAP).all() and (t or (q!=1).all())
    return {k:np.stack([r[k] for r in records],axis=1) for k in records[0]}


def fit(sample,seed):
    import torch
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    x = sample['x'][sample['valid']]
    y = sample['gain'][sample['valid']]
    mu = x.mean(axis=0)
    scale = np.maximum(.04,x.std(axis=0))
    xx = torch.tensor((x-mu)/scale,dtype=torch.float32)
    yy = torch.tensor(y>0,dtype=torch.float32)
    weight = torch.tensor(np.abs(y)*100,dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1],40),torch.nn.Tanh(),
                              torch.nn.Linear(40,24),torch.nn.Tanh(),torch.nn.Linear(24,1))
    optimizer = torch.optim.AdamW(net.parameters(),lr=.004)
    log = []
    for _ in range(12):
        total = 0.
        for ix in torch.randperm(len(x)).split(1024):
            optimizer.zero_grad()
            logits = net(xx[ix])[:,0]
            risk = torch.nn.functional.binary_cross_entropy_with_logits(
                   logits,yy[ix],weight=weight[ix],reduction='sum')
            (risk/len(ix)).backward()
            optimizer.step()
            total += risk.item()
        log.append(total/len(x))
    model = dict(mu=mu,scale=scale)
    for layer,a,b in zip(net[::2],'ACF','bdg'):
        model[a] = layer.weight.detach().numpy().T.astype(float)
        model[b] = layer.bias.detach().numpy().astype(float)
    return model,log


def fit_all(sample):
    fits = [fit(sample,seed) for seed in INITS]
    return [net for net,loss in fits],np.array([loss for net,loss in fits])


def simulate(pool,prev,ds,w,past,items,settings):
    raw = ds.diagnosis.prev.stack(list(pool.map(A.physical,items,chunksize=2)))
    return raw,worlds(prev,ds.diagnosis,w,raw,*settings)


def blocks(d,size=64):
    for start in range(0,len(d['width']),size):
        yield {k:v[start:start+size] for k,v in d.items()}


def label(data,mode,nets):
    samples,logs = [],[]
    for b,portion in enumerate(blocks(data)):
        result = play(portion,mode,nets,train=True,random_seed=230910+b)
        costs,valid = A.counterfactuals(portion,result,OLD)
        y = A.gather(costs[:,:,2],result['free'])-A.gather(costs[:,:,2],result['paid'])
        v = valid[:,:,2]
        samples.append(dict(x=result['x'],gain=y,valid=v))
        xhash = np.array([hashlib.sha256(row.tobytes()).digest() for row in result['x']],dtype='S32')
        logs.append(dict(gain=y,valid=v,xhash=xhash,
                         **{k:result[k] for k in ('route','action','J','free','paid')}))
    print(mode,'training positions',sum(s['valid'].sum() for s in samples),flush=True)
    return A.join(samples),A.join(logs)


def train(pool,prev,ds,w,past,out):
    log = {}
    seen = set()
    for part,base,num in [('diagnosis',230101,160),('routing',230201,48)]:
        starts = ds.arrays(ds.H20,part+'-raw')['start']
        assert len(starts)==4*num
        seen.update(row.tobytes() for row in starts)
        items = [(past,ds.H20,base+j,i,starts[j*num+i]) for j in range(4) for i in range(num)]
        data,ids = [],[]
        rng = np.random.default_rng(base+870)
        for b in range(len(items)//64):
            settings = (base+400+b,3,9,12,39)
            raw,d = simulate(pool,prev,ds,w,past,items[64*b:64*(b+1)],settings)
            if part=='diagnosis':
                # Two matched environments per initial family; order fixed before labels.
                j = rng.choice(10,64,p=[.24,.09,.07,.07,.12,.08,.04,.04,.11,.14])
                other = (j+rng.integers(1,10,64))%10
                for index in (j,other):
                    data.append(A.one_world(d,index))
                    ids.append(dict(seeds=d['seeds'],world=index,switch=d['switch']))
            else:
                data.append(flatten(d))
                ids.append(dict(seeds=d['seeds'],switch=d['switch']))
        print(part,'starts',len(items),flush=True)
        if part=='diagnosis':
            study = A.join(data)
            log.update(A.join(ids))
            sessions = []
            for name in ('h22','explore','full'):
                if name=='full':
                    initial,loss0 = fit_all(A.join(sessions))
                sample,records = label(study,name,initial if name=='full' else ())
                sessions.append(sample)
                log.update({name+'_'+k:v for k,v in records.items()})
            np.savez_compressed(out/'train.npz',**log)
            models,loss1 = fit_all(A.join(sessions))
            print('final training complete',flush=True)
        else:
            assert len(seen)==832
            calib = A.join(data)
            def grid(mode,values):
                scores = []
                for v in values:
                    r = play(calib,mode,models if mode=='full' else (),cut=v,price=v)
                    scores.append(r['J'].reshape(192,10,T).mean(2))
                return np.stack(scores)
            first,second = grid('full',GATE_GRID),grid('calibrated',PRICE_GRID)
            cut = GATE_GRID[first.mean((1,2)).argmin()]
            price = PRICE_GRID[second.mean((1,2)).argmin()]
            np.savez_compressed(out/'calibration.npz',**A.join(ids),full=first,calibrated=second,
                                gate_grid=GATE_GRID,price_grid=PRICE_GRID)
    np.savez_compressed(out/'models.npz',cut=cut,price=price,inits=INITS,loss0=loss0,loss1=loss1,
                        **{f'{name}{i}_{k}':v for name,nets in [('a',initial),('m',models)]
                           for i,net in enumerate(nets) for k,v in net.items()})
    print('frozen cut',cut,'price',price,flush=True)
    return models,cut,price


def intervention(obs,nets,cut,n):
    x = obs['base'].reshape(n,10,-1)[:,8:10]
    h = obs['history'].reshape(n,10,12,7)[:,8:10]
    tokens = obs['tokens'].reshape(n,10)[:,8:10]
    assert (tokens>=0).all() and (tokens[:,0]==tokens[:,1]).all()
    scores = np.empty((n,2,2,2,3))
    for base in range(2):
        for source in range(2):
            for reverse in range(2):
                history = h[:,source].copy()
                if reverse:
                    history[:,-6:] = history[:,-6:][:,::-1].copy()
                scores[:,base,source,reverse] = ensemble(nets,features(x[:,base],history))
    return dict(base=x,history=h,tokens=tokens,score=scores,buy=(scores.mean(-1)>cut)&(tokens[:,:,None,None]>0))


def exam(d,models,cut,price):
    flat = flatten(d)
    n = len(d['width'])
    obs = dict(ticks=np.repeat(d['switch']+6,10),base=np.empty((10*n,35)),
               history=np.empty((10*n,12,7)),tokens=np.empty(10*n,int))
    logs = []
    for mode in MODES:
        gate = mode in ('full','nohistory') or mode.startswith('seed')
        r = play(flat,mode,models if gate else (),cut,price,
                 observe_at=obs if mode=='clock' else None)
        logs.append({k:r[k].reshape(n,10,T) for k in ('route','action','J')})
        if mode=='full':
            values = {k:r[k].reshape(n,10,T,-1) for k in ('value','free','paid')}
    for k in logs[0]:
        d[k] = np.stack([r[k] for r in logs],axis=-1)
    d.update(modes=np.array(MODES),worlds=np.array(WORLDS))
    mask = np.arange(T)<=d['switch'][:,None]
    for i,j in [(4,5),(8,9)]:
        np.testing.assert_array_equal(d['route'][:,i][mask],d['route'][:,j][mask])
    np.testing.assert_array_equal(d['route'][:,2],d['route'][:,3])
    return intervention(obs,models,cut,n),values


def summarize(m,d,probe):
    by = {k:d['J'][...,i].mean(2) for i,k in enumerate(MODES)}
    q = d['route']>=2
    null = q[:,1].sum(1)
    paid = probe['buy'].astype(float)
    swap = (paid[:,:,1,0]-paid[:,:,0,0]).mean(1)
    delta = {k:(by[k]-by['full']).mean(1) for k in ('h22','calibrated','threshold','rare','nohistory')}
    delta.update(null=null[:,1]-null[:,0],main=by['h22'][:,0]-by['full'][:,0]+.0002,feedback=swap)
    tests = m.h.family(delta)
    wins = sum(int(by[k].mean()<by['calibrated'].mean()) for k in MODES[8:11])
    primary = all(tests[k]['passed'] for k in ('h22','calibrated','threshold','rare','null'))
    available = int((probe['tokens'][:,0]>0).sum())
    practical = available==128 and all(r['passed'] for r in tests.values()) and wins>=2
    return dict(primary=primary,practical=practical,available=available,tests=tests,seed_wins=wins,
                J={k:float(v.mean()) for k,v in by.items()},
                means={k:v.mean(0).tolist() for k,v in by.items()},
                purchases={k:q[...,i].sum(2).mean(0).tolist() for i,k in enumerate(MODES)},
                swapped=paid[:,:,:,0].mean((0,1)).tolist(),order_flips=int((paid[:,:,:,0]!=paid[:,:,:,1]).sum()))


def main(choice,past,prior,out):
    out.mkdir(exist_ok=False)
    prev,ds,w = setup(choice,past,prior)
    report = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        models,cut,price = train(pool,prev,ds,w,past,out)
        for part,settings in PANEL.items():
            items = [(past,ds.H20,s,i,None) for s in range(settings[0],settings[0]+4) for i in range(32)]
            raw,d = simulate(pool,prev,ds,w,past,items,settings)
            probe,values = exam(d,models,cut,price)
            report[part] = summarize(ds.diagnosis,d,probe)
            np.savez_compressed(out/(part+'.npz'),**d)
            np.savez_compressed(out/(part+'-probe.npz'),**probe)
            np.savez_compressed(out/(part+'-values.npz'),**values)
            ix = (np.arange(128)[:,None],d['cause'][:,0],np.arange(T))
            for k in ('reading','effect','delayed'):
                raw[k] = raw[k][ix]
            np.savez_compressed(out/(part+'-physical.npz'),
                  **{k:raw[k] for k in ('start','initial','loss_gain','drift','contrib','reading','effect','delayed')})
            print(part,'128 x 10 x 48 x 12 decisions, practical',report[part]['practical'],flush=True)
    report['passed'] = all(r['practical'] for r in report.values())
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=5 or not __debug__:
        raise SystemExit('python3 -B life23.py CHOICE_DIR LIFE21_DIR LIFE22_DIR NEW_RESULTS')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
