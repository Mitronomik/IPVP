"""Life-H24. Learn to choose between fallible instruments from the chosen trajectory."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

PANEL = dict(test=(241101,7,14,10,14,30,34,.90),confirm=(241201,3,8,14,18,34,37,.80))
MODES = 'full alwaysA alwaysB alternate ema nohistory nofeedback free hold seed1 seed2 seed3'.split()
WORLDS = 'stableA stableB swapA swapB memoryA memoryB physicalA physicalB bothA bothB jointA jointB'.split()
INITS = (240271,240272,240273)
T,CAP,H = 48,16,32
GRID = np.array([-.002,0,.0005,.001,.002,.003,.005,.008,.014,.025,1.e6])
FIELDS = ('alarm','sigma','loc','cue','diag','cause','loss','proposal')


def setup(choice,past,prior):
    if hashlib.sha256((prior/'life22.py').read_bytes()).hexdigest()!=(
            '52862ad47f7ba000a74226041f590a4f884376b3b5c2a890400176ccac61434e'):
        raise ValueError('H22 generator changed')
    sys.path.insert(0,str(prior))
    import life22 as a
    prev,ds,old,w = a.source(choice,past)
    return a,prev,ds,w


def worlds(prev,m,w,raw,seed,lo,hi,s0,s1,b0,b1,good):
    n = len(raw['width'])
    shape = n,len(WORLDS),T
    t = np.arange(T)
    g = np.arange(len(WORLDS))[None,:,None]
    rng = np.random.default_rng(seed+3700)
    s,b = rng.integers(s0,s1+1,n),rng.integers(b0,b1+1,n)
    mid = (t>=s[:,None,None])&(t<b[:,None,None])
    stream = prev.history(n,seed,lo,hi,False)['cause']
    cause = (stream[:,None]+(mid&(g//2==3)))%3
    flipped = mid & np.isin(g//2,(1,5))
    high_a = ((g%2)==0)^flipped
    both = mid & (g//2==4)
    memory = ~(mid & np.isin(g//2,(2,5)))
    rel = np.where(np.stack([memory,high_a&~both,~high_a&~both],axis=-1),good,1/3)
    y = np.stack([np.roll(cause,1,axis=2),cause,cause],axis=-1)
    report = (y+(rng.random((n,1,T,3))>=rel)*rng.integers(1,3,(n,1,T,3)))%3
    report[:,:,0,0] = -1
    # q=0 uses only alarm + unit contributions. All intervention copies must agree.
    qnode = prev.decode(m,w,raw)['loc']
    assert np.all(qnode==qnode[:,:1])
    loc = np.broadcast_to(qnode[:,:1],shape)
    proposal = np.full(shape+(4,),-1,int)
    proposal[...,1:] = np.select((report<0,report==0),(-1,loc[...,None]+1),report+6)
    public = {k:np.broadcast_to(raw[k][:,None],shape+raw[k].shape[2:]) for k in ('alarm','sigma','target')}
    return dict(**public,seeds=raw['seeds'],width=raw['width'],bounds=np.c_[s,b],cause=cause,
                loss=raw['loss'][np.arange(n)[:,None,None],cause,t],loc=loc,cue=report[...,0],
                diag=report[...,1:],proposal=proposal,reliability=rel)


def flat(d):
    return dict(width=np.repeat(d['width'],len(WORLDS)),
                **{k:d[k].reshape((-1,)+d[k].shape[2:]) for k in FIELDS})


def sigmoid(x):
    return 1/(1+np.exp(-x))


def step(models,h,x):
    states,values = [],[]
    for net,u in zip(models,h):
        r,z,g = np.split(x@net['W']+net['b'],3,axis=1)
        R,Z,G = np.split(u@net['U']+net['c'],3,axis=1)
        keep = sigmoid(z+Z)
        v = keep*u+(1-keep)*np.tanh(g+sigmoid(r+R)*G)
        states.append(v)
        o = v@net['V']+net['e']
        values.append(np.c_[sigmoid(o[:,:4]),o[:,4:]/100])
    return np.stack(states),np.mean(values,axis=0)


def encode(alarm,sigma,width,loc,cue,active,previous,answer,mse,last,trace):
    kind = np.where(active==0,-1,np.where(active<=6,0,active-6))
    hot = lambda x: x[:,None]==np.arange(3)
    return np.concatenate([alarm*5,np.linalg.norm(alarm,axis=1,keepdims=True)*8,
        sigma*10,hot(kind),hot(cue),hot(previous),hot(answer),last[:,None]==np.arange(4),
        np.stack([width/6,active==loc+1,kind==cue,(cue==previous)&(cue>=0),
            (answer==cue)&(answer>=0),np.clip(mse*50,0,3)],axis=1),trace],axis=1)


def labels(d,t,active):
    # Training only. Counterfactual one-step costs of every legal route, relative to hold.
    n = len(active)
    y = d['cause'][:,t]
    old = d['cause'][:,max(0,t-1)]
    candidate = d['proposal'][:,t]
    switch = np.where(candidate<0,active[:,None],candidate)
    costs = d['loss'][np.arange(n)[:,None],t,switch]+.00025*(switch!=active[:,None])
    costs[:,2:] += .0006
    target = np.c_[d['cue'][:,t]==old,d['diag'][:,t]==y[:,None],y!=old,
                   100*(costs[:,1:]-costs[:,:1])]
    return target


def winner(z,t):
    return 2+np.where(z[:,0]==z[:,1],t//3%2,z.argmax(1))


def play(d,mode,models=(),cut=0.,seed=0,train=False,probe=None):
    n = len(d['width'])
    i = np.arange(n)
    rng = np.random.default_rng(seed)
    q,a,spent = np.zeros((3,n),int)
    mse = np.zeros(n)
    prev,obs = np.full((2,n),-1,int)
    ema = np.full((n,2),.5)
    trace = np.zeros((n,5))
    use = [models[int(mode[-1])-1]] if mode.startswith('seed') else models
    h = np.zeros((len(use),n,H))
    data = []
    if probe is not None:
        p = {}
    for t in range(T):
        cue = d['cue'][:,t]
        if mode=='nohistory':
            h.fill(0)
            prev.fill(-1)
            q.fill(-1)
        if mode in ('nohistory','nofeedback'):
            obs.fill(-1)
            mse.fill(0.)
        completed = (obs[:,None]>=0)&(q[:,None]==np.arange(2,4))
        agree = (obs==cue)[:,None]
        ema = np.where(completed,.5*(ema+agree),ema)
        trace[:,:2] = 2*ema-1
        trace[:,2:4] = np.where(completed,.8*trace[:,2:4]+.2*(2.*agree-1),trace[:,2:4])
        trace[:,4] = .7*trace[:,4]+.3*np.clip(50*mse,0,3)
        x = encode(d['alarm'][:,t],d['sigma'][:,t],d['width'],d['loc'][:,t],
                   cue,a,prev,obs,mse,q,trace)
        if probe is not None:
            rows = np.flatnonzero(probe==t)
            if len(rows):
                ix = rows[:,None]*12+np.arange(4)
                if not p:
                    p = dict(x=np.empty((len(probe),4,x.shape[1])),h=np.empty((len(probe),4,len(use),H)))
                p['x'][rows] = x[ix]
                p['h'][rows] = h[:,ix].transpose(1,2,0,3)
        if use:
            h,z = step(use,h,x)
            channel = winner(z[:,1:3],t)
            basic = ((z[:,4]<0)&(cue>=0)).astype(int)
            if mode=='free':
                value = np.minimum(0.,z[:,4])-z[i,3+channel]
                buy = (spent<CAP)&(value>cut)
            else:
                buy = t%3==0
            if mode in ('alwaysA','alwaysB','alternate'):
                channel = {'alwaysA':2,'alwaysB':3,'alternate':2+t//3%2}[mode]
            if mode=='ema':
                channel = winner(ema,t)
            q = np.where(buy,channel,basic)
        elif mode=='hold':
            q = np.zeros(n,int)
        else:
            assert train and mode in ('mix','random')
            paid = (t%3==0) if mode=='mix' else (rng.random(n)<1/3)&(spent<CAP)
            q = np.where(paid,rng.integers(2,4,n),((cue>=0)&(rng.random(n)<.55)).astype(int))
        if train:
            y = labels(d,t,a)
        # Reveal only the chosen answer after the decision. Unchosen answers never enter history.
        proposal = d['proposal'][i,t,q]
        active = np.where(proposal<0,a,proposal)
        mse = d['loss'][i,t,active]
        J = mse+.00025*(active!=a)+.0006*(q>=2)
        obs = np.full(n,-1,int)
        billed = q>=2
        obs[billed] = d['diag'][i[billed],t,q[billed]-2]
        spent += billed
        prev,a = cue.copy(),active
        row = dict(route=q.copy(),action=a,J=J)
        if mode in ('full','nohistory') and not train:
            row.update(pred=z[:,:3],pred_change=z[:,3])
        if train:
            row.update(x=x,y=y)
        data.append(row)
    assert (spent<=CAP).all()
    result = {k:np.stack([r[k] for r in data],axis=1) for k in data[0]}
    if probe is not None:
        result['probe'] = p
    return result

def fit(sample,seed,epochs):
    import torch as t
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    t.manual_seed(seed)
    x,y = (t.tensor(sample[key],dtype=t.float32) for key in ('x','y'))
    gru = t.nn.GRU(x.shape[-1],H,batch_first=True)
    head = t.nn.Linear(H,7)
    opt = t.optim.AdamW([*gru.parameters(),*head.parameters()],lr=.007)
    record = []
    for epoch in range(epochs):
        if epoch==epochs-3:
            opt.param_groups[0]['lr'] = .002
        total = 0.
        for ix in t.randperm(len(x)).split(128):
            f = head(gru(x[ix])[0])
            binary = t.nn.functional.binary_cross_entropy_with_logits(
                f[:,:,:4],y[ix,:,:4],reduction='none')
            binary[:,0,::3] = 0
            error = t.nn.functional.smooth_l1_loss(f[:,:,4:],y[ix,:,4:],beta=.25)
            loss = 6*binary.mean()+error
            opt.zero_grad()
            loss.backward()
            t.nn.utils.clip_grad_norm_([*gru.parameters(),*head.parameters()],1.)
            opt.step()
            total += float(loss.detach())*len(ix)
        record.append(total/len(x))
    params = (gru.weight_ih_l0.T,gru.weight_hh_l0.T,gru.bias_ih_l0,gru.bias_hh_l0,
              head.weight.T,head.bias)
    model = {k:v.detach().numpy().astype(float) for k,v in zip('W U b c V e'.split(),params)}
    with t.no_grad():
        ref = head(gru(x[:32])[0])
        ref[:,:,:4] = ref[:,:,:4].sigmoid()
        ref[:,:,4:] /= 100
    h,z = np.zeros((1,32,H)),[]
    for tick in range(T):
        h,p = step([model],h,x[:32,tick].numpy())
        z.append(p)
    np.testing.assert_allclose(np.stack(z,1),ref.numpy(),rtol=0,atol=.00005)
    return model,record


def fit_all(sample,epochs):
    fits = [fit(sample,seed,epochs) for seed in INITS]
    return [v for v,_ in fits],np.array([r for _,r in fits])


def simulate(pool,ctx,items,settings):
    a,prev,ds,w = ctx
    raw = ds.diagnosis.prev.stack(list(pool.map(a.physical,items,chunksize=2)))
    return raw,worlds(prev,ds.diagnosis,w,raw,*settings)


def pack(models,prefix):
    return {f'{prefix}{j}_{key}':v for j,net in enumerate(models) for key,v in net.items()}


def train(pool,ctx,past,out):
    a,prev,ds,w = ctx
    seen = set()
    for part,base,num in [('diagnosis',240101,160),('routing',240201,48)]:
        starts = ds.arrays(ds.H20,part+'-raw')['start']
        assert len(starts)==4*num
        seen.update(row.tobytes() for row in starts)
        items = [(past,ds.H20,base+j,i,starts[j*num+i]) for j in range(4) for i in range(num)]
        data,ids = [],[]
        rng = np.random.default_rng(base+870)
        for block in range(len(items)//64):
            settings = (base+400+block,4,12,6,19,24,41,.86)
            raw,d = simulate(pool,ctx,items[64*block:64*(block+1)],settings)
            if part=='diagnosis':
                draws = rng.random((64,12)).argsort(axis=1)[:,:3]
                for ix in draws.T:
                    data.append(dict(width=d['width'],**{k:d[k][np.arange(64),ix] for k in FIELDS}))
                    ids.append(dict(seeds=d['seeds'],bounds=d['bounds'],world=ix))
            else:
                data.append(flat(d))
                ids.append(dict(seeds=d['seeds'],bounds=d['bounds']))
        print(part,'starts',len(items),flush=True)
        study,log = a.join(data),a.join(ids)
        if part=='diagnosis':
            sessions = []
            for j,name in enumerate(('mix','random','full')):
                if j==2:
                    initial,loss0 = fit_all(a.join(sessions),7)
                    print('initial fit complete',flush=True)
                r = play(study,name,initial if j==2 else (),seed=240940+j,train=True)
                sessions.append({key:r.pop(key) for key in ('x','y')})
                log.update({name+'_'+k:v for k,v in r.items()})
            np.savez_compressed(out/'train.npz',**log)
            models,loss1 = fit_all(a.join(sessions),12)
            print('final fit complete',flush=True)
        else:
            assert len(seen)==832
            scores = np.stack([play(study,'free',models,cut=v)['J'].reshape(192,12,T).mean(2)
                               for v in GRID])
            cut = GRID[scores.mean((1,2)).argmin()]
            np.savez_compressed(out/'calibration.npz',**log,J=scores,grid=GRID)
            np.savez_compressed(out/'models.npz',**pack(initial,'initial'),**pack(models,'m'),
                                cut=cut,seeds=INITS,loss0=loss0,loss1=loss1)
    return models,cut,seen


def intervene(p,models,at):
    # Stable input held fixed. Paired hidden states before processing that input.
    n = len(at)
    x = p['x'][:,:2].reshape(2*n,-1)
    scores = []
    for offset in (0,2):
        h = p['h'][:,offset:offset+2].transpose(2,0,1,3).reshape(len(models),2*n,H)
        _,z = step(models,h,x)
        scores.append(z[:,1:3].reshape(n,2,2))
    z = np.stack(scores,2)
    q = np.where(z[...,0]==z[...,1],(at//3%2)[:,None,None],z.argmax(-1))
    return dict(p,at=at,scores=z,channel=q)


def exam(d,models,cut):
    n = len(d['width'])
    at = ((d['bounds'][:,0]+11)//3)*3
    assert (at<d['bounds'][:,1]).all()
    paths = []
    r = flat(d)
    for mode in MODES:
        values = play(r,mode,models if mode!='hold' else (),cut,probe=at if mode=='full' else None)
        if mode=='full':
            p = intervene(values.pop('probe'),models,at)
            d['pred'] = values.pop('pred').reshape(n,12,T,3)
            d['pred_change'] = values.pop('pred_change').reshape(n,12,T)
        if mode=='nohistory':
            d['blind_pred'] = values.pop('pred').reshape(n,12,T,3)
            values.pop('pred_change')
        paths.append(values)
    d.update({k:np.stack([v[k].reshape(n,12,T) for v in paths],axis=-1) for k in paths[0]})
    d.update(modes=np.array(MODES),worlds=np.array(WORLDS))
    np.testing.assert_array_equal(p['channel'][:,:,0]+2,d['route'][np.arange(n),:2,at,0])
    return p


def summarize(m,d,p):
    y = d['diag'][:,:,::3]==d['cause'][:,:,::3,None]
    q = d['route'][:,:,::3]
    brier = {k:((x-y)**2).mean((1,2,3)) for k,x in {
        'full':d['pred'][:,:,::3,1:],'prior':.62,'nohistory':d['blind_pred'][:,:,::3,1:]}.items()}
    accuracy = {}
    for j,k in enumerate(MODES):
        if k not in ('hold','free'):
            accuracy[k] = np.take_along_axis(y,q[...,j:j+1]-2,axis=-1).mean((1,2,3))
    by = {k:d['J'][...,i].mean(2) for i,k in enumerate(MODES)}
    diff = {'brier_'+k:brier[k]-brier['full'] for k in ('prior','nohistory')}
    diff.update({'correct_'+k:accuracy['full']-accuracy[k] for k in ('ema','alternate')})
    diff.update({'J_'+k:(by[k]-by['full']).mean(1) for k in ('ema','alternate','nohistory','nofeedback')})
    changed = (p['channel']!=np.arange(2)[None,:,None]).mean(1)
    diff.update(hidden=changed[:,1]-changed[:,0])
    tests = m.h.family(diff)
    primary = all(r['passed'] for k,r in tests.items() if k.startswith(('brier_','correct_')))
    wins = sum(int(by[k].mean()<by['ema'].mean()) for k in MODES[-3:])
    return dict(primary=primary,practical=all(r['passed'] for r in tests.values()) and wins>=2,
                tests=tests,seed_wins=wins,Brier={k:float(v.mean()) for k,v in brier.items()},
                correct={k:float(v.mean()) for k,v in accuracy.items()},probe=changed.mean(0).tolist(),
                J={k:float(v.mean()) for k,v in by.items()},means={k:v.mean(0).tolist() for k,v in by.items()},
                purchases={k:(d['route'][...,i]>=2).sum(2).mean(0).tolist() for i,k in enumerate(MODES)})


def main(choice,past,prior,out):
    out.mkdir(exist_ok=False)
    ctx = setup(choice,past,prior)
    ds = ctx[2]
    report = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        models,cut,seen = train(pool,ctx,past,out)
        for part,settings in PANEL.items():
            items = [(past,ds.H20,s,i,None) for s in range(settings[0],settings[0]+4) for i in range(32)]
            raw,d = simulate(pool,ctx,items,settings)
            before = len(seen)
            seen.update(row.tobytes() for row in raw['start'])
            assert len(seen)==before+128
            probe = exam(d,models,cut)
            report[part] = summarize(ds.diagnosis,d,probe)
            np.savez_compressed(out/(part+'.npz'),**d)
            np.savez_compressed(out/(part+'-probe.npz'),**probe)
            ix = (np.arange(128)[:,None],d['cause'][:,0],np.arange(T))
            for k in ('reading','effect','delayed'):
                raw[k] = raw[k][ix]
            np.savez_compressed(out/(part+'-physical.npz'),
                  **{k:raw[k] for k in ('start','initial','loss_gain','drift','contrib','reading','effect','delayed')})
            print(part,'128 x 12 x 48 x 12 decisions, practical',report[part]['practical'],flush=True)
    report['passed'] = all(r['practical'] for r in report.values())
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=5 or not __debug__:
        raise SystemExit('python3 -B life24.py CHOICE_DIR LIFE21_DIR LIFE22_DIR NEW_RESULTS')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
