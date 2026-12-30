"""Life-H21. Reversible use of noisy evidence and persistent correction modes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

T = 48
CAP = 16
FEE = .00025
COST = .0006
MODES = ('full','always','never','hold','self','reverse','quiet','random','clock',
         'shuffle','type_self','type_reverse','type_quiet')
PARTS = dict(test=(211101,4,11),confirm=(211201,2,7))


def check(p,sha):
    if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
        raise ValueError('Source mismatch '+p.name)


def source(root):
    for folder,digest in ((root,'c2a4bd33b814712dc8f9174f0ab31cfcbde777d9ed02432586f5fa9a576b0b14'),
                           (root.parents[1]/'imports/life-h20/20261230','1ccb1b07ece2aa09f87b496971442112f1148ab58842fbc79d619d4d2d9e78d2')):
        check(folder/'SHA256SUMS',digest)
        for row in (folder/'SHA256SUMS').read_text().splitlines():
            sha,name = row.split('  ',1)
            check(folder/name,sha)
    sys.path.insert(0,str(root))
    import dataset as ds
    return ds


def load(file):
    with np.load(file,allow_pickle=False) as data:
        return dict(data)


def generate(args):
    folder,seed,num = args
    sys.path.insert(0,str(folder))
    import life20 as m
    ids = (seed,num)
    model = m.prev.Env(ids).start
    cases = [m.case(model,m.h.stream(*ids,t,2115)) for t in range(T)]
    data = {k:np.asarray([c[k] for c in cases]) for k in
            ('alarm','target','contrib','reading','effect','sigma','loss','delayed','initial','loss_gain','drift')}
    for k in ('reading','effect','loss','delayed'):
        data[k] = data[k].swapaxes(0,1)
    return dict(data,seeds=ids,width=model.n,start=m.h.pack(model))


def history(n,seed,lo,hi,train):
    rng = np.random.default_rng(seed+80000)
    y = np.empty((n,T),int)
    for row in y:
        i,c = 0,rng.integers(3)
        while i<T:
            j = i+rng.integers(lo,hi+1)
            row[i:j] = c
            i,c = j,(c+rng.integers(1,3))%3
    a = rng.integers(6 if train else 11,20 if train else 16,n)
    b = rng.integers(24 if train else 29,40 if train else 35,n)
    early = np.arange(T)<a[:,None]
    late = np.arange(T)>=b[:,None]
    if train:
        phases = rng.random((n,3))<.5
        high = np.where(early,phases[:,0:1],np.where(late,phases[:,2:3],phases[:,1:2]))[:,None]
    else:
        high = np.stack((early|late,early,np.ones_like(early)),axis=1)
    uniform = rng.random((n,1,T))
    honest = uniform<np.where(high,.9,.1)
    honest[:,:,0] = False
    rotate = rng.integers(1,3,(n,1,T))
    return dict(cause=y,bounds=np.c_[a,b],high=high,honest=honest,rotate=rotate)


def decode(m,w,d):
    # Evaluate potential measurements, independently of the scheduler. No current
    # observation enters a decision until its corresponding route is chosen.
    bank = m.heads(d,w)
    prob = bank['forget'][...,1:,:]
    attempt = m.repair(prob,bank['qnode'][...,1:])
    alt = d['reading'].copy()
    alt[...,1,:] = d['delayed']
    features = m.measurements(dict(d,reading=alt),2,nohistory=True)
    witness = m.forward(w['nohistory2'],features).argmax(-1)
    return dict(diag=prob.argmax(-1),probe=np.where(attempt==0,-1,attempt),
                loc=bank['qnode'][...,0],witness=witness,loss=d['loss'])


def assemble(m,w,d,seed,lo,hi,train=False):
    n = len(d['width'])
    h = history(n,seed,lo,hi,train)
    step = (np.random.default_rng(seed+979).integers(4,size=(n,T)) if train
            else np.broadcast_to(np.arange(T),(n,T)))
    i = np.arange(n)[:,None]
    code = d.get('cause')
    j = h['cause'] if code is None else (code[i,:,step]==h['cause'][...,None]).argmax(-1)
    if code is not None:
        np.testing.assert_array_equal(code[i,j,step],h['cause'])
    chosen = {k:v[i,j,step] for k,v in decode(m,w,d).items()}
    public = {k:d[k][i,step] for k in ('target','alarm','sigma')}
    cue = (np.roll(chosen['witness'],1,axis=1)[:,None]+h['rotate']*(~h['honest']))%3
    cue[:,:,0] = -1
    read = np.where(cue<0,-1,np.where(cue==0,chosen['loc'][:,None]+1,cue+6))
    proposal = np.concatenate([-np.ones_like(read[...,None]),read[...,None],
                np.broadcast_to(chosen['probe'][:,None],cue.shape+(3,))],axis=-1)
    return dict(h,**public,**chosen,step=step,cue=cue,proposal=proposal,
                seeds=d['seeds'],width=d['width'])


def take(arr,index):
    return np.take_along_axis(arr,index[...,None],axis=-1)[...,0]


def kind(action):
    return np.where(action==0,-1,np.where(action<=6,0,action-6))


def features(alarm,sigma,width,active,cue,loc,trace):
    # Only current public data and traces of previous, actually selected outcomes.
    onehot = np.arange(3)
    current = kind(active)
    base = np.concatenate([alarm*5,np.linalg.norm(alarm,axis=-1,keepdims=True)*8,
                           sigma*10,width[:,None]/6],axis=-1)
    return np.concatenate([np.broadcast_to(base[:,None],cue.shape+(base.shape[-1],)),
              current[...,None]==onehot,cue[...,None]==onehot,
              (current==cue)[...,None],(active==loc[:,None]+1)[...,None],trace],axis=-1)


def update(trace,route,selected_diagnosis,cue,mse,previous_cue):
    compare = (route>=2)&(cue>=0)
    match = np.where(selected_diagnosis==cue,1.,-1.)
    stable = np.where(cue==previous_cue,1.,-1.)*(previous_cue>=0)
    discrepancy = np.clip(10*mse,0,3)
    x = trace.copy()
    x[...,0] = np.where(compare,.45*trace[...,0]+.55*match,.94*trace[...,0])
    x[...,1] = .65*trace[...,1]+.35*stable
    x[...,2] = .85*trace[...,2]+.15*discrepancy
    x[...,3] = discrepancy-trace[...,2]
    x[...,4] = stable
    x[...,5] = route>=2
    return x


def forward(w,x):
    return np.tanh(x@w['a']+w['b'])@w['c']+w['e']


def decide(scores,mode,t,budget,fixed,random,explore):
    s = scores.copy()
    if not t or mode=='never':
        s[...,1] = np.inf
    s[...,2:] = np.where((budget>0)[...,None],s[...,2:],np.inf)
    free = s[...,:2].argmin(-1)
    if mode=='always':
        return np.full_like(free,int(t>0))
    if mode=='hold':
        return np.zeros_like(free)
    if mode=='shuffle':
        return fixed
    if mode.startswith('type_'):
        return np.where(fixed>=2,MODES.index(mode)-8,free)
    if mode in ('self','reverse','quiet','clock'):
        return free if t%3 else (s[...,2:].argmin(-1)+2 if mode=='clock' else np.full_like(free,MODES.index(mode)-2))
    if mode=='random':
        return np.where(random>=2,random,free)
    if mode in ('explore','mix'):
        fall = np.where((random>=2)&(budget>0),random,np.where((explore<.5)&(t>0),1,0))
        return fall if mode=='explore' else np.where(explore<.35,fall,s.argmin(-1))
    return s.argmin(-1)


def play(d,weights,mode,seed,full=None):
    n,nw,_ = d['cue'].shape
    rng = np.random.default_rng(seed)
    random = np.where(rng.random((n,T)).argsort(axis=1)<CAP,rng.integers(2,5,(n,T)),0)
    explore = rng.random((n,1,T))
    fixed = np.zeros_like(d['cue']) if full is None else full.copy()
    if mode=='shuffle':
        ix = rng.random((n,T-1)).argsort(axis=1)
        fixed[:,:,1:] = np.take_along_axis(full[:,:,1:],ix[:,None,:],axis=2)
    active = np.zeros((n,nw),int)
    budget = np.full_like(active,CAP)
    trace = np.zeros((n,nw,6))
    prior_cue = np.full_like(active,-1)
    out = []
    for t in range(T):
        cue = d['cue'][:,:,t]
        x = features(d['alarm'][:,t],d['sigma'][:,t],d['width'],active,cue,d['loc'][:,t],trace)
        predicted = np.zeros(cue.shape+(4,)) if weights is None else forward(weights,x)/100
        scores = np.concatenate([np.zeros_like(predicted[...,:1]),predicted],axis=-1)
        q = decide(scores,mode,t,budget,fixed[:,:,t],random[:,None,t],explore[:,:,t])
        budget -= (q>=2)
        assert np.all(budget>=0) and (t>0 or not (q==1).any())
        p = d['proposal'][:,:,t]
        new = take(p,q)
        new = np.where(new<0,active,new)
        mse = take(d['loss'][:,None,t],new)
        bill = mse+COST*(q>=2)+FEE*(new!=active)
        selected = np.where(q>=2,take(d['diag'][:,None,t],np.maximum(0,q-2)),-1)
        out.append(dict(route=q,action=new,J=bill,features=x,scores=scores,selected=selected))
        trace = update(trace,q,selected,cue,mse,prior_cue)
        active,prior_cue = new,cue
    return {k:np.stack([r[k] for r in out],axis=2) for k in out[0]}


def alternatives(d,r):
    a = r['action']
    old = np.zeros_like(a)
    old[:,:,1:] = a[:,:,:-1]
    actions = np.where(d['proposal']<0,old[...,None],d['proposal'])
    value = np.take_along_axis(d['loss'][:,None],actions,axis=-1)+FEE*(actions!=old[...,None])
    value[...,2:] += COST
    valid = np.ones_like(value,dtype=bool)
    valid[:,:,0,1] = False
    paid = r['route']>=2
    valid[...,2:] = (paid.cumsum(2)-paid<CAP)[...,None]
    return value,valid

def fit(paths,d,seed):
    import torch as torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rows = []
    for r in paths:
        cost,valid = alternatives(d,r)
        rows.append((r['features'],100*(cost[...,1:]-cost[...,:1]),valid[...,1:]))
    x,y,v = [torch.from_numpy(np.concatenate(z).reshape(-1,z[0].shape[-1])) for z in zip(*rows)]
    width = x.shape[1]
    def layer(i,j):
        return torch.nn.Parameter(torch.randn(i,j,dtype=torch.float64)/np.sqrt(i))
    def bias(j):
        return torch.nn.Parameter(torch.zeros(j,dtype=torch.float64))
    w = dict(a=layer(width,24),b=bias(24),c=layer(24,4),e=bias(4))
    optimizer = torch.optim.AdamW(w.values(),lr=.025,weight_decay=.01)
    trace = []
    for _ in range(130):
        optimizer.zero_grad()
        score = (x@w['a']+w['b']).tanh()@w['c']+w['e']
        loss = (((score-y)**2)*v).sum()/v.sum()
        loss.backward()
        optimizer.step()
        trace.append(loss.item())
    return dict(**{k:t.detach().numpy().copy() for k,t in w.items()},trace=np.array(trace))


def train(ds,w,out):
    d0 = []
    for part in ('diagnosis','routing'):
        ids,_,labels = ds.diagnostic(part)
        d = ds.arrays(ds.H20,part)
        np.testing.assert_array_equal(ids['H20'],d['seeds'])
        np.testing.assert_array_equal(labels['repair_mse'],d['loss'])
        d0.append(d)
    source_arrays = {k:np.concatenate([d[k] for d in d0]) for k in d0[0]}
    d = assemble(ds.diagnosis,w,source_arrays,210501,3,9,train=True)
    first = play(d,None,'explore',210011)
    target,v = alternatives(d,first)
    avg = np.array([(target[...,j]-target[...,0])[v[...,j]].mean() for j in range(1,5)])
    w1 = fit([first],d,210021)
    second = play(d,w1,'mix',210012)
    w2 = fit([first,second],d,210021)
    np.savez_compressed(out/'models.npz',mean=avg,
                        **{name+'_'+k:v for name,w in [('initial',w1),('final',w2)] for k,v in w.items()})
    record = {k:d[k] for k in ('seeds','step','cause','bounds','high','honest','cue','witness')}
    for name,r in [('explore',first),('mix',second)]:
        record.update({name+'_'+k:r[k] for k in ('route','action','J')})
    np.savez_compressed(out/'train.npz',**record)
    print('frozen',len(d['seeds']),'D0 training families, two training paths',flush=True)
    return w2,avg


def analyze(m,d,full,avg):
    def reduce(x):
        return x.mean((1,2))
    def masked(x,mask):
        return (x*mask).sum((1,2,3))/mask.sum((1,2,3))
    cost,v = alternatives(d,full)
    np.testing.assert_allclose(take(cost,full['route']),full['J'],rtol=0,atol=2e-15)
    target = cost[...,1:]-cost[...,:1]
    model = masked((full['scores'][...,1:]-target)**2,v[...,1:])
    base = masked((avg-target)**2,v[...,1:])
    bymode = {k:reduce(d['J'][...,i]) for i,k in enumerate(MODES)}
    contrasts = {k:bymode[k]-bymode['full'] for k in ('hold','always','never','clock')}
    tests = m.h.family(dict(contrasts,forecast=base-model))
    primary = all(tests[k]['passed'] for k in ('hold','always','never'))
    old = np.zeros_like(full['action'])
    old[:,:,1:] = full['action'][:,:,:-1]
    change = full['action']!=old
    gain = cost[...,0]-full['J']
    return dict(primary=primary,practical=all(t['passed'] for t in tests.values()),tests=tests,
                J={k:float(x.mean()) for k,x in bymode.items()},
                counts=np.bincount(full['route'].ravel(),minlength=5).tolist(),
                changes=int(change.sum()),helped=int((change&(gain>0)).sum()),
                hurt=int((change&(gain<0)).sum()),mean_predicted=float(take(full['scores'],full['route']).mean()),
                mean_actual=float(-gain.mean()),forecast=float(model.mean()),constant=float(base.mean()),
                local_best=float(np.where(v,cost,np.inf).min(-1).mean()))


def exam(d,weights,seed):
    rows = []
    for mode in MODES:
        r = play(d,weights,mode,seed+15,rows[0]['route'] if rows else None)
        rows.append(r)
    for k in ('route','action','J'):
        d[k] = np.stack([r[k] for r in rows],axis=-1)
    d.update(scores=rows[0]['scores'],selected=rows[0]['selected'],modes=np.array(MODES))
    return rows[0]


def main(root,out,workers):
    out.mkdir(exist_ok=False)
    ds = source(root)
    m = ds.diagnosis
    w = {}
    for key,value in ds.arrays(ds.H20,'models').items():
        name,p = key.rsplit('_',1)
        w.setdefault(name,{})[p] = value
    weights,avg = train(ds,w,out)
    summary = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part,(seed,lo,hi) in PARTS.items():
            items = [(ds.H20,s,i) for s in range(seed,seed+4) for i in range(32)]
            raw = m.prev.stack(list(pool.map(generate,items,chunksize=2)))
            d = assemble(m,w,raw,seed,lo,hi)
            full = exam(d,weights,seed)
            summary[part] = analyze(m,d,full,avg)
            # Save the responses actually encountered and the seed for every control movement.
            # Unselected cause alternatives and check movements can be regenerated by generate().
            ix = (np.arange(128)[:,None],d['cause'],np.arange(T))
            for k in ('reading','effect','delayed'):
                raw[k] = raw[k][ix]
            np.savez_compressed(out/(part+'-physical.npz'),
                     **{k:raw[k] for k in ('start','initial','loss_gain','drift','contrib','reading','effect','delayed')})
            np.savez_compressed(out/(part+'.npz'),**d)
            print(part,'128 lines x 3 worlds x 48 decisions, practical',summary[part]['practical'],flush=True)
    summary['passed'] = all(s['practical'] for s in summary.values())
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('choice',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    if not __debug__ or not 1<=args.workers<=8:
        parser.error('Enable assertions and select 1 to 8 processes')
    main(args.choice.resolve(),args.out.resolve(),args.workers)
