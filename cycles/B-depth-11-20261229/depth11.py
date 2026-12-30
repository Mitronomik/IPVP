"""B-depth-11. Learned decision to pay for a fresh calibration after a possible shift."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys
import numpy as np
import torch

OLD = Path(__file__).resolve().parents[1]/'B-depth-10-20261229'
if not OLD.exists():
    OLD = OLD.parent/'depth10'
sys.path.insert(0,str(OLD))
import depth10 as d10

d5 = d10.d5
SEEDS = tuple(range(51001,51014))
WORLDS = ('base','held','mix')
HORIZONS = np.array([128,4096])
DEN = 128+HORIZONS
GRID = d10.GRID


def load(key):
    path = OLD/'results'/f'cal{key}.npz'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert f'{digest}  results/{path.name}' in (OLD/'SHA256SUMS').read_text().splitlines()
    core,nets,params,meta = d10.load(key-1000)
    with np.load(path,allow_pickle=False) as c:
        assert (c['bias'][1]==c['bias'][1,0]).all()
        b = c['bias'][1,0]
        assert c['model_digest']==meta['model_digest']
    return core,nets['split'],b,dict(calibration_digest=np.array(digest),
                                    core_digest=meta['core_digest'],model_digest=meta['model_digest'])


def observe(seed,world,n):
    def generate(stage,size):
        return d10.d9.observations(seed,stage,size)
    if world=='mix':
        held = d5.rng(seed,92).integers(0,2,n).astype(bool)
        values = generate(11,n)
        alt = generate(13,int(held.sum()))
        for v,a in zip(values,alt):
            v[held] = a
        return values
    return generate(11 if world=='base' else 13,n)


def block(seed,world,n,steps,core,nets,b):
    # Packed independent cases for this segment. Outcomes are read only after the supplied action.
    x,y,k,fresh = observe(seed,world,n*steps)
    price = d5.rng(seed,91).choice(d10.T,len(x))
    p = d5.forecast(core,x,k,fresh)
    idx = np.arange(len(x))
    f = d5.before(x,p[:,0],k,price)
    v = nets[0](f).numpy()
    score = v[:,0].astype(float)
    pay = score>b
    resource = np.where(v[:,1]>=0,1,2).astype('int8')
    g = d5.after(f,p[:,0],resource,p[idx,resource])
    forced = np.where(nets[1](g).numpy().ravel()>0,3,resource).astype('int8')
    e0 = (p[:,0].astype(float)-y)**2
    e1 = (p[idx,forced].astype(float)-y)**2
    cost = price*d10.K[forced]
    hit = (e1<.25)+.5*(e1==.25)
    hit0 = (e0<.25)+.5*(e0==.25)
    return {key:a.reshape(n,steps) for key,a in dict(
        score=score,pay=pay,e0=e0,mse=np.where(pay,e1,e0),
        hit=np.where(pay,hit,hit0),cost=cost,delta=e0-e1-cost-.010*4*15/288,
        error_saved=e0-e1).items()}


def prefix(d):
    return np.column_stack((d['score'].mean(1),d['score'].std(1),d['pay'].mean(1),
                            d['e0'].mean(1),d['mse'].mean(1),(d['cost']*d['pay']).mean(1),
                            d['hit'].mean(1)))


def refit(score,delta):
    rewards = np.stack([((score>v)*delta).sum(1) for v in GRID],axis=1)
    return GRID[rewards.argmax(1)]


def draw(seed,world,n,core,nets,b):
    def get(j,steps):
        return block(seed+j,'base' if j==0 else world,n,steps,core,nets,b)
    past,recent = get(0,64),get(1,64)
    x = np.column_stack((prefix(past),prefix(recent)))
    d = get(2,128)
    fitted = refit(d['score'],d['delta'])
    p = get(3,4096)
    changed = (p['score']>fitted[:,None]).astype(int)-p['pay']
    summary = dict(x=x,bias=fitted,probe_score=d['score'].astype('float32'),probe_delta=d['delta'])
    for k,data,flag in (('probe',d,~d['pay']),('future',p,changed)):
        for name,val in [('',data['delta']),('_error_saved',data['error_saved']),
                         ('_cost',data['cost']),('_control',.010*4*15/288)]:
            v = flag*val
            summary[k+name] = v.sum(1) if k=='probe' else np.column_stack(
                [v[:,:h].sum(1) for h in HORIZONS])
    summary['fingerprint'] = d5.digest(*(a for group in (past,recent,d,p) for a in group.values()))
    return summary


def generate(seed,mode,n,core,nets,b):
    worlds = WORLDS[:2] if mode==0 else WORLDS
    rows = [draw(1000*seed+100*mode+10*i,w,n,core,nets,b) for i,w in enumerate(worlds)]
    a = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    if mode==0:
        del a['probe_score'],a['probe_delta']
    return a


def benefits(data):
    return (data['probe'][...,None]+data['future'])/DEN


def train(seed,data):
    x = data['x'].reshape(-1,14)
    y = benefits(data).reshape(-1,2)
    state = {}
    def standard(a,name):
        m,s = a.mean(0),a.std(0).clip(min=1e-10)
        state[name+'_mean'],state[name+'_std'] = m,s
        return torch.Tensor((a-m)/s)
    f,t = standard(x,'x'),standard(y,'y')
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(14,8),torch.nn.Tanh(),torch.nn.Linear(8,2))
    opt = torch.optim.Adam(net.parameters(),lr=.005)
    losses = []
    for _ in range(400):
        loss = (net(f)-t).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    state.update({k:v.numpy() for k,v in net.state_dict().items()})
    state['loss'] = np.array(losses)
    return net.requires_grad_(False).eval(),state


def decide(net,state,x):
    z = torch.Tensor((x-state['x_mean'])/state['x_std'])
    score = net(z).numpy()*state['y_std']+state['y_mean']
    rule = np.zeros_like(score,dtype=bool)
    rule[...,1] = np.abs(x[...,2]-x[...,9])>=.10
    return score,rule


def effects(data):
    gain = benefits(data)
    call = data['score']>0
    net = call*gain
    freq = call[:2].mean((0,1))
    v = dict(vs_global=net,vs_always=net-gain,vs_simple=net-data['simple']*gain,
             vs_permuted=net-freq*gain,vs_flip=net-call[...,::-1]*gain,
             request=call.astype(float),always=gain,oracle=gain.clip(min=0),
             probe=call*data['probe'][...,None]/DEN,future=call*data['future']/DEN,
             added_cost=call*(data['probe_cost'][...,None]+data['future_cost'])/DEN,
             control=call*(data['probe_control'][...,None]+data['future_control'])/DEN,
             error_saved=call*(data['probe_error_saved'][...,None]+data['future_error_saved'])/DEN)
    assert np.allclose(net,v['error_saved']-v['control']-v['added_cost'],atol=1.e-14,rtol=0.)
    return v


def summarize(seed,data):
    metrics = effects(data)
    rows = []
    for i,world in enumerate(('main',*WORLDS)):
        sl = slice(0,2) if i==0 else slice(i-1,i)
        for j,h in enumerate(('all','short','long')):
            idx = slice(None) if j==0 else slice(j-1,j)
            result = {k:float(v[sl,:,idx].mean()) for k,v in metrics.items()}
            rows.append(dict(seed=seed,world=world,horizon=h,**result))
    return rows


def combine(rows):
    ci = d10.d4.ci
    def series(world,h,k):
        group = [r for r in rows if (r['world'],r['horizon'])==(world,h)]
        assert len(group)==13
        return np.array([r[k] for r in group])
    keys = [k for k in rows[0] if k not in ('seed','world','horizon')]
    panels = {w:{h:{k:ci(series(w,h,k)) for k in keys}
                 for h in ('all','short','long')} for w in ('main',*WORLDS)}
    def diff(w,h):
        return ci(series('held','long','request')-series(w,h,'request'))
    drift,length = diff('base','long'),diff('held','short')
    both = int(((series('main','all','vs_global')>0)&(series('main','all','vs_permuted')>0)).sum())
    a = panels['main']['all']
    checks = dict(detection=drift[1]>0 and panels['held']['long']['vs_global'][1]>0,
                  profit=both>=10 and all(a[k][1]>0 for k in ('vs_global','vs_always','vs_permuted')),
                  duration=length[1]>0 and a['vs_flip'][1]>0,
                  practical=a['vs_simple'][1]>0 and panels['base']['all']['vs_global'][1]>-.0005
                  and panels['held']['short']['vs_global'][1]>-.0005)
    return dict(primary=all(checks[k] for k in ('detection','profit','duration')),
                practical=all(checks.values()),checks=checks,both=both,drift=drift,length=length,panels=panels)


def run(folder,verify=False,smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    d5.prev.setup()
    if not verify:
        folder.mkdir(exist_ok=False)
    pairs = list(zip(SEEDS,d10.SEEDS))
    if smoke:
        pairs = [(951001+i,50001+i) for i in range(13)]
    # For smoke all 13 lines exercise aggregation and JSON with tiny independent samples.
    rows = []
    for seed,key in pairs:
        core,nets,b,meta = load(key)
        learning = generate(seed,0,2 if smoke else 96,core,nets,b)
        net,state = train(seed,learning)
        d10.save_npz(folder/f'train{seed}.npz',dict(seed=np.array(seed),key=np.array(key),global_bias=np.array(b),
                     **meta,**learning,**state),verify)
        test = generate(seed,1,2 if smoke else 48,core,nets,b)
        test['score'],test['simple'] = decide(net,state,test['x'])
        d10.save_npz(folder/f'probes{seed}.npz',dict(score=test.pop('probe_score'),delta=test.pop('probe_delta')),verify)
        d10.save_npz(folder/f'line{seed}.npz',dict(seed=np.array(seed),global_bias=np.array(b),**test),verify)
        rows.extend(summarize(seed,test))
        print(seed,'verified' if verify else 'complete',flush=True)
    stats = combine(rows)
    versions = dict(python=platform.python_version(),machine=platform.machine(),
                    torch=str(torch.__version__),numpy=np.__version__,threads=torch.get_num_threads(),
                    worlds=WORLDS,horizons=HORIZONS.tolist(),tariffs=d10.T.tolist(),pairs=pairs,smoke=smoke)
    for name,obj in [('summary',stats),('versions',versions)]:
        d10.d9.save(folder/(name+'.json'),json.dumps(obj,indent=2,allow_nan=False)+'\n',verify)
    d10.table(folder/'lines.csv',rows,verify)
    print({k:v for k,v in stats.items() if k!='panels'})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    run(args.destination,args.verify,args.smoke)
