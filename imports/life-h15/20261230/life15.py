"""Life-H15: a single prospective choice on matched continuations of a real Life 0.2 RNN."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'life-h14' / '20261230'
if not BASE.is_dir():
    BASE = HERE.parent / 'life14'
if hashlib.sha256((BASE/'life14.py').read_bytes()).hexdigest() != '55ea2310c388cbbde77aaa36a009c466cd0189fc70dcce037edcb5bcec3cf0ca':
    raise ValueError('Life-H14 loader changed')
sys.path.insert(0,str(BASE))
import life14 as prev

d0,life = prev.d0,prev.life
SEQUENCES = ((0,0,0,0),(1,1,1,1),(1,1,0,0),(0,0,1,1),(1,1,1,0))
ACTIONS = ('learn','memory','experience','grow')
FEE = np.array([0,10000,160000,0])
PRICE = 5.e-10
RESERVE = 10000
CAP = 3400000
EPS = .0001


def sources(part):
    if part=='test':
        return [(2026122902+i,j,154101+i) for i in range(3) for j in range(16)]
    blocks = [0] if part=='calibration' else range(1,5)
    return [(153000+i,j,154000+i) for i in blocks for j in range(24)]


def pack(model):
    a = np.concatenate([p.ravel() for p in model.arrays()])
    return np.pad(a,(0,332-len(a)))


def evaluate(model,data):
    y,h = model.forward(data[0])
    return np.mean((y-data[1])**2),np.mean(np.abs(h[:,1:])>.8)


def prepare(model,rate,observed,reserve):
    p = deepcopy(model)
    x = [p.n,rate]
    for obs in observed:
        validation = d0.split(obs,24,36)
        before = p.loss(validation)
        for _ in range(2):
            p.train(d0.split(obs,0,24),rate)
        err,saturation = evaluate(p,validation)
        x.extend((before,err,p.loss(reserve),saturation))
    return np.array(x),p


def tariff(n):
    return int(3*40*10*n*(n+6))


def take(data,choice,axis=-1):
    return np.take_along_axis(data,np.expand_dims(choice,axis),axis=axis).squeeze(axis)


def line_task(arg):
    part,idx,out = arg
    source,num,seed = sources(part)[idx]
    assert source!=seed
    initial = (prev.get_start if part=='test' else prev.training_start)(source,num)
    parent,rate = initial['model'],initial['lr']
    common = [life.observed(source,num,g) for g in (1,10,11,12)]
    old_train = d0.concat(*(d0.split(j,0,4) for j in common))
    reserve = d0.concat(*(d0.split(j,36,40) for j in common))

    def rng(g,stream):
        return life.stream(seed,num,g,stream)

    def world(g,stream,n,law):
        return d0.world(rng(g,stream),n,law)

    arms = 7 if part=='test' else 4
    x = np.empty((5,14))
    stat = np.empty((5,arms,6,5))
    initial_weights = np.zeros((5,332))
    weights = np.zeros((5,arms,6 if part=='test' else 1,332))
    errors = []
    step_cap = tariff(parent.n+3)*6
    for m,seq in enumerate(SEQUENCES):
        history = [world(i+1,10,48,law) for i,law in enumerate(seq[:3])]
        x[m],base = prepare(parent,rate,history,reserve)
        initial_weights[m] = pack(base)
        models = [deepcopy(base) for _ in range(arms)]
        models[3] = base.grow(3,rng(4,30),cap=15)
        gap = np.abs(base.forward(reserve[0])[0]-models[3].forward(reserve[0])[0]).max()
        assert gap<=1.e-12
        errors.append(gap)
        for t in range(6):
            g = t+4
            main = d0.split(world(g,10,48,seq[-1]),0,24)
            batches = [d0.concat(main,data) for data in (
                d0.split(main,0,16),old_train,world(g,11,16,seq[-1]))]
            exam = world(g,20,96,seq[-1])
            archive = world(g,21,96,0)
            for a,p in enumerate(models):
                kind = a if a<4 else a-4
                fee = int(FEE[kind])
                steps = 6 if a<4 else (step_cap-fee)//tariff(p.n)
                assert steps>=6
                mac = sum(p.train(batches[kind%3],rate) for _ in range(steps))
                assert mac==steps*tariff(p.n)
                assert mac+fee+RESERVE*(t==0)<=CAP
                if a>=4:
                    assert 0<=step_cap-mac-fee<tariff(p.n)
                stat[m,a,t] = p.loss(exam),p.loss(archive),mac+fee,steps,p.n
                if part=='test' or t==5:
                    weights[m,a,t if part=='test' else 0] = pack(p)
    np.testing.assert_array_equal(x[1],x[4])
    np.testing.assert_array_equal(initial_weights[1],initial_weights[4])
    assert np.isfinite(stat).all() and np.isfinite(x).all()
    np.savez_compressed(out/f'{part}_{idx:02d}.npz',source_weights=pack(parent),
                        snapshots=initial_weights,weights=weights)
    return x,stat,errors


def generate(part,out,workers):
    out.mkdir(exist_ok=True,parents=True)
    jobs = [(part,i,out) for i in range(len(sources(part)))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        values = list(pool.map(line_task,jobs))
    x,stat,errors = map(np.stack,zip(*values))
    data = dict(x=x,seeds=np.array(sources(part),dtype=np.int64),invariance=errors)
    for i,name in enumerate(('current','old','mac','steps','width')):
        a = stat[...,i]
        if i>=2:
            a = a.astype(np.int64)
        data[name] = a[:,:,:4]
        if part=='test':
            data['extra_'+name] = a[:,:,4:]
    np.savez_compressed(out/(part+'.npz'),**data)
    print(part,len(jobs),'lines, max output deviation',errors.max(),flush=True)
    return data


def cost(d,prefix=''):
    c = d[prefix+'mac'].astype(float)
    c[...,0] += RESERVE
    return .8*d[prefix+'current']+.2*d[prefix+'old']+c*PRICE


def labels(loss,more=None):
    fixed = loss[:,:,:3]
    if more is not None:
        fixed = np.concatenate([fixed,more],axis=2)
    def gap(idx):
        return fixed[...,idx].mean(-1).min(-1)-loss[:,:,3,idx].mean(-1)
    first,late = gap(slice(None)),gap(slice(3,None))
    return np.where((first>EPS)&(late>EPS),1,np.where((first< -EPS)&(late< -EPS),-1,0))


def coverage(label,threshold):
    signs = {}
    for value,name in ((1,'benefit'),(-1,'harm'),(0,'uncertain')):
        mask = label==value
        signs[name] = dict(cases=int(mask.sum()),lines=int(mask.any(-1).sum()))
    signs['passed'] = all(signs[name]['cases']>=threshold and
                          signs[name]['lines']>=threshold//2 for name in ('benefit','harm'))
    return signs


def fit(train):
    loss = cost(train).mean(-1)
    target = loss[:,:,:1]-loss[:,:,1:]
    models = []
    for i in range(4):
        loc = slice(i*24,(i+1)*24)
        x = train['x'][loc].reshape(120,14)
        y = target[loc].reshape(120,3)
        center,scale = x.mean(0),x.std(0).clip(min=1.e-9)
        hidden = np.random.default_rng(155001+i).normal(0,1/np.sqrt(14),(14,32))
        h = np.tanh(((x-center)/scale) @ hidden)
        z = h-h.mean(0)
        coef = np.linalg.solve(z.T @ z+5*np.eye(32),z.T @ (y-y.mean(0)))
        models.append((center,scale,hidden,coef,y.mean(0)-h.mean(0) @ coef))
    return dict(zip(('center','scale','hidden','coef','bias'),map(np.stack,zip(*models))))


def predict(models,x):
    rows = []
    for i in range(4):
        h = np.tanh(((x-models['center'][i])/models['scale'][i]) @ models['hidden'][i])
        pred = h @ models['coef'][i]+models['bias'][i]
        rows.append(np.concatenate([np.zeros_like(pred[...,:1]),pred],axis=-1))
    return np.stack(rows)


def policy(models,x,best):
    pred = predict(models,x)
    mean = pred.mean(0)
    slow = (x[...,3::4]>.01)&(x[...,3::4]>.9*x[...,2::4])
    actions = dict(net=mean.argmax(-1),no_grow=mean[...,:3].argmax(-1),
                   slow=np.where(slow.sum(-1)>=2,3,0),constant=np.full(x.shape[:2],best))
    for a in actions.values():
        np.testing.assert_array_equal(a[:,1],a[:,4])
    return dict(**actions,pred=pred)

def estimate(x):
    x = np.asarray(x,float)
    assert x.shape==(48,)
    series = [float(a[np.isfinite(a)].mean()) if np.isfinite(a).any() else None
              for a in x.reshape(3,16)]
    data = x[np.isfinite(x)]
    n = len(data)
    if n<2:
        return dict(n=n,mean=float(data[0]) if n else None,low=None,high=None,p=1.,series=series)
    mean = float(data.mean())
    se = float(data.std(ddof=1)/np.sqrt(n))
    w = float(student.ppf(.975,n-1))*se
    p = float(2*student.sf(abs(mean)/se,n-1)) if se else float(mean==0)
    return dict(n=n,mean=mean,low=mean-w,high=mean+w,p=p,series=series)


def family(values):
    rows = {k:estimate(v) for k,v in values.items()}
    last = 0.
    for i,r in enumerate(sorted(rows.values(),key=lambda z:z['p'])):
        last = max(last,min(1.,(len(rows)-i)*r['p']))
        r['holm'] = last
        r['passed'] = bool(last<=.05 and r['low'] is not None and r['low']>0 and
                           sum(v is not None and v>0 for v in r['series'])>=2)
    return rows


def fraction(good,mask):
    return np.divide((good&mask).sum(-1),mask.sum(-1),where=mask.any(-1),
                     out=np.full(len(mask),np.nan))-.5


def summarize(calibration,d,choices):
    loss,extra = cost(d),cost(d,'extra_')
    y = loss.mean(-1)
    target = labels(loss)
    stricter = labels(loss,extra)
    a = choices['net']
    chosen = take(y,a)
    steady = take(y,choices['no_grow'])
    permuted = take(y.mean(1,keepdims=True).repeat(5,axis=1),a)
    extended = take(extra.mean(-1),choices['no_grow'])
    main = family(dict(sensitivity=fraction(a==3,target==1),
                       specificity=fraction(a!=3,target==-1),
                       incremental=(steady-chosen).mean(-1),permutation=(permuted-chosen).mean(-1)))
    controls = dict(grow=y[:,:,3],learn=y[:,:,0],extra=extended,
                    constant=take(y,choices['constant']),slow=take(y,choices['slow']))
    practical = family({k:(v-chosen).mean(-1) for k,v in controls.items()})
    old = d['old'][...,3:].mean(-1)
    net_old,learn_old = take(old,a).mean(),old[:,:,0].mean()
    cap_ok = bool(net_old<=1.05*learn_old)
    coverage_test = coverage(target,16)
    primary = bool(calibration['passed'] and coverage_test['passed'] and
                   all(v['passed'] for v in main.values()))
    def counts(mask):
        return dict(total=int(mask.sum()),grow=int(((a==3)&mask).sum()))
    def details(mask):
        return {name:counts(mask==code) for name,code in
                [('benefit',1),('harm',-1),('uncertain',0)]}
    def policy_info(z):
        return dict(loss=take(y,z).mean(),mse=take(d['current'].mean(-1),z).mean(),
                    old=take(d['old'].mean(-1),z).mean(),
                    charged=take(d['mac'].mean(-1),z).mean()+RESERVE/6,
                    counts=np.bincount(z.ravel(),minlength=4).tolist(),
                    regret=(take(y,z)-y.min(-1)).mean())
    policies = {k:policy_info(choices[k]) for k in ('net','no_grow','slow','constant')}
    for i,k in enumerate(ACTIONS):
        policies[k] = policy_info(np.full(a.shape,i))
    by_case = []
    for m,code in enumerate(SEQUENCES):
        by_case.append(dict(law=code,loss=chosen[:,m].mean(),actions=np.bincount(a[:,m],minlength=4).tolist(),
                            best=np.bincount(y[:,m].argmin(-1),minlength=4).tolist(),
                            beneficial=int((target[:,m]==1).sum()),harmful=int((target[:,m]==-1).sum()),
                            incremental=(steady[:,m]-chosen[:,m]).mean()))
    best = y.argmin(-1)
    twin = y[:,[1,4]]
    ambiguity = dict(different_best=int((best[:,1]!=best[:,4]).sum()),
                     opposite=int((target[:,1]*target[:,4]<0).sum()),
                     hindsight_gap=float((twin.mean(1).min(-1)-twin.min(-1).mean(1)).mean()))
    return dict(primary=primary,practical=bool(primary and cap_ok and all(v['passed'] for v in practical.values())),
                coverage=coverage_test,calibration=calibration,main=main,controls=practical,retention=cap_ok,
                old_net=net_old,old_learn=learn_old,choices=details(target),against_six=details(stricter),
                policies=policies,models=[policy_info(v.argmax(-1)) for v in choices['pred']],
                scenarios=by_case,twins=ambiguity,extra_loss=extended.mean(),oracle=y.min(-1).mean())


def write_json(path,d):
    path.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


def run(out,workers):
    out.mkdir(exist_ok=False)
    calibration = generate('calibration',out,workers)
    stats = coverage(labels(cost(calibration)),8)
    write_json(out/'calibration.json',stats)
    print('coverage',stats,flush=True)
    train = generate('train',out,workers)
    models = fit(train)
    best = int(cost(train).mean((0,1,3)).argmin())
    np.savez_compressed(out/'models.npz',best=best,**models)
    test = generate('test',out,workers)
    actions = policy(models,test['x'],best)
    np.savez_compressed(out/'decisions.npz',**actions)
    summary = summarize(stats,test,actions)
    write_json(out/'summary.json',summary)
    print('primary',summary['primary'],'practical',summary['practical'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    if not __debug__ or not 1<=args.workers<=8:
        parser.error('Enable assertions and select 1 to 8 processes')
    run(args.out,args.workers)
