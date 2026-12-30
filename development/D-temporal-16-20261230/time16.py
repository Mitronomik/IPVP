"""D-temporal-16: value of history in the decision to request one paired trial."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.stats import t


HIDDEN = 64
RIDGE = 10.
SEEDS = (716001,716002,716003)
HISTORIES = ('000-0','010-0','100-0','001-1','111-1','111-0','010-1','100-1')
TIMING = (1,2,6,7)
PAIRS = ((1,6),(2,7),(4,5))
NETS = ('ordered','unordered','last')
NAMES = NETS+('rule','swap','direct','always','blind','exchange')
EPS = 1.e-5


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prefix(path,train):
    groups = range(163001,163005) if train else range(163101,163105)
    size = 48 if train else 24
    with np.load(path,allow_pickle=False) as archive:
        ids,x = archive['seeds'],archive['x']
    np.testing.assert_array_equal(ids,[(s,i,s+1000) for s in groups for i in range(size)])
    assert x.shape==(4*size,8,14) and np.isfinite(x).all() and (x>=0).all()
    assert np.isin(x[...,0],(3,6,9,12)).all() and (x[...,:2]==x[:,:1,:2]).all()
    for i,j in PAIRS:
        np.testing.assert_array_equal(x[:,i],x[:,j])
    return ids,x


def trial(path,n):
    with np.load(path,allow_pickle=False) as archive:
        a = archive['probe']
    assert a.shape==(n,8,2,7) and np.isfinite(a).all()
    return a[:,:,0]


def outcomes(path,n):
    with np.load(path,allow_pickle=False) as archive:
        arrays = [archive[name] for name in ('current','old','mac')]
    for a in arrays:
        assert a.shape==(n,8,5,2,6) and np.isfinite(a).all() and (a>=0).all()
    current,old,mac = [a[:,:,[0,2]].mean(-1) for a in arrays]
    assert (mac==mac[:,:1]).all()
    return .8*current+.2*old+5.e-10*mac,old,current,mac


def transform(x):
    x = x.astype(float,copy=True)
    b = x[...,2:14].reshape(*x.shape[:-1],3,4)
    b[...,:3] = np.log(b[...,:3]+1.e-12)
    return x


def swap(x):
    return np.concatenate([x[...,:2],x[...,6:10],x[...,2:6],x[...,10:]],-1)


def basis(raw,model,kind):
    x = (transform(raw)-model['mu'])/model['sd']
    if kind=='last':
        x[...,2:10] = 0.
    z = np.tanh(x @ model['w'] + model['b'])
    if kind=='unordered':
        z = (z+np.tanh(swap(x) @ model['w']+model['b']))*.5
    return z


def fit(x,y,seed,kind='ordered'):
    width = x.shape[-1]
    x = x.reshape(-1,width)
    y = y.reshape(len(x),-1)
    f = transform(x)
    mean,sd = f.mean(axis=0),f.std(axis=0)
    early = f[:,2:10].reshape(-1,4)
    mean[2:10] = np.tile(early.mean(0),2)
    sd[2:10] = np.tile(early.std(0),2)
    gen = np.random.default_rng(seed)
    model = dict(mu=mean,sd=sd.clip(min=1.e-9),w=gen.normal(0,width**-.5,(width,HIDDEN)),
                 b=gen.normal(0,.5,HIDDEN))
    z = basis(x,model,kind)
    m = z.mean(0)
    z = z-m
    coef = np.linalg.solve(z.T @ z + RIDGE*np.eye(HIDDEN),z.T @ (y-y.mean(0)))
    model.update(coef=coef,bias=y.mean(0)-m @ coef)
    return model


def predict(x,model,kind='ordered'):
    return basis(x,model,kind) @ model['coef'] + model['bias']


def simple_rule(x,gain):
    e = x[...,11].ravel()
    idx = np.argsort(e,kind='stable')
    e = e[idx]
    cumulative = gain.ravel()[idx].cumsum()
    total = cumulative[-1]
    best = (-1.,int(total>0),int(total>0))
    score = max(0.,total)
    for i in np.flatnonzero(e[:-1]<e[1:]):
        left,right = cumulative[i],total-cumulative[i]
        value = max(0.,left)+max(0.,right)
        if value>score:
            best = ((e[i]+e[i+1])/2,int(left>0),int(right>0))
            score = value
    return np.array(best)


def evaluate(x):
    assert x.ndim==1 and np.isfinite(x).all()
    n = len(x)
    m,se = x.mean(),x.std(ddof=1)/np.sqrt(n)
    hw = t.ppf(.975,n-1)*se
    p = float(2*t.sf(abs(m)/se,n-1)) if se else float(m==0)
    series = x.reshape(4,-1).mean(1)
    return dict(mean=m,low=m-hw,high=m+hw,p=p,series=series.tolist(),
                positive=int(np.sum(x>0)))


def holm(rows):
    adj = 0.
    for i,row in enumerate(sorted(rows.values(),key=lambda z:z['p'])):
        adj = min(1.,max(adj,row['p']*(len(rows)-i)))
        row.update(holm=adj,passed=bool(adj<=.05 and row['low']>0 and
                                      sum(m>0 for m in row['series'])>=3))
    return all(r['passed'] for r in rows.values())


def fit_terminal(x,probe,y):
    return [fit(x,y[:,:,0,0]-y[:,:,0,1],SEEDS[0]),
            fit(np.concatenate((x,probe),-1),y[:,:,1,0]-y[:,:,1,1],SEEDS[1])]


def pick(y,stage,move):
    i,j = np.indices(move.shape[:2])
    if move.ndim==3:
        i,j = i[...,None],j[...,None]
    return y[i,j,stage,move]


def pack(out,tag,model):
    for k,v in model.items():
        out[tag+'_'+k] = v


def learn(x,probe,y):
    archive = {}
    folds = np.arange(len(x))//48
    raw = np.empty((len(x),8,2))
    for k in range(4):
        test = folds==k
        models = fit_terminal(x[~test],probe[~test],y[~test])
        for j,m in enumerate(models):
            pack(archive,f'fold{k}_{j}',m)
            data = np.concatenate((x[test],probe[test]),-1) if j else x[test]
            raw[test,:,j] = predict(data,m)[...,0]
    gain = pick(y,0,(raw[:,:,0]>0).astype(int))-pick(y,1,(raw[:,:,1]>0).astype(int))
    archive['out_of_fold'] = raw
    archive['gain'] = gain
    archive['rule'] = simple_rule(x,gain)
    terminals = fit_terminal(x,probe,y)
    terminals.append(fit(x,y[:,:,1,0]-y[:,:,1,1],SEEDS[0]))
    gates = {k:fit(x,gain,SEEDS[2],k) for k in NETS}
    for k,m in zip(('direct','tested','blind'),terminals):
        pack(archive,k,m)
    for k,m in gates.items():
        pack(archive,k,m)
    return archive,terminals,gates


def ask(x,gates,rule):
    scores = np.stack([predict(x,gates[k],k)[...,0] for k in NETS],-1)
    stage = np.zeros((*x.shape[:2],len(NAMES)),np.int8)
    stage[:,:,:3] = scores>0
    stage[:,:,3] = np.where(x[:,:,11]<=rule[0],rule[1],rule[2])
    stage[:,:,4] = stage[:,[0,2,1,3,4,5,7,6],0]
    stage[:,:,6] = 1
    stage[:,:,7:] = stage[:,:,[0]]
    for i,j in PAIRS:
        np.testing.assert_array_equal(stage[:,i],stage[:,j])
    return stage,scores


def decide(x,probe,stage,terminals):
    raw = np.stack([predict(np.concatenate((x,probe),-1) if j==1 else x,m)[...,0]
                    for j,m in enumerate(terminals)],-1)
    direct,tested,blind = np.moveaxis((raw>0).astype(np.int8),-1,0)
    for i,j in PAIRS:
        np.testing.assert_array_equal(direct[:,i],direct[:,j])
        np.testing.assert_array_equal(blind[:,i],blind[:,j])
    action = np.where(stage,tested[...,None],direct[...,None])
    action[:,:,7] = np.where(stage[:,:,7],blind,direct)
    action[:,[4,5],8] = action[:,[5,4],0]
    return action,raw


def report(y,old,current,mac,stage,action):
    loss = pick(y,stage,action)
    old_loss = pick(old,stage,action)
    now = pick(current,stage,action)
    charge = pick(mac,stage,action)
    main,controls,coverage = {},{},{}
    for i in range(1,5):
        main[NAMES[i]] = evaluate((loss[:,TIMING,i]-loss[:,TIMING,0]).mean(1))
        coverage[NAMES[i]] = int((stage[:,TIMING,i]!=stage[:,TIMING,0]).any(1).sum())
    gain = loss[:,:,5]-loss[:,:,6]
    for sign,label in ((1,'useful'),(-1,'waste')):
        coverage[label] = int((sign*gain[:,TIMING]>EPS).any(1).sum())
    for i in (5,6):
        controls[NAMES[i]] = evaluate((loss[:,:,i]-loss[:,:,0]).mean(1))
    for i in (5,7,8):
        controls['twins_'+NAMES[i]] = evaluate((loss[:,4:6,i]-loss[:,4:6,0]).mean(1))
    twins = dict(asked=int(stage[:,4,0].sum()),changed=int((action[:,4,0]!=action[:,5,0]).sum()))
    guard = bool(old_loss[:,:,0].mean()<=1.05*old_loss[:,:,5].mean())
    primary = holm(main) and min(coverage.values())>=12
    practical = holm(controls) and primary and min(twins.values())>=12 and guard
    values = {}
    for i,name in enumerate(NAMES):
        values[name] = dict(asked=int(stage[:,:,i].sum()),grew=int(action[:,:,i].sum()),
            loss=loss[:,:,i].mean(),current=now[:,:,i].mean(),old=old_loss[:,:,i].mean(),
            mac=charge[:,:,i].mean(),timing=loss[:,TIMING,i].mean(),twins=loss[:,4:6,i].mean())
    return dict(primary=primary,practical=practical,main=main,controls=controls,guard=guard,
                coverage=coverage,twins=twins,policies=values,order=NAMES,
                scenarios=HISTORIES,seeds=SEEDS),loss


def run(root,out):
    out.mkdir(exist_ok=False)
    train,test = root/'train.npz',root/'test.npz'
    train_ids,x = prefix(train,True)
    archive,terminals,gates = learn(x,trial(train,192),outcomes(train,192)[0])
    np.savez_compressed(out/'fit.npz',ids=train_ids,**archive)
    ids,x = prefix(test,False)
    stage,scores = ask(x,gates,archive['rule'])
    np.savez_compressed(out/'orders.npz',ids=ids,stage=stage,scores=scores)
    print('Trial requests fixed',flush=True)
    action,raw = decide(x,trial(test,96),stage,terminals)
    np.savez_compressed(out/'decisions.npz',action=action,raw=raw)
    print('Final decisions fixed',flush=True)
    summary,loss = report(*outcomes(test,96),stage,action)
    np.savez_compressed(out/'loss.npz',loss=loss)
    summary['inputs'] = {p.name:digest(p) for p in (train,test)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('D-temporal-16',summary['primary'],summary['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B time16.py LIFE_RESULTS NEWDIR')
    run(*map(Path,sys.argv[1:]))
