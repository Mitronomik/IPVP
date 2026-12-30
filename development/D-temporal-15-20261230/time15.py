"""D-temporal-15: decisions from three pre-choice observations on common Life-H15 forks."""
from pathlib import Path
import hashlib
import json
import platform
import sys
import numpy as np
import scipy
from scipy.stats import t


HORIZON = 6
PRICE = 5e-10
RESERVE = 10_000
SEEDS = tuple(range(715000,715004))
NETWORKS = ('ordered','last','unordered')
SCENARIOS = ('000-0','111-1','110-0','001-1','111-0')
MENUS = {'pair':(1,3),'all':(0,1,2,3)}
OPTIONS = ('learn','memory','experience','grow')
MOVES = (2,3,0,1,4)
CONTROLS = NETWORKS+('swap','rule')
EPS = 1e-5


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path,n):
    with np.load(path,allow_pickle=False) as archive:
        data = {k:archive[k] for k in ('x','seeds','current','old','mac')}
    assert data['x'].shape==(n,5,14) and data['seeds'].shape==(n,3)
    assert np.unique(data['seeds'][:,:2],axis=0).shape[0]==n
    assert np.all(np.isin(data['x'][...,0],(3,6,9,12)))
    assert np.all(data['x'][:,:,:2]==data['x'][:,:1,:2])
    np.testing.assert_array_equal(data['x'][:,1],data['x'][:,4])
    for name in ('current','old','mac'):
        assert data[name].shape==(n,5,4,HORIZON)
    for arr in data.values():
        assert np.isfinite(arr).all() and (arr>=0).all()
    return data


def losses(d):
    return (.8*d['current']+.2*d['old']+PRICE*d['mac']).mean(-1)+PRICE*RESERVE/HORIZON


def features(x):
    v = x.reshape(-1,14).astype(float,copy=True)
    b = v[:,2:].reshape(-1,3,4)
    b[:,:,:3] = np.log(b[:,:,:3]+1.e-12)
    return v


def normalization(x):
    mu,sd = x.mean(0),x.std(0)
    early = x[:,2:10].reshape(-1,4)
    mu[2:10] = np.tile(early.mean(0),2)
    sd[2:10] = np.tile(early.std(0),2)
    return mu,np.maximum(sd,1.e-9)


def hidden(x,kind,w,b):
    if kind=='last':
        x = x.copy()
        x[:,2:10] = 0.
    z = np.tanh(x @ w+b)
    if kind=='unordered':
        other = np.concatenate((x[:,:2],x[:,6:10],x[:,2:6],x[:,10:]),axis=1)
        z = (z+np.tanh(other @ w+b))*.5
    return z


def fit(x,y,seed):
    f = features(x)
    mu,sd = normalization(f)
    f = (f-mu)/sd
    target = (y[...,:1]-y[...,1:]).reshape(-1,3)
    gen = np.random.default_rng(seed)
    w = gen.normal(0.,14**-.5,(14,64))
    b = gen.normal(0.,.5,64)
    weights = dict(mu=mu,sd=sd,w=w,b=b)
    for kind in NETWORKS:
        z = hidden(f,kind,w,b)
        m = z.mean(0)
        z = z-m
        coef = np.linalg.solve(z.T @ z+10.*np.eye(64),z.T @ (target-target.mean(0)))
        weights[kind+'_coef'] = coef
        weights[kind+'_bias'] = target.mean(0)-m @ coef
    return weights


def predict(x,model):
    f = (features(x)-model['mu'])/model['sd']
    scores = np.zeros((len(NETWORKS),*x.shape[:2],4))
    for k,kind in enumerate(NETWORKS):
        z = hidden(f,kind,model['w'],model['b'])
        estimate = z @ model[kind+'_coef']+model[kind+'_bias']
        scores[k,...,1:] = estimate.reshape(*x.shape[:2],3)
    return scores


def stump(x,y,menu):
    # Raw last post-training MSE. First candidate is the best constant.
    e = x[...,11].ravel()
    alt = y[...,list(menu)].reshape(len(e),-1)
    order = np.argsort(e,kind='stable')
    e = e[order]
    acc = np.cumsum(alt[order],axis=0)
    best = menu[acc[-1].argmin()]
    value = acc[-1].min()
    fitted = (-1.,best,best)
    for j in np.flatnonzero(e[1:]>e[:-1]):
        left,right = acc[j],acc[-1]-acc[j]
        if left.min()+right.min()<value:
            value = left.min()+right.min()
            fitted = ((e[j]+e[j+1])*.5,menu[left.argmin()],menu[right.argmin()])
    return fitted


def choose(score,menu):
    return np.asarray(menu,dtype=np.int8)[np.argmax(score[...,list(menu)],axis=-1)]


def policies(x,menu,scores,rule):
    threshold,left,right = rule
    neural = choose(scores.mean(0),menu)
    table = np.empty((len(x),5,len(CONTROLS)+len(menu)),np.int8)
    table[:,:,:3] = np.moveaxis(neural,0,-1)
    table[:,:,3] = neural[0][:,MOVES]
    table[:,:,4] = np.where(x[...,11]<=threshold,left,right)
    table[:,:,5:] = menu
    keep = [0,1,2,4]
    np.testing.assert_array_equal(table[:,1,keep],table[:,4,keep])
    assert np.isin(table,menu).all()
    return table


def estimate(sample):
    x = np.asarray(sample)
    assert x.shape==(48,) and np.all(np.isfinite(x))
    mean,se = x.mean(),x.std(ddof=1)/np.sqrt(48.)
    width = t.ppf(.975,47)*se
    p = 2*t.sf(abs(mean)/se,47) if se else float(mean==0)
    series = x.reshape(3,16).mean(1)
    return dict(mean=mean,low=mean-width,high=mean+width,p=float(p),
                by_series=series.tolist(),series_won=int((series>0).sum()),positive=int((x>0).sum()))


def holm(tests):
    adj = 0.
    for j,k in enumerate(sorted(tests,key=lambda name:tests[name]['p'])):
        row = tests[k]
        adj = min(1.,max(adj,row['p']*(len(tests)-j)))
        row.update(holm=adj,passed=bool(adj<=.05 and row['low']>0 and row['series_won']>=2))
    return all(r['passed'] for r in tests.values())


def take(a,actions):
    return np.take_along_axis(a,actions,axis=2)


def describe(d,cost,menu,actions):
    names = CONTROLS+tuple(OPTIONS[j] for j in menu)
    value = take(cost,actions)
    old = take(d['old'].mean(-1),actions)
    tests,totals = {},{}
    for j,name in enumerate(names):
        if j:
            tests[name] = estimate((value[:,:,j]-value[:,:,0]).mean(1))
        totals[name] = dict(loss=value[:,:,j].mean(),old=old[:,:,j].mean(),
                            current=take(d['current'].mean(-1),actions)[:,:,j].mean(),
                            mac=take(d['mac'].mean(-1),actions)[:,:,j].mean()+RESERVE/HORIZON,
                            counts=np.bincount(actions[:,:,j].ravel(),minlength=4).tolist())
    passed = holm(tests)
    coverage = {k:int((actions[:,:,j]!=actions[:,:,0]).any(1).sum()) for j,k in enumerate(names) if 1<=j<=3}
    if len(menu)==2:
        for i,j in ((1,3),(3,1)):
            coverage[OPTIONS[i]] = int((cost[:,:,j]-cost[:,:,i]>EPS).any(1).sum())
    else:
        passed = passed and bool(totals['ordered']['old']<=1.05*totals['learn']['old'])
    passed = passed and min(coverage.values())>=12
    chosen = actions[:,:,0]
    optimal = np.asarray(menu)[cost[...,list(menu)].argmin(-1)]
    floor = cost[...,list(menu)].min(-1)
    contexts = {}
    for j,label in enumerate(SCENARIOS):
        contexts[label] = dict(counts=np.bincount(chosen[:,j],minlength=4).tolist(),
            best=np.bincount(optimal[:,j],minlength=4).tolist(),
            correct=int((chosen[:,j]==optimal[:,j]).sum()),
            loss=value[:,j,0].mean(),old=old[:,j,0].mean(),best_loss=floor[:,j].mean(),
            gap=(value[:,j,0]-floor[:,j]).mean(),
            current=take(d['current'].mean(-1),actions)[:,j,0].mean(),
            mac=take(d['mac'].mean(-1),actions)[:,j,0].mean()+RESERVE/HORIZON,
            advantages={name:float((value[:,j,i]-value[:,j,0]).mean()) for i,name in enumerate(names[1:],1)})
    pairs = {}
    hit = chosen==optimal
    for i,j in ((0,2),(1,3),(1,2),(1,4)):
        opposite = optimal[:,i]!=optimal[:,j]
        right = hit[:,i]&hit[:,j]
        forced = (cost[:,i,list(menu)]+cost[:,j,list(menu)]).min(1)
        pairs[str(i)+'-'+str(j)] = dict(opposite=int(opposite.sum()),both_right=int(right.sum()),
            both_on_opposite=int((opposite&right).sum()),changed=int((chosen[:,i]!=chosen[:,j]).sum()),
            tied_choice_gap=float((forced-floor[:,i]-floor[:,j]).mean()/2))
    return dict(passed=passed,tests=tests,coverage=coverage,totals=totals,contexts=contexts,pairs=pairs)


def run(src,out):
    if not __debug__:
        raise ValueError('Run without -O')
    out.mkdir(exist_ok=False)
    train = read(src/'train.npz',96)
    np.testing.assert_array_equal(train['seeds'][:,0],np.repeat(np.arange(153001,153005),24))
    np.testing.assert_array_equal(train['seeds'][:,2],np.repeat(np.arange(154001,154005),24))
    y = losses(train)
    models = [fit(train['x'][24*j:24*j+24],y[24*j:24*j+24],seed) for j,seed in enumerate(SEEDS)]
    rules = {k:stump(train['x'],y,menu) for k,menu in MENUS.items()}
    for j,model in enumerate(models):
        np.savez_compressed(out/f'model{j}.npz',**model)
    test = read(src/'test.npz',48)
    np.testing.assert_array_equal(test['seeds'][:,0],np.repeat([2026122902,2026122903,2026122904],16))
    np.testing.assert_array_equal(test['seeds'][:,1],np.tile(np.arange(16),3))
    np.testing.assert_array_equal(test['seeds'][:,2],np.repeat(np.arange(154101,154104),16))
    assert not np.intersect1d(train['seeds'][:,(0,2)],test['seeds'][:,(0,2)]).size
    x = test['x']
    scores = np.stack([predict(x,m) for m in models])
    outputs = dict(x=x,seeds=test['seeds'],scores=scores)
    for k,menu in MENUS.items():
        outputs[k+'_rule'] = np.array(rules[k])
        outputs[k+'_members'] = choose(scores,menu)
        outputs[k] = policies(x,menu,scores,rules[k])
    costs = losses(test)
    outputs.update(cost=costs,current=test['current'].mean(-1),old=test['old'].mean(-1),mac=test['mac'].mean(-1))
    np.savez_compressed(out/'decisions.npz',**outputs)
    report = {k:describe(test,costs,menu,outputs[k]) for k,menu in MENUS.items()}
    main = report['pair']['passed']
    report.update(primary=main,practical=main and report['all']['passed'],
                  order=CONTROLS,options=OPTIONS,seeds=SEEDS,price=PRICE,reserve=RESERVE,
                  inputs={s:digest(src/s) for s in ('train.npz','test.npz')},
                  versions=dict(numpy=np.__version__,scipy=scipy.__version__,python=platform.python_version()))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('D-temporal-15',report['primary'],report['practical'])


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('python3 -B time15.py LIFE_RESULTS NEWDIR')
    run(Path(sys.argv[1]),Path(sys.argv[2]))
