"""Audit Life-H15 readouts, allocations and all aggregate results from NPZ records."""
from pathlib import Path
from itertools import permutations
import sys
import json
import numpy as np
from scipy import stats

NAMES = ['learn','memory','experience','grow']
LAWS = [[0,0,0,0],[1,1,1,1],[1,1,0,0],[0,0,1,1],[1,1,1,0]]
STATES = {'benefit':1,'harm':-1,'uncertain':0}


def read(root,name):
    with np.load(root/(name+'.npz'),allow_pickle=False) as z:
        return dict(z)


def same(actual,want,path=''):
    if isinstance(want,dict):
        assert set(actual)==set(want),path
        for key,v in want.items():
            same(actual[key],v,path+'/'+key)
    elif isinstance(want,list):
        for i,(u,v) in enumerate(zip(actual,want,strict=True)):
            same(u,v,path+'/'+str(i))
    elif want is None or isinstance(want,bool):
        assert actual is want,path
    elif isinstance(want,(int,np.integer)):
        assert actual==want,path
    else:
        np.testing.assert_allclose(actual,want,rtol=0,atol=1.e-10,err_msg=path)


def validate(d,seeds):
    np.testing.assert_array_equal(d['seeds'],seeds)
    assert d['x'].shape==(len(seeds),5,14)
    assert all(np.isfinite(a).all() for a in d.values())
    np.testing.assert_array_equal(d['x'][:,1],d['x'][:,4])
    assert np.all((d['invariance']>=0)&(d['invariance']<=1.e-12))
    assert np.isin(d['x'][...,0],(3,6,9,12)).all()
    assert np.all(d['x'][...,0]==d['x'][:,0:1,0])


def costs(d,extra=False):
    key = 'extra_' if extra else ''
    shape = (len(d['x']),5,3 if extra else 4,6)
    for name in ('mac','width','steps','old','current'):
        a = d[key+name]
        assert a.shape==shape and (a>=0).all()
    n = d[key+'width']
    for i in range(shape[2]):
        assert np.all(n[:,:,i]==d['x'][...,:1]+3*(i==3))
    step = (n*n+6*n)*1200
    charge = d[key+'mac']
    fee = np.array([0,10000,160000,0])[:shape[2],None]
    np.testing.assert_array_equal(charge,step*d[key+'steps']+fee)
    if extra:
        slack = d['mac'][:,:,3:4]-charge
        assert np.all((slack>=0)&(slack<step))
        assert np.all(d[key+'steps']>=6)
    else:
        assert np.all(d['steps']==6)
    assert np.all(charge==charge[:,:1])
    paid = charge+np.array([10000,0,0,0,0,0])
    assert np.max(paid)<=3400000
    value = (4*d[key+'current']+d[key+'old'])/5 + paid/2.e9
    return value,paid


def recover(train,test,models,decisions):
    target = costs(train)[0].mean(-1)
    best = int(target.sum((0,1)).argmin())
    assert models['best']==best
    scores = np.zeros((4,48,5,4))
    x = test['x']
    for g in range(4):
        rows = np.arange(24)+g*24
        block = train['x'][rows].reshape(120,14)
        mu = np.average(block,axis=0)
        sigma = np.sqrt(np.mean((block-mu)**2,axis=0)).clip(1.e-9)
        w = np.random.default_rng(155001+g).standard_normal((14,32))/np.sqrt(14)
        same(models['center'][g],mu)
        same(models['scale'][g],sigma)
        same(models['hidden'][g],w)
        def design(a):
            h = np.tanh(((a-mu)/sigma) @ w)
            return np.column_stack((h,np.ones(len(h))))
        # Solve the rectangular regularised regression by SVD, without
        # centring the output or penalising the constant term.
        z = np.vstack((design(block),np.sqrt(5)*np.eye(32,33)))
        outcomes = target[rows].reshape(120,4)
        rhs = np.vstack((outcomes[:,[0]]-outcomes[:,1:],np.zeros((32,3))))
        beta = np.linalg.lstsq(z,rhs,rcond=None)[0]
        same(models['coef'][g],beta[:-1])
        same(models['bias'][g],beta[-1])
        scores[g,:,:,1:] = (design(x.reshape(-1,14)) @ beta).reshape(48,5,3)
    same(decisions['pred'],scores)
    pauses = np.zeros((48,5),int)
    for j in (2,6,10):
        pauses += (x[...,j+1]>.01)&(x[...,j+1]>.9*x[...,j])
    total = scores.sum(0)
    actions = dict(net=total.argmax(-1),no_grow=total[...,:3].argmax(-1),
                   constant=np.full((48,5),best),slow=3*(pauses>=2))
    assert set(decisions)==set(actions)|{'pred'}
    for key,a in actions.items():
        np.testing.assert_array_equal(a,decisions[key])
        np.testing.assert_array_equal(a[:,1],a[:,4])
    np.testing.assert_array_equal(scores.argmax(-1),decisions['pred'].argmax(-1))
    return actions,scores.argmax(-1)


def labels(y,extra=None):
    s = np.zeros(y.shape[:2],int)
    for i,j in np.ndindex(s.shape):
        alt = list(y[i,j,:3])
        if extra is not None:
            alt.extend(extra[i,j])
        inc = [min(v[start:].mean() for v in alt)-y[i,j,3,start:].mean() for start in (0,3)]
        if min(inc)>.0001:
            s[i,j] = 1
        if max(inc)<-.0001:
            s[i,j] = -1
    return s


def coverage(sign,n):
    out = {}
    for key,value in STATES.items():
        idx = np.nonzero(sign==value)[0]
        out[key] = dict(cases=len(idx),lines=len(set(idx)))
    out['passed'] = all(out[k]['cases']>=n and 2*out[k]['lines']>=n for k in ('harm','benefit'))
    return out


def describe(sign,net):
    return {k:dict(total=int((sign==v).sum()),grow=int((net[sign==v]==3).sum()))
            for k,v in STATES.items()}


def proportion(sign,value,net):
    out = []
    for row,decision in zip(sign,net,strict=True):
        used = decision[row==value]
        correct = used==3 if value>0 else used!=3
        out.append(correct.mean()-.5 if len(used) else np.nan)
    return np.array(out)


def family(effects):
    rows = {}
    for k,data in effects.items():
        assert data.shape==(48,) and not np.isinf(data).any()
        x = data[~np.isnan(data)]
        series = [np.nanmean(z) if np.isfinite(z).any() else None for z in np.split(data,3)]
        if len(x)<2:
            low,high,p = None,None,1.
        elif np.ptp(x)==0:
            low,high,p = x[0],x[0],float(x[0]==0)
        else:
            result = stats.ttest_1samp(x,0.)
            low,high = result.confidence_interval(.95)
            p = float(result.pvalue)
        rows[k] = dict(low=low,high=high,p=p,n=len(x),mean=x.mean() if len(x) else None,series=series)
    order = sorted(rows,key=lambda a:rows[a]['p'])
    adjusted = np.maximum.accumulate([rows[k]['p']*(len(rows)-i) for i,k in enumerate(order)])
    for key,v in zip(order,adjusted,strict=True):
        row = rows[key]
        wins = sum(m is not None and m>0 for m in row['series'])
        ok = wins>=2 and v<=.05 and row['low'] is not None and row['low']>0
        row.update(holm=min(1.,v),passed=bool(ok))
    return rows


def count(a):
    return [int(np.sum(a==i)) for i in range(4)]


def pick(x,act):
    return x[np.arange(48)[:,None],np.arange(5),act]


def rebuild(cal,test,actions,individual):
    y,paid = costs(test)
    extra = costs(test,True)[0]
    sign = labels(y)
    strict = labels(y,extra)
    assert np.all(strict<=sign)
    m = y.mean(-1)
    net = actions['net']
    chosen = pick(m,net)
    narrower = pick(m,actions['no_grow'])
    extended = pick(extra.mean(-1),actions['no_grow'])
    perms = []
    for order in permutations(range(5)):
        swapped = net[:,list(order)]
        perms.append(pick(m,swapped).mean(-1))
        np.testing.assert_array_equal(pick(paid,net).sum((1,2)),pick(paid,swapped).sum((1,2)))
    main = family(dict(sensitivity=proportion(sign,1,net),specificity=proportion(sign,-1,net),
                       incremental=(narrower-chosen).mean(-1),
                       permutation=np.mean(perms,axis=0)-chosen.mean(-1)))
    controls = dict(grow=m[...,3],learn=m[...,0],extra=extended,
                    constant=pick(m,actions['constant']),slow=pick(m,actions['slow']))
    practical = family({k:(a-chosen).mean(-1) for k,a in controls.items()})
    net_old = pick(test['old'],net)[...,-3:].mean()
    learn_old = test['old'][:,:,0,-3:].mean()
    guard = bool(net_old<=learn_old*1.05)
    cover = coverage(sign,16)
    primary = cal['passed'] and cover['passed'] and all(z['passed'] for z in main.values())
    best = m.argmin(-1)
    oracle = m.min(-1).mean()
    def metrics(a):
        loss = pick(y,a).mean()
        return dict(loss=loss,mse=pick(test['current'],a).mean(),old=pick(test['old'],a).mean(),
                    charged=pick(test['mac'],a).mean()+10000/6,counts=count(a),regret=loss-oracle)
    policies = {k:metrics(a) for k,a in actions.items()}
    policies.update({k:metrics(np.full_like(net,i)) for i,k in enumerate(NAMES)})
    rows = []
    for j,law in enumerate(LAWS):
        rows.append(dict(law=law,actions=count(net[:,j]),best=count(best[:,j]),loss=chosen[:,j].mean(),
                         beneficial=int((sign[:,j]==1).sum()),harmful=int((sign[:,j]==-1).sum()),
                         incremental=narrower[:,j].mean()-chosen[:,j].mean()))
    common = np.min(m[:,1]+m[:,4],axis=1).mean()/2
    separate = (m[:,1].min(1)+m[:,4].min(1)).mean()/2
    twins = dict(different_best=int((best[:,1]!=best[:,4]).sum()),
                 opposite=int((np.abs(sign[:,1]-sign[:,4])==2).sum()),hindsight_gap=common-separate)
    return dict(primary=primary,practical=primary and guard and all(z['passed'] for z in practical.values()),
                coverage=cover,calibration=cal,main=main,controls=practical,retention=guard,
                old_net=net_old,old_learn=learn_old,choices=describe(sign,net),against_six=describe(strict,net),
                policies=policies,models=[metrics(a) for a in individual],scenarios=rows,twins=twins,
                extra_loss=extended.mean(),oracle=oracle)


def audit(root):
    if not __debug__:
        raise RuntimeError('Assertions required')
    root = Path(root)
    cal,train,test,models,choices = [read(root,name) for name in
                                     ('calibration','train','test','models','decisions')]
    validate(cal,[[153000,i,154000] for i in range(24)])
    validate(train,[[153001+s,i,154001+s] for s in range(4) for i in range(24)])
    validate(test,[[2026122902+s,i,154101+s] for s in range(3) for i in range(16)])
    c = coverage(labels(costs(cal)[0]),8)
    if (root/'calibration.json').is_file():
        same(json.loads((root/'calibration.json').read_text()),c)
    actions,individual = recover(train,test,models,choices)
    summary = rebuild(c,test,actions,individual)
    same(json.loads((root/'summary.json').read_text()),summary)
    return True


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('python3 -B audit15.py RESULTS')
    audit(sys.argv[1])
    print('PASS 24 calibration, 96 training, 48 evaluation lines, stream IDs and per-action budgets')
    print('PASS 4 SVD fits, 960 individual and 960 combined/control decisions, matching histories')
    print('PASS 120 permutations, coverage, sustained labels, extra steps, retention, 9 tests')
    print('PASS all summary fields and both verdicts. Numeric tolerance 1e-10.')
