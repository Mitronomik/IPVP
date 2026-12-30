"""Audit Life-H16 decisions and summary from saved arrays, without a simulator.

Solve eight augmented least-squares problems from scratch. Rebuild the decision
tree, budgets, Holm families and full report. State replay is a separate check.
"""
import json
from pathlib import Path
import sys
import numpy as np
from scipy import stats

EQ = np.testing.assert_array_equal
PLANS = ('0', 'A', 'T', 'AT', 'TT')
PAIRS = {'010':(1,6), '100':(2,7), '111':(4,5)}


def near(a,b,field):
    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-10,equal_nan=False,err_msg=field)


def read(path):
    with np.load(path,allow_pickle=False) as data:
        output = {k:data[k] for k in data.files}
        assert len(output)==len(data.files) and all(np.isfinite(v).all() for v in output.values())
        return output


def ledger(root,train):
    m,seed = (48,163001) if train else (24,163101)
    d = read(root/('train.npz' if train else 'test.npz'))
    shape = (4*m,8)
    dims = dict(x=(14,),obs=(3,),probe=(2,7),fees=(5,),invariance=())
    dims.update(dict.fromkeys(('steps','mac','current','old'),(5,2,6)))
    if not train:
        dims['trace'] = (8,)
    assert set(d)==set(dims)|{'seeds'}
    EQ(d['seeds'],[(j,i,j+1000) for j in range(seed,seed+4) for i in range(m)])
    for key,tail in dims.items():
        assert d[key].shape==shape+tail,key
        assert d[key].dtype==(np.int64 if key in ['steps','mac','fees'] else np.float64)
    assert np.abs(d['invariance']).max()<=1.e-12
    assert min(d['current'].min(),d['old'].min())>=0
    x,a,t = d['x'],d['obs'],d['probe']
    for i,j in PAIRS.values():
        EQ(x[:,i],x[:,j])
    EQ(t[...,1]-t[...,2],t[...,3])
    EQ(t[...,4]-t[...,5],t[...,6])
    n = x[...,0].astype(int)
    EQ(n,x[...,0])
    assert np.isin(n,[3,6,9,12]).all()
    u,v = n*(n+6),(n+3)*(n+9)
    obs,trial = u*240+24000,1600*u+1360*v
    EQ(d['fees'],np.stack([n*0,obs,trial,obs+trial,2*trial],axis=-1))
    first = (np.arange(6)==0)
    fees = d['fees'][...,None]*first
    for act,unit in enumerate([u*1200,v*1200]):
        steps = (v[...,None,None]*7200-fees)//unit[...,None,None]
        EQ(d['steps'][:,:,:,act],steps)
        EQ(d['mac'][:,:,:,act],steps*unit[...,None,None]+fees+20000*first)
    assert d['steps'].min()>0 and d['mac'].max()<=3400000
    d['loss'] = d['current']*.8+d['old']*.2+d['mac']*5.e-10
    d['y'] = d['loss'].mean(-1)
    t1,t2 = t[:,:,0],t[:,:,1]
    d['features'] = [x]+[np.concatenate([x,*z],axis=-1) for z in [(a,),(t1,),(a,t1),(t1,t2)]]
    return d


def rebuild(train,test,saved):
    assert set(saved)=={'best'}|{f'{i}_{k}' for i in range(8)
                        for k in ('center','scale','hidden','b','w')}
    worst = []
    def fit(idx,base,rows,target):
        f = train['features'][base][rows]
        p = f.shape[-1]
        x = f.reshape(-1,p)
        mean,std = x.mean(axis=0),np.maximum(1.e-9,x.std(axis=0))
        hidden = np.random.default_rng(165000+idx).standard_normal((p,48))*(1/np.sqrt(p))
        def design(raw):
            z = (raw-mean)/std
            return np.concatenate([np.ones_like(z[...,:1]),z,np.tanh(z @ hidden)],axis=-1)
        # Intercept in column zero is not penalised.
        ridge = np.sqrt(8)*np.eye(1+p+48)[1:]
        y = target[rows].reshape(len(x),-1)
        matrix = np.vstack([design(x),ridge])
        rhs = np.pad(y,((0,len(ridge)),(0,0)))
        w,_,rank,_ = np.linalg.lstsq(matrix,rhs,rcond=None)
        assert rank==len(w)
        parms = dict(center=mean,scale=std,hidden=hidden,b=w[0],w=w[1:])
        for key,value in parms.items():
            name = f'{idx}_{key}'
            near(value,saved[name],name)
            worst.append(np.abs(value-saved[name]).max())
        return [design(d['features'][base]) @ w for d in (train,test)]

    y = train['y']
    scores = [fit(i,i,slice(96),y[:,:,i,0]-y[:,:,i,1]) for i in range(5)]
    def terminal(part):
        return np.concatenate([p[part] for p in scores],axis=-1)
    paid = np.where(terminal(0)>0,y[...,1],y[...,0])
    a = fit(5,1,slice(96,144),paid[...,1]-paid[...,3])
    t = fit(6,2,slice(96,144),paid[...,2:3]-paid[...,3:5])
    after_a = np.where(a[0][...,0]>0,paid[...,3],paid[...,1])
    options = np.concatenate([np.zeros_like(t[0][...,:1]),t[0]],axis=-1).argmax(-1)
    after_t = np.choose(options,np.moveaxis(paid[...,2:5],-1,0))
    gate = fit(7,0,slice(144,None),paid[...,:1]-np.stack([after_a,after_t],axis=-1))
    best = int(paid[144:].mean(axis=(0,1)).argmin())
    EQ(best,saved['best'])
    print('8 augmented least-squares fits, max parameter error',float(max(worst)),'best plan',PLANS[best])
    return best,terminal(1),a[1][...,0],t[1],gate[1]


def replay(test,scores,after_a,after_t,gate):
    # Recover all 768 traces one case at a time with the protocol tie breaks.
    trace = np.zeros_like(test['trace'])
    for idx in np.ndindex(trace.shape[:2]):
        first = int(np.argmax([0,*gate[idx]]))
        follow = [0.,0.]
        last = first
        if first==1:
            follow[0] = after_a[idx]
            if follow[0]>0:
                last = 3
        if first==2:
            follow = after_t[idx]
            last = 2+int(np.argmax([0,*follow]))
        score = scores[idx][last]
        trace[idx] = [first,last,int(score>0),*gate[idx],*follow,score]
    EQ(trace[...,:3],test['trace'][...,:3])
    near(trace[...,3:],test['trace'][...,3:],'predictions')
    for i,j in PAIRS.values():
        EQ(trace[:,i,0],trace[:,j,0])
        EQ(trace[:,i,3:5],trace[:,j,3:5])
    print('768 first queries, follow-up decisions, actions and predictions matched')
    return np.moveaxis(trace[...,:3].astype(int),-1,0)


def family(net,**controls):
    table = {}
    for key,values in controls.items():
        diff = (values-net).mean(axis=1)
        assert diff.shape==(96,)
        avg = diff.mean()
        if np.std(diff,ddof=1)>0:
            res = stats.ttest_1samp(diff,0)
            p = res.pvalue
            lo,hi = res.confidence_interval(.95)
        else:
            p,lo,hi = float(avg==0),avg,avg
        table[key] = dict(mean=avg,low=lo,high=hi,p=p,
                          series=[part.mean() for part in np.split(diff,4)],positive=int((diff>0).sum()))
    pvals = np.array([s['p'] for s in table.values()])
    order = np.argsort(pvals)
    holm = np.maximum.accumulate(pvals[order]*np.arange(len(order),0,-1)).clip(max=1)
    for result,p in zip(table.values(),holm[np.argsort(order)],strict=True):
        result.update(holm=p,passed=bool(p<=.05 and result['low']>0 and
                                         sum(x>0 for x in result['series'])>2))
    return table


def count(mask):
    return int(np.count_nonzero(mask))


def risks(label,act):
    out = {}
    for name,i in (('benefit',1),('harm',-1),('uncertain',0)):
        mask = label==i
        out[name] = dict(n=count(mask),lines=count(mask.any(axis=1)),grow=count(act[mask]))
    return out


def recompute(d,best,scores,gate,start,plan,grow):
    i,j = np.indices(plan.shape)
    y = d['y']
    fixed,expanded = y[...,0],y[...,1]
    matrix = np.where(scores>0,expanded,fixed)
    direct = matrix[...,0]
    net = y[i,j,plan,grow]
    EQ(net,matrix[i,j,plan])

    # Exact expectation over random assignments of the observed plans in each line.
    frequency = np.eye(5)[plan].mean(axis=1)
    expected_loss = (frequency[:,None,:]*matrix).sum(axis=2).mean(axis=1)
    # Use the archive's reduction order to preserve exact ties for the strict sign count.
    shuffled = matrix.mean(axis=1)[i,plan].mean(axis=1,keepdims=True)
    near(expected_loss,shuffled[:,0],'permutation expectation')
    main = family(net,immediate=direct,mandatory=matrix[...,2],
                  no_trial=np.where(gate[...,0]>0,matrix[...,1],direct),shuffled=shuffled)
    rule = d['probe'][:,:,0,3]*.8+d['probe'][:,:,0,6]*.2
    checks = family(net,best=matrix[...,best],repeat=matrix[...,4],reserve=matrix[...,3],
                    fixed=fixed[...,0],grow=expanded[...,0],
                    rule=np.where(rule>0,expanded[...,2],fixed[...,2]))
    change = d['loss'][:,:,:,0]-d['loss'][:,:,:,1]
    windows = np.stack([change.mean(-1),change[...,3:].mean(-1)])
    signs = np.select([windows.min(0)>1.e-4,windows.max(0)<-1.e-4],[1,-1],default=0)
    pre,post = signs[...,0],signs[i,j,plan]
    before,after = risks(pre,grow),risks(post,grow)
    good,bad = before['benefit'],before['harm']
    risk_ok = (good['n']>=24 and bad['n']>=24 and good['lines']>=12 and bad['lines']>=12
               and good['grow']/good['n']>=.6 and bad['grow']/bad['n']<=.25)
    trial = np.isin(plan,[2,3,4])
    initial = (scores[...,0]>0).astype(int)
    counts = dict(immediate=count(plan==0),observed=count(plan==1),tested=count(trial),
                  adopted=count(grow[trial]),rollback=count(1-grow[trial]),
                  grew=count(grow),changed=count(grow-initial),changed_by_trial=count((grow-initial)[trial]),
                  reversed_sign=count(np.abs(pre-post)==2),
                  up=count((grow-initial)[trial]>0),down=count((grow-initial)[trial]<0))
    coverage = (counts['immediate']>=24 and counts['tested']>=24 and
                counts['adopted']>=12 and counts['rollback']>=12)
    paths = {}
    for key in ('direct','A','T','AT','TA','TT'):
        stage = 0 if key=='direct' else PLANS.index('AT' if key=='TA' else key)
        mask = plan==stage
        if stage==3:
            mask &= start==PLANS.index(key[0])
        paths[key] = dict(n=count(mask),grow=count(grow[mask]),benefit=count(pre[mask]>0),
                          harm=count(pre[mask]<0),delta_sum=(direct-net)[mask].sum())
    assert sum(row['n'] for row in paths.values())==768
    twins = {}
    optimal = (expanded[...,0]<fixed[...,0]).astype(int)
    correct = optimal==grow
    for key,(a,b) in PAIRS.items():
        opposed = optimal[:,a]!=optimal[:,b]
        twins[key] = dict(different_best=count(opposed),different_decision=count(grow[:,a]!=grow[:,b]),
                          correct_both=count(correct[:,a]&correct[:,b]&opposed),
                          different_stage=count(plan[:,a]!=plan[:,b]))
    old_net = d['old'][i,j,plan,grow,3:].mean()
    old_fixed = d['old'][:,:,0,0,3:].mean()
    retention = bool(old_net<=1.05*old_fixed)
    primary = coverage and risk_ok and all(row['passed'] for row in main.values())
    practical = primary and retention and all(row['passed'] for row in checks.values())
    same = y[i,j,0,grow]
    return dict(primary=primary,practical=practical,coverage=coverage,risk_ok=risk_ok,
                main=main,controls=checks,best=PLANS[best],old_net=old_net,old_fixed=old_fixed,
                retention=retention,counts=counts,paths=paths,before=before,after=after,twins=twins,
                mean_loss=net.mean(),plan_loss={s:matrix[...,k].mean() for k,s in enumerate(PLANS)},
                mean_paid_mac=d['mac'][i,j,plan,grow].sum(-1).mean(),
                mean_experiment_mac=d['fees'][i,j,plan].mean(),
                decision_gain=(direct-same).mean(),resource_effect=(same-net).mean(),
                oracle_immediate=np.minimum(fixed,expanded)[...,0].mean(),
                oracle_all=np.minimum(fixed,expanded).min(axis=2).mean())


def compare(expected,saved,key='summary'):
    if isinstance(expected,dict):
        assert isinstance(saved,dict) and expected.keys()==saved.keys(),key
        return sum(compare(v,saved[k],key+'.'+k) for k,v in expected.items())
    if isinstance(expected,list):
        assert isinstance(saved,list) and len(expected)==len(saved),key
        return sum(compare(v,saved[k],key+'.'+str(k)) for k,v in enumerate(expected))
    if type(expected) in (bool,int):
        assert type(saved) is type(expected) and saved==expected,key
    elif isinstance(expected,str):
        assert expected==saved,key
    else:
        assert type(saved) is float,key
        near(expected,saved,key)
    return 1


def audit(root):
    if not __debug__:
        raise RuntimeError('Assertions required')
    root = Path(root)
    train,test = ledger(root,True),ledger(root,False)
    print('192 training and 96 test lines, 8 scenarios each, all tariffs, steps and budgets matched')
    best,scores,a,t,gate = rebuild(train,test,read(root/'models.npz'))
    decisions = replay(test,scores,a,t,gate)
    expected = recompute(test,best,scores,gate,*decisions)
    n = compare(expected,json.loads((root/'summary.json').read_text()))
    print('All',n,'summary values matched including Holm families, coverage, risks, plans, twins')
    print('primary',expected['primary'],'practical',expected['practical'],'PASS audit')
    return True


if __name__=='__main__':
    audit(sys.argv[1])
