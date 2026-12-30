"""Re-estimate depth selection without importing the simulator or tested policy."""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import sys
import numpy as np
from scipy import stats

P = (.1,1.,16.)
H = (1,6)
SCENARIOS = ['000-0','010-0','100-0','001-1','111-1','111-0','010-1','100-1']


def read(path):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def close(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-10,rtol=0.)


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            check(x,y)
    elif isinstance(a,float):
        close(a,float(b))
    else:
        assert a==b


def verify_csv(path,expected):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len(expected)
    for a,b in zip(rows,expected):
        assert a.keys()==b.keys()
        for k in a:
            if k=='context':
                assert a[k]==b[k]
            else:
                close(float(a[k]),float(b[k]))


def data(path,start,n):
    d = read(path)
    ids = [(start+i,j,start+i+1000) for i in range(4) for j in range(n)]
    np.testing.assert_array_equal(d['seeds'],ids)
    x = d['x']
    assert x.shape==(4*n,8,14)
    for a,b in ((1,6),(2,7),(4,5)):
        np.testing.assert_array_equal(x[:,a],x[:,b])
    n0 = x[:,:,0]
    assert np.isin(n0,(3,6,9,12)).all() and (n0==n0[:,0:1]).all()
    u = n0**2+6*n0
    v = (n0+3)**2+6*(n0+3)
    fee = 1600*u+1360*v
    y = np.empty((n*4,8,2,2,2))
    stop = np.empty((n*4,8,2,2))
    for j,key in enumerate((2,4)):
        close(d['fees'][:,:,key],(j+1)*fee)
        for a,w in enumerate((u,v)):
            pos = np.s_[:,:,key,a]
            spent = np.zeros((n*4,8,6))
            spent[...,0] = (j+1)*fee
            work = np.floor((7200*v[...,None]-spent)/(1200*w[...,None]))
            close(d['steps'][pos],work)
            spent[...,0] += 20000
            total = spent+work*1200*w[...,None]
            close(d['mac'][pos],total)
            period = (.8*d['current'][pos]+.2*d['old'][pos])+total/2.e9
            y[:,:,j,0,a] = period[...,0]
            y[:,:,j,1,a] = period.sum(-1)/6
            stop[:,:,j,a] = d['old'][pos][...,3:].sum(-1)/3
    joined = np.concatenate((x,d['probe'].reshape(4*n,8,14)),axis=2)
    return d['seeds'],joined,y,fee,stop


def estimator(db,key,x,y,seed,apply):
    width = x.shape[2]
    xx = x.reshape(-1,width)
    yy = y.reshape(-1,2)
    center = xx.mean(0)
    scale = np.maximum(xx.std(0),1.e-9)
    w = np.random.default_rng(seed).standard_normal((width,32))/np.sqrt(width)
    def features(arr):
        z = np.tanh((arr.reshape(-1,width)-center)/scale @ w)
        return np.column_stack((z,np.ones(len(z))))
    matrix = np.vstack((features(xx),np.sqrt(10)*np.eye(32,33)))
    response = np.vstack((yy,np.zeros((32,2))))
    beta,_,_,_ = np.linalg.lstsq(matrix,response,rcond=None)
    for name,value in [('W',w),('center',center),('scale',scale),('B',beta[:-1]),('b',beta[-1])]:
        close(db[key+'_'+name],value)
    return (features(apply) @ beta).reshape(*apply.shape[:2],2)


def family(lines,keys):
    table = {}
    for key in keys:
        v = lines[key]
        group = [v[i:i+24].mean()>0 for i in range(0,96,24)]
        mu = float(np.mean(v))
        if v.min()==v.max():
            p = float(mu==0)
            lo,hi = mu,mu
        else:
            lo,hi = stats.t.interval(.95,df=95,loc=mu,scale=stats.sem(v))
            p = float(stats.ttest_1samp(v,0).pvalue)
        table[key] = dict(mean=mu,low=float(lo),high=float(hi),p=p,
                          positive=int(sum(v>0)),wins=int(sum(group)))
    order = sorted(table,key=lambda k:table[k]['p'])
    corrected = np.maximum.accumulate([table[k]['p']*(len(keys)-i) for i,k in enumerate(order)])
    for key,p in zip(order,corrected):
        a = table[key]
        a['holm'] = min(1.,float(p))
        a['passed'] = bool(a['low']>0 and p<=.05 and a['wins']>=3)
    return table


def audit(root,out):
    s,x,y,fees,_ = data(root/'train.npz',163001,48)
    ids,features,truth,charge,old = data(root/'test.npz',163101,24)
    model = read(out/'models.npz')
    archive = read(out/'crossfit.npz')
    orders = read(out/'orders.npz')
    scored = read(out/'scores.npz')
    assert len(model)==55
    np.testing.assert_array_equal(s,archive['ids'])
    np.testing.assert_array_equal(ids,orders['ids'])
    held = np.empty((192,8,2,2))
    test = []
    for arm,width in enumerate((21,28)):
        inputs = x[:,:,:width]
        response = y[:,:,arm,:,0]-y[:,:,arm,:,1]
        seed = 56016001+arm
        for g in range(4):
            keep = np.arange(192)//48!=g
            assert not set(s[keep,0]).intersection(s[~keep,0])
            group = f'fold{g}_{arm}'
            out_of_fold = estimator(model,group,inputs[keep],response[keep],seed,inputs[~keep])
            close(archive['pred'][~keep,:,arm],out_of_fold)
            held[~keep,:,arm] = np.where(out_of_fold>0,y[~keep,:,arm,:,1],y[~keep,:,arm,:,0])
        test.append(estimator(model,f'final{arm}',inputs,response,seed,features[:,:,:width]))
    close(held,archive['held'])
    lift = held[:,:,0]-held[:,:,1]
    close(lift,archive['gain'])
    gate = estimator(model,'gate',x[:,:,:21],lift,56016003,features[:,:,:21])
    close(gate,orders['gate'])
    close(test[0],orders['one'])
    close(test[1],scored['two'])
    close(truth,scored['y'])
    decision = np.stack(test,axis=2)>0
    selected = np.where(decision,truth[...,1],truth[...,0])
    has = np.empty((96,8,3,2),bool)
    gain = np.empty(has.shape)
    revision = np.empty(has.shape)
    rule = np.empty((3,2),bool)
    for pi,p in enumerate(P):
        for hi,h in enumerate(H):
            penalty = (p-1)/2.e9/h
            has[:,:,pi,hi] = gate[:,:,hi]-penalty*charge>0
            gain[:,:,pi,hi] = selected[:,:,0,hi]-selected[:,:,1,hi]-penalty*charge
            preserve = np.where(decision[:,:,0,hi],truth[:,:,1,hi,1],truth[:,:,1,hi,0])
            revision[:,:,pi,hi] = preserve-selected[:,:,1,hi]
            rule[pi,hi] = (lift[:,:,hi]-penalty*fees).sum()>0
    close(orders['buy'],has)
    close(archive['fixed'],rule)
    close(scored['gains'],gain)
    close(scored['extra'],revision)
    actions = np.where(has,decision[:,:,1,None],decision[:,:,0,None])
    close(read(out/'actions.npz')['act'],actions)
    chosen = selected[:,:,0,None]-has*gain
    close(chosen,scored['chosen'])
    net = has[:,:,1,1]
    g0 = gain[:,:,1,1]
    lines = {'stop':(net*g0).mean(1),'repeat':(-g0*(~net)).mean(1)}
    permutations = []
    for b,g in zip(net,g0):
        k = b.sum()
        expected = np.mean([g[list(subset)].sum() for subset in itertools.combinations(range(8),k)])
        permutations.append((g[b].sum()-expected)/8)
    lines['permutation'] = np.array(permutations)
    for key,control in [('fixed',rule),('nominal',has[:,:,1:2]),('long',has[:,:,:,1:2])]:
        lines[key] = (np.where(has,gain,0.)-np.where(control,gain,0.)).mean((1,2,3))
    lines['frozen'] = np.where(has,revision,0.).mean((1,2,3))
    old1 = np.where(decision[:,:,0,1],old[:,:,0,1],old[:,:,0,0])
    old2 = np.where(decision[:,:,1,1],old[:,:,1,1],old[:,:,1,0])
    after = np.where(net,old2,old1).mean()
    safe = bool(after<=1.05*old1.mean())
    cov = dict(good_lines=int(sum(g0.max(1)>1.e-5)),harm_lines=int(sum(g0.min(1)<-1.e-5)),
               mixed_lines=int(sum((net.sum(1)>0)&(net.sum(1)<8))))
    cov['passed'] = min(cov.values())>=12
    main = family(lines,['stop','repeat','permutation'])
    controls = family(lines,['fixed','nominal','long','frozen'])
    first = cov['passed'] and all(z['passed'] for z in main.values())
    success = first and safe and all(z['passed'] for z in controls.values())
    expected = dict(primary=first,practical=success,main=main,controls=controls,
                    old=dict(net=float(after),stop=float(old1.mean()),guard=safe),coverage=cov,
                    horizons=list(H),tariffs=list(P),contexts=SCENARIOS,fixed=rule.tolist(),
                    inputs={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in ('train.npz','test.npz')})
    check(expected,json.loads((out/'summary.json').read_text()))
    verify_csv(out/'lines.csv',[dict(source=i,line=j,stream=k,**{z:v[l] for z,v in lines.items()})
                                for l,(i,j,k) in enumerate(ids)])
    panels = []
    for pi,p in enumerate(P):
        for hi,h in enumerate(H):
            for j,name in enumerate(SCENARIOS+['all']):
                ids = np.s_[:,j] if j<8 else np.s_[:,:]
                vals = (v[:,:,pi,hi][ids] for v in (has,gain,revision,chosen))
                take,g,r,v = vals
                a,b = (decision[:,:,arm,hi][ids] for arm in (0,1))
                panels.append(dict(price=p,horizon=h,context=name,n=take.size,orders=take.sum(),
                                   good=(g[take]>1.e-5).sum(),bad=(g[take]<-1.e-5).sum(),
                                   missed=(g[~take]>1.e-5).sum(),fg=((~a)&b&take).sum(),gf=(a&(~b)&take).sum(),
                                   improved=(r[take]>1.e-10).sum(),worsened=(r[take]<-1.e-10).sum(),
                                   net=v.mean(),gain=g[take].sum()/take.size,
                                   spent=(g[take].sum()-r[take].sum())/take.size,revised=r[take].sum()/take.size))
    verify_csv(out/'panels.csv',panels)
    print('192 training and 96 evaluation lines, all action-specific prices and update counts verified')
    print('11 augmented least-squares fits, out-of-fold predictions, orders, decisions and losses verified')
    print('96 exact permutation means, 96 paired records, 54 panels and seven tests verified')
    print('PASS')
    return True


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
