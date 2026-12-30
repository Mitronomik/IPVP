"""Stand-alone H15-M audit. No imports from the simulator or the primary scorers."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy import stats

EQ = np.testing.assert_array_equal
ACTIONS = ['learn','memory','experience','grow','more_learn','more_memory','more_experience']
ORIGINAL = [0,1,2,3]
BUDGET = [4,5,6,3]


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-11,equal_nan=False)


def compare(expected,got,path='H15M'):
    if isinstance(expected,dict):
        assert expected.keys()==got.keys(),path
        for key in expected:
            compare(expected[key],got[key],path+'.'+key)
    elif isinstance(expected,list):
        assert len(expected)==len(got),path
        for i,v in enumerate(expected):
            compare(v,got[i],path+'['+str(i)+']')
    elif isinstance(expected,(float,np.floating)):
        assert abs(expected-got)<=1.e-11,(path,expected,got)
    else:
        assert type(expected) is type(got) and expected==got,(path,expected,got)


def read(path):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def panel(seed,line,law,stream):
    # Last generation. Generate the same untouched exam panel from the D0 dynamics.
    rng = np.random.default_rng([int(seed),int(line),9,stream])
    q = rng.uniform(-.85,.85,(96,2))
    velocity = rng.uniform(-.6,.6,(96,2))
    controls = rng.uniform(-1.,1.,(96,10,2))
    obs,out = [],[]
    for control in controls.transpose(1,0,2):
        obs.append(np.column_stack((q,control)))
        if law:
            other = q[:,[1,0]]
            velocity = .45*velocity+.75*control+.24*other
            q = np.tanh(1.05*q+.60*velocity+1.1*(other*control)+.35*np.sin(4*other+2*control))
        else:
            velocity = .58*velocity+.55*control
            q = np.tanh(.55*q+.71*velocity)
        out.append(q)
    return np.stack(obs),np.stack(out)


def endpoint(w,n,panel_data):
    x,y = panel_data
    a,b,c,d,e,padding = np.split(w,np.cumsum([4*n,n*n,2*n,n,2]))
    assert np.all(padding==0)
    state = np.zeros((n,len(x[0])))
    pred = []
    for features in x:
        state = np.tanh(a.reshape(n,4) @ features.T+b.reshape(n,n) @ state+d[:,None])
        pred.append((c.reshape(2,n) @ state).T+e)
    return float(np.mean(np.square(np.stack(pred)-y)))


def phase(root,tag,groups):
    data = read(root/(tag+'.npz'))
    expected = [[156000+i,j,157000+i] for i in groups for j in range(24)]
    size = len(expected)
    EQ(data['seeds'],expected)
    assert np.isfinite(data['x']).all() and data['x'].shape==(size,5,14)
    x = data['x']
    assert np.all(x[:,:,:2]==x[:,:1,:2])
    assert np.all(np.isin(x[...,0],(3,6,9,12)))
    EQ(x[:,0,:10],x[:,3,:10])
    EQ(x[:,1,:10],x[:,2,:10])
    EQ(x[:,1],x[:,4])
    for key in ('current','old','mac','steps'):
        v = data[key]
        assert v.shape==(size,5,7,6) and np.all(v>=0.) and np.isfinite(v).all()
    widths = x[:,:,0,None]+[0,0,0,3,0,0,0]
    cost = 1200*widths*(widths+6)
    extra = np.array([0,10000,160000,0,0,10000,160000])
    upper = 6*cost[:,:,[3]]
    count = np.full(cost.shape,6,dtype=int)
    count[:,:,4:] = (upper-extra[4:])//cost[:,:,4:]
    mac = cost*count+extra
    assert np.min(count)>=6 and np.max(mac+10000)<=3400000
    assert np.all((upper-mac[:,:,4:]>=0)&(upper-mac[:,:,4:]<cost[:,:,4:]))
    EQ(data['mac'],np.repeat(mac[...,None],6,-1))
    EQ(data['steps'],np.repeat(count[...,None],6,-1))
    # Every file covers six lines. Initial tensors and five groups of parent + seven final tensors.
    error = 0.
    for block in range(0,size,6):
        w = read(root/f'{tag}_weights_{block:02}.npz')['weights']
        assert w.shape==(6,41,332) and np.all(np.isfinite(w))
        for offset,tensors in enumerate(w):
            i = block+offset
            _,line,seed = expected[i]
            n = int(x[i,0,0])
            assert np.all(tensors[0,n*n+7*n+2:]==0)
            branches = tensors[1:].reshape(5,8,332)
            EQ(branches[1,0],branches[4,0])
            assert np.all(branches[:,0,n*n+7*n+2:]==0)
            cur = [panel(seed,line,j,20) for j in (0,1)]
            old = panel(seed,line,0,21)
            for m,law in enumerate((0,1,0,1,0)):
                for action in range(7):
                    q = branches[m,action+1]
                    for name,exam in (('current',cur[law]),('old',old)):
                        err = endpoint(q,int(widths[i,m,action]),exam)
                        error = max(error,abs(err-data[name][i,m,action,5]))
    assert error<1.e-12
    print(tag,size,'lines, final exam max error',error)
    # Reserve once at the decision, independent of which action was taken.
    loss = (4*data['current']+data['old'])/5+data['mac']/2.e9
    loss[:,:,:,0] += 5.e-6
    return data,loss


def fit_and_choose(root,train,test,cost):
    params,archive = read(root/'fit.npz'),read(root/'decisions.npz')
    scores,choices = {},{}
    maxerr = 0.
    for tag,menu in [('original',ORIGINAL),('adjusted',BUDGET),('width',BUDGET)]:
        batch = train['x'].reshape(4,120,14).copy()
        exam = test['x'].reshape(-1,14).copy()
        if tag=='width':
            batch[:,:,2:] = 0.
            exam[:,2:] = 0.
        targets = cost[:,:,menu].mean(-1).reshape(4,120,4)
        scores[tag] = np.zeros((4,72,5,4))
        for idx,z in enumerate(batch):
            mu = np.average(z,axis=0)
            sd = np.maximum(1.e-9,np.std(z,axis=0))
            hidden = np.random.default_rng(155001+idx).standard_normal((14,32))/np.sqrt(14.)
            h = np.tanh(((np.vstack((z,exam))-mu)/sd) @ hidden)
            features = np.column_stack((h,np.ones(len(h))))
            reg = np.sqrt(5.)*np.eye(33)[:32]
            payoff = targets[idx,:,0,None]-targets[idx,:,1:]
            coef = np.linalg.lstsq(np.vstack((features[:120],reg)),
                                    np.vstack((payoff,np.zeros((32,3)))),rcond=None)[0]
            for key,expected in [('center',mu),('scale',sd),('hidden',hidden),('coef',coef[:-1]),('bias',coef[-1])]:
                close(params[tag+'_'+key][idx],expected)
            scores[tag][idx,:,:,1:] = (features[120:] @ coef).reshape(72,5,3)
        close(archive[tag+'_scores'],scores[tag])
        maxerr = max(maxerr,np.max(abs(archive[tag+'_scores']-scores[tag])))
        choices[tag] = np.argmax(np.average(scores[tag],axis=0),axis=-1)
    choices['restricted'] = np.argmax(scores['adjusted'][:,:,:,:3].mean(0),axis=-1)
    for k,row in choices.items():
        EQ(row,archive[k])
        EQ(row[:,1],row[:,4])
    constant = int(np.argmin(cost[:,:,BUDGET].mean((0,1,3))))
    assert int(params['best'])==constant
    print('12 augmented least-squares fits, all decisions OK, maximum raw score error',float(maxerr))
    return choices,constant


def labels(loss):
    delta = []
    for start in (0,3):
        v = np.average(loss[:,:,:,start:],axis=3)
        delta.append(np.min(v[:,:,:3],axis=2)-v[:,:,3])
    return ((np.minimum(*delta)>.0001).astype(int)-
            (np.maximum(*delta)<-.0001).astype(int))


def counts(mask,a):
    return {key:dict(n=int(np.count_nonzero(mask==v)),growth=int(np.count_nonzero(a[mask==v]==3)))
            for key,v in (('benefit',1),('harm',-1),('uncertain',0))}


def tests(differences):
    rows = {}
    for key,d in differences.items():
        x = np.average(d,axis=1)
        assert x.shape==(72,)
        m = np.mean(x)
        if np.ptp(x)==0:
            lo,hi,p = m,m,float(m==0)
        else:
            lo,hi = stats.t.interval(.95,71,loc=m,scale=stats.sem(x))
            p = stats.ttest_1samp(x,0.).pvalue
        rows[key] = dict(mean=m,low=lo,high=hi,p=p,series=[np.mean(v) for v in np.split(x,3)])
    order = sorted(rows,key=lambda a:rows[a]['p'])
    adjusted = np.minimum(1.,np.maximum.accumulate([3*rows[order[0]]['p'],2*rows[order[1]]['p'],rows[order[2]]['p']]))
    for k,p in zip(order,adjusted):
        row = rows[k]
        yes = sum(v>0. for v in row['series'])>=2 and p<=.05 and row['low']>0.
        row.update(holm=p,passed=bool(yes))
    return rows


def summary(data,cost,choices,constant):
    matched = cost[:,:,BUDGET]
    tag = labels(matched)
    floor = matched.mean(-1)
    orig = choices['original']
    net = choices['adjusted']
    idx = np.arange(72)[:,None],np.arange(5)[None,:]
    policy = {}
    for k,a in choices.items():
        policy[k] = dict(actions=[int((a==i).sum()) for i in range(4)],
                         loss=floor[idx+(a,)].mean(),counts=counts(tag,a))
    selected = floor[idx+(net,)]
    delta = {k:floor[idx+(choices[k],)]-selected for k in ('original','restricted')}
    delta['fixed'] = floor[:,:,constant]-selected
    contrasts = tests(delta)
    retention = [np.mean(data['old'][idx+(np.array(BUDGET)[choices[k]],slice(3,6))])
                 for k in ('adjusted','restricted')]
    widths = data['x'][:,0,0].astype(int)
    by_width = {}
    for n in sorted(set(widths)):
        use = widths==n
        by_width[str(n)] = dict(lines=int(np.count_nonzero(use)),counts=counts(tag[use],net[use]),
                                gain_vs_original=np.mean(delta['original'][use]),
                                gain_vs_restricted=np.mean(delta['restricted'][use]))
    best = floor.argmin(axis=2)
    return dict(support=bool(retention[0]<=1.05*retention[1] and all(s['passed'] for s in contrasts.values())),
                names=ACTIONS,matched_menu=BUDGET,retention=retention,tests=contrasts,constant=constant,
                constant_losses=cost.mean((0,1,3)).tolist(),
                original_menu=dict(loss=np.mean(cost[idx+(orig,)]),counts=counts(labels(cost[:,:,ORIGINAL]),orig)),
                policies=policy,by_width=by_width,different_best=int(np.sum(best[:,1]!=best[:,4])),
                opposite=int(np.sum(tag[:,1]*tag[:,4]==-1)))


def audit(root):
    if not __debug__:
        raise RuntimeError('Assertions required')
    root = Path(root)
    train,c1 = phase(root,'train',range(1,5))
    test,c2 = phase(root,'test',range(101,104))
    all_seeds = [set(d['seeds'][:,i]) for d in (train,test) for i in (0,2)]
    prior = {153000,154000,2026122902,2026122903,2026122904}
    prior |= set(range(153001,153005)) | set(range(154001,154005)) | set(range(154101,154104))
    assert len(set.union(*all_seeds))==14 and not set.union(*all_seeds).intersection(prior)
    print('Distinct warmup, continuation, training and exam streams, 168 lines, 840 histories')
    print('35280 generation bills, 11760 final exam MSEs, all seven arms verified')
    choices,constant = fit_and_choose(root,train,test,c1)
    expected = summary(test,c2,choices,constant)
    compare(expected,json.loads((root/'summary.json').read_text()))
    print('All summary fields, width strata, three comparisons, Holm and retention verified')
    print('Exploratory support:',expected['support'])
    return True


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('python3 -B audit_matched.py MATCHED')
    audit(sys.argv[1])
