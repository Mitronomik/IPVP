"""Audit D-temporal-16 against Life ledgers. Refit via augmented least squares."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy import stats

EQ = np.testing.assert_array_equal
LABELS = ['ordered','unordered','last','rule','swap','direct','always','blind','exchange']
SCENES = ['000-0','010-0','100-0','001-1','111-1','111-0','010-1','100-1']


def near(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-10,rtol=0)


def read(path):
    with np.load(path,allow_pickle=False) as archive:
        return {k:archive[k] for k in archive.files}


def ledger(root,train):
    path = root/('train.npz' if train else 'test.npz')
    size = 48 if train else 24
    first = 163001 if train else 163101
    ids = np.array([(j,i,j+1000) for j in range(first,first+4) for i in range(size)])
    with np.load(path,allow_pickle=False) as data:
        EQ(data['seeds'],ids)
        raw,signal = data['x'],data['probe'][:,:,0]
        steps,mac,fees = data['steps'],data['mac'],data['fees']
        current,old = data['current'],data['old']
    for i,j in [(1,6),(2,7),(4,5)]:
        EQ(raw[:,i],raw[:,j])
    near(signal[...,1]-signal[...,2],signal[...,3])
    near(signal[...,4]-signal[...,5],signal[...,6])
    assert raw.shape==(size*4,8,14) and signal.shape==(size*4,8,7)
    assert steps.shape==mac.shape==current.shape==old.shape==(size*4,8,5,2,6)
    assert fees.shape==(size*4,8,5)
    n = raw[...,0].astype(int)
    EQ(raw[...,0],n)
    assert np.isin(n,(3,6,9,12)).all()
    u,v = n*(n+6),(n+3)*(n+9)
    trial_cost = 1360*(u+v)+240*u
    EQ(fees[...,0],0)
    EQ(fees[...,2],trial_cost)
    for stream in (0,2):
        for act,cost in enumerate((1200*u,1200*v)):
            for step in range(6):
                money = 7200*v
                paid = fees[...,stream] if step==0 else 0
                expected = (money-paid)//cost
                EQ(steps[:,:,stream,act,step],expected)
                EQ(mac[:,:,stream,act,step],paid+expected*cost+(20000 if not step else 0))
    total = (.8*current+.2*old+mac*5.e-10).mean(-1)[:,:,[0,2]]
    return dict(ids=ids,x=raw,probe=signal,loss=total,old=old.mean(-1)[:,:,[0,2]],
                current=current.mean(-1)[:,:,[0,2]],mac=mac.mean(-1)[:,:,[0,2]]),hashlib.sha256(path.read_bytes()).hexdigest()


def refit(saved,key,seed,x,target,query):
    rng = np.random.default_rng(seed)
    size = x.shape[-1]
    w = rng.standard_normal((size,64))*(size**-.5)
    b = rng.standard_normal(64)/2.
    def prepare(a):
        rows = a.reshape(-1,size).copy()
        idx = [2,3,4,6,7,8,10,11,12]
        rows[:,idx] = np.log(1.e-12+rows[:,idx])
        return rows
    raw = prepare(x)
    mu,sigma = raw.mean(0),raw.std(0)
    pooled = raw[:,2:10].reshape(-1,4)
    for j in (2,6):
        mu[j:j+4],sigma[j:j+4] = pooled.mean(0),pooled.std(0)
    sigma = np.maximum(1.e-9,sigma)
    def basis(values):
        z = (prepare(values)-mu)/sigma
        if key=='last':
            z[:,2:10]=0
        h = np.tanh(z @ w+b)
        if key=='unordered':
            z[:,2:10] = z[:,[6,7,8,9,2,3,4,5]]
            h = (h+np.tanh(z @ w+b))/2
        return h
    h = basis(x)
    aug = np.vstack((np.c_[h,np.ones(len(h))],
                     np.c_[np.eye(64)*np.sqrt(10.),np.zeros(64)]))
    rhs = np.r_[target.ravel(),np.zeros(64)]
    fit = np.linalg.lstsq(aug,rhs,rcond=None)[0]
    for suffix,value in dict(mu=mu,sd=sigma,w=w,b=b,bias=fit[-1:],coef=fit[:-1,None]).items():
        near(saved[key+'_'+suffix],value)
    return (basis(query) @ fit[:-1]+fit[-1]).reshape(query.shape[:2])


def contrast(values):
    mean = float(np.mean(values))
    se = stats.sem(values)
    if se:
        low,high = stats.t.interval(.95,df=95,loc=mean,scale=se)
        p = stats.ttest_1samp(values,0).pvalue
    else:
        low = high = mean
        p = float(mean==0.)
    return dict(mean=mean,low=low,high=high,p=p,series=[np.mean(row) for row in np.split(values,4)],
                positive=int(np.count_nonzero(values>0)))


def adjust(table):
    seq = sorted(table,key=lambda k:table[k]['p'])
    scores = np.maximum.accumulate([table[k]['p']*(len(seq)-i) for i,k in enumerate(seq)])
    for name,q in zip(seq,scores):
        r = table[name]
        r['holm'] = min(1.,q)
        r['passed'] = bool(q<=.05 and r['low']>0 and np.count_nonzero(np.array(r['series'])>0)>=3)
    return all(r['passed'] for r in table.values())


def compare(expected,found):
    if isinstance(expected,dict):
        assert expected.keys()==found.keys()
        for k,r in expected.items():
            compare(r,found[k])
    elif isinstance(expected,(str,int,bool)):
        assert expected==found
    elif isinstance(expected,list) and isinstance(expected[0],str):
        assert expected==found
    else:
        near(expected,found)


def audit(root,out):
    if not __debug__:
        raise ValueError('Assertions required')
    root,out = Path(root),Path(out)
    tr,h_train = ledger(root,True)
    te,h_test = ledger(root,False)
    model = read(out/'fit.npz')
    EQ(tr['ids'],model['ids'])
    orders = read(out/'orders.npz')
    EQ(te['ids'],orders['ids'])
    frozen = read(out/'decisions.npz')
    def design(d,j):
        return np.concatenate([d['x'],d['probe']],-1) if j==1 else d['x']
    targets = tr['loss'][...,0]-tr['loss'][...,1]
    scores = np.empty((192,8,2))
    for k in range(4):
        rows = tr['ids'][:,0]==163001+k
        for j in (0,1):
            matrix = design(tr,j)
            scores[rows,:,j] = refit(model,f'fold{k}_{j}',716001+j,matrix[~rows],targets[~rows,:,j],matrix[rows])
    near(scores,model['out_of_fold'])
    direct,tested = [np.where(scores[:,:,j]>0,tr['loss'][:,:,j,1],tr['loss'][:,:,j,0]) for j in (0,1)]
    gain = direct-tested
    near(gain,model['gain'])
    raw = np.stack([refit(model,key,716001+(j==1),design(tr,j),targets[:,:,int(j>0)],design(te,j))
                    for j,key in enumerate(('direct','tested','blind'))],-1)
    near(raw,frozen['raw'])
    request = np.stack([refit(model,key,716003,tr['x'],gain,te['x']) for key in LABELS[:3]],-1)
    near(request,orders['scores'])
    threshold,left,right = model['rule']
    e = tr['x'][...,11].ravel()
    g = gain.ravel()
    candidates = np.unique(e)
    mids = (candidates[1:]+candidates[:-1])/2
    assert threshold==-1 or threshold in mids
    upper = max(np.maximum(g[e<=t].sum(),0)+np.maximum(g[e>t].sum(),0) for t in np.r_[-1,mids])
    near(upper,np.sum(g*np.where(e<=threshold,left,right)))
    flag = np.where(te['x'][...,11]<=threshold,left,right).astype(int)
    ordered,unordered,last = np.moveaxis((request>0).astype(int),-1,0)
    stage = np.stack((ordered,unordered,last,flag,ordered[:,[0,2,1,3,4,5,7,6]],
                      np.zeros_like(ordered),np.ones_like(ordered),ordered,ordered),-1)
    EQ(stage,orders['stage'])
    acts = np.where(stage,raw[...,[1]],raw[...,[0]])>0
    acts[:,:,7] = np.where(ordered,raw[...,2],raw[...,0])>0
    acts[:,:,8] = acts[:,[0,1,2,3,5,4,6,7],0]
    acts = acts.astype(int)
    EQ(acts,frozen['action'])
    for i,j in ((1,6),(2,7),(4,5)):
        EQ(stage[:,i],stage[:,j])
        EQ(acts[:,i,5],acts[:,j,5])
    def realized(field):
        idx = 2*stage+acts
        return np.take_along_axis(te[field].reshape(96,8,4),idx,2)
    loss,old,cur,mac = map(realized,('loss','old','current','mac'))
    near(loss,read(out/'loss.npz')['loss'])
    timing = [1,2,6,7]
    main,controls,coverage,policies = {},{},{},{}
    for j,key in enumerate(LABELS):
        policies[key] = dict(asked=int(stage[...,j].sum()),grew=int(acts[...,j].sum()),
            loss=loss[...,j].mean(),current=cur[...,j].mean(),old=old[...,j].mean(),
            mac=mac[...,j].mean(),timing=loss[:,timing,j].mean(),twins=loss[:,4:6,j].mean())
        if 1<=j<=4:
            main[key] = contrast(np.mean(loss[:,timing,j]-loss[:,timing,0],1))
            coverage[key] = int(np.any(stage[:,timing,j]!=ordered[:,timing],1).sum())
        if j in (5,6):
            controls[key] = contrast(np.mean(loss[...,j]-loss[...,0],1))
        if j in (5,7,8):
            controls['twins_'+key] = contrast(np.mean(loss[:,4:6,j]-loss[:,4:6,0],1))
    v = loss[:,timing,5]-loss[:,timing,6]
    coverage.update(useful=int((v.max(1)>1.e-5).sum()),waste=int((v.min(1)<-1.e-5).sum()))
    twins = dict(asked=int(ordered[:,4].sum()),changed=int((acts[:,4,0]!=acts[:,5,0]).sum()))
    guard = bool(old[...,0].mean()<=1.05*old[...,5].mean())
    primary = adjust(main) and min(coverage.values())>=12
    practical = adjust(controls) and primary and min(twins.values())>=12 and guard
    expected = dict(primary=primary,practical=practical,guard=guard,twins=twins,
        seeds=[716001,716002,716003],coverage=coverage,scenarios=SCENES,order=LABELS,
        policies=policies,main=main,controls=controls,inputs={'train.npz':h_train,'test.npz':h_test})
    compare(expected,json.loads((out/'summary.json').read_text()))
    print('D-temporal-16: all 288 line IDs, 2304 paired histories and stage budgets verified')
    print('14 augmented least squares fits, cross-fitting and threshold verified')
    print('6912 orders, final decisions and losses, 9 comparisons and both verdicts verified')
    print('Max abs difference of gate outputs',float(abs(orders['scores']-request).max()))
    return True


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('python3 -B audit16.py LIFE_RESULTS RESULTS')
    audit(*map(Path,sys.argv[1:]))
