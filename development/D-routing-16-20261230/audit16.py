"""D-routing-16 audit from Life records. Uses no simulation or routing imports."""
from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np
from scipy import stats

ROUTES = ('D','A','T')
ORDER = ('router','DA','DT','D','A','T')


def read(path):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def near(actual,expected,label='audit'):
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys(),label
        for key in expected:
            near(actual[key],expected[key],label+'/'+key)
    elif isinstance(expected,(bool,str,int)) or expected is None:
        assert actual==expected,label
    else:
        a,b = np.array(actual),np.array(expected)
        assert a.shape==b.shape,label
        if b.dtype.kind in 'iubUS':
            np.testing.assert_array_equal(a,b,err_msg=label)
        else:
            np.testing.assert_allclose(a,b,rtol=0,atol=1.e-10,err_msg=label)


def source(root,training):
    p = root/('train.npz' if training else 'test.npz')
    q = read(p)
    start,width = (163001,48) if training else (163101,24)
    n = 4*width
    ids = np.array([[j,i,j+1000] for j in range(start,start+4) for i in range(width)])
    near(q['seeds'],ids)
    x = q['x']
    assert x.shape==(n,8,14)
    for left,right in [(4,5),(1,6),(2,7)]:
        np.testing.assert_array_equal(x[:,left],x[:,right])
    inputs = [x,np.dstack((x,q['obs'])),np.dstack((x,q['probe'][:,:,0]))]
    assert [z.shape[-1] for z in inputs]==[14,17,21]
    for v in inputs:
        assert np.isfinite(v).all()
    # Independently price all three routes before calculating policy scores.
    for i,k in enumerate(x[:,0,0].astype(int)):
        assert k in (3,6,9,12) and np.all(x[i,:,0]==k)
        f = k*k+6*k
        g = (k+3)*(k+3)+6*(k+3)
        bill = [0,240*f+24000,240*f+(2*16*3*10+(24+16)*10)*(g+f)]
        for j,fee in enumerate(bill):
            assert (q['fees'][i,:,j]==fee).all()
            for a,step in enumerate((1200*f,1200*g)):
                count = [divmod(7200*g-charge,step)[0] for charge in [fee,0,0,0,0,0]]
                pay = np.array(count)*step
                pay[0] += fee+20000
                assert (q['steps'][i,:,j,a]==count).all()
                assert (q['mac'][i,:,j,a]==pay).all()
    current,old,mac = [q[k][:,:,:3].mean(-1) for k in ('current','old','mac')]
    loss = .8*current+.2*old+.0005*mac/1.e6
    faces = dict(current=current,old=old,mac=mac,loss=loss,fees=q['fees'][:,:,:3])
    return ids,inputs,faces


def svd(X,Y,seed,queries):
    train = np.concatenate(X)
    target = np.concatenate(Y)
    center = train.mean(0)
    scale = np.maximum(1.e-9,train.std(0))
    h = np.random.default_rng(seed).standard_normal((len(center),32))*(1/np.sqrt(len(center)))
    def transform(z):
        return np.tanh(np.dot((z-center)/scale,h))
    design = np.vstack((np.c_[transform(train),np.ones(len(train))],np.c_[np.sqrt(8)*np.eye(32),np.zeros(32)]))
    rhs = np.vstack((target,np.zeros((32,target.shape[-1]))))
    coeff = np.linalg.lstsq(design,rhs,rcond=None)[0]
    params = dict(center=center,scale=scale,hidden=h,coeff=coeff[:-1],bias=coeff[-1])
    return params,[np.dot(transform(q),coeff[:-1])+coeff[-1] for q in queries]


def refit(train,test):
    trainids,tx,tb = train
    testids,sx,sb = test
    assert not set(trainids[:,[0,2]].ravel()).intersection(testids[:,[0,2]].ravel())
    model = dict(train_ids=trainids)
    score,estimate = [],[]
    margin = np.subtract(*tb['loss'].transpose(3,0,1,2))
    for j in range(3):
        m,pred = svd(tx[j][:96],margin[:96,:,j:j+1],160701+j,[tx[j][96:],sx[j]])
        model.update({f'm{j}_{k}':v for k,v in m.items()})
        score.append(pred[0])
        estimate.append(pred[1])
    model['train_scores'] = np.concatenate(score,-1)
    cost = np.where(model['train_scores']>0,tb['loss'][96:,:,:,1],tb['loss'][96:,:,:,0])
    model['router_targets'] = cost[...,0:1]-cost[...,1:]
    m,pred = svd(tx[0][96:],model['router_targets'],160704,[sx[0]])
    model.update({f'm3_{k}':v for k,v in m.items()})
    gains = pred[0]
    a,t = gains.transpose(2,0,1)
    da,dt = np.where(a>0,1,0),np.where(t>0,2,0)
    active = np.where(t>a,dt,da)
    order = np.stack([active,da,dt,*[np.full_like(active,i) for i in range(3)]])
    for i,j in [(4,5),(1,6),(2,7)]:
        np.testing.assert_array_equal(order[...,i],order[...,j])
    req = dict(test_ids=testids,gains=gains,order=order)
    score = np.concatenate(estimate,-1)
    decision = np.stack([(score[np.arange(len(k))[:,None],np.arange(8),k]>0).astype(int) for k in order])
    act = dict(pred=score,potential=(score>0).astype(int),decision=decision)
    return model,req,act


def enumerate_plans(row,y,bill,fixed):
    # All distinguishable assignments, equivalent to permutations with duplicates.
    active = tuple(np.nonzero(row)[0]) if fixed else tuple(range(8))
    paid = sum(row>0)
    trial = sum(row==2)
    due = bill[np.arange(8),row].sum()
    bills = []
    for ask in combinations(active,paid):
        for tests in combinations(ask,trial):
            batch = np.zeros(8,int)
            batch[list(ask)] = 1
            batch[list(tests)] = 2
            assert bill[np.arange(8),batch].sum()==due
            bills.append(y[np.arange(8),batch])
    if len(bills)==1:
        return bills[0]
    return np.mean(np.stack(bills),axis=0)


def family(values):
    rows = {}
    for key,v in values.items():
        assert v.shape==(96,) and np.isfinite(v).all()
        group = [s.mean() for s in np.split(v,4)]
        mean = v.mean()
        if np.ptp(v)==0:
            lo,hi,p = mean,mean,float(mean==0)
        else:
            lo,hi = stats.t.interval(.95,df=95,loc=mean,scale=stats.sem(v))
            p = stats.ttest_1samp(v,0.).pvalue
        rows[key] = dict(mean=mean,low=lo,high=hi,p=p,by_series=group,paired=v)
    sorted_p = sorted((r['p'],k) for k,r in rows.items())
    adj = np.minimum(1.,np.maximum.accumulate([p*(len(rows)-i) for i,(p,k) in enumerate(sorted_p)]))
    for (_,k),p in zip(sorted_p,adj):
        r = rows[k]
        r['holm'] = p
        r['passed'] = bool(p<=.05 and r['low']>0 and np.count_nonzero(np.array(r['by_series'])>0)>=3)
    return rows


def summarize(outcomes,req,act):
    y = np.where(act['potential']==1,outcomes['loss'][...,1],outcomes['loss'][...,0])
    x = req['order'][0]
    axis = np.indices(x.shape)
    money = outcomes['fees']
    avg = []
    for fixed in (True,False):
        avg.append(np.stack([enumerate_plans(order,cost,bill,fixed) for order,cost,bill in zip(x,y,money)]))
    choices = {}
    costs = {}
    for key,order,decision in zip(ORDER,req['order'],act['decision']):
        index = axis[0],axis[1],order,decision
        costs[key] = outcomes['loss'][index]
        choices[key] = dict(loss=costs[key].mean(),current=outcomes['current'][index].mean(),
                            old=outcomes['old'][index].mean(),mac=outcomes['mac'][index].mean(),
                            fees=money[index[:-1]].mean(),
                            routes=[int((order==j).sum()) for j in range(3)],
                            expanded=int(decision.sum()),
                            changed=int((decision!=act['potential'][...,0]).sum()))
    cov,passed = {},{}
    for j,key in enumerate(ROUTES):
        flag = np.logical_and.reduce([y[...,k]>y[...,j]+1.e-8 for k in range(3) if j!=k])
        if j==0:
            no = flag
        n = int(flag.sum())
        m = int(flag.any(-1).sum())
        ok = int(((x==j)&flag).sum())
        cov[key] = dict(total=n,correct=ok,lines=m,by_series=[int(v.sum()) for v in np.split(flag,4)],
                        rate=ok/n if n>0 else None)
        passed[key] = n>=16 and m>=8
    split = int(sum({1,2}<=set(row.tolist()) for row in x))
    rev = {k:(v-costs['router']).mean(1) for k,v in costs.items()}
    main = family(dict(DA=rev['DA'],DT=rev['DT'],switch=(avg[0]-costs['router']).mean(1)))
    add = family(dict(D=rev['D'],A=rev['A'],T=rev['T'],shuffle=(avg[1]-costs['router']).mean(1),
                      decline=np.where(no,np.where(x==0,.5,-.5),0.).mean(1)))
    guard = bool(choices['router']['old']<=1.05*choices['D']['old'])
    full = all(r['passed'] for r in main.values()) and passed['A'] and passed['T'] and split>=12
    practical = full and all(r['passed'] for r in add.values()) and guard and passed['D']
    bounds = y[no,0]-outcomes['loss'][no,1:,:].min((1,2))
    why = dict(impossible=int(sum(bounds< -1.e-8)),possible=int(sum(bounds>1.e-8)),
               boundary=int(sum(abs(bounds)<=1.e-8)))
    return dict(primary=full,practical=practical,main=main,controls=add,guard=guard,mixed=split,
                coverage=cov,enough=passed,policies=choices,decline_diagnosis=why,
                policies_order=ORDER,routes=ROUTES,by_context=[[(col==j).sum() for j in range(3)] for col in x.T])


def audit(root,out):
    train,test = source(root,True),source(root,False)
    print('192 development and 96 evaluation lines, seeds, histories, charges and step counts verified')
    weights,orders,actions = refit(train,test)
    for key,expected in [('fit',weights),('requests',orders),('actions',actions),('costs',test[2])]:
        near(read(out/(key+'.npz')),expected,key)
    print('4 augmented least squares fits, all initial requests and final decisions verified')
    near(json.loads((out/'summary.json').read_text()),summarize(test[2],orders,actions))
    print('96 paired groups, conditional and full permutations, 8 contrasts, all summary fields verified')
    print('PASS')
    return True


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit16.py LIFE_RESULTS RESULTS')
    audit(*map(Path,sys.argv[1:]))
