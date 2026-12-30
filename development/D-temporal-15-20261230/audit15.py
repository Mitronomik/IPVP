"""Audit D-temporal-15 independently of both simulator and published scoring program."""
import sys
import hashlib
from pathlib import Path
import json
import numpy as np
from scipy import stats

EQ = np.testing.assert_array_equal
NETS = ('ordered','last','unordered')
TAGS = NETS+('swap','rule')
NAMES = ('learn','memory','experience','grow')
SCENES = ('000-0','111-1','110-0','001-1','111-0')


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0.,atol=1.e-10,equal_nan=False)


def load(path):
    with np.load(path,allow_pickle=False) as d:
        return dict(d)


def check_input(path,receipts,exam):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==receipts[path.name]
    data = load(path)
    if exam:
        keys = [[2026122902+i,j,154101+i] for i in range(3) for j in range(16)]
    else:
        keys = [[153001+i,j,154001+i] for i in range(4) for j in range(24)]
    EQ(data['seeds'],keys)
    x = data['x']
    assert x.shape==(len(keys),5,14)
    EQ(x[:,0,:10],x[:,3,:10])
    EQ(x[:,1,:10],x[:,2,:10])
    EQ(x[:,1],x[:,4])
    n = x[...,0,None]+[0,0,0,3]
    assert (n<=15).all()
    mac = 7200*n*(n+6)+[0,10000,160000,0]
    assert (mac+10000<=3400000).all()
    EQ(data['mac'],np.repeat(mac[...,None],6,-1))
    mean = [data[k].mean(3) for k in ('current','old','mac')]
    total = (.8*mean[0]+.2*mean[1])+(mean[2]+10000/6)/2.e9
    return data,total,mean


def transform(x):
    f = x.reshape(-1,14).copy()
    for i in range(2,14):
        if i%4!=1:
            f[:,i] = np.log(f[:,i]+1.e-12)
    return f


def refit(src,test,target,idx,weights):
    rows = transform(src)
    more = transform(test)
    blocks = [rows[:,i] if not 2<=i<=9 else
              np.hstack((rows[:,2+(i-2)%4],rows[:,6+(i-2)%4])) for i in range(14)]
    mu = np.array([a.mean() for a in blocks])
    sd = np.array([max(a.std(),1.e-9) for a in blocks])
    gen = np.random.default_rng(715000+idx)
    w = gen.standard_normal((14,64))/np.sqrt(14.)
    b = gen.standard_normal(64)/2.
    for key,v in zip(('mu','sd','w','b'),(mu,sd,w,b)):
        close(weights[key],v)
    standardized = (np.vstack((rows,more))-mu)/sd
    y = target.reshape(-1,4)
    gains = y[:,[0]]-y[:,1:]
    activations = np.tanh(standardized @ w+b)
    short = np.tanh(standardized[:,[0,1,10,11,12,13]] @ w[[0,1,10,11,12,13]]+b)
    reversed_input = standardized[:,[0,1,6,7,8,9,2,3,4,5,10,11,12,13]]
    symmetric = .5*(activations+np.tanh(reversed_input @ w+b))
    scores = np.zeros((3,48,5,4))
    for j,(name,signal) in enumerate(zip(NETS,(activations,short,symmetric))):
        matrix = np.column_stack((signal,np.ones(len(signal))))
        penalize = np.sqrt(10.)*np.eye(65)[:64]
        design = np.vstack((matrix[:len(rows)],penalize))
        rhs = np.vstack((gains,np.zeros((64,3))))
        solved = np.linalg.lstsq(design,rhs,rcond=None)[0]
        close(weights[name+'_coef'],solved[:-1])
        close(weights[name+'_bias'],solved[-1])
        scores[j,:,:,1:] = (matrix[len(rows):] @ solved).reshape(48,5,3)
    return scores


def best(seq,menu):
    return min(menu,key=lambda a:seq[a])


def rule_audit(train,labels,menu,par):
    errors = train[...,11].ravel()
    values = labels.reshape(-1,4)
    threshold,left,right = par
    assert left in menu and right in menu
    constant = values.sum(0)
    optimum = constant[best(constant,menu)]
    u = np.unique(errors)
    candidates = (u[:-1]+u[1:])/2
    assert threshold==-1 or threshold in candidates
    for v in candidates:
        lo = values[errors<=v].sum(0)
        hi = values[errors>v].sum(0)
        optimum = min(optimum,lo[best(lo,menu)]+hi[best(hi,menu)])
    observed = np.where(errors<=threshold,values[:,int(left)],values[:,int(right)]).sum()
    close(observed,optimum)


def inference(diff,ref):
    m = np.mean(diff)
    degenerate = np.ptp(diff)==0
    if degenerate:
        lo,hi,p = m,m,float(m==0)
    else:
        lo,hi = stats.t.interval(.95,df=47,loc=m,scale=stats.sem(diff))
        p = stats.ttest_1samp(diff,0).pvalue
    for key,v in zip(('mean','low','high','p'),(m,lo,hi,p)):
        close(ref[key],v)
    series = np.array([np.mean(block) for block in np.split(diff,3)])
    close(ref['by_series'],series)
    assert ref['series_won']==(series>0).sum() and ref['positive']==(diff>0).sum()
    return p,lo,(series>0).sum()


def compare_section(archive,ref,tag,menu,score,x,tr_x,tr_y,y,means):
    rule = archive[tag+'_rule']
    rule_audit(tr_x,tr_y,menu,rule)
    pred = np.zeros((48,5,5+len(menu)),int)
    vote = score.mean(0)
    for i,j in np.ndindex(48,5):
        for v in range(3):
            for m in range(4):
                assert archive[tag+'_members'][m,v,i,j]==max(menu,key=lambda k:score[m,v,i,j,k])
            pred[i,j,v] = max(menu,key=lambda k:vote[v,i,j,k])
        pred[i,j,4] = int(rule[1] if x[i,j,11]<=rule[0] else rule[2])
        pred[i,j,5:] = menu
    pred[:,:,3] = pred[:,[2,3,0,1,4],0]
    EQ(pred,archive[tag])
    for c in (0,1,2,4):
        EQ(pred[:,1,c],pred[:,4,c])
    idx = np.arange(48)[:,None,None],np.arange(5)[None,:,None],pred
    loss = y[idx]
    current,old,mac = (v[idx] for v in means)
    cols = TAGS+tuple(NAMES[i] for i in menu)
    comparisons = {}
    for c,k in enumerate(cols):
        stats_out = ref['totals'][k]
        for field,array in zip(('loss','current','old','mac'),(loss,current,old,mac)):
            close(stats_out[field],array[:,:,c].mean()+(10000/6 if field=='mac' else 0))
        EQ(stats_out['counts'],np.bincount(pred[:,:,c].ravel(),minlength=4))
        if c:
            # Work with the saved per-action costs when checking signs at exact ties.
            cost = archive['cost'][idx]
            v = np.average(cost[:,:,c]-cost[:,:,0],axis=1)
            comparisons[k] = inference(v,ref['tests'][k])
    order = sorted(comparisons,key=lambda k:comparisons[k][0])
    adjusted = np.maximum.accumulate([min(1.,comparisons[k][0]*(len(order)-j)) for j,k in enumerate(order)])
    passed = True
    for k,p in zip(order,adjusted):
        close(ref['tests'][k]['holm'],p)
        ok = bool(p<=.05 and comparisons[k][1]>0 and comparisons[k][2]>=2)
        assert ref['tests'][k]['passed'] is ok
        passed &= ok
    net = pred[:,:,0]
    counts = {cols[i]:int(np.count_nonzero(np.any(pred[:,:,i]!=net,axis=1))) for i in (1,2,3)}
    if tag=='pair':
        for a,b in ((1,3),(3,1)):
            counts[NAMES[a]] = int(((y[:,:,b]-y[:,:,a])>1.e-5).any(1).sum())
    else:
        passed &= bool(old[:,:,0].mean()<=1.05*old[:,:,5].mean())
    assert counts==ref['coverage']
    passed &= min(counts.values())>=12
    assert ref['passed'] is passed
    opt = np.array([[best(r,menu) for r in rows] for rows in y])
    floor = np.min(y[...,list(menu)],axis=-1)
    for c,label in enumerate(SCENES):
        stage = ref['contexts'][label]
        EQ(stage['counts'],np.bincount(net[:,c],minlength=4))
        EQ(stage['best'],np.bincount(opt[:,c],minlength=4))
        assert stage['correct']==(net[:,c]==opt[:,c]).sum()
        for field,a in zip(('loss','current','old','mac'),(loss,current,old,mac)):
            close(stage[field],a[:,c,0].mean()+(10000/6 if field=='mac' else 0))
        close(stage['best_loss'],floor[:,c].mean())
        close(stage['gap'],(loss[:,c,0]-floor[:,c]).mean())
        for j,k in enumerate(cols[1:],1):
            close(stage['advantages'][k],loss[:,c,j].mean()-loss[:,c,0].mean())
    for i,j in ((0,2),(1,3),(1,2),(1,4)):
        pair = ref['pairs'][str(i)+'-'+str(j)]
        opposite = opt[:,i]!=opt[:,j]
        right = (net[:,i]==opt[:,i])&(net[:,j]==opt[:,j])
        assert pair['opposite']==opposite.sum() and pair['both_right']==right.sum()
        assert pair['both_on_opposite']==(opposite&right).sum()
        assert pair['changed']==(net[:,i]!=net[:,j]).sum()
        joint = [min((line[i,k]+line[j,k])/2 for k in menu) for line in y]
        close(pair['tied_choice_gap'],np.mean(joint)-floor[:,[i,j]].mean())
    return passed


def audit(root,out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    root,out = Path(root),Path(out)
    ref = json.loads((out/'summary.json').read_text())
    assert ref['seeds']==list(range(715000,715004))
    assert tuple(ref['order'])==TAGS and tuple(ref['options'])==NAMES
    assert ref['price']==5.e-10 and ref['reserve']==10000
    train,labels,_ = check_input(root/'train.npz',ref['inputs'],False)
    test,cost,means = check_input(root/'test.npz',ref['inputs'],True)
    arr = load(out/'decisions.npz')
    EQ(arr['seeds'],test['seeds'])
    EQ(arr['x'],test['x'])
    close(arr['cost'],cost)
    for k,values in zip(('current','old','mac'),means):
        close(arr[k],values)
    score = np.array([refit(a,test['x'],b,j,load(out/f'model{j}.npz'))
                      for j,(a,b) in enumerate(zip(np.split(train['x'],4),np.split(labels,4)))])
    close(score,arr['scores'])
    flags = [compare_section(arr,ref[tag],tag,menu,score,test['x'],train['x'],labels,cost,means)
             for tag,menu in (('pair',(1,3)),('all',(0,1,2,3)))]
    assert ref['primary'] is flags[0] and ref['practical'] is all(flags)
    print('D-temporal-15: input pins, 144 lines, 720 histories, matched prefixes and MAC bounds OK')
    print('12 augmented least-squares fits, maximum absolute raw score error',float(np.max(abs(score-arr['scores']))))
    print('240 paired exam contexts, both menus, 14 tests, Holm, coverage, 8 pair summaries and verdicts OK')
    return True


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('python3 -B audit15.py LIFE_RESULTS RESULTS')
    audit(sys.argv[1],sys.argv[2])
