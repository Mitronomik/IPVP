"""Revisit only already-paid #69 observations. No fresh trial or new initial weights."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261230-69'/'src'))
from train69 import (STORE as B69,HOLD,TRAIN,RUNS,LAWS,T,CAP,SIZE,FEE,
                     read,save,sub,record,same,filehash,objective,counts,decode)

STORE = ROOT/'artifacts'
COPIES = ('old','adam','rprop')
HISTORY = ('real','permuted')
KEYS = ('emb','head','bias','emit')


def seal(name,data,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    print(name,len(r),filehash(path),flush=True)


def copy_params(w):
    return {k:w[k].copy() for k in KEYS}


def resume(base,method,x,times,y):
    # Both optimizers start with identical original network parameters.
    w = copy_params(base)
    m = {k:np.zeros_like(v) for k,v in w.items()}
    v = {k:np.full_like(z,.05 if method=='rprop' else 0.) for k,z in w.items()}
    args = (x,*counts(times,y))
    loss = []
    best = np.inf
    trace = []
    for i in range(151):
        score,g = objective(w,*args)
        trace.append(np.concatenate([w[key].ravel() for key in KEYS]))
        loss.append(score)
        if score<best:
            chosen,at,best = copy_params(w),i,score
        if i==150:
            break
        for key,d in g.items():
            if method=='adam':
                m[key] = .9*m[key]+.1*d
                v[key] = .999*v[key]+.001*d*d
                w[key] -= .055*(m[key]/(1-.9**(i+1)))/(np.sqrt(v[key]/(1-.999**(i+1)))+1e-8)
            else:
                change = d*m[key]
                v[key] = np.clip(v[key]*np.where(change>0,1.2,np.where(change<0,.5,1.)),1.e-6,.5)
                m[key] = np.where(change<0,0.,d)
                w[key] -= v[key]*np.sign(m[key])
    return dict(**chosen,loss=np.array(loss),at=np.array([at]),trace=np.stack(trace))


def permute(k,x,times,y):
    rng = np.random.default_rng([7000,k])
    r = y.copy()
    for part in (0,1):
        for token in (0,1):
            subset = (np.arange(len(x))%2==part)&(x==token)
            for t in range(T):
                mask = subset[:,None]&(times==t)
                r[mask] = rng.permutation(y[mask])
    return r


def replay(w,x,times,y):
    _,table,e = decode(w)
    p,a,b = table[x].T
    p = p.copy()
    hidden = p.copy()
    seen = np.zeros_like(p,dtype=int)
    pred,blank = [],[]
    for j in range(CAP):
        for _ in range(T):
            waiting = seen<times[:,j]
            if not waiting.any():
                break
            p[waiting] = (a+(b-a)*p)[waiting]
            hidden[waiting] = (a+(b-a)*hidden)[waiting]
            seen += waiting
        q = (1-p)*e[0]+p*e[1]
        if j:
            pred.append(q)
            blank.append((1-hidden)*e[0]+hidden*e[1])
        p = np.where(y[:,j],p*e[1]/q,p*(1-e[1])/(1-q))
    pred,blank = np.stack(pred,1),np.stack(blank,1)
    pay = np.where(y[:,1:],1.,-3.)
    gain = (pay*(pred>=.75)).mean(1)-FEE/SIZE
    masked = (pay*(blank>=.75)).mean(1)
    return dict(pred=pred,blank=blank,gain=gain,masked=masked)


def compare(review,baseline):
    d = np.column_stack((review['gain'],review['gain']-review['masked'],
                         review['gain']-baseline['gain']))
    mean = d.mean(0)
    se = d.std(0,ddof=1)/np.sqrt(len(d))
    return dict(mean=mean,se=se,lower=mean-2*se)


def revisit(base,x,times,y):
    result = dict(x=x,times=times,y=y)
    scores = [0.]
    for method in COPIES:
        if method=='old':
            w = copy_params(base)
        else:
            w = resume(base,method,x[::2],times[::2],y[::2])
        review = replay(w,x[1::2],times[1::2],y[1::2])
        if method=='old':
            baseline = review
        stats = compare(review,baseline)
        if method!='old':
            scores.append(stats['lower'].min())
        record(result,method,dict(**w,**review,**stats))
    result.update(scores=np.array(scores),choice=np.array([np.argmax(scores)],dtype='i1'))
    return result


def source(k):
    path = B69/f'fit_{k}.zip'
    # Never load the latent regime, true versions, identities or object weights.
    with np.load(path,allow_pickle=False) as d:
        return ({key:d['net__'+key] for key in KEYS},d['token'],d['times'],d['code']>0)


def run(mode):
    for k in RUNS:
        base,x,times,y = source(k)
        for tag,z in zip(HISTORY,(y,permute(k,x,times,y))):
            d = revisit(base,x,times,z)
            seal(f'fit_{k}_{tag}',d,dict(run=k,history=tag,
                 parent=filehash(B69/f'fit_{k}.zip')),mode)
            print(tag,d['scores'],COPIES[d['choice'][0]],flush=True)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    run(mode)
