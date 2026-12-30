"""Neural two-state sequence likelihood. Hidden environments never enter fit()."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261230-68'/'src'))
from train68 import (B65,B67,HOLD,TRAIN,LAWS,RUNS,read,save,same,record,sub,
                     filehash,stream,load_models,load,get_codec,bank,measure,
                     noisy,frozen,environment_target,targeted,damage,channels,
                     OLD,Revised,sources)
STORE = ROOT/'artifacts'
N,T,CAP,SIZE,FEE = 4096,16,8,8,.25


def seal(name,data,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    print(name,len(r),filehash(path),flush=True)


def decode(w):
    # Two context tokens, hidden tanh layer, three sigmoid transition/prior heads.
    h = np.tanh(w['emb'])
    return h,expit(h@w['head']+w['bias']),expit(w['emit'])


def objective(w,token,wins,miss):
    h,params,e = decode(w)
    init,a,b = params[token].T
    p = init
    cache = []
    ll = 0.
    lh = e[:,None,None]**wins*(1-e[:,None,None])**miss
    for u,v in zip(*lh):
        z = (1-p)*u+p*v
        post = p*v/z
        ll += np.log(z).sum()
        cache.append((post,(v-u)/z,u*v/z**2))
        p = a+(b-a)*post
    # Backpropagate through the normalised Bayesian recurrence.
    delta = np.zeros_like(p)
    g = np.zeros_like(params)
    ge = np.zeros_like(e)
    for (post,local,jac),y,n in zip(cache[::-1],wins[::-1],(wins+miss)[::-1]):
        g[:,1] += np.bincount(token,weights=delta*(1-post),minlength=2)
        g[:,2] += np.bincount(token,weights=delta*post,minlength=2)
        q = delta*(b-a)
        responsibility = post+q*post*(1-post)
        ge[1] += (responsibility*(y-n*e[1])).sum()
        ge[0] += ((1-responsibility)*(y-n*e[0])).sum()
        delta = local+q*jac
    g[:,0] = np.bincount(token,weights=delta,minlength=2)
    g *= params*(1-params)
    grad = dict(emb=(g@w['head'].T)*(1-h*h),head=h.T@g,bias=g.sum(0),emit=ge)
    size = wins.sum()+miss.sum()
    return -ll/size,{k:-x/size for k,x in grad.items()}


def counts(times,success):
    m = np.arange(len(times))[:,None]
    y = np.zeros((T,len(times)),dtype='i2')
    n = np.zeros_like(y)
    np.add.at(y,(times,m),success.astype('i2'))
    np.add.at(n,(times,m),1)
    return y,n-y


def init(seed):
    rng = np.random.default_rng(seed)
    return dict(emb=rng.normal(size=(2,8))*.4,head=rng.normal(size=(8,3))*.3,
                bias=np.zeros(3),emit=rng.normal(size=2))


def fit(seed,token,times,success):
    y,n = counts(times,success)
    w = init(seed)
    m,v = [{k:np.zeros_like(x) for k,x in w.items()} for _ in range(2)]
    loss = []
    for i in range(1,151):
        score,g = objective(w,token,y,n)
        loss.append(score)
        for k,r in g.items():
            m[k] = .9*m[k]+.1*r
            v[k] = .999*v[k]+.001*r*r
            w[k] -= .055*(m[k]/(1-.9**i))/(np.sqrt(v[k]/(1-.999**i))+1.e-8)
    loss.append(objective(w,token,y,n)[0])
    return dict(**w,loss=np.array(loss))


def simulate(rng,token):
    p = np.where(token==0,.01,.18)
    flip = rng.random((len(token),T))<p[:,None]
    flip[:,0] = rng.random(len(token))<.5
    return np.cumsum(flip,axis=1).astype('i1')%2


def candidates(d,history,model,k):
    critic = sub(read(B67/f'fit_{k}.zip')[1],'context')
    a = frozen(d['bits'],history,model,critic)
    return np.flatnonzero(a['eligible']),a['a']


def run(mode):
    actor = load_models()['actor']
    banks = {line:bank(line) for line in TRAIN}
    codec = get_codec(read(B65/'fit_650_first.zip')[1])
    models = load()
    d,y = stream(69,32768,actor,banks,codec)
    coin = np.random.default_rng(6900).random((len(y),3,12))
    h = noisy(d,d['state'],coin,.1)
    d['counts'] = np.rint(6*(h+1)).astype('i1')
    seal('pool',d,dict(stage=69,banks={str(k):b['parent'] for k,b in banks.items()}),mode)
    for k in RUNS:
        rng = np.random.default_rng([6901,k])
        ix,a = candidates(d,h,models[k],k)
        token = rng.integers(2,size=N,dtype='i1')
        state = simulate(rng,token)
        times = np.sort(rng.integers(T,size=(N,CAP),dtype='i1'),axis=1)
        rows = np.stack([rng.choice(ix,CAP,replace=False) for _ in range(N)])
        bad = state[np.arange(N)[:,None],times]==0
        active = np.where(bad,rng.integers(2,size=rows.shape,dtype='i1'),y[rows])
        j = rows.ravel()
        code = measure(banks,d['ids'][j],d['pairs'][j],active.ravel(),a[j])[0].reshape(rows.shape)
        w = fit(k+30,token,times,code>0)
        out = dict(token=token,state=state,times=times,rows=rows.astype('u2'),active=active,
                   code=code,answer=a[rows])
        record(out,'net',w)
        seal(f'fit_{k}',out,dict(run=k,parent=filehash(B67/f'fit_{k}.zip'),
             pool=filehash(STORE/'pool.zip')),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    run(mode)
