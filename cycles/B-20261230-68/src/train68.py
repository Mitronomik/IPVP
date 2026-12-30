"""Learn selective reinstatement and the value of sampling previous refusals."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261230-67'/'src'))
from train67 import (STORE as B67,B65,TRAIN,HOLD,PRICE,RUNS,LAWS,load,read,save,same,
                     record,sub,filehash,Revised,OLD,get_codec,load_models,bank,
                     sources,measure,environment_target,targeted,damage,channels,
                     rates,issue,revise,net,stream)
STORE = ROOT/'artifacts'
N = 8192
WIDTH = 128
CAP = 8
FEE = .25


def seal(name,data,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    print(name,len(r),filehash(path),flush=True)


def noisy(d,state,coins,rate):
    flip = (coins<rate)&(state[:,None,None]==np.arange(3)[None,:,None])
    return rates(dict(key=d['key'],past=d['past']^np.packbits(flip,axis=2)))


def frozen(bits,h,model,critic):
    a = issue(bits,h,model)
    p = revise(a,critic,'context')
    a.update(score=p,eligible=(a['a']!=2)&(p<.75))
    return a


def features(a):
    return np.column_stack((a['p'],a['score'],a['count']/12,
                            np.eye(3)[a['route']],a['reply']==-1))


def select(mask,priority,enabled):
    ix = np.argsort(np.where(mask,priority,2.),axis=1)[:,:CAP]
    ok = np.take_along_axis(mask,ix,axis=1)&enabled[:,None]
    return np.where(ok,ix,-1).astype('i2')


def evidence(code,fraction):
    n = (code>=0).sum(1)
    rate = (code>0).sum(1)/np.maximum(1,n)
    return np.column_stack((4*fraction,n/CAP,rate))


def gain_input(frac):
    return (4*frac)[:,None]


def plan(frac,w):
    value = net.value(gain_input(frac),2,w)*4.02-3.02
    v = np.column_stack((np.zeros(len(frac)),value))
    return v.argmax(1).astype('i1'),v


def outcome(d,y,banks,row,act,flip):
    # Only requested indices are physically tested. The actor sees success/failure.
    target = y[row]^flip
    return measure(banks,d['ids'][row],d['pairs'][row],target,act)[0]


def draw(rng,start):
    # Uniform ordered samples without replacement within each block.
    ix = rng.integers(N,size=(N,WIDTH),dtype='i4')
    while True:
        order = np.argsort(ix,axis=1)
        i,j = np.where(np.diff(np.take_along_axis(ix,order,axis=1),axis=1)==0)
        if not len(i):
            return start+ix
        ix[i,order[i,j+1]] = rng.integers(N,size=len(i))


def learn(k,stage,d,y,banks,views,judge):
    rng = np.random.default_rng([6801,k,stage])
    mode = rng.integers(3,size=N,dtype='i1')
    paid = rng.integers(2,size=N,dtype='i1')
    past = draw(rng,stage*2*N)
    future = draw(rng,(stage*2+1)*N)
    # Index the clean and noisy views, without including mode in the learner.
    noisy_view = (mode!=0).astype(int)
    eligible = np.stack([a['eligible'] for a in views])
    acts = np.stack([a['a'] for a in views])
    x = np.stack([features(a) for a in views])
    prior = eligible[noisy_view[:,None],past]
    frac = prior.mean(1)
    audit = select(prior,rng.random(prior.shape),paid==1)
    i,j = np.where(audit>=0)
    rows = past[i,audit[i,j]]
    flip = (mode[i]==2)&(rng.random(len(i))<.5)
    code = np.full(audit.shape,-1,dtype='i1')
    code[i,j] = outcome(d,y,banks,rows,acts[noisy_view[i],rows],flip)
    info = evidence(code,frac)
    mask = eligible[noisy_view[:,None],future]
    if stage==0:
        u = np.where(mask.any(1))[0]
        v = np.where(mask,rng.random(mask.shape),2.).argmin(1)[u]
    else:
        u,v = np.where(mask)
    rows = future[u,v]
    xx = np.column_stack((x[noisy_view[u],rows],info[u]))
    if stage==1:
        go = net.nn.predict(xx,judge)>=.75
        u,v,rows = u[go],v[go],rows[go]
    flip = (mode[u]==2)&(rng.random(len(u))<.5)
    response = outcome(d,y,banks,rows,acts[noisy_view[u],rows],flip)
    log = dict(mode=mode,paid=paid,frac=frac,audit=audit,code=code,
               ep=u.astype('i2'),col=v.astype('i2'),response=response)
    if stage==0:
        w = net.nn.fit(xx,(response>0).astype(float),False,k+20)
    else:
        gain = (np.bincount(u,weights=np.where(response>0,1.,-3.),minlength=N)
                -FEE*(code>=0).sum(1))/WIDTH
        log['gain'] = gain
        assert np.all((gain>=-3.02)&(gain<=1))
        w = net.estimator(gain_input(frac),paid,(gain+3.02)/4.02,2,k+120)
    return w,log


def run(mode):
    actor = load_models()['actor']
    banks = {line:bank(line) for line in TRAIN}
    codec = get_codec(read(B65/'fit_650_first.zip')[1])
    models = load()
    d,y = stream(68,4*N,actor,banks,codec)
    coin = np.random.default_rng(6800).random((4*N,3,12))
    h = noisy(d,d['state'],coin,.1)
    d['counts'] = np.rint(6*(h+1)).astype('i1')
    seal('pool',d,dict(stage=68,banks={str(k):b['parent'] for k,b in banks.items()}),mode)
    for k in RUNS:
        path = B67/f'fit_{k}.zip'
        critic = sub(read(path)[1],'context')
        views = [frozen(d['bits'],t,models[k],critic) for t in (rates(d),h)]
        judge,trial = learn(k,0,d,y,banks,views,None)
        planner,choice = learn(k,1,d,y,banks,views,judge)
        for tag,w,log in [('judge',judge,trial),('planner',planner,choice)]:
            out = {}
            record(out,'learner',w)
            record(out,'trial',log)
            seal(f'{tag}_{k}',out,dict(run=k,parent=filehash(path),
                 pool=filehash(STORE/'pool.zip'),stage=tag),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    run(mode)
