"""Offline training. Only D26's censored Own and context log are used."""
from policy import *
from fit22 import prior_dir
from sys import argv
from prior.model import step
def pool(s):
    z=read(f'Own{s}')
    with np.load(prior_dir(26)/f'stream{s}.npz') as t:
        p=t['panels'];k=(t['orientation'][np.arange(8)[:,None],p]*576+p).ravel()
        x=t['x']
    assert np.array_equal(np.isfinite(z['label']),z['buy'])
    hits=np.bincount(k[z['buy']],minlength=1152)
    tasks=np.flatnonzero(hits>=4)
    ids=np.full((len(tasks),8),-1,dtype='i2')
    for j,key in enumerate(tasks):
        ix=np.flatnonzero((k==key)&z['buy']);ids[j,:len(ix)]=ix
        assert np.all(x[ix]==x[ix[0]])
    prior=score(z,x[ids[:,0]])
    return dict(tasks=tasks,ids=ids,prior=prior,hits=hits)
def design(r,p):
    ix=top(r.random((32,len(p['tasks']))),24)
    log=p['ids'][ix]
    rank=top(np.where(log>=0,r.random(log.shape),-1),4)
    take=np.take_along_axis(log,rank,-1)
    assert (take>=0).all()
    return p['prior'][ix],take
def train(s,p,blind=False,archive=None):
    r=rng(s,11);g=rng(s,12);w=start(s)
    m=[np.zeros_like(v) for v in w];v=[a.copy() for a in m]
    checkpoints=[pack(w)];trace=[];idx=[];logs=[]
    if archive is None:labels=read(f'Own{s}')['label']
    for i in range(320):
        T=2+2*(i%2);a,take=design(r,p);mem=state(a)
        pay=[];history=[]
        order=np.full((32,4,8),255,'u1');links=np.full((32,4,8),-1,'i2')
        for t in range(T):
            if t==0:ix=top(a)
            else:
                z,c=predict27(inputs27(a,mem,T-t-1,blind),w)
                ix=top(z+g.gumbel(size=z.shape))
                ll,u=pg(z,ix)
                history.append((c,u))
            chosen=mask(a,ix);order[:,t]=ix
            j=take[...,t][chosen].reshape(32,8);links[:,t]=j
            if archive is None:y=labels[j]
            else:
                assert np.array_equal(j,archive['links'][i,:,t])
                y=archive['paid'][i,:,t]
            update(mem,chosen,y.ravel());pay.append(y.sum(1))
        grad=[np.zeros_like(d) for d in w]
        rewards=np.array(pay)
        for t,(c,u) in enumerate(history,1):
            q=rewards[t:].sum(0)
            advantage=(q-q.mean())*32/31/.2
            for b,d in zip(grad,back(c,w,-advantage[:,None]*u/32)):b+=d
        norm=step(w,m,v,grad,i+1)
        checkpoints.append(pack(w));trace.append([T,rewards.mean()/8,norm])
        idx.append(order);logs.append(links)
    result=dict(path=np.stack(checkpoints),stats=np.array(trace),choices=np.stack(idx),links=np.stack(logs))
    if archive is None:
        result['paid']=np.where(result['links']>=0,labels[result['links']],np.nan)
    else:
        for name,val in result.items():
            assert val.tobytes()==archive[name].tobytes(),name
    assert np.isfinite(result['path']).all()
    return result
if __name__=='__main__':
    replay='replay' in argv
    for s in SEEDS:
        p=read(f'pool{s}') if replay else pool(s)
        if not replay:save(f'pool{s}',**p)
        for method in ('Native','NoMask'):
            tag=f'{method}{s}'
            u=train(s,p,method=='NoMask',read(tag) if replay else None)
            if not replay:save(tag,**u)
            print(tag,len(p['tasks']),int((p['ids']>=0).sum()),int((u['links']>=0).sum()),'byte-replay' if replay else 'fit',flush=True)
