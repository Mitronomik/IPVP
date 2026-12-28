"""21S. Unlabelled neural mixture of triples. No training access to mechanism indices."""
import hashlib,sys
from pathlib import Path
import numpy as np
from scipy.special import softmax,log_softmax,expit
from study import N,S,ROOT,POOL,sub,read,save,same,path,choose,infer,vote,effects
from world import panel,extra_pairs
from metrics import key_for,ci,write,wilson
from neural import Adam,init,output as dense,grad

def file(i):
    return ROOT/f"artifacts/natural_{POOL[i]['seed']}.zip"


def observations(seed):
    rng=np.random.default_rng(seed+700000)
    n=4096
    paired=rng.random((n,1,1))<.5
    x=rng.random((n,32,1))<.5
    drift=rng.random((n,32,3))<.5
    # Return only observed triples, without the regime chosen to simulate each series.
    return x^np.where(paired,drift[:,:,:1],drift)^(rng.random((n,32,3))<.2)


def counts(x):
    idx=x.astype('i1')@np.array([1,2,4])
    return np.stack([(idx==v).sum(-1) for v in range(8)],-1)


def elbo(m,n):
    x=n/8.-.5
    logit=dense(m,x)
    q=expit(logit)
    probs=np.column_stack([1-q,q])
    logp=log_softmax(m['emission'],axis=1)
    ll=n@logp.T
    kl=q*logit-np.logaddexp(0.,logit)+np.log(2.)
    loss=np.mean(kl-(probs*ll).sum(1))
    dz=q*(1.-q)*(logit+ll[:,0]-ll[:,1])/len(x)
    g,_=grad(m,x,dz)
    g['emission']=probs.T@(n.sum(1,keepdims=True))*np.exp(logp)/len(x)-probs.T@n/len(x)
    return loss,g


def learn(seed,train):
    rng=np.random.default_rng(seed+700001)
    m=init(rng,8,12)
    m['emission']=rng.normal(0,.15,(2,8))
    opt=Adam()
    trace=[]
    dataset=counts(train)
    for i in range(1200):
        loss,g=elbo(m,dataset[rng.integers(len(dataset),size=128)])
        opt.step(m,g,.015 if i<1000 else .002)
        trace.append(loss)
    return m,np.array(trace)


def classify(m,x):
    label=softmax(m['emission'],axis=1)[:,[0,7]].sum(1).argmax()
    logits=dense(m,counts(x)/8.-.5)
    return expit((2*label-1)*logits)


def exam(seed,f,w,q,m):
    rng=np.random.default_rng(seed+700102)
    d=panel(seed+700100,3)
    line=d['line']
    raw=extra_pairs(seed,line,24,700101)
    p=effects(f,raw)
    ix=np.arange(N)
    button=choose(q,p,d['lottery'])
    predicted=p[ix,button]
    top=predicted.argsort(1,kind='stable')[:,-3:]
    actual=(line[:,None,:]==np.arange(5)[None,:,None]).sum(2).argmax(1)
    group=line==actual[:,None]
    drift=rng.random((N,48,S))<.5
    linked=np.where(group[:,None,:],drift[ix,:,group.argmax(1)][:,:,None],drift)
    y=rng.random((N,48))<.5
    noise=rng.random((N,48,S))<.2
    decoy=rng.random((N,48,S))<.5
    coin=rng.random(N)<.5
    bypass=(line==button[:,None])
    all_read=[]
    truth_est=[]
    for offset in [linked,drift]:
        active=offset.copy()
        active[:,32:]&=~bypass[:,None,:]
        obs=np.where(line[:,None,:]<0,decoy,y[:,:,None]^noise^active)
        all_read.append(obs)
        truth_est.append(vote(infer(w,predicted,obs[:,32:]),coin))
    readings=np.array(all_read)
    # The classifier never receives the 16 post-intervention readings or the actual wiring.
    history=np.take_along_axis(readings[:,:,:32],top[None,:,None,:],axis=3)
    mix=np.random.default_rng(seed+700103).random((N,32,3)).argsort(axis=1)
    shuffled=np.take_along_axis(history,mix[None],axis=2)
    assert np.array_equal(history.sum(2),shuffled.sum(2))
    usual=classify(m,history)
    scrambled=classify(m,shuffled)
    rule=(history==np.roll(history,1,axis=-1)).mean((2,3))>.6
    return dict(line=line,tape=raw,p=p,button=button.astype('i1'),triple=top.astype('i1'),
                lottery=d['lottery'],readings=readings,y=y,coin=coin,answer=np.array(truth_est),
                mix=mix.astype('i1'),prob=usual,scrambled=scrambled,rule=rule)


def run(i,mode):
    assert i in range(len(POOL)) and mode in ('fit','verify')
    dest=file(i)
    if mode=='fit':
        assert not dest.exists()
    info=POOL[i]
    seed=info['seed']
    x=observations(seed)
    m,trace=learn(seed,x)
    a=read(path(i))[1]
    result=exam(seed,sub(a,'effect'),sub(a,'reader'),sub(a,'choice'),m)
    result.update(train=x,loss=trace,**{'model_'+k:v for k,v in m.items()})
    source=hashlib.sha256(path(i).read_bytes()).hexdigest()
    meta=dict(**info,models=['common','independent'],source=source)
    if mode=='fit':
        save(dest,meta,result)
    z,b=read(dest)
    assert meta==z
    same(result,b)
    print(i,seed,mode,'OK',source,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)


def derive(root):
    rows=[]
    for i,r in enumerate(POOL):
        meta,a=read(file(i))
        target=np.array([[True],[False]])
        ok=(a['prob']>.5)==target
        ac=ok.mean()
        scr=((a['scrambled']>.5)==target).mean()
        heuristic=(a['rule']==target).mean()
        right=((a['line']==a['button'][:,None]).sum(1)==3).mean()
        good=a['answer']==a['y'][None,:,32:]
        combo=(ok[:,:,None]&good).mean()
        tests=[ac>=.85,ok[0].mean()>=.8,ok[1].mean()>=.8,ac-scr>=.25,
               right>=.8,good.mean()>=.8,combo>=.75]
        emission=softmax(a['model_emission'],axis=1)[:,[0,7]].sum(1)
        rows.append(dict(**key_for(r),accuracy=ac,sensitivity=ok[0].mean(),specificity=ok[1].mean(),
                         scrambled=scr,gap=ac-scr,rule=heuristic,over_rule=ac-heuristic,button=right,
                         state=good.mean(),joint=combo,low=emission.min(),high=emission.max(),passed=int(all(tests))))
    write(root/'natural.csv',rows)
    summary=[]
    rates=[]
    for group in ('main16','main16F','pilot16','pilot16F'):
        current=[r for r in rows if r['group']==group]
        for k in list(rows[0])[2:-1]:
            summary.append(dict(group=group,metric=k,**ci([r[k] for r in current])))
        n=len(current)
        total=sum(r['passed'] for r in current)
        rates.append(dict(group=group,k=total,n=n,**wilson(total,n)))
    write(root/'natural_means.csv',summary)
    write(root/'natural_rates.csv',rates)

if __name__=='__main__':
    if sys.argv[1]=='tables':
        derive(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
    else:
        run(int(sys.argv[1]),sys.argv[2])
