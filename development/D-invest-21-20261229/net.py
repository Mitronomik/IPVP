"""Two learned regressors. Training rewards are always held out from features."""
from world import *
def fit(x,y,s,k,width,epochs):
    g=rng(s,k);w1,w2=width
    m=x.mean(0);sd=np.maximum(x.std(0),1e-8)
    mean=y.mean();scale=max(y.std(),1e-8)
    a=(x-m)/sd;target=(y-mean)/scale
    p=[]
    for i,j in [(x.shape[1],w1),(w1,w2),(w2,1)]:
        h=np.sqrt(6/(i+j))
        p.extend([g.uniform(-h,h,(i,j)),np.zeros(j)])
    v=[np.zeros_like(w) for w in p];u=[z.copy() for z in v]
    t=0;history=[]
    for _ in range(epochs):
        order=g.permutation(len(a));ss=0.
        for start in range(0,len(order),128):
            idx=order[start:start+128];xx=a[idx]
            c=np.tanh(xx@p[0]+p[1]);d=np.tanh(c@p[2]+p[3])
            err=(d@p[4]+p[5])[:,0]-target[idx];ss+=err@err
            h=2*err[:,None]/len(idx)
            j=(h@p[4].T)*(1-d*d);l=(j@p[2].T)*(1-c*c)
            t+=1
            for i,z in enumerate([xx.T@l,l.sum(0),c.T@j,j.sum(0),d.T@h,h.sum(0)]):
                v[i]=.9*v[i]+.1*z;u[i]=.999*u[i]+.001*z*z
                p[i]-=.002*(v[i]/(1-.9**t))/(np.sqrt(u[i]/(1-.999**t))+1e-8)
        history.append(ss/len(a))
    assert np.isfinite(history).all()
    return dict(m=m,sd=sd,mean=mean,scale=scale,loss=np.array(history),steps=t,**{f'w{i}':w for i,w in enumerate(p)})
def score(z,x):
    w=[z[f'w{i}'] for i in range(6)]
    a=np.tanh((x-z['m'])/z['sd']@w[0]+w[1])
    v=np.tanh(a@w[2]+w[3])
    return ((v@w[4]+w[5])[...,0]*z['scale']+z['mean'])
def candidate_data(obs,pred):
    n,c=pred.shape
    total=rawtotal(obs)
    leader=total.argmax(1);idx=np.arange(n)
    strict=total<total[idx,leader,None]
    pair=obs[...,0].sum(-1).mean(2)/20
    diff=pair-pair[idx,leader,None,:]
    upper=pred[idx,leader,None]+np.zeros_like(pred)
    gates=np.stack([upper,pred,pred-upper,abs(pred-upper),diff.mean(2),diff.std(2),(diff>0).mean(2)],-1)
    return leader,strict,gates
def offer(obs,net,gate):
    pre=score(net,features(obs))
    leader,strict,x=candidate_data(obs,pre)
    ix=np.arange(len(pre))
    def pick(value):
        return np.where(strict.any(1),np.where(strict,value,-np.inf).argmax(1),leader)
    challenger=pick(pre);runner=pick(rawtotal(obs))
    expected=score(gate,x[ix,challenger])
    ask=(expected>COST)&strict.any(1)
    immediate=np.where(pre[ix,challenger]>pre[ix,leader],challenger,leader)
    return dict(pred=pre,lead=leader,strict=strict,chall=challenger,runner=runner,gain=expected,ask=ask,immediate=immediate)
