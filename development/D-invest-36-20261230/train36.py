"""First 360 Adam steps with a masked refusal, last 120 with original D35 routine."""
from common import *

def objective(y,act,adv,ret):
    p=base.probs(y[...,:3])
    lp=np.log(p)
    ent=-(lp*p).sum(-1)
    hot=np.eye(3)[act]
    pg=-(lp*hot).sum(-1)*adv
    v=y[...,4]-ret
    loss=pg+.25*v*v-.02*ent
    g=np.zeros_like(y)
    g[...,4]=.5*v
    g[...,:3]=(p-hot)*adv[...,None]+.02*p*(lp+ent[...,None])
    return np.array([loss.mean(),pg.mean(),(v*v).mean(),ent.mean()]),g/act.size

def required(w,world,r):
    p,m,pay,_,_=world;x=base.obs(p);n=p.shape[1];idx=np.arange(n)
    h=np.zeros((n,12));hist=[];out=[];u=r.random(p.shape)
    acts=np.empty_like(p);rew=np.empty_like(p);msg=np.empty_like(p)
    for t in range(T):
        h,y,z=base.step(w,x[t],h);hist.append(z);out.append(y)
        a=(u[t,:,None]>base.probs(y[:,:3]).cumsum(-1)[:,:2]).sum(-1)
        acts[t]=a;rew[t]=pay[t,idx,a];msg[t]=m[t,idx,a]
        base.feedback(x,t,idx,a,msg[t],rew[t])
    ret=rew/40.-.7
    for t in range(T-2,-1,-1):ret[t]+=.92*ret[t+1]
    y=np.array(out)
    loss,g=objective(y,acts,ret-y[...,4],ret)
    return base.bptt(w,hist,g),loss,token(acts,msg,rew),rew.mean()/10

def fit(seed):
    eligible=old('train_pool')['eligible']
    history=prior(seed)
    r=base.rng(3,seed);v=base.flat(base.init(seed));mom=0;var=0;stats=[];log=[];path=[v.copy()]
    assert np.array_equal(v,history['path'][0])
    perms=[]
    for j in range(1,481):
        world,ids=rotated(j,eligible)
        assert np.array_equal(ids,history['permutations'][j-1])
        perms.append(ids)
        rollout=required if j<=360 else base.rollout
        g,cost,z,ret=rollout(base.restore(v),world,r)
        norm=np.linalg.norm(g);g/=max(1.,norm)
        mom=.9*mom+.1*g;var=.999*var+.001*g*g
        v-=.003*(mom/(1-.9**j))/(np.sqrt(var/(1-.999**j))+1e-8)
        if j<=360:
            assert np.all(z%4<3)
            for x,y in zip(base.restore(v)[-2:],base.restore(path[0])[-2:]):
                assert np.array_equal(x[...,3],y[...,3])
        stats.append([*cost,norm,ret]);log.append(z)
        assert np.isfinite(v).all()
        if j%20==0:path.append(v.copy())
        if j%120==0:
            save('log%d_%d'%(seed,j),selected=np.stack(log));log=[]
            print(j,seed,np.mean(stats[-120:],axis=0),flush=True)
    save('fit%d'%seed,path=np.array(path),stats=np.array(stats),permutations=np.stack(perms))

def gradient():
    x=np.sin(np.arange(96.)).reshape(4,3,8)
    def path(v):
        w=base.restore(v);h=np.zeros((3,12));hist=[];out=[]
        for t in x:
            h,y,s=base.step(w,t,h);hist.append(s);out.append(y)
        return np.array(out),hist
    w=base.init(11);v=base.flat(w);y,hist=path(v)
    ret=np.cos(x[...,0]);adv=ret-y[...,4];act=np.arange(12).reshape(4,3)%3
    fun=lambda v:objective(path(v)[0],act,adv,ret)[0][0]
    numeric=np.array([(fun(v+dv)-fun(v-dv))/(2e-5) for dv in np.eye(len(v))*1e-5])
    err=max(abs(numeric-base.bptt(w,hist,objective(y,act,adv,ret)[1])))
    print('required',len(v),'derivatives max absolute error',err)
    assert err<1e-8
    base.gradcheck()

if __name__=='__main__':
    if len(sys.argv)==1:gradient()
    else:fit(int(sys.argv[1]))
