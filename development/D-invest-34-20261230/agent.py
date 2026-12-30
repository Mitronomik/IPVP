"""Recurrent actor-critic with bandit feedback. No sensor identity targets."""
from sim import *
import sys
SHAPES=[(20,24),(24,),(20,12),(12,),(12,5),(5,)]
def init(seed):
    r=rng(2,seed);w=[]
    for shape in SHAPES:
        if len(shape)==1:w.append(np.zeros(shape));continue
        s=np.sqrt(6/sum(shape));w.append(r.uniform(-s,s,shape))
    return w
def flat(w):return np.concatenate([v.ravel() for v in w])
def restore(y):
    return [v.reshape(i) for v,i in zip(np.split(y,np.cumsum([np.prod(i) for i in SHAPES])[:-1]),SHAPES)]
def step(w,x,h):
    u,b,v,c,o,d=w
    xh=np.concatenate([x,h],-1)
    zr=1/(1+np.exp(-(xh@u+b)))
    z=zr[:,:12];r=zr[:,12:]
    xr=np.concatenate([x,h*r],-1)
    cand=np.tanh(xr@v+c)
    new=h+z*(cand-h)
    y=new@o+d
    return new,y,(h,xh,z,r,xr,cand,new)
def obs(p):
    x=np.zeros((*p.shape,8))
    x[:,:,0]=2*p-1
    x[1:,:,5]=x[:-1,:,0]
    return x
def feedback(x,t,idx,a,m,pay):
    if t+1==len(x):return
    x[t+1,idx,1+a]=1.
    x[t+1,:,6]=2*m-1
    x[t+1,:,7]=pay/40.
def bptt(w,hist,go):
    gs=[np.zeros_like(v) for v in w];dh=0.
    for (old,xh,z,r,xr,cand,h),g in zip(hist[::-1],go[::-1]):
        gs[4]+=h.T@g;gs[5]+=g.sum(0)
        dh=dh+g@w[4].T
        dc=dh*z*(1-cand*cand)
        gs[2]+=xr.T@dc;gs[3]+=dc.sum(0)
        dr=dc@w[2][8:].T
        dg=np.concatenate([dh*(cand-old)*z*(1-z),dr*old*r*(1-r)],1)
        gs[0]+=xh.T@dg;gs[1]+=dg.sum(0)
        dh=dh*(1-z)+dr*r+dg@w[0][8:].T
    return flat(gs)
def probs(y):
    z=y[...,:4];v=np.exp(z-z.max(-1,keepdims=True))
    return v/v.sum(-1,keepdims=True)
def objective(y,act,adv,ret):
    p=probs(y);lp=np.log(p)
    ent=-(lp*p).sum(-1)
    hot=np.eye(4)[act]
    pg=-(lp*hot).sum(-1)*adv
    v=y[...,4]-ret
    loss=pg+.25*v*v-.02*ent
    g=np.empty_like(y)
    g[...,4]=.5*v
    g[...,:4]=(p-hot)*adv[...,None]+.02*p*(lp+ent[...,None])
    return np.array([loss.mean(),pg.mean(),(v*v).mean(),ent.mean()]),g/act.size
def gradcheck():
    x=np.sin(np.arange(96.)).reshape(4,3,8)
    def path(w):
        h=np.zeros((3,12));hist=[];out=[]
        for t in x:
            h,y,s=step(w,t,h);hist.append(s);out.append(y)
        return np.array(out),hist
    w=init(11);v=flat(w)
    y,hist=path(w)
    ret=np.cos(x[...,0]);adv=ret-y[...,4];act=np.arange(12).reshape(4,3)%4
    fun=lambda v:objective(path(restore(v))[0],act,adv,ret)[0][0]
    numeric=np.array([(fun(v+dv)-fun(v-dv))/(2e-5) for dv in np.eye(len(v))*1e-5])
    err=max(abs(numeric-bptt(w,hist,objective(y,act,adv,ret)[1])))
    print(len(v),'derivatives max absolute error',err,flush=True)
    assert err<1e-8
def rollout(w,world,r):
    p,m,pay,_,_=world;x=obs(p);n=p.shape[1];idx=np.arange(n)
    h=np.zeros((n,12));hist=[];out=[];u=r.random(p.shape)
    acts=np.empty_like(p);rew=np.empty_like(p);msg=np.empty_like(p)
    for t in range(T):
        h,y,z=step(w,x[t],h);hist.append(z);out.append(y)
        a=(u[t,:,None]>probs(y).cumsum(-1)[:,:3]).sum(-1)
        acts[t]=a;rew[t]=pay[t,idx,a];msg[t]=m[t,idx,a]
        feedback(x,t,idx,a,msg[t],rew[t])
    ret=rew/40.-.7
    for t in range(T-2,-1,-1):ret[t]+=.92*ret[t+1]
    y=np.array(out)
    loss,g=objective(y,acts,ret-y[...,4],ret)
    return bptt(w,hist,g),loss,token(acts,msg,rew),rew.mean()/10
def fit(seed):
    eligible=read('train_pool')['eligible']
    r=rng(3,seed);v=flat(init(seed));mom=0;var=0;stats=[];log=[];path=[v.copy()]
    for j in range(1,481):
        g,cost,z,ret=rollout(restore(v),env(tape(j,eligible)),r)
        norm=np.linalg.norm(g);g/=max(1.,norm)
        mom=.9*mom+.1*g;var=.999*var+.001*g*g
        v-=.003*(mom/(1-.9**j))/(np.sqrt(var/(1-.999**j))+1e-8)
        stats.append([*cost,norm,ret]);log.append(z)
        assert np.isfinite(v).all()
        if j%20==0:path.append(v.copy())
        if j%120==0:
            save('log%d_%d'%(seed,j),selected=np.stack(log));log=[]
            print(j,seed,np.mean(stats[-120:],axis=0),flush=True)
    save('fit%d'%seed,path=np.array(path),stats=np.array(stats))
if __name__=='__main__':
    if len(sys.argv)==1:gradcheck()
    else:fit(int(sys.argv[1]))
