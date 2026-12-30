"""D37: only previously selected outcomes are inputs. NumPy CPU."""
from pathlib import Path
import hashlib, csv, itertools
import numpy as np
ARMS=('C','M','S','MS')
SEEDS=(11,23,37,41,53)
BLOCKS=range(2201,2213)
PERM=np.array(list(itertools.permutations(range(3))),dtype='i1')
SHAPES=[(24,24),(24,),(24,12),(12,),(12,4),(4,)]
def rng(stream,k):
    return np.random.default_rng([2026123037,stream,k])
def save(name,**d):
    with open(f'raw/{name}.npz','xb') as f:np.savez_compressed(f,**d)
def read(name):
    with np.load(f'raw/{name}.npz') as u:return dict(u)
def write(name,data):
    with open('results/'+name+'.csv','x') as out:
        w=csv.DictWriter(out,fieldnames=data[0]);w.writeheader();w.writerows(data)
def rows(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def check():
    for line in Path('LOCK.sha256').read_text().splitlines():
        sha,file=line.split('  ')
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==sha,file
def init(seed):
    r=rng(1,seed);w=[]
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
def obs(stable,arm,mode='own'):
    x=np.zeros((12,len(stable),12))
    x[6:,:,4]=1
    if 'S' in arm:x[6:,:,11]=np.where(stable,1,-1)*(-1 if mode=='flip' else 1)
    return x
def update(x,t,act,rew,arm,mode='own'):
    if t+1==len(x):return
    ix=np.arange(len(act))
    x[t+1,ix,act]=1
    x[t+1,:,3]=rew
    if 'M' in arm and mode!='erase':
        x[t+1,:,5:11]=x[t,:,5:11]
        fail=rew==-1
        x[t+1,ix[fail],5+3*(t>=6)+act[fail]]=1
def bptt(w,hist,go):
    gs=[np.zeros_like(v) for v in w];dh=0.
    for (old,xh,z,r,xr,cand,h),g in zip(hist[::-1],go[::-1]):
        gs[4]+=h.T@g;gs[5]+=g.sum(0)
        dh=dh+g@w[4].T
        dc=dh*z*(1-cand*cand)
        gs[2]+=xr.T@dc;gs[3]+=dc.sum(0)
        dr=dc@w[2][12:].T
        dg=np.concatenate([dh*(cand-old)*z*(1-z),dr*old*r*(1-r)],1)
        gs[0]+=xh.T@dg;gs[1]+=dg.sum(0)
        dh=dh*(1-z)+dr*r+dg@w[0][12:].T
    return flat(gs)
def probs(y):
    z=y[...,:3];v=np.exp(z-z.max(-1,keepdims=True))
    return v/v.sum(-1,keepdims=True)
def objective(y,act,adv,ret):
    p=probs(y);lp=np.log(p)
    ent=-(lp*p).sum(-1)
    hot=np.eye(3)[act]
    pg=-(lp*hot).sum(-1)*adv
    v=y[...,3]-ret
    loss=pg+.25*v*v-.02*ent
    g=np.empty_like(y)
    g[...,3]=.5*v
    g[...,:3]=(p-hot)*adv[...,None]+.02*p*(lp+ent[...,None])
    return np.array([loss.mean(),pg.mean(),(v*v).mean(),ent.mean()]),g/act.size
def world(j):
    r=rng(3,j);n=128
    start=r.integers(3,size=n,dtype='i1');end=r.integers(3,size=n,dtype='i1')
    stable=r.random(n)<.5
    live=np.where((np.arange(12)[:,None]<6)|stable,start,end)
    coins=r.integers(2,size=(12,n,3),dtype='i1')
    return stable,live,np.where(live[...,None]==np.arange(3),1,2*coins-1).astype('i1')
def rollout(w,arm,env,r):
    stable,live,yield_=env
    x=obs(stable,arm);n=len(stable);ix=np.arange(n)
    h=np.zeros((n,12));hist=[];out=[];u=r.random(live.shape)
    acts=np.empty_like(live);rew=np.empty_like(live)
    for t in range(12):
        h,y,z=step(w,x[t],h);hist.append(z);out.append(y)
        a=(u[t,:,None]>probs(y).cumsum(-1)[:,:2]).sum(-1)
        acts[t]=a;rew[t]=yield_[t,ix,a]
        update(x,t,a,rew[t],arm)
    ret=rew.astype(float)
    for t in range(10,-1,-1):ret[t]+=.92*ret[t+1]
    y=np.array(out)
    loss,g=objective(y,acts,ret-y[...,3],ret)
    return bptt(w,hist,g),loss,acts+4*(rew<0).astype('i1'),rew.mean(),(acts==live).mean()
def fit(arm,seed):
    r=rng(2,seed);v=flat(init(seed));mom=0;var=0;stats=[];log=[];path=[v.copy()]
    for j in range(1,481):
        g,cost,z,ret,hit=rollout(restore(v),arm,world(j),r)
        norm=np.linalg.norm(g);g/=max(1.,norm)
        mom=.9*mom+.1*g;var=.999*var+.001*g*g
        v-=.003*(mom/(1-.9**j))/(np.sqrt(var/(1-.999**j))+1e-8)
        stats.append([*cost,norm,ret,hit]);log.append(z)
        assert np.isfinite(v).all()
        if j%20==0:path.append(v.copy())
        if j%120==0:print(j,arm,seed,np.mean(stats[-120:],axis=0),flush=True)
    save('fit%s%d'%(arm,seed),path=np.array(path),stats=np.array(stats),selected=np.array(log))
def gradcheck():
    x=np.sin(np.arange(144.)).reshape(4,3,12)
    def path(w):
        h=np.zeros((3,12));hist=[];out=[]
        for t in x:
            h,y,s=step(w,t,h);hist.append(s);out.append(y)
        return np.array(out),hist
    w=init(11);v=flat(w)
    y,hist=path(w)
    ret=np.cos(x[...,0]);adv=ret-y[...,3];act=np.arange(12).reshape(4,3)%3
    fun=lambda v:objective(path(restore(v))[0],act,adv,ret)[0][0]
    numeric=np.array([(fun(v+dv)-fun(v-dv))/(2e-5) for dv in np.eye(len(v))*1e-5])
    err=max(abs(numeric-bptt(w,hist,objective(y,act,adv,ret)[1])))
    print(len(v),'derivatives max absolute error',err,flush=True)
    assert err<1e-8
    for arm in ARMS:
        x=obs(np.array([True,False]),arm)
        for t in range(12):
            update(x,t,np.array([t%3,t%3]),np.array([-1 if t in (5,6) else 1,1]),arm)
        assert not x[:6,:,5:].any()
        assert not x[:,1,5:11].any()
        assert x[6,0,7]==int('M' in arm) and x[6,0,8]==0 and x[7,0,8]==int('M' in arm)
        assert (x[6:,:,11]==np.array([1,-1])*int('S' in arm)).all()
    print('input chronology and masking OK')
if __name__=='__main__':
    import sys
    if len(sys.argv)==1:gradcheck()
    else:
        for arm in ARMS:fit(arm,int(sys.argv[1]))
