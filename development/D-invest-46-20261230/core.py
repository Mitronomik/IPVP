"""D41. GRU and A2C adapted from D38 and D40."""
import numpy as np
from pathlib import Path
import itertools,hashlib,csv
SEEDS=(11,23,37,41,53)
ARMS=('Slot','Rel')
BLOCKS=range(2601,2613)
SHAPES=[(16,24),(24,),(16,12),(12,),(12,3),(3,)]
def rng(stream,k):
    return np.random.default_rng([2026123041,stream,k])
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
def bptt(w,hist,go):
    gs=[np.zeros_like(v) for v in w];dh=0.
    for (old,xh,z,r,xr,cand,h),g in zip(hist[::-1],go[::-1]):
        gs[4]+=h.T@g;gs[5]+=g.sum(0)
        dh=dh+g[:,:2]@w[4][:,:2].T
        dc=dh*z*(1-cand*cand)
        gs[2]+=xr.T@dc;gs[3]+=dc.sum(0)
        dr=dc@w[2][4:].T
        dg=np.concatenate([dh*(cand-old)*z*(1-z),dr*old*r*(1-r)],1)
        gs[0]+=xh.T@dg;gs[1]+=dg.sum(0)
        dh=dh*(1-z)+dr*r+dg@w[0][4:].T
    return flat(gs)
def probs(y):
    z=y[...,:2];v=np.exp(z-z.max(-1,keepdims=True))
    return v/v.sum(-1,keepdims=True)
def objective(y,act,adv,ret,mask):
    p=probs(y);lp=np.log(p)
    ent=-(lp*p).sum(-1)
    hot=np.eye(2)[act]
    pg=-(lp*hot).sum(-1)*adv
    v=y[...,2]-ret
    loss=pg+.25*v*v-.02*ent
    g=np.empty_like(y)
    g[...,2]=.5*v
    g[...,:2]=(p-hot)*adv[...,None]+.02*p*(lp+ent[...,None])
    return np.array([z[mask].mean() for z in (loss,pg,v*v,ent)]),g*mask[...,None]/mask.sum()
def tape(stream,k,n):
    r=rng(stream,k);shape=(12,n)
    P=r.integers(2,size=shape,dtype='i1')
    tag=r.integers(48,size=shape,dtype='i1')
    x=r.integers(3,size=shape,dtype='i1')
    y=(x+1+r.integers(2,size=shape,dtype='i1'))%3
    return dict(p=P,ids=tag,x=x,y=y,noise=r.random(shape),coin=r.integers(2,size=shape,dtype='i1'),regime=r.random(n))
def features(arm,p,prev=None):
    v=np.zeros((len(p),4));v[:,0]=2*p-1 if arm=='Slot' else 1
    if prev is not None:
        last,slot,reward=prev
        v[:,1]=2*last-1 if arm=='Slot' else 1
        v[:,2]=2*(slot if arm=='Slot' else slot^last)-1
        v[:,3]=reward
    return v
def environment(z,reliability,blind=False):
    live=z['p']^(z['noise']>=reliability).astype('i1')
    other=z['y'].copy()
    if blind:other[:6]=z['x'][:6]
    source=np.where(live,other,z['x'])
    return live,other,source
def payoff(z,env,reader,t,slot):
    live,other,source=env
    chosen=reader[z['ids'][t],z['x'][t],other[t],slot]
    reward=np.where((chosen==source[t])|(z['coin'][t]==1),1,-1).astype('i1')
    return chosen,reward
def rollout(w,arm,reader,j,r):
    n=128;z=tape(3,j,n);env=environment(z,np.where(z['regime']<.75,.9,.1))
    u=r.random((12,n));h=np.zeros((n,12));hist=[];out=[];acts=[];log=[];prev=None
    for t,p in enumerate(z['p']):
        h,y,info=step(w,features(arm,p,prev),h)
        act=(u[t]>probs(y)[:,0]).astype('i1')
        slot=act if arm=='Slot' else act^p
        chosen,rew=payoff(z,env,reader,t,slot)
        prev=(p,slot,rew)
        hist.append(info);out.append(y);acts.append(act);log.append(slot+2*chosen+8*(rew<0).astype('i1'))
    log=np.array(log);y=np.array(out)
    ret=np.where(log<8,1.,-1.)
    for t in range(10,-1,-1):ret[t]+=.92*ret[t+1]
    stats,g=objective(y,np.array(acts),ret-y[...,2],ret,np.ones_like(log,bool))
    return bptt(w,hist,g),stats,log,(log%2==env[0]).mean()
def fit(arm,seed):
    r=rng(2,seed);v=flat(init(seed));mom=0;var=0;stats=[];log=[];path=[v.copy()]
    reader=read('readers')['id'+str(seed)][0]
    for j in range(1,481):
        g,cost,z,hit=rollout(restore(v),arm,reader,j,r)
        norm=np.linalg.norm(g);g/=max(1.,norm)
        mom=.9*mom+.1*g;var=.999*var+.001*g*g
        v-=.003*(mom/(1-.9**j))/(np.sqrt(var/(1-.999**j))+1e-8)
        stats.append([*cost,norm,2*(z<8).mean()-1,hit]);log.append(z)
        assert np.isfinite(v).all()
        if j%20==0:path.append(v.copy())
        if j%120==0:print(j,arm,seed,np.mean(stats[-120:],axis=0),flush=True)
    save('fit%s%d'%(arm,seed),path=np.array(path),stats=np.array(stats),selected=np.array(log))
def test():
    x=np.sin(np.arange(48.)).reshape(4,3,4)
    def path(v):
        h=np.zeros((3,12));hist=[];out=[]
        for t in x:
            h,y,s=step(restore(v),t,h);hist.append(s);out.append(y)
        return np.array(out),hist
    v=flat(init(11));y,hist=path(v);ret=np.cos(x[...,0]);adv=ret-y[...,2]
    act=np.arange(12).reshape(4,3)%2;mask=np.ones_like(act,bool)
    def fun(vv):
        yy=path(vv)[0]
        if not np.array_equal(vv[:-39],v[:-39]):yy[...,2]=y[...,2]
        return objective(yy,act,adv,ret,mask)[0][0]
    numeric=np.array([(fun(v+dv)-fun(v-dv))/(2e-5) for dv in np.eye(len(v))*1e-5])
    err=max(abs(numeric-bptt(restore(v),hist,objective(y,act,adv,ret,mask)[1])))
    print(len(v),'derivatives max absolute error',err)
    assert err<1e-8
    for arm in ARMS:
        z=tape(3,1,128);rd=read('readers')['id11'][0]
        for rate in (0.,1.):
            e=environment(z,rate,True)
            for t,p in enumerate(z['p']):
                for slot in (p,1-p):
                    chosen,rew=payoff(z,e,rd,t,slot)
                    if t<6 or (slot==e[0][t]).all():assert (rew==1).all()
                    else:assert np.array_equal(rew,2*z['coin'][t]-1)
    print('outcomes, equal-content control OK')
if __name__=='__main__':
    import sys
    if len(sys.argv)==1:test()
    else:
        for a in ARMS:fit(a,int(sys.argv[1]))
