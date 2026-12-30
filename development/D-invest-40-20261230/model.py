"""D40. D39 equations with one partial stop-gradient."""
from pathlib import Path
import numpy as np
import itertools,hashlib,csv
LEARN=('Free','FreeCut','Read','ReadCut')
ARMS=(*LEARN,'Key')
SEEDS=(11,23,37,41,53)
BLOCKS=range(2501,2513)
PERM=np.array(list(itertools.permutations(range(3))),dtype='i1')
LEX=('old','novel')
TAGS=np.array([v for v in itertools.product((-1,1),repeat=4) if np.prod(v)==1],float)
PAIRS=np.array([(u,v) for u in TAGS for v in TAGS if u@v==0])
assert PAIRS.shape==(48,2,4)
def rng39(stream,k):return np.random.default_rng([2026123039,stream,k])
def codes(stream,k,n):
    r=rng39(stream,k)
    return r.integers(48,size=n),r.integers(2,size=n)
def tags(ids,lex):
    return PAIRS[ids]*np.array([-1 if lex=='novel' else 1,1,1,1])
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

def shapes(a):
    if a=='GRU':return [(33,18),(18,),(33,9),(9,),(9,4),(4,)]
    if a=='Flat':return [(24,33),(33,),(33,4),(4,)]
    return [(6,85),(85,),(85,4),(4,)]+([(4,4)] if a in LEARN else [])
def init(a,seed):
    r=rng39(1,seed);w=[]
    for shape in shapes(a):
        if len(shape)==1 or shape==(4,4):w.append(np.zeros(shape));continue
        s=np.sqrt(6/sum(shape));w.append(r.uniform(-s,s,shape))
    return w
def flat(w):return np.concatenate([v.ravel() for v in w])
def restore(a,y):
    return [v.reshape(i) for v,i in zip(np.split(y,np.cumsum([np.prod(i) for i in shapes(a)])[:-1]),shapes(a))]
def step(w,x,h):
    u,b,v,c,o,d=w
    xh=np.concatenate([x,h],-1)
    zr=1/(1+np.exp(-(xh@u+b)))
    z=zr[:,:9];r=zr[:,9:]
    xr=np.concatenate([x,h*r],-1)
    cand=np.tanh(xr@v+c)
    new=h+z*(cand-h)
    y=new@o+d
    return new,y,(h,xh,z,r,xr,cand,new)
def random38(stream,k):
    return np.random.default_rng([2026123038,stream,k])
def bptt(w,hist,go):
    gs=[np.zeros_like(v) for v in w];dh=0.
    for (old,xh,z,r,xr,cand,h),g in zip(hist[::-1],go[::-1]):
        gs[4]+=h.T@g;gs[5]+=g.sum(0)
        dh=dh+g@w[4].T
        dc=dh*z*(1-cand*cand)
        gs[2]+=xr.T@dc;gs[3]+=dc.sum(0)
        dr=dc@w[2][24:].T
        dg=np.concatenate([dh*(cand-old)*z*(1-z),dr*old*r*(1-r)],1)
        gs[0]+=xh.T@dg;gs[1]+=dg.sum(0)
        dh=dh*(1-z)+dr*r+dg@w[0][24:].T
    return flat(gs)
def probs(y):
    z=y[...,:3];v=np.exp(z-z.max(-1,keepdims=True))
    return v/v.sum(-1,keepdims=True)
def objective(y,act,adv,ret,mask):
    p=probs(y);lp=np.log(p)
    ent=-(lp*p).sum(-1)
    hot=np.eye(3)[act]
    pg=-(lp*hot).sum(-1)*adv
    v=y[...,3]-ret
    loss=pg+.25*v*v-.02*ent
    g=np.empty_like(y)
    g[...,3]=.5*v
    g[...,:3]=(p-hot)*adv[...,None]+.02*p*(lp+ent[...,None])
    return np.array([z[mask].mean() for z in (loss,pg,v*v,ent)]),g*mask[...,None]/mask.sum()
def world(j,condition):
    r=random38(3,j);n=128
    k,b,route,q=r.integers(3,size=(4,n),dtype='i1')
    coin=r.integers(2,size=(12,n,3),dtype='i1')
    abc=PERM[r.integers(6,size=64)]
    err=r.integers(2,size=(64,3))
    offset=r.integers(6,size=64)
    forced=np.full((12,n),-1,dtype='i1')
    if condition!='Free':
        forced[:6,:64]=np.tile(abc.T,(2,1))
        forced[6:8,:64]=q[:64]
    if condition=='Conflict':
        b[:64]=(q[:64]+np.maximum(offset-3,0))%3
        i=np.arange(64)
        for t in range(6):
            a=forced[t,:64]
            coin[t,i,a]=(err[i,a]!=t//3)
        coin[6:8,i,q[:64]]=1
    t=np.arange(12)[:,None]
    is_a=(t<6)|(route==0)|((t>=9)&(route==2))
    live=np.where(is_a,k,b)
    rewards=np.where(live[...,None]==np.arange(3),1,2*coin-1).astype('i1')
    return is_a,live,rewards,forced,route
def store(mem,slot,act,rew):
    i=np.arange(len(act))
    mem[i,slot,act]+=(rew==1)
    bad=rew<0
    mem[i[bad],slot[bad],3+act[bad]]=1
def forward(a,w,mem,keys,query,h,mode='own'):
    if a in ('GRU','Flat'):
        x=np.column_stack([mem.reshape(len(mem),12),keys.reshape(len(keys),8),query])
        if a=='GRU':
            h,y,s=step(w,x,h)
            return h,y,s,None
        info=None;alpha=None
    else:
        if mode=='swap':mem,keys=mem[:,::-1],keys[:,::-1]
        if mode=='false':keys=keys[:,::-1]
        delta=keys[:,0]-keys[:,1]
        if a=='Mix' or mode=='mix':alpha=np.full(len(mem),.5)
        elif a=='Key' or mode=='key':alpha=(query==keys[:,0]).all(1).astype(float)
        else:alpha=1/(1+np.exp(-((query@w[4])*delta).sum(1)))
        x=alpha[:,None]*mem[:,0]+(1-alpha[:,None])*mem[:,1]
        info=(query,delta,mem[:,0]-mem[:,1],alpha)
    hid=np.tanh(x@w[0]+w[1])
    return h,hid@w[2]+w[3],(x,hid,info),alpha
def backward(a,w,hist,g):
    if a=='GRU':return bptt(w,hist,g)
    inp,hid,info=zip(*hist);x=np.vstack(inp);r=np.vstack(hid)
    go=g.reshape(-1,4);dh=(go@w[2].T)*(1-r*r)
    out=[x.T@dh,dh.sum(0),r.T@go,go.sum(0)]
    if a in LEARN:
        q,d,v,al=map(np.concatenate,zip(*info))
        # Only the adjoint to W changes. The other gradients are already stored.
        if a.endswith('Cut'):
            actor_go=go.copy()
            actor_go[:,3]=0.
            dh=(actor_go@w[2].T)*(1-r*r)
        dz=((dh@w[0].T)*v).sum(1)*al*(1-al)
        out.append(q.T@(d*dz[:,None]))
    return flat(out)
def rollout(w,a,j,r):
    is_a,live,pay,forced,_=world(j,'Free' if a.startswith('Free') else 'Conflict')
    ids,first=codes(3,j,128);keys=tags(ids,'old')
    mem=np.zeros((128,2,6));h=np.zeros((128,9));ix=np.arange(128)
    u=r.random(live.shape);acts=np.empty_like(live);rew=np.empty_like(live)
    hist=[];out=[]
    for t in range(12):
        slot=np.where(is_a[t],first,1-first)
        h,y,z,_=forward(a,w,mem,keys,keys[ix,slot],h)
        hist.append(z);out.append(y)
        draw=(u[t,:,None]>probs(y).cumsum(-1)[:,:2]).sum(-1)
        act=np.where(forced[t]>=0,forced[t],draw)
        acts[t]=act;rew[t]=pay[t,ix,act]
        store(mem,slot,act,rew[t])
    ret=rew.astype(float)
    for t in range(10,-1,-1):ret[t]+=.92*ret[t+1]
    y=np.array(out)
    loss,g=objective(y,acts,ret-y[...,3],ret,forced<0)
    return backward(a,w,hist,g),loss,acts+4*(rew<0).astype('i1'),rew.mean(),(acts==live).mean()
def fit(a,seed):
    r=rng(2,seed);v=flat(init(a,seed));mom=0;var=0;stats=[];log=[];path=[v.copy()]
    for j in range(1,481):
        g,cost,z,ret,hit=rollout(restore(a,v),a,j,r)
        norm=np.linalg.norm(g);g/=max(1.,norm)
        mom=.9*mom+.1*g;var=.999*var+.001*g*g
        v-=.003*(mom/(1-.9**j))/(np.sqrt(var/(1-.999**j))+1e-8)
        stats.append([*cost,norm,ret,hit]);log.append(z)
        assert np.isfinite(v).all()
        if j%20==0:path.append(v.copy())
        if j%120==0:print(j,a,seed,np.mean(stats[-120:],axis=0),flush=True)
    save('fit%s%d'%(a,seed),path=np.array(path),stats=np.array(stats),selected=np.array(log))
def test():
    mem=np.sin(np.arange(4*3*12.)).reshape(4,3,2,6)
    keys=PAIRS[[3,12,25]]
    for a in ARMS:
        def path(v):
            w=restore(a,v);h=np.zeros((3,9));hist=[];out=[]
            for t in range(4):
                h,y,z,_=forward(a,w,mem[t],keys,keys[:,t%2],h)
                hist.append(z);out.append(y)
            return np.array(out),hist
        v=flat(init(a,11))
        if a in LEARN:v[-16:]=np.arange(16)/50
        y,hist=path(v);ret=np.cos(mem[...,0,0]);adv=ret-y[...,3];act=np.arange(12).reshape(4,3)%3
        mask=np.ones_like(act,bool);mask[:3,:2]=False
        def fun(vv):
            yy=path(vv)[0]
            if a.endswith('Cut') and not np.array_equal(vv[-16:],v[-16:]):
                yy[...,3]=y[...,3]
            return objective(yy,act,adv,ret,mask)[0][0]
        numeric=np.array([(fun(v+dv)-fun(v-dv))/(2e-5) for dv in np.eye(len(v))*1e-5])
        err=max(abs(numeric-backward(a,restore(a,v),hist,objective(y,act,adv,ret,mask)[1])))
        print(a,len(v),err)
        assert err<1e-8
    for a in ('Read','Free'):
        for seed in SEEDS:
            w=init(a,seed)
            full=rollout(w,a,1,rng(2,seed))
            cut=rollout(w,a+'Cut',1,rng(2,seed))
            for u,v in zip(full[1:],cut[1:]):assert np.array_equal(u,v)
            assert np.array_equal(full[0][:-16],cut[0][:-16])
            assert not np.array_equal(full[0][-16:],cut[0][-16:])
            print('identical outputs and 939 common derivatives',a,seed)
    for j in range(1,481):
        ids,first=codes(3,j,128);p=tags(ids,'old')
        assert ((p[:,0]*p[:,1]).sum(1)==0).all()
        assert (np.prod(tags(ids,'novel'),axis=2)==-1).all()
    m=np.zeros((3,2,6))
    for _ in range(2):store(m,np.array([1,0,1]),np.array([2,0,1]),np.array([-1,1,-1]))
    assert m[0,1,5]==m[2,1,4]==1 and m[1,0,0]==2 and m.sum()==4
    print('gradient, address and storage checks OK')
if __name__=='__main__':
    import sys
    if len(sys.argv)==1:test()
    else:
        for a in LEARN:fit(a,int(sys.argv[1]))
