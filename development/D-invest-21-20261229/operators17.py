"""D-invest-17. Search receives only paid outcomes through returns, and in C action bins."""
from common import *
S=(359,373,389)
ARMS='ABC'
def rng(s,k):return np.random.default_rng([2026122917,s,k])
def draw(g,n):
    x=g.integers(1,34,(n,7))
    x[:,:3]=np.where(g.random((n,3))<.25,34,x[:,:3])
    x[:,3]=g.integers(5,size=n)
    x[:,4]=g.integers(34,size=n)
    x[:,5:]=g.choice([1,2,4,8,12,16,24,32,33,34],(n,2))
    return x
def breed(g,elite):
    mutants=elite[g.integers(8,size=32)].copy()
    idx=np.arange(32),g.integers(7,size=32)
    mutants[idx]=draw(g,32)[idx]
    a,b=elite[g.integers(8,size=(2,16))]
    return np.vstack([elite,mutants,np.where(g.random((16,7))<.5,a,b),draw(g,8)])
def compile_net(x):
    first,sealed,one,r,cut,lo,hi=map(int,x)
    w=np.zeros((6,8));b=np.zeros(8)
    d=1 if hi<=lo else -1
    w[1,0]=4*r*d;w[3,0]=4*(4-r)*d;b[0]=(16.5-cut)*d
    for j,gap in enumerate([min(lo,hi),max(lo,hi),first,one,sealed],1):
        w[4,j]=32;b[j]=1.5-gap
    for j,(new,old) in enumerate([(1,1)]*3+[(0,None),(1,0),(None,None)]):
        w[5,j]=-32 if j==5 else 32
        b[j]-=32
        for i,v in [(0,new),(2,old)]:
            if v is not None:
                w[i,j]=64 if v else -64
                b[j]-=64*v
    return np.r_[16*w.ravel(),16*b,[.5,.5,1,1,1,1,0,0],3.5]
def check(logits,genes):
    ch,i,j,a=np.indices((2,10,10,33))
    for z,(first,closed,one,r,c,lo,hi) in zip(logits,genes,strict=True):
        gap=np.where(ch,closed,np.where(i==9,first,np.where(j==9,one,np.where(r*i+(4-r)*j>=c,hi,lo))))
        assert np.array_equal((a+1>=gap).reshape(2,100,33),z>0)
def choose(rank,bins):
    selected=list(rank[:4]);seen=set(map(tuple,bins[selected]))
    for i in rank[4:]:
        key=tuple(bins[i])
        if key not in seen:
            selected.append(i);seen.add(key)
            if len(selected)==8:break
    return np.array((selected+[i for i in rank if i not in selected])[:8])
def run(arm,s,worlds):
    g=rng(s,3 if arm=='B' else 2)
    mu=np.zeros(65);sd=np.full(65,.65)
    chan=np.repeat([0,1],80)
    for n,k in enumerate(worlds):
        if n%4==0:data=[]
        extra={}
        if arm=='B':
            x=draw(g,64) if n==0 else breed(g,x[elite])
            p=np.stack(list(map(compile_net,x)))
            extra.update(genes=x)
        else:
            p=g.normal(mu,sd,(64,65))
            extra.update(before=mu,sd=sd)
        z=lut(p)
        if arm=='B':check(z,x)
        both=np.tile(k,(2,1))
        actions=rollout(z,both,chan,chan==0)
        pay=units(actions,both)
        rank=np.argsort(-pay.sum(1),kind='stable')
        counts=actions.reshape(64,2,80,H).sum((2,3))
        bins=np.searchsorted(np.array([0,1,4,8,16,32,64,128])*80,counts)
        elite=choose(rank,bins) if arm=='C' else rank[:8]
        if n==0:initial=p[rank[0]].copy()
        data.append(dict(params=p,actions=np.packbits(actions,axis=2),reward20=pay,rank=rank,
                    counts=counts,bins=bins,elite=elite,**extra))
        if arm!='B':
            mu=.4*mu+.6*p[elite].mean(0)
            sd=np.maximum(.04,.4*sd+.6*p[elite].std(0))
        if n%4==3:
            save(f'learn{arm}{s}_{n//4}',**{key:np.stack([z[key] for z in data]) for key in data[0]})
    extra=dict(genes=x[rank[0]]) if arm=='B' else dict(mean=mu,sd=sd)
    save(f'final{arm}{s}',params=p[rank[0]],initial=initial,logits=z[rank[0]],**extra)
    print(arm,s,'16 x 64 complete',flush=True)
if __name__=='__main__':
    for s in S:
        g=rng(s,1);ts=[];worlds=[]
        for _ in range(16):
            tau=np.r_[np.full(64,H),g.integers(16,97,16)]
            ts.append(tau);worlds.append(trials(g.random((80,H,8)),tau))
        save(f'data{s}',tau=ts,k=worlds)
        for arm in ARMS:run(arm,s,worlds)
