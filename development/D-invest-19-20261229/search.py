"""D19. Observed payoffs only."""
from operators17 import draw,breed,choose,compile_net,check
from common import *
SEEDS=range(421,433)
METHODS='SMX'
def stream(s,k):return np.random.default_rng([2026122919,s,k])
def maps(g,n):
    t=np.r_[np.full(4*n//5,H),g.integers(16,97,n//5)]
    return t,trials(g.random((n,H,8)),t)
def play(p,k,genes=None):
    z=lut(p)
    if genes is not None:check(z,genes)
    worlds=np.tile(k,(2,1))
    ch=np.repeat([0,1],len(k))
    acts=rollout(z,worlds,ch,ch==0)
    money=units(acts,worlds).astype('i2')
    counts=acts.reshape(len(p),2,len(k),H).sum((2,3))
    rank=np.argsort(-money.sum(1),kind='stable')
    limits=np.array([0,1,4,8,16,32,64,128])*len(k)
    bins=np.searchsorted(limits,counts)
    # First hit at each fixed memory. 129 denotes no scheduled purchase.
    hits=z>0
    gaps=np.where(hits.any(3),hits.argmax(3)+1,H+1).astype('u1')
    return dict(params=p,reward=money,actions=np.packbits(acts,axis=-1),rank=rank.astype('u1'),
                gaps=gaps,bins=bins.astype('u1'))
from itertools import combinations
def step(x,k,parent,other,mask,place):
    y=play(np.stack([compile_net(z) for z in x]),k,x)
    y.update(genes=x.astype('u1'),parent=parent,other=other,mask=mask,place=place)
    return y
def fields():
    return (np.full(64,-1,'i2'),np.full(64,-1,'i2'),np.zeros((64,7),bool),np.full(64,-1,'i2'))
def warm(s,worlds):
    g=stream(s,3);hist=[]
    for n in range(5):
        par,other,mask,col=fields()
        if n==0:x=draw(g,64)
        else:
            elite=hist[-1]['rank'][:8]
            par[:8]=elite;par[8:56]=g.choice(elite,48)
            x=np.vstack([x[par[:56]],draw(g,8)])
            col[8:56]=g.integers(7,size=48)
            x[np.arange(8,56),col[8:56]]=draw(g,48)[np.arange(48),col[8:56]]
        hist.append(step(x,worlds[n],par,other,mask,col))
    return hist
def leaders(prev,a,n):
    if n==5 or a=='S':return [int(prev['rank'][0])]*(1 if a=='S' else 4)
    size=16 if a=='M' else 12
    return [next(int(i) for i in prev['rank'] if i//size==h) for h in range(4)]
def after(hist,a,n,k,g,c):
    par,other,mask,col=fields()
    previous=hist[-1]
    lead=leaders(previous,a,n)
    size={'S':64,'M':16,'X':12}[a]
    change=g.integers(7,size=63);values=draw(g,63)
    x=np.empty((64,7),int)
    for h,idx in enumerate(lead):
        pos=h*size
        ix=np.arange(pos+1,pos+size)
        par[pos:pos+size]=idx
        x[pos:pos+size]=previous['genes'][idx]
        move=15*h+np.arange(size-1)
        col[ix]=change[move]
        x[ix,col[ix]]=values[move,col[ix]]
    if a=='X':
        pairs=np.array(list(combinations(range(4),2)))
        q=c.permutation(pairs)
        rows=c.permutation(np.vstack([q,q,q[:4]]))
        par[48:]=np.array(lead)[rows[:,0]]
        other[48:]=np.array(lead)[rows[:,1]]
        mask[48:]=c.random((16,7))<.5
        x[48:]=np.where(mask[48:],previous['genes'][par[48:]],previous['genes'][other[48:]])
    return step(x,k,par,other,mask,col)
def run(s):
    g=stream(s,1)
    ts,worlds=map(np.stack,zip(*(maps(g,80) for _ in range(15))))
    vt,valid=maps(stream(s,2),320)
    save('world'+str(s),tau=ts,k=worlds,vt=vt,valid=valid)
    base=warm(s,worlds)
    for a in METHODS:
        hist=base.copy();g=stream(s,4);c=stream(s,5)
        for n in range(5,15):
            hist.append(after(hist,a,n,worlds[n],g,c))
        p=np.stack([np.zeros(65)]+[v['params'][v['rank'][0]] for v in hist])
        cup=play(p,valid);best=int(cup['rank'][0])
        assert all(np.array_equal(v['gaps'][v['rank'][0]],cup['gaps'][i+1]) for i,v in enumerate(hist))
        assert not cup['actions'][0].any()
        arrays={key:np.stack([v[key] for v in hist]) for key in hist[0]}
        save(a+str(s),**arrays,**{'cup_'+key:v for key,v in cup.items()},selected=best,final=p[best])
    print(s,'three finalists frozen',flush=True)
if __name__=='__main__':
    for s in SEEDS:run(s)
