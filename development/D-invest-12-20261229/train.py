from model import *
def generate(g,n):
    flips=g.random((n,33))<.04
    flips[:,0]=g.random(n)<.5
    state=np.cumsum(flips,axis=1)%2
    k=g.binomial(8,np.where(state,.7,.5)).astype(np.int8)
    kind=g.integers(0,4,n)
    mask=np.zeros((n,32),bool)
    rev=np.arange(31,-1,-1)
    for i in range(4):
        idx=kind==i
        size=idx.sum()
        if i==0:mask[idx]=rev<g.integers(0,33,(size,1))
        if i==1:mask[idx]=g.random((size,32))<g.uniform(.1,1.,(size,1))
        if i>=2:
            tail=g.integers(0,17,(size,1))
            keep=rev>=tail
            if i==2:keep&=rev<tail+g.integers(1,33-tail)
            else:keep&=g.random((size,32))<.5
            mask[idx]=keep
    return dict(state=state.astype(bool),k=k,kind=kind.astype('i1'),mask=mask)
def run(s):
    g=gen(s)
    d=generate(g,131072)
    save('train'+str(s),**d)
    x=memory(np.where(d['mask'],d['k'][:,:32],-1))
    y=d['k'][:,32]/8.
    w=init(g)
    rec={'initial'+str(i):p.copy() for i,p in enumerate(w)}
    m=[p*0 for p in w];v=[p*0 for p in w]
    curve=[]
    for epoch in range(10):
        for ix in g.permutation(len(y)).reshape(-1,256):
            obj,gr=loss(x[ix],y[ix],w)
            norm=step(w,m,v,gr,len(curve)+1)
            curve.append((epoch+1,obj,norm))
        print(s,epoch+1,float(np.mean(np.array(curve)[-512:,1])),flush=True)
    assert np.isfinite(curve).all() and len(curve)==5120
    save(f'net{s}',curve=curve,**rec,**{'final'+str(i):p for i,p in enumerate(w)})
if __name__=='__main__':
    for s in SEEDS:run(s)
