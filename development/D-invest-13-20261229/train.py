from model import *
def generate(g,n):
    state=g.random(n)<.5
    size=g.integers(0,17,n)
    k=g.binomial(8,np.where(state,.7,.5)[:,None],(n,16))
    k[np.arange(16)>=size[:,None]]=-1
    i,j=g.integers(0,4,(2,n))
    d=np.where(g.random(n)<.30,0,g.integers(1,65,n))
    flip=(g.random((n,64))<H[i,None]) & (np.arange(64)<d[:,None])
    final=state^(flip.sum(1)%2==1)
    probe=g.binomial(8,np.where(final,.7,.5))
    return dict(state=state,k=k.astype('i1'),i=i.astype('i1'),j=j.astype('i1'),d=d.astype('i1'),
                flips=np.packbits(flip,axis=1),final=final,probe=probe.astype('i1'),y=probe/4.-1-C[j])
def run(s):
    g=gen(s)
    a=generate(g,262144)
    for i in range(2):
        save(f'train{s}_{i}',**{key:z[i*131072:(i+1)*131072] for key,z in a.items()})
    x=design(a['k'],a['d'],H[a['i']],C[a['j']])
    y=a['y']
    w=init(g)
    rec={'initial'+str(i):p.copy() for i,p in enumerate(w)}
    m=[p*0 for p in w];v=[p*0 for p in w]
    curve=[]
    for epoch in range(10):
        for ix in g.permutation(len(y)).reshape(-1,512):
            obj,gr=loss(x[ix],y[ix],w)
            norm=step(w,m,v,gr,len(curve)+1)
            curve.append((epoch+1,obj,norm))
        print(s,epoch+1,float(np.mean(np.array(curve)[-512:,1])),flush=True)
    assert np.isfinite(curve).all() and len(curve)==5120
    save(f'net{s}',curve=curve,**rec,**{'final'+str(i):p for i,p in enumerate(w)})
if __name__=='__main__':
    for s in SEEDS:run(s)
