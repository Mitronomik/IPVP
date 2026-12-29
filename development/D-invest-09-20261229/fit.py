from neural import *
def logdata(g,n):
    start=g.integers(0,4,n)
    start[g.random(n)<.15]=-1
    r=g.random(n)
    end=np.where((start==-1)|(r>=.9),-1,np.where(r<.5,start,(start+g.integers(1,4,n))%4))
    when=g.integers(4,10,n)
    active=np.where(np.arange(1,13)<when[:,None],start[:,None],end[:,None])
    phase=g.integers(0,4,(n,12))
    for k in range(1,12):
        hold=g.random(n)<.5
        phase[hold,k]=phase[hold,k-1]
    good=g.random((n,12))<np.where(phase==active,.8,.03)
    a=g.binomial(64,.2,(n,12))
    b=g.binomial(64,np.where(good,.03,.37))
    return dict(start=start,end=end,when=when,active=active,phase=phase,good=good,a=a,b=b)
def features(d):
    v=obs(d['phase'],d['a']-d['b'])
    x=np.zeros((*v.shape[:2],6,5))
    for j in range(1,7):x[:,j:,j-1]=v[:,:-j]
    return x.reshape(-1,30)
def fit(s):
    g=gen(s,0)
    d=logdata(g,32768)
    save('log'+str(s),**d)
    x=features(d)
    y=(d['a']>d['b']).ravel()
    phase=d['phase'].ravel()
    w=init(g)
    rec={'initial'+str(i):p.copy() for i,p in enumerate(w)}
    m=[p*0 for p in w];v=[p*0 for p in w]
    curve=[]
    for epoch in range(8):
        for batch in g.permutation(len(y)).reshape(-1,256):
            obj,gr=loss(x[batch],w,phase[batch],y[batch])
            norm=step(w,m,v,gr,len(curve)+1)
            curve.append((epoch+1,obj,norm))
        print(s,epoch+1,np.mean(np.array(curve)[-1536:,1]),flush=True)
    assert np.isfinite(curve).all() and len(curve)==12288
    save(f'net{s}',curve=curve,**rec,**{'final'+str(i):p for i,p in enumerate(w)})
if __name__=='__main__':
    for s,_ in PAIRS:fit(s)
