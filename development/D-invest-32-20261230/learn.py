"""Hand-differentiated GRU. Only observed action returns supervise the readout."""
from world import *
H=12
def params(seed):
    r=rng(seed,2);w=[]
    for i,j in [(4+H,2*H),(4+H,H),(H,2)]:
        a=np.sqrt(6/(i+j));w.extend([r.uniform(-a,a,(i,j)),np.zeros(j)])
    return w
def pack(w):return np.concatenate([a.ravel() for a in w])
def unpack(z):
    shapes=[i.shape for i in params(0)]
    return [v.reshape(i) for v,i in zip(np.split(z,np.cumsum([np.prod(i) for i in shapes])[:-1]),shapes)]
def forward(w,x,cache=False):
    u,b,v,c,p,d=w;hist=[];h=np.zeros((len(x),H))
    for j in range(x.shape[1]):
        t=x[:,j]
        xh=np.concatenate((t,h),1)
        gates=1/(1+np.exp(-(xh@u+b)))
        z,r=gates[:,:H],gates[:,H:]
        xr=np.concatenate((t,h*r),1)
        cand=np.tanh(xr@v+c)
        if cache:hist.append((h,xh,z,r,xr,cand))
        h=h+z*(cand-h)
    return h@p+d,h,hist
def deriv(w,x,a,y):
    pred,h,hist=forward(w,x,True)
    sel=np.arange(len(a)),a
    diff=pred[sel]-y
    g=np.zeros_like(pred);g[sel]=diff/len(a)
    out=[np.zeros_like(i) for i in w[:4]]+[h.T@g,g.sum(0)]
    dh=g@w[4].T
    for old,xh,z,r,xr,cand in reversed(hist):
        dc=dh*z*(1-cand*cand)
        out[2]+=xr.T@dc;out[3]+=dc.sum(0)
        drh=dc@w[2][4:].T
        dg=np.concatenate([dh*(cand-old)*z*(1-z),drh*old*r*(1-r)],1)
        out[0]+=xh.T@dg;out[1]+=dg.sum(0)
        dh=dh*(1-z)+drh*r+dg@w[0][4:].T
    return .5*np.mean(diff**2),out
def dataset():
    data=[]
    for L in (8,12,16):
        u=read('train'+str(L))
        data.append((features(u),u['action'],u['pay2']/8))
    return data
def fit(seed,data):
    w=params(seed);snap=[pack(w)];m=[0]*6;v=[0]*6
    r=rng(seed,3);trace=[];it=0;plans=[]
    for epoch in range(12):
        ids=np.stack([r.permutation(len(u[1])).reshape(-1,256) for u in data])
        seq=r.permutation(3*len(ids[0]));plans.append(seq)
        for k in seq:
            group,batch=divmod(k,len(ids[0]))
            ix=ids[group,batch];x,a,y=data[group];it+=1
            loss,g=deriv(w,x[ix],a[ix],y[ix])
            for i,grad in enumerate(g):
                m[i]=.9*m[i]+.1*grad;v[i]=.999*v[i]+.001*grad**2
                w[i]-=.003*(m[i]/(1-.9**it))/(np.sqrt(v[i]/(1-.999**it))+1e-8)
            trace.append(loss)
        snap.append(pack(w))
    assert np.isfinite(snap).all() and np.isfinite(trace).all()
    save('fit'+str(seed),path=np.stack(snap),loss=np.array(trace).reshape(12,-1),order=np.array(plans))
    print(seed,it,len(snap[0]),np.array(trace).reshape(12,-1).mean(1),flush=True)
def checkgrad(data):
    x,a,y=data[0];w=params(11);v=pack(w);delta=1e-5
    def loss(z):return deriv(unpack(z),x[:21],a[:21],y[:21])[0]
    numeric=np.array([(loss(v+dz)-loss(v-dz))/(2*delta) for dz in np.eye(len(v))*delta])
    err=max(abs(pack(deriv(w,x[:21],a[:21],y[:21])[1])-numeric))
    assert err<1e-8
    print(len(v),'derivatives, max error',err,flush=True)
if __name__=='__main__':
    data=dataset();checkgrad(data)
    for seed in SEEDS:fit(seed,data)
