"""Two small chosen-action regressors downstream of the frozen D32 prediction."""
from world import *
def init(r,stage):
    w=[]
    for x,y in [(3,16),(16,16),(16,1+stage)]:
        t=np.sqrt(6/(x+y))
        w.extend([r.uniform(-t,t,(x,y)),np.zeros(y)])
    return w
def flat(w):return np.concatenate([v.ravel() for v in w])
def restore(y,stage):
    shapes=[v.shape for v in init(rng(0,0),stage)]
    return [v.reshape(i) for v,i in zip(np.split(y,np.cumsum([np.prod(i) for i in shapes])[:-1]),shapes)]
def input3(*a):return np.stack(np.broadcast_arrays(*a),-1)
def predict(w,x,cache=False):
    a,b,d,e,f,g=w
    h=np.tanh(x@a+b);k=np.tanh(h@d+e);o=k@f+g
    return (h,k,o) if cache else o
def deriv(w,x,a,y):
    h,k,o=predict(w,x,True)
    sel=(np.arange(len(a)),a)
    err=o[sel]-y
    g=np.zeros_like(o);g[sel]=err/len(a)
    g2=(g@w[4].T)*(1-k*k)
    g1=(g2@w[2].T)*(1-h*h)
    return .5*np.mean(err**2),[x.T@g1,g1.sum(0),h.T@g2,g2.sum(0),k.T@g,g.sum(0)]
def train_input(u,si,stage,dec):
    addr,bit,_=execute(u);ix=np.arange(len(bit))
    c=u['c'][si];q=u['q'];a=u['act'];A=u['actual'];f=u['fee']
    # Unpurchased addresses never enter a model call in the learning trajectory.
    fin=a.copy();take=a==2
    if stage==1:
        x=input3(c,q,addr[A,ix])
    else:
        x=input3(c,q,f)
        fin[take]=predict(dec,input3(c[take],q[take],addr[A[take],ix[take]])).argmax(-1)
    pay=np.where(fin==1,2.5,np.where(A==1,4,4*bit))-take*f
    return x,a,pay/4,fin
def gradcheck(w,stage,x,a,y):
    v=flat(w);delta=1e-5
    def loss(z):return deriv(restore(z,stage),x,a,y)[0]
    numeric=np.array([(loss(v+dz)-loss(v-dz))/(2*delta) for dz in np.eye(len(v))*delta])
    err=max(abs(flat(deriv(w,x,a,y)[1])-numeric))
    assert err<1e-8
    print(stage,len(v),'derivatives max absolute error',err,flush=True)
def fit(seed,stage,data):
    r=rng(10+stage,seed);w=init(r,stage)
    x,a,y,fin=data
    assert x.shape==(49152,3)
    if seed==11:gradcheck(w,stage,x[:43],a[:43],y[:43])
    snap=[flat(w)];trace=[];m=[0]*6;v=[0]*6;it=0
    for epoch in range(16):
        for j in r.permutation(len(a)).reshape(-1,256):
            loss,gg=deriv(w,x[j],a[j],y[j]);it+=1;trace.append(loss)
            for i,g in enumerate(gg):
                m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g
                w[i]-=.003*(m[i]/(1-.9**it))/(np.sqrt(v[i]/(1-.999**it))+1e-8)
        snap.append(flat(w))
    assert np.isfinite(snap).all() and np.isfinite(trace).all() and it==3072
    loss=np.reshape(trace,(16,-1))
    save('fit%d_%d'%(stage,seed),path=np.stack(snap),loss=loss,fin=fin,pay10=np.rint(y*40).astype('i1'))
    print(stage,seed,it,len(snap[0]),loss.mean(1),flush=True)
    return w
def model(stage,seed):return restore(read('fit%d_%d'%(stage,seed))['path'][-1],stage)
if __name__=='__main__':
    nets=[None]*5
    for stage in (1,2):
        data=[]
        for L in (8,12,16):
            u=trainset(stage,L)
            save('train%d_%d'%(stage,L),**u)
            data.append(u)
        for i,seed in enumerate(SEEDS):
            z=[train_input(u,i,stage,nets[i]) for u in data]
            nets[i]=fit(seed,stage,tuple(np.concatenate(k) for k in zip(*z)))
