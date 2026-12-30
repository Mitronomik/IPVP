"""One regression update sees only the chosen action and its own episode return."""
from core import *
def init(seed):
    r=rng(seed,4);w=[]
    for i,j in [(13,32),(32,16),(16,6)]:
        u=np.sqrt(6/(i+j))
        w.extend([r.uniform(-u,u,(i,j)),np.zeros(j)])
    return w
def pack(w):return np.concatenate([a.ravel() for a in w])
def unpack(z):
    return [v.reshape(i.shape) for v,i in zip(np.split(z,[416,448,960,976,1072]),init(0))]
def net(w,x):
    a=np.tanh(x@w[0]+w[1]);b=np.tanh(a@w[2]+w[3])
    return b@w[4]+w[5],a,b
def gradient(w,x,action,y):
    pred,a,b=net(w,x)
    idx=np.arange(len(x)),action
    diff=pred[idx]-y;g=np.zeros_like(pred);g[idx]=diff/len(x)
    db=(g@w[4].T)*(1-b*b);da=(db@w[2].T)*(1-a*a)
    return .5*np.mean(diff**2),[x.T@da,da.sum(0),a.T@db,db.sum(0),b.T@g,g.sum(0)]
def train(seed,x,act,y):
    w=init(seed);r=rng(seed,5)
    m=[i*0 for i in w];v=[i*0 for i in w]
    trace=[];snap=[pack(w)];t=0
    for epoch in range(10):
        for ix in r.permutation(len(y)).reshape(-1,512):
            t+=1
            loss,grad=gradient(w,x[ix],act[ix],y[ix])
            for i,g in enumerate(grad):
                m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g
                w[i]-=.003*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.999**t))+1e-8)
            trace.append(loss)
        snap.append(pack(w))
    assert np.isfinite(snap).all() and np.isfinite(trace).all()
    return np.array(snap),np.array(trace)
def dataset():
    data=[read('train%d'%i) for i in range(8)]
    s,h,d,a,y=[np.concatenate([u[k] for u in data]) for k in ('s','h','d','action','log')]
    return h,F[s,h]+d[:,None]*np.arange(17)/16,a,y[:,:,1].sum(1)/256
def fit():
    h,v,a,y=dataset();paths=[];errors=[]
    for arm in ARMS:
        x=inputs(h,v,arm)
        for seed in SEEDS:
            p,e=train(seed,x,a,y)
            paths.append(p);errors.append(e)
            print(arm,seed,e[:512].mean(),e[-512:].mean(),flush=True)
    save('weights',path=np.array(paths).reshape(3,5,11,-1),loss=np.array(errors).reshape(3,5,10,512))
if __name__=='__main__':fit()
