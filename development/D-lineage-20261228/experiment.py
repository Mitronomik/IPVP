"""D-lineage-01. Run once in a new directory containing this source."""
import numpy as np
from pathlib import Path
import platform, json, sys

SEEDS = (11,23,37)
raw = Path("raw")
def save(stem, **kw):
    with (raw/(stem+".npz")).open("xb") as f:
        np.savez_compressed(f, **kw)

def roles(g, n):
    # C,C,I,N: family, family, independent, noise
    return np.array([0,0,1,2],np.uint8)[g.random((n,4)).argsort(axis=1)]

def archive(g, k, role):
    # k in 0..10, shared proportion k/10. Each subblock is balanced.
    # Row order discarded, all inputs are relative to column 0.
    h = np.zeros((len(k),32),np.uint8)
    for num in np.unique(k):
        ids = np.where(k==num)[0]
        for ix in np.array_split(ids, 1+len(ids)//1024):
            if not len(ix): continue
            for shared,size in [(True,5*int(num)),(False,50-5*int(num))]:
                if not size: continue
                for truth in (0,1):
                    ranks = g.random((len(ix),6,size)).argsort(axis=-1)
                    cut = np.column_stack((np.full((len(ix),2),.2),
                                           np.array([.2,.3,.5])[role[ix]]))
                    err = ranks < np.rint(cut*size).astype(int)[:,:,None]
                    if shared:
                        err[:,1] = err[:,0]
                        err[:,2:] = np.where(role[ix,:,None]==0,err[:,:1],err[:,2:])
                    votes = err ^ bool(truth)
                    codes = ((votes[:,1:] ^ votes[:,:1])*np.array([1,2,4,8,16])[None,:,None]).sum(1)
                    h[ix] += np.bincount((codes+32*np.arange(len(ix))[:,None]).ravel(),
                                          minlength=len(ix)*32).reshape(-1,32).astype('u1')
    assert (h.sum(1)==100).all()
    return h

def current(k,role,u):
    # Exactly simulate the conditional law given two equal readings.
    r=k/10.
    common = u[:,0] < r/(.68+.32*r)
    right = u[:,1] < np.where(common,.8,16/17)
    agree = (u[:,2:6]<np.array([.8,.7,.5])[role]) == right[:,None]
    agree |= common[:,None] & (role==0)
    return dict(bit=u[:,6]<.5,common=common,right=right,agree=agree,role=role,k=k)

def data():
    g=np.random.default_rng(2026122801)
    n=65536
    k=g.choice(np.array([0,6,10],np.uint8),n)
    role=roles(g,n)
    h=archive(g,k,role)
    y=current(k,role,g.random((n,7)))
    a=g.integers(4,size=n,dtype=np.uint8)
    target=2*y["right"]+y["agree"][np.arange(n),a]
    save("train",h=h,query=a,target=target,**y)
    return h,a,target

def forward(x,w):
    a=np.tanh(x@w[0]+w[1])
    b=np.tanh(a@w[2]+w[3])
    z=(b@w[4]+w[5]).reshape(-1,4,4)
    q=np.exp(z-z.max(axis=2,keepdims=True))
    return q/q.sum(axis=2,keepdims=True),a,b

def train(seed,h,query,target):
    g=np.random.default_rng(seed)
    w=[]
    for i,j in [(32,64),(64,64),(64,16)]:
        s=(6/(i+j))**.5
        w.extend([g.uniform(-s,s,(i,j)),np.zeros(j)])
    m=[np.zeros_like(p) for p in w]
    v=[np.zeros_like(p) for p in w]
    x=h.astype(float)/10
    t=0
    loss=[]
    for epoch in range(36):
        total=0.
        for ix in g.permutation(len(h)).reshape(-1,256):
            t+=1
            q,a,b=forward(x[ix],w)
            rows=np.arange(256)
            action=query[ix]
            truth=target[ix]
            total-=np.log(q[rows,action,truth]).sum()
            dz=np.zeros_like(q)
            dz[rows,action]=q[rows,action]
            dz[rows,action,truth]-=1
            dz=dz.reshape(256,16)/256
            db=(dz@w[4].T)*(1-b*b)
            da=(db@w[2].T)*(1-a*a)
            grad=[x[ix].T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0)]
            for j,d in enumerate(grad):
                m[j]=.9*m[j]+.1*d
                v[j]=.999*v[j]+.001*d*d
                w[j]-=.002*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
        loss.append(total/len(h))
    assert np.isfinite(loss).all()
    save(f"weights_{seed}",loss=loss,**{f"w{i}":p for i,p in enumerate(w)})
    print(seed,loss[0],loss[-1],flush=True)
    return w

def predict(h,w):
    joint=forward(h.astype(float)/10,w)[0].reshape(len(h),4,2,2)
    marg=joint.sum(3)[:,:,1]
    pr=joint.sum(2)
    posterior=joint[:,:,1,:]/pr
    gain=(pr*(posterior-marg[:,:,None])**2).sum(2)
    return dict(joint=joint,prior=marg.mean(1),query=gain.argmax(1).astype('u1'),
                gain=gain,shared_error=joint[:,:,0,1]/joint[:,:,0,:].sum(2))

def run():
    raw.mkdir(exist_ok=True)
    if list(raw.iterdir()): raise RuntimeError("fresh raw directory required")
    (raw/'runtime.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,
                                  machine=platform.machine(),platform=platform.system()),indent=2))
    h,query,target=data()
    weights={s:train(s,h,query,target) for s in SEEDS}
    g=np.random.default_rng(2026122802)
    n=8192
    role=roles(g,n)
    u=g.random((n,7))
    for num in (0,4,6,8,10):
        k=np.full(n,num,'u1')
        h=archive(g,k,role)
        save(f"panel_{num}",h=h,**current(k,role,u))
        for s,w in weights.items():
            save(f"forecast_{s}_{num}",**predict(h,w))
    save("panel_stale",h=h,**current(k,roles(g,n),u))
    save('test_uniforms',u=u)
if __name__=="__main__": run()
