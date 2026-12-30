"""NumPy GRU for trust revision. Time-major streams."""
import numpy as np
from pathlib import Path
import sys, platform, json

T=40
D=24
SEEDS=(11,23,37)
WORLDS=('stable','switch','placebo','silent','weak')
ROOT=Path("raw")
def write(name,**values):
    with (ROOT/(name+'.npz')).open("xb") as file:
        np.savez_compressed(file,**values)
def read(name):
    with np.load(ROOT/(name+'.npz')) as file: return dict(file)
def weights(s):
    g=np.random.default_rng(s)
    def xavier(i,j):
        a=(6/(i+j))**.5
        return g.uniform(-a,a,(i,j))
    return [np.hstack([xavier(D+4,D),xavier(D+4,D)]),np.zeros(2*D),
            xavier(D+4,D),np.zeros(D),xavier(D,4),np.zeros(4)]
def sigmoid(x):return 1/(1+np.exp(-x))
def cell(x,h,w):
    xh=np.hstack((x,h))
    z,r=np.split(sigmoid(xh@w[0]+w[1]),2,1)
    xr=np.hstack((x,h*r))
    n=np.tanh(xr@w[2]+w[3])
    return h+z*(n-h),(xh,z,r,xr,n)
def probs(h,w):
    v=h@w[4]+w[5]
    q=np.exp(v-v.max(-1,keepdims=True))
    return q/q.sum(-1,keepdims=True)
def objective(x,y,w):
    B=x.shape[1]
    h=np.zeros((B,D))
    tape=[]
    outputs=[]
    for xt in x:
        h,c=cell(xt,h,w)
        tape.append(c)
        outputs.append(h)
    H=np.array(outputs).reshape(-1,D)
    q=probs(H,w)
    rows=np.arange(y.size)
    loss=-np.log(q[rows,y.ravel()]).mean()
    q[rows,y.ravel()]-=1
    q/=y.size
    dw=[np.zeros_like(a) for a in w]
    dw[4]=H.T@q
    dw[5]=q.sum(0)
    dH=(q@w[4].T).reshape(-1,B,D)
    prev=np.zeros((B,D))
    for (xh,z,r,xr,n),dh in zip(tape[::-1],dH[::-1]):
        dh=dh+prev
        h=xh[:,4:]
        dn=dh*z*(1-n*n)
        dw[2]+=xr.T@dn
        dw[3]+=dn.sum(0)
        drh=dn@w[2][4:].T
        dg=np.hstack((dh*(n-h)*z*(1-z),drh*h*r*(1-r)))
        dw[0]+=xh.T@dg
        dw[1]+=dg.sum(0)
        prev=dh*(1-z)+drh*r+dg@w[0][4:].T
    return loss,dw
def batch(g):
    shape=(T,128)
    flip=g.random(shape)<.08
    flip[0]=False
    best=g.random(128)<.5
    echo=g.random(128)<.5
    a=best ^ (np.cumsum(flip & (g.random(shape)<.5),0)%2==1)
    c=echo ^ (np.cumsum(flip,0)%2==1)
    count=g.binomial(8,np.where(c,.9,.1)).astype('u1')
    start=g.binomial(4,np.where(best,6/7,1/7)).astype('u1')
    p=np.where(a,6/7,1/7)
    audit=g.random(shape)<p
    fresh=g.random(shape)<p
    open_=g.random(shape)<.18
    code=count+16*audit+32*fresh+64*open_+128*a
    return code.astype('u1'),start,c
def decode(code,start):
    x=np.zeros((*code.shape,4))
    x[:,:,0]=(code%16)/4.-1
    x[1:,:,1]=((code[:-1]&64)>0)*(2.*((code[:-1]&16)>0)-1)
    x[0,:,2]=start/2.-1
    x[0,:,3]=1
    return x,(code>>4)&3
def train(s):
    g=np.random.default_rng(281221)
    w=weights(s)
    m=[np.zeros_like(a) for a in w]
    v=[np.zeros_like(a) for a in w]
    log=[]; codes=[]; starts=[]; mirrors=[]
    for step in range(1,1201):
        code,start,c=batch(g)
        if s==11:
            codes.append(code);starts.append(start);mirrors.append(c)
            if step%200==0:
                write(f'train_{step}',code=codes,start=starts,echo=np.packbits(mirrors,axis=2))
                codes=[];starts=[];mirrors=[]
        loss,dw=objective(*decode(code,start),w)
        norm=sum((a*a).sum() for a in dw)**.5
        assert np.isfinite(loss+norm)
        log.append((loss,norm))
        for i,d in enumerate(dw):
            d=d/max(1,norm)
            m[i]=.9*m[i]+.1*d
            v[i]=.999*v[i]+.001*d*d
            w[i]-=.005*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
        if step%200==0:print(s,step,np.mean(log[-200:],axis=0),flush=True)
    write(f'weights_{s}',log=log,**{f'w{i}':a for i,a in enumerate(w)})
def panels():
    g=np.random.default_rng(281222)
    n=2048
    u=g.integers(10,26,n)
    best=g.random(n)<.5
    echo=g.random(n)<.5
    start=g.binomial(4,np.where(best,6/7,1/7)).astype('u1')
    post=np.arange(T)[:,None]>=u
    draws=g.random((T,n,8))
    qa,qt=g.random((2,T,n))
    write("uniforms",qa=qa,qt=qt)
    for i in range(4):write(f'uniform_echo_{i}',x=draws[10*i:10*i+10])
    for key in WORLDS:
        a=best ^ (post & (key in ('switch','silent','weak')))
        c=echo ^ (post & (key in ('switch','placebo','weak')))
        high=.7 if key=='weak' else .9
        count=(draws<np.where(c,high,1-high)[:,:,None]).sum(2).astype('u1')
        p=np.where(a,6/7,1/7)
        write('test_'+key,u=u,start=start,leader=a,echo=c,count=count,audit=qa<p,target=qt<p)
def play(w,d,plan=None,invert=False):
    n=len(d['u'])
    h=np.zeros((n,D))
    x=np.zeros((n,4))
    x[:,2]=d['start']/2.-1
    x[:,3]=1
    qs=[]; masks=[]; finals=[]
    for t in range(T):
        x[:,0]=d['count'][t]/4.-1
        h,_=cell(x,h,w)
        q=probs(h,w)
        qs.append(q)
        p=q[:,1]+q[:,3]
        p0=q[:,1]/(q[:,0]+q[:,1])
        p1=q[:,3]/(q[:,2]+q[:,3])
        gain=(q[:,0]+q[:,1])*(p0-p)**2+(q[:,2]+q[:,3])*(p1-p)**2
        buy=gain>.04 if plan is None else plan[t]
        answer=d['audit'][t] ^ (invert & (t>=d['u']))
        finals.append(np.where(buy,np.where(answer,p1,p0),p))
        masks.append(buy)
        x[:,1]=buy*(2.*answer-1)
        x[:,2:]=0
    return np.array(qs),np.array(masks),np.array(finals)
def test(s):
    store=read(f'weights_{s}')
    w=[store[f'w{i}'] for i in range(6)]
    for key in WORLDS:
        d=read('test_'+key)
        q,b,p=play(w,d)
        policies=dict(buy=b,native=p)
        plans=dict(never=np.zeros_like(b),always=np.ones_like(b),yoked=np.roll(b,1,axis=1))
        if key=='switch':plans['invert']=b
        for label,plan in plans.items():
            policies[label]=play(w,d,plan,label=='invert')[2]
        write(f'paths_{s}_{key}',**policies)
        for half in (0,1):write(f'joint_{s}_{key}_{half}',q=q[20*half:20*(half+1)])
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    if list(ROOT.iterdir()):raise RuntimeError('use empty raw folder')
    (ROOT/'runtime.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,machine=platform.machine(),system=platform.system())))
    for seed in SEEDS:train(seed)
    panels()
    for seed in SEEDS:test(seed)
