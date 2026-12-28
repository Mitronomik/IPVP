"""D-doubt-01. No access to latent variables or clock in cell() and values()."""
from pathlib import Path
import numpy as np
ROOT=Path("raw")
D=16
SEEDS=(11,23,37)
N=2048
T=64
CASES=('main','stable','once','fast','coin')
def save(key,**values):
    with (ROOT/(key+'.npz')).open('xb') as f: np.savez_compressed(f,**values)
def load(key):
    with np.load(ROOT/(key+'.npz')) as f: return dict(f)
def xavier(g,n,m):
    b=np.sqrt(6/(n+m))
    return g.uniform(-b,b,size=(n,m))
def init(g):
    return [np.hstack([xavier(g,D+2,D),xavier(g,D+2,D)]),np.zeros(2*D),
            xavier(g,D+2,D),np.zeros(D),xavier(g,D,1),np.zeros(1)]
def initq(g):return [xavier(g,D,32),np.zeros(32),xavier(g,32,2),np.zeros(2)]
def sig(v):return 1/(1+np.exp(-v))
def cell(x,h,w):
    xh=np.concatenate((x,h),axis=1)
    gates=sig(xh@w[0]+w[1])
    z,r=gates[:,:D],gates[:,D:]
    xr=np.concatenate((x,h*r),axis=1)
    n=np.tanh(xr@w[2]+w[3])
    return h+z*(n-h),(xh,z,r,xr,n)
def head(h,w):return sig(h@w[4]+w[5]).ravel()
def step(h,obs,w):
    x=np.zeros((len(h),2))
    x[:,1]=obs
    return cell(x,h,w)[0]
def start(a,w):
    x=np.zeros((len(a),2));x[:,0]=2.*a-1
    return cell(x,np.zeros((len(a),D)),w)[0]
def loss(x,y,w):
    h=np.zeros((x.shape[1],D))
    tape=[];outputs=[]
    for xt in x:
        h,c=cell(xt,h,w)
        tape.append(c);outputs.append(h)
    H=np.array(outputs).reshape(-1,D)
    p=head(H,w)
    e=p-y.ravel()
    q=(2*e*p*(1-p)/y.size)[:,None]
    dw=[np.zeros_like(a) for a in w]
    dw[4]=H.T@q;dw[5]=q.sum(0)
    dH=(q@w[4].T).reshape(-1,x.shape[1],D)
    prev=np.zeros_like(h)
    for (xh,z,r,xr,n),dh in zip(tape[::-1],dH[::-1]):
        dh=dh+prev
        h=xh[:,2:]
        dn=dh*z*(1-n*n)
        dw[2]+=xr.T@dn;dw[3]+=dn.sum(0)
        drh=dn@w[2][2:].T
        dg=np.hstack((dh*(n-h)*z*(1-z),drh*h*r*(1-r)))
        dw[0]+=xh.T@dg;dw[1]+=dg.sum(0)
        prev=dh*(1-z)+drh*r+dg@w[0][2:].T
    return np.mean(e*e),dw
def values(h,w):
    return np.tanh(h@w[0]+w[1])@w[2]+w[3]
def qloss(h,y,w):
    a=np.tanh(h@w[0]+w[1])
    e=a@w[2]+w[3]-y
    dq=e/len(y)
    da=(dq@w[2].T)*(1-a*a)
    return np.mean(e*e),[h.T@da,da.sum(0),a.T@dq,dq.sum(0)]
class Adam:
    def __init__(self,w,lr):
        self.w=w;self.lr=lr;self.t=0
        self.m=[np.zeros_like(a) for a in w]
        self.v=[np.zeros_like(a) for a in w]
    def update(self,grad,limit=np.inf):
        self.t+=1
        norm=sum(np.sum(d*d) for d in grad)**.5
        assert np.isfinite(norm)
        for i,d in enumerate(grad):
            d=d/max(1,norm/limit)
            self.m[i]=.9*self.m[i]+.1*d
            self.v[i]=.999*self.v[i]+.001*d*d
            self.w[i]-=self.lr*(self.m[i]/(1-.9**self.t))/(np.sqrt(self.v[i]/(1-.999**self.t))+1e-8)
        return norm
def mapping(w,prefix):return {prefix+str(i):p for i,p in enumerate(w)}
def getparams(s,coin):
    z=load(f"weights_{s}_{int(coin)}")
    return [z['final'+str(i)] for i in range(6)],[[z['q'+str(i)][k] for i in range(4)] for k in (0,-1)]
