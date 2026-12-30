"""IPVP-D. CPU float64; Adam and storage functions from D-invest-10."""
import csv
import numpy as np
SEEDS=(211,223,227)
N=2048
RATES=((.9,.5),(.7,.5),(.9,.7),(.5,.5))
def gen(s,k=0):return np.random.default_rng([2026122911,s,k])
def save(name,**d):
    with open(f'raw/{name}.npz','xb') as f:np.savez_compressed(f,**d)
def read(name):
    with np.load(f'raw/{name}.npz') as u:return dict(u)
def write(name,rows):
    with open('results/'+name+'.csv','x') as out:
        wr=csv.DictWriter(out,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def rows(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def step(w,m,v,gr,i):
    norm=np.sqrt(sum(np.sum(d*d) for d in gr))
    for j,g in enumerate(gr):
        g=g/max(1,norm/2)
        m[j]=.9*m[j]+.1*g
        v[j]=.999*v[j]+.001*g*g
        w[j]-=.003*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1.e-8)
    return norm
def sigmoid(z):return 1/(1+np.exp(-z))
def code(a,y,h):return (4*a+2*y+h).astype(np.int8)
def unpack(x):return x//4,(x//2)%2,x%2
def init(g,out):
    def mat(i,j):
        h=np.sqrt(6/(i+j))
        return g.uniform(-h,h,(i,j))
    return [mat(8,4),mat(96,48),np.zeros(48),mat(48,32),np.zeros(32),mat(32,out),np.zeros(out)]
def fwd(x,w):
    z=w[0][x].reshape(len(x),96)
    a=np.tanh(z@w[1]+w[2]);b=np.tanh(a@w[3]+w[4])
    return z,a,b,b@w[5]+w[6]
def out(x,w):return fwd(x,w)[-1]
def bce(z,y):return np.logaddexp(0.,z)-y*z
def loss(x,w,action,y,square=False):
    z,a,b,u=fwd(x,w)
    ix=(np.arange(len(x)),action)
    v=u[ix]
    obj=(.5*(v-y)**2 if square else bce(v,y)).mean()
    t=np.zeros_like(u)
    t[ix]=((v if square else sigmoid(v))-y)/len(x)
    h=(t@w[5].T)*(1-b*b)
    f=(h@w[3].T)*(1-a*a)
    dz=(f@w[1].T).reshape(-1,4)
    emb=np.stack([np.bincount(x.ravel(),weights=dz[:,j],minlength=8) for j in range(4)],1)
    return obj,[emb,z.T@f,f.sum(0),a.T@h,h.sum(0),b.T@t,t.sum(0)]
def weights(d,key):return [d[key+str(i)] for i in range(7)]
def loadnet(s):
    d=read(f'net{s}')
    return [weights(d,k) for k in ['decode','plan','signal']]
def logdata(g,n):
    strong=g.integers(0,2,n)
    inverse=g.integers(0,2,n)
    when=np.where(g.random(n)<.3,g.integers(1,25,n),25)
    a=g.integers(0,2,(n,25))
    y=g.integers(0,2,(n,25))
    role=strong[:,None]^(np.arange(25)>=when[:,None])
    q=np.where(a==role,np.where(inverse[:,None],.1,.9),.5)
    h=y^(g.random(q.shape)>=q)
    return dict(records=code(a,y,h),strong=strong.astype('i1'),inverse=inverse.astype('i1'),when=when.astype('i1'))
