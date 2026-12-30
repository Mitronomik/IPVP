"""IPVP-D D-invest-10. MLP and Adam adapted from D-invest-09."""
import numpy as np
import csv
SEEDS=(163,181,199)
BASE=(4,5,6,8,10,12)
TEST=(3,15,20)
J=np.arange(1,13)
T=np.arange(-35,1)
N=4096
def gen(s,k=0):return np.random.default_rng([2026122910,s,k])
def save(name,**d):
    with open(f'raw/{name}.npz','xb') as f:np.savez_compressed(f,**d)
def read(name):
    with np.load(f'raw/{name}.npz') as u:return dict(u)
def write(name,rows):
    with open('results/'+name+'.csv','x') as out:
        wr=csv.DictWriter(out,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def rows(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def context(g,n,p=None):
    period=g.choice(BASE,n) if p is None else np.full(n,p)
    phase=g.integers(1,period)
    active=(T%period[:,None]==phase[:,None])
    return dict(p=period,r=phase,dense=g.random(active.shape)<np.where(active,.9,.05),
                sparse=g.random((n,3))<.05,L=g.integers(1,13,n))
def design(d):
    return np.column_stack((d['dense'],d['sparse'],np.eye(12)[d['L']-1]))
def logged(g,n):
    d=context(g,n)
    j=g.integers(1,13,n)
    H=g.integers(0,2,n)
    rate=np.where(j==d['L'],.98,np.where((H==1)&(j%d['p']==d['r']),.90,.05))
    return dict(**d,j=j,H=H,y=g.random(n)<rate)
def init(g):
    w=[]
    for i,j in [(51,64),(64,64),(64,12)]:
        h=np.sqrt(6/(i+j))
        w.extend([g.uniform(-h,h,(i,j)),np.zeros(j)])
    return w
def fwd(x,w):
    a=np.tanh(x@w[0]+w[1]);b=np.tanh(a@w[2]+w[3])
    return a,b,b@w[4]+w[5]
def step(w,m,v,gr,i):
    norm=np.sqrt(sum(np.sum(d*d) for d in gr))
    for j,g in enumerate(gr):
        g=g/max(1,norm/2)
        m[j]=.9*m[j]+.1*g
        v[j]=.999*v[j]+.001*g*g
        w[j]-=.003*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1.e-8)
    return norm
def sigmoid(z):return 1/(1+np.exp(-z))
def loss(x,w,action,y):
    a,b,u=fwd(x,w)
    ix=(np.arange(len(x)),action)
    z=u[ix]
    obj=(np.logaddexp(0,z)-z*y).mean()
    t=np.zeros_like(u)
    t[ix]=(sigmoid(z)-y)/len(x)
    h=(t@w[4].T)*(1-b*b)
    f=(h@w[2].T)*(1-a*a)
    return obj,[x.T@f,f.sum(0),a.T@h,h.sum(0),b.T@t,t.sum(0)]
def decode(param,y):
    return sigmoid((2.*y-1)*param[0]+param[1])>=.5
def weights(net,name):return [net[f'{name}{i}'] for i in range(6)]
