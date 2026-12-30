"""Neural quota chooser. No world type or unrevealed outcome enters these functions."""
import numpy as np
from pathlib import Path
import csv
SEEDS=(11,23,37,41,53)
def rng(s,k):return np.random.default_rng([2026123028,s,k])
def save(name,**d):
    with open(f'raw/{name}.npz','xb') as f:np.savez_compressed(f,**d)
def read(name):
    with np.load(f'raw/{name}.npz') as u:return dict(u)
def write(name,data):
    with open('results/'+name+'.csv','x') as out:
        w=csv.DictWriter(out,fieldnames=data[0]);w.writeheader();w.writerows(data)
def rows(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
DIMS=(10,32,16,9)
def init(s):
    r=rng(s,10);w=[]
    for i,j in zip(DIMS,DIMS[1:]):
        h=np.sqrt(6/(i+j))
        w.extend([r.uniform(-h,h,(i,j)),np.zeros(j)])
    return w
def pack(w):return np.concatenate([a.ravel() for a in w])
def unpack(t):
    w=init(0)
    return [v.reshape(u.shape).copy() for v,u in zip(np.split(t,np.cumsum([a.size for a in w])[:-1]),w)]
def features(mem,h,c8):
    return np.column_stack((mem,h/8.,c8/8.))
def forward(w,x):
    a=np.tanh(x@w[0]+w[1]);b=np.tanh(a@w[2]+w[3])
    return b@w[4]+w[5],a,b
def deriv(w,x,k,r8):
    pred,a,b=forward(w,x)
    v=pred[np.arange(len(k)),k]-r8/32.
    loss=.5*v@v/len(k)
    d=np.zeros_like(pred);d[np.arange(len(k)),k]=v/len(k)
    g=d@w[4].T*(1-b*b)
    f=g@w[2].T*(1-a*a)
    return loss,[x.T@f,f.sum(0),a.T@g,g.sum(0),b.T@d,d.sum(0)]
def step(w,m,v,t,x,k,reward):
    loss,grad=deriv(w,x,k,reward)
    for i,g in enumerate(grad):
        m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g
        w[i]-=.003*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.999**t))+1e-8)
    return loss
def memory(mem,pair):
    for j in range(2):
        hit=pair[:,j]!=0
        mem[hit,:-1]=mem[hit,1:];mem[hit,-1]=pair[hit,j]
    return mem
def gradient():
    r=rng(0,40)
    w=init(0);x=r.normal(size=(11,10));k=np.arange(11)%9;q=r.integers(-32,33,11)
    value,g=deriv(w,x,k,q);v=pack(w);delta=1e-5
    def f(u):return deriv(unpack(u),x,k,q)[0]
    numeric=np.array([(f(v+z)-f(v-z))/(2*delta) for z in np.eye(len(v))*delta])
    err=max(abs(pack(g)-numeric))
    assert err<1e-8
    print('gradient',len(v),err)
if __name__=='__main__':gradient()
