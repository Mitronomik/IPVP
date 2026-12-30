"""IPVP-D. MLP and Adam adapted from D-invest-12."""
import csv
import numpy as np
SEEDS=(277,293,307)
H=np.array([0.,.005,.02,.08])
C=np.array([.06,.10,.16,.24])
def gen(s,k=0):return np.random.default_rng([2026122913,s,k])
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
def init(g):
    w=[]
    for i,j in [(35,48),(48,32),(32,1)]:
        h=np.sqrt(6/(i+j))
        w.extend([g.uniform(-h,h,(i,j)),np.zeros(j)])
    return w
def fwd(x,w):
    a=np.tanh(x@w[0]+w[1]);b=np.tanh(a@w[2]+w[3])
    return a,b,b@w[4]+w[5]
def weights(s):
    d=read(f'net{s}')
    return [d[f'final{i}'] for i in range(6)]
def memory(k):
    return np.stack((k>=0,np.where(k>=0,(k-4)/4.,0.)),axis=-1).reshape(len(k),-1)
def design(k,d,h,c):
    return np.column_stack((memory(k),*[np.broadcast_to(z,(len(k),)) for z in (d/64,h/.08,c/.24)]))
def loss(x,y,w):
    a,b,u=fwd(x,w)
    obj=.5*np.mean((u[:,0]-y)**2)
    t=(u-y[:,None])/len(x)
    h=(t@w[4].T)*(1-b*b)
    f=(h@w[2].T)*(1-a*a)
    return obj,[x.T@f,f.sum(0),a.T@h,h.sum(0),b.T@t,t.sum(0)]
def belief(k):
    return sigmoid(np.where(k<0,0,k*np.log(1.4)+(8-k)*np.log(.6)).sum(axis=1))
def ref(b,d,h,c):
    return .4*(.5+(b-.5)*(1-2*h)**d)-c
def first(scores):
    assert np.isfinite(scores).all()
    yes=scores>0
    return np.where(yes.any(1),yes.argmax(1),65)
