"""IPVP-D. Storage and Adam from D-invest-11, MLP from D-invest-10."""
import csv
import numpy as np
SEEDS=(233,251,269)
N=2048
LENGTHS=(0,1,2,4,8,16,32)
REGIMES={'NN':(.5,.5),'NS':(.5,.7),'NW':(.5,.6),'SS':(.7,.7),'SN':(.7,.5)}
MAIN=('NN','NS','SS','SN')
def gen(s,k=0):return np.random.default_rng([2026122912,s,k])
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
def bce(z,y):return np.logaddexp(0.,z)-y*z
def init(g):
    w=[]
    for i,j in [(64,48),(48,32),(32,1)]:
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
def predict(k,w):
    return sigmoid(fwd(memory(k),w)[2][:,0])
def loss(x,y,w):
    a,b,u=fwd(x,w)
    obj=bce(u[:,0],y).mean()
    t=(sigmoid(u)-y[:,None])/len(x)
    h=(t@w[4].T)*(1-b*b)
    f=(h@w[2].T)*(1-a*a)
    return obj,[x.T@f,f.sum(0),a.T@h,h.sum(0),b.T@t,t.sum(0)]
def update(b,k):
    ratio=1.4**k * .6**(8-k)
    posterior=np.where(k>=0,b*ratio/(1-b+b*ratio),b)
    return .04+.92*posterior
def emp(k):
    return np.divide(np.maximum(k,0).sum(1),8*(k>=0).sum(1),out=np.full(len(k),.6),where=(k>=0).any(1))
