"""Neural decision policy. Only public covariates and retained B outcomes are used."""
from pathlib import Path
import numpy as np
import math
RAW=Path('raw')
SEEDS=(11,23,37)
TRAIN_A=(18,22,24,26,28,29,31,34,38)
TRAIN_H=(1,2,4,6,7,9)
def store(name,**d):
    with (RAW/(name+'.npz')).open('xb') as f:np.savez_compressed(f,**d)
def load(name):
    with np.load(RAW/(name+'.npz')) as z:return dict(z)
def init(seed):
    g=np.random.default_rng(seed)
    par=[]
    for n,m in ((6,24),(24,24),(24,1)):
        k=np.sqrt(6/(n+m))
        par.extend([g.uniform(-k,k,(n,m)),np.zeros(m)])
    return par
def table(H):
    return np.array([(h,w,t-w) for h in range(1,H+1) for t in range(H-h+1) for w in range(t+1)])
def features(settings,st):
    # settings columns A risk, feedback availability, stable flag
    m,n=len(settings),len(st)
    x=np.empty((m,n,6))
    x[:,:,0]=(settings[:,0,None]-.30)/.1
    x[:,:,1]=(st[:,0]-1)/8
    x[:,:,2:4]=settings[:,None,1:]
    x[:,:,4:]=np.log1p(st[:,1:])
    return x.reshape(-1,6)
def net(x,par):
    a=np.tanh(x@par[0]+par[1])
    b=np.tanh(a@par[2]+par[3])
    p=1/(1+np.exp(-(b@par[4]+par[5])))
    return p[:,0],a,b
def weights(seed,which):
    z=load(f'{which}_{seed}')
    return [z[f'final_{i}'] for i in range(6)]
