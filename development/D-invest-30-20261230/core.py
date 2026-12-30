"""D-invest-30. Values are in units of net payoff except paid2 (half-units)."""
from pathlib import Path
import numpy as np
import csv,hashlib
BASE=Path('../D-invest-29-20261230')
if not BASE.exists():BASE=Path('../invest29')
def check(file='INPUTS.sha256'):
    for line in Path(file).read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256(Path(f.replace('../invest29/',str(BASE)+'/')).read_bytes()).hexdigest()==h,f
check()
with np.load(BASE/'raw/lookup.npz') as data:
    F=data['values'][:,0]
    MEM=data['states']
SEEDS=[11,23,37,41,53]
IDS=np.array([96,160,288,352])
ARMS=['Past','Preview','Memory']
TIMES=np.array([-1,4,7,10,13,16])
BLOCKS=range(1501,1513)
def rng(i,k):return np.random.default_rng([2026123030,i,k])
def save(name,**d):
    with open('raw/'+name+'.npz','xb') as f:np.savez_compressed(f,**d)
def read(name):
    with np.load('raw/'+name+'.npz') as u:return dict(u)
def write(name,data):
    with open('results/'+name+'.csv','x') as out:
        w=csv.DictWriter(out,fieldnames=data[0]);w.writeheader();w.writerows(data)
def rows(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def contexts(r,n):
    pool=np.argwhere((F[:,:,0]<=0)&(MEM[None,:,-1]<0)&~np.isin(np.arange(512),IDS))
    take=[];cnt=0
    while cnt<n:
        s,h=pool[r.integers(len(pool),size=n)].T
        drift=r.uniform(-6,3,n)
        profile=F[s,h]+drift[:,None]*np.arange(17)/16
        keep=profile[:,:5].max(1)<=0
        take.append([a[keep] for a in (s.astype('i1'),h.astype('i2'),drift,profile)])
        cnt+=keep.sum()
    return tuple(np.concatenate(t)[:n] for t in zip(*take))
def inputs(h,v,arm):
    z=v[:,[0,4,8,12,16]] if arm=='Preview' else v[:,:5].copy()
    if arm=='Memory':z[:,1:]=0
    return np.column_stack((MEM[h],z/4))
def world(r,n,t=40):
    change=r.integers(1,17,n,dtype='i1') if t==40 else r.integers(33,65,n,dtype='i1')
    plus=r.integers(0,2,(n,t,3),dtype='i1')
    used=np.minimum(2,plus.sum(2)).astype('i1')
    # i.i.d. fair signs for the selected (+) candidates, in selection order
    coins=r.integers(0,2,(n,t,2,4),dtype='i1')
    return change,plus,used,coins
def tape(used,coins,change,t0=4):
    st=np.arange(used.shape[1])+t0>=change[:,None]
    signs=np.where(st[:,:,None,None],1,2*coins-1).astype('i1')*(used[:,:,None,None]>np.arange(2)[None,None,:,None])
    return ((signs.sum((2,3))*2-3).astype('i1'),signs[:,:,:,0])
def update(h,a,sig):
    for x in sig.T:
        j=h*2+(x>0)
        h=np.where(x==0,h,np.where(j>=512,256+j%256,j))
    return h,np.where(sig[:,0]!=0,0,np.minimum(a+1,16))
def rollout(s,h,v,act,y2,signal):
    # Until first purchase, the same history with the experimental refusal profile.
    n,t=y2.shape
    fresh=np.ones(n,bool);age=np.full(n,4,dtype='i1')
    log=np.zeros((n,t,4),'i1')
    for j in range(t):
        regular=np.where(fresh,v[:,min(4+j,16)],F[s,h,age])>0
        special=fresh&~regular&(TIMES[act]==4+j)
        buy=regular|special
        sig=signal[:,j]*buy[:,None]
        log[:,j,0]=regular+2*special
        log[:,j,1]=y2[:,j]*buy+3*special-3*((act>0)&(j==0))
        log[:,j,2:]=sig
        h,age=update(h,age,sig)
        fresh&=~buy
    return log
def collect(n=262144):
    s,h,d,v=contexts(rng(0,1),n);r=rng(0,3)
    act=rng(0,2).integers(0,6,n,dtype='i1')
    improve=r.random(n)<.25
    c,p,u,b=world(r,n)
    # reconstructible from the protocol seed; only selected observations enter the log
    log=rollout(s,h,v,act,*tape(u,b,np.where(improve,c,100)))
    assert not np.isin(h,IDS).any() and not (v[:,:5]>0).any()
    # split compressed log to keep git transport small
    for part in range(8):
        ix=slice(part*(n//8),(part+1)*(n//8))
        save('train%d'%part,s=s[ix],h=h[ix],d=d[ix],action=act[ix],log=log[ix])
    print(n,'episodes, action counts',np.bincount(act),'openings',np.count_nonzero(log[:,:,0]),flush=True)
if __name__=='__main__':collect()
