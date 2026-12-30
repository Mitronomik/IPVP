"""One nonrenewable right. Rewards stored as signed half-units."""
from pathlib import Path
import numpy as np
import csv,hashlib
def sibling(i):
    p=Path('../D-invest-%s-20261230'%i)
    return p if p.exists() else Path('../invest%s'%i)
def check(path='ORIGIN.sha256'):
    for row in Path(path).read_text().splitlines():
        digest,f=row.split('  ')
        for i in [29,30]:f=f.replace('../invest%d/'%i,str(sibling(i))+'/')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest,f
check()
with np.load(sibling(29)/'raw/lookup.npz') as z:
    F=z['values'][:,0];MEM=z['states']
SEEDS=[11,23,37,41,53]
TIMES=np.array([-1,4,7,10,13,16])
BLOCKS=range(1601,1613)
def rng(i,k):return np.random.default_rng([2026123031,i,k])
def save(name,**d):
    with open(f'raw/{name}.npz','xb') as f:np.savez_compressed(f,**d)
def read(name):
    with np.load(f'raw/{name}.npz') as u:return dict(u)
def write(name,data):
    with open('results/'+name+'.csv','x') as out:
        w=csv.DictWriter(out,fieldnames=data[0]);w.writeheader();w.writerows(data)
def rows(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def world(r,n):
    c=r.integers(33,65,n,dtype='i1')
    plus=r.integers(0,2,(n,96,3),dtype='i1')
    coins=r.integers(0,2,(n,96,2,4),dtype='i1')
    return c,plus,coins
def tape(c,plus,coins):
    positive=np.arange(1,97)>=c[:,None]
    selected=plus.sum(2)[:,:,None]>np.arange(2)
    signs=np.where(positive[:,:,None,None],1,coins*2-1).astype('i1')*selected[:,:,:,None]
    return (2*signs.sum((2,3))-3).astype('i1'),signs[:,:,:,0]
def update(h,age,sig):
    for x in sig.T:
        j=h*2+(x>0)
        h=np.where(x==0,h,np.where(j>=512,256+j%256,j))
    return h,np.where(sig[:,0]!=0,0,np.minimum(age+1,16))
def profiles(s,h,d,peak):
    v=F[s,h]+d[:,None]*np.arange(17)/16
    ix=np.flatnonzero(peak>0)
    v[ix,peak[ix]]=.25
    return v
def samples(i,n=8192):
    r=rng(i,1)
    c,plus,coins=world(r,n)
    c=np.where(r.random(n)<.25,c,100)
    z=rng(i,2);s=z.integers(1,5,n,dtype='i1')
    slope=np.where(z.random((96,n))<.25,z.uniform(-5.,0.,(96,n)),0.)
    peak=np.where((slope<0)&(z.random((96,n))<.25),z.integers(5,17,(96,n),dtype='i1'),0)
    e=rng(i,3)
    policy=np.where(e.random((96,n))<.75,0,e.integers(1,6,(96,n),dtype='i1'))
    return s,c,plus,coins,slope,peak,policy
def collect(i):
    s,c,plus,coins,slope,peak,policy=samples(i);n=len(s)
    pay,sig=tape(c,plus,coins)
    h=np.ones(n,'i2');age=np.zeros(n,'i2');run=age.copy()
    d=np.zeros(n);p=np.zeros(n,'i1')
    due=np.full(n,-1);available=np.ones(n,bool)
    log=np.zeros((n,96,4),'i1');actions=np.full((n,96),-1,'i1')
    events=[]
    for t in range(96):
        reg=np.where(age==p,.25,F[s,h,age]+d*age/16)>0
        # peak=0 is the sentinel, never change the age-zero forecast
        reg=np.where(age==0,F[s,h,age]>0,reg)
        offer=available&(age==4)&(run==4)&(MEM[h,-1]<0)&~reg
        ix=np.flatnonzero(offer)
        events.append((ix,np.full(len(ix),t),h[ix],d[ix],p[ix]))
        actions[ix,t]=policy[t,ix]
        order=actions[:,t]>0
        available[order]=False;due[order]=t+TIMES[actions[order,t]]-4
        special=(due==t)&~reg
        buy=reg|special;due[buy]=-1
        obs=sig[:,t]*buy[:,None]
        log[:,t,0]=reg+2*special
        log[:,t,1]=pay[:,t]*buy+3*special-3*order
        log[:,t,2:]=obs
        h,age=update(h,age,obs);run=np.where(buy,0,run+1)
        receipt=obs[:,0]!=0;neg=MEM[h,-1]<0
        d=np.where(receipt,slope[t]*neg,d);p=np.where(receipt,peak[t]*neg,p)
    a,b,k,q,l=map(np.concatenate,zip(*events))
    assert ((actions>0).sum(1)<=1).all()
    save('train%02d'%i,s=s,log=log,actions=actions,row=a.astype('i2'),time=b.astype('i1'),key=k,d=q,peak=l)
    print(i,len(a),int((actions>0).sum()),'offers, orders',flush=True)
if __name__=='__main__':
    for i in range(16):collect(i)
