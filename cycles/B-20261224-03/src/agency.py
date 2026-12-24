"""Sensorimotor intervention pilot. The forward methods never receive the world bit."""
import sys,time
from pathlib import Path
import numpy as np
from scipy.special import expit
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE.parent/'B-20261224-02'/'src'))
from repeat import m,save
N=256
STEPS=2400
ROLES=('active','replay','external','lamps')
PRICES={'K':.015,'D':.03}

class Net(m.Net):
    def __init__(self,seed,blind=False,dtype='float32'):
        super().__init__(seed,16,dtype)
        self.blind=blind
        self.p['R']=np.random.default_rng(seed+57).normal(0,.25,(16,3)).astype(dtype)
        self.p['t']=np.zeros(3,dtype=dtype)
        for k in ('R','t'):
            self.m[k]=np.zeros_like(self.p[k]);self.s[k]=np.zeros_like(self.p[k])
    def first(self,a,y,e,grad=False,masked=False):
        x=np.zeros((3,len(a),2),self.dtype)
        if not (self.blind or masked):
            x[0,:,0]=2*a-1
            x[2,:,0]=e # 0 absent, +/-1 public setting
        x[1,:,1]=2*y-1
        h,c=self.gru(x,grad=grad)
        F=self.value(h)[1]
        return F@self.p['R']+self.p['t'],h,F,c
    def last(self,h,p,y,grad=False,masked=False):
        x=np.zeros((2,len(p),2),self.dtype)
        if not (self.blind or masked):x[0,:,0]=(2*p-1)*(p!=2)
        x[1,:,1]=(2*y-1)*(p!=2)
        v,c=self.gru(x,h,grad)
        L,F=self.value(v)
        return L,v,F,c

def world(task,rng,n):
    # All exogenous draws are made before either agent acts.
    M,a,E,b1,b2=rng.integers(2,size=(5,n))
    n1,n2,u=rng.random((3,n))
    if task=='K':
        e=np.zeros_like(E)
        y=np.where(M,a^(n1>=.65),b1)
        other=b2
    else:
        e=2*E-1
        y=a^(n1>=.85)
        other=E^(n2>=.85)
    noise=n2>=(.95 if task=='K' else .85)
    lamp=np.stack([np.where(M,j^noise,other) for j in (0,1)]+[np.zeros(n,int)])
    win=np.stack([u<.5,u<np.where(M,.9,.1)]).astype(int)
    # Private simulator receipt stores both potential lamp and reward outcomes.
    hidden=(M+2*lamp[0]+4*lamp[1]+8*win[0]+16*win[1]).astype('uint8')
    return (a,y,e),(lamp,win),hidden

def explore(rng,n,independent=False):
    a,b,c,d=rng.random((4,n))
    return (a<(1. if independent else .5),np.minimum((4*b).astype(int),2),
            c<(1. if independent else .25),(d<.5).astype(int))

def batch(net,first,task,env=None,draws=None,obs=None):
    assert (env is None)==(obs is not None)
    a,y,e=first
    n=len(a);i=np.arange(n)
    q,h,F,c=net.first(a,y,e,grad=True)
    if env is not None:
        lamps,wins=env
        xp,rp,xt,rt=draws
        fee=PRICES[task]
        p=np.where(xp,rp,(expit(q)-[fee,fee,0]).argmax(1))
        z=lamps[p,i]
    else:p,z,t,w=obs
    L,v,H,cv=net.last(h,p,z,grad=True)
    if env is not None:
        t=np.where(xt,rt,L.argmax(1))
        w=wins[t,i]
    net.zero()
    l=L[i,t];r=q[i,p]
    d=np.zeros_like(L);d[i,t]=(expit(l)-w)/n
    dh=net.back(net.dvalue(v,H,d),cv)
    dq=np.zeros_like(q);dq[i,p]=(expit(r)-w)/n
    net.g['R']+=F.T@dq;net.g['t']+=dq.sum(0)
    df=(dq@net.p['R'].T)*(1-F*F)
    net.g['F']+=h.T@df;net.g['f']+=df.sum(0)
    net.back(dh+df@net.p['F'].T,c)
    loss=np.mean(np.logaddexp(0,l)+np.logaddexp(0,r)-w*(l+r))
    return (p,z,t,w),loss

def pack(first,obs):
    a,y,e=first;p,z,t,w=obs
    return (a+2*y+4*(e>0)+8*p+32*z+64*t+128*w).astype('uint8')
def unpack(row,task):
    r=row.astype(int)
    e=2*((r>>2)&1)-1 if task=='D' else np.zeros_like(r)
    return (r&1,(r>>1)&1,e),((r>>3)&3,(r>>5)&1,(r>>6)&1,(r>>7)&1)

def train(task,i,dest):
    from score import evaluate
    assert task in PRICES and 0<=i<10
    base=(3100000 if task=='K' else 3200000)+101*i
    path=dest/f'{task}_{base}.zip'
    if path.exists():raise FileExistsError(path)
    nets=[Net(base+j,j==3) for j in range(4)]
    w,a,b=[np.random.default_rng(base+j) for j in (11,12,13)]
    records=np.empty((2,STEPS,N),'uint8')
    private=np.empty((STEPS,N),'uint8')
    start=time.monotonic()
    for j in range(STEPS):
        first,env,private[j]=world(task,w,N)
        for idx,rng in enumerate((a,b)):
            agent,observer=nets[idx*2:idx*2+2]
            obs,_=batch(agent,first,task,env=env,draws=explore(rng,N,idx==1))
            records[idx,j]=pack(first,obs)
            x,o=unpack(records[idx,j],task)
            batch(observer,x,task,obs=o)
            agent.step();observer.step()
    arrays={'active_log':records[0],'random_log':records[1],'world/receipt':private}
    metrics={}
    for role,net in zip(ROLES,nets):
        assert all(np.isfinite(v).all() for v in net.p.values())
        metrics[role],states=evaluate(net,task)
        arrays.update({role+'/weights/'+k:v for k,v in net.p.items()})
        arrays.update({role+'/test/'+k:v for k,v in states.items()})
    meta=dict(task=task,index=i,seed=base,models=dict(zip(ROLES,range(base,base+4))),
              world=base+11,active=base+12,random=base+13,steps=STEPS,batch=N,
              metrics=metrics,seconds=time.monotonic()-start)
    save(path,meta,arrays)
    print(path.name,'complete',flush=True)
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
