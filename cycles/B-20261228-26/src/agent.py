"""Train two scalar neural value functions. Input excludes simulator state."""
import numpy as np
from world import init,grad,Adam,output,training,EDIT,COST,pref

def learn(seed,x,y):
    rng=np.random.default_rng(seed)
    m=init(rng,x.shape[1],24)
    opt=Adam()
    losses=[]
    for i in range(2000):
        batch=rng.integers(len(y),size=256)
        difference=output(m,x[batch])-y[batch]
        g,_=grad(m,x[batch],difference/len(batch))
        opt.step(m,g,.009 if i<1700 else .0012)
        losses.append(np.mean(difference**2))
    return m,np.array(losses)

def features(h,r,t=None):
    cols=[2*h-1.,(r==0).astype(float),(r==1).astype(float)]
    if t is not None:
        cols.append(np.where(r==2,0.,2*t-1.))
    return np.stack(cols,-1)
def samples(d):
    bits=np.unpackbits(d['fail'],axis=1)
    return bits[:,:4].mean(1),d['route'],bits[:,4:9].mean(1)

def fit(seed,a,b):
    # Evaluate a real candidate write and learn the change in later success.
    e=training(seed+101,a,b,32768,True)
    h,r,t=samples(e)
    editor,le=learn(seed+102,features(h,r,t),e['gain'])
    q=training(seed+103,a,b,32768,False)
    h,r,t=samples(q)
    write=output(editor,features(h,r,t))>EDIT
    q['write']=write
    q['return']=np.where(write,q['gain']-EDIT,0.)
    selector,lq=learn(seed+104,features(h,r),q['return'])
    data=dict(**pref('e',e),**pref('q',q),**pref('editor',editor),
              **pref('selector',selector),e_loss=le,q_loss=lq)
    return editor,selector,data

def choose(editor,selector,h):
    n=len(h)
    ch=np.broadcast_to(np.arange(2),(n,5,2))
    z=features(np.broadcast_to(h[...,None],ch.shape),ch)
    q=output(selector,z.reshape(-1,3)).reshape(n,10)-COST
    y=features(h,np.full_like(h,2),np.zeros_like(h))
    direct=output(editor,y.reshape(-1,4)).reshape(n,5)-EDIT
    values=np.c_[q,direct,np.zeros(n)]
    return values.argmax(1).astype('i1'),values

def apply(editor,h,plan,obs):
    k=np.arange(len(h))
    slot=np.where(plan<10,plan//2,plan-10).clip(max=4)
    r=np.where(plan<10,plan%2,2)
    t=np.where(r==2,0.,obs[k,slot,r.clip(max=1)])
    utility=output(editor,features(h[k,slot],r,t))-EDIT
    loc=np.where((plan!=15)&(utility>0.),slot,5)
    return loc.astype('i1'),t,utility
