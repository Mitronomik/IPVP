"""The scheduler observes only spent actions and their sampled net rewards."""
import numpy as np
from world38 import H,BUDGET,train_reward
from neural import Adam

D,WIDTH=11,24
STEPS,BATCH=500,128
POINTS=[100,200,300,400,500]
def init(rng):
    return dict(w=rng.normal(0,.27,(D,WIDTH)),b=np.zeros(WIDTH),
                v=rng.normal(0,.08,(WIDTH,4)),c=np.zeros(4))

def soft(x):
    y=np.exp(x-x.max(axis=-1,keepdims=True))
    return y/y.sum(axis=-1,keepdims=True)

def forward(net,x):
    return np.tanh(x@net['w']+net['b'])@net['v']+net['c']

def play(net,reward,rng=None,mode='net'):
    # No dates of change, probabilities, task types or feedback from waiting.
    n=len(reward)
    state=np.zeros((n,H,D))
    remaining=np.full(n,BUDGET)
    history=np.zeros((n,8))
    gap=np.zeros(n)
    actions=np.full((n,H),2,dtype='int8')
    paid=np.zeros((n,H))
    for j in range(H):
        x=state[:,j]
        x[:,0]=(H-j)/H
        x[:,1]=remaining/BUDGET
        x[:,2]=np.minimum(gap/6.,2.)
        if mode!='blind':
            x[:,3:]=history
        z=forward(net,x)[:,:3]
        if mode=='no_wait':
            z[:,2]=-np.inf
        if rng is None:
            action=z.argmax(1)
        else:
            action=(rng.random((n,1))>np.cumsum(soft(z),axis=1)[:,:2]).sum(1)
        action[remaining==0]=2
        actions[:,j]=action
        ids=np.flatnonzero(action<2)
        src=action[ids]
        value=reward[ids,j,src]
        paid[ids,j]=value
        remaining[ids]-=1
        gap+=1
        gap[ids]=0
        y=np.clip(value/.02,-2.,2.)
        history[ids,0]=1.
        history[ids,1]=y
        history[ids,2]=.70*history[ids,2]+.30*y
        history[ids,3]=.50*history[ids,3]+.50*np.sign(y)
        history[ids,4+src]=.55*history[ids,4+src]+.45*y
        history[ids,6+src]+=1./BUDGET
    return actions,state,paid

def step(net,opt,actions,state,reward,k):
    x=state.reshape(-1,D)
    h=np.tanh(x@net['w']+net['b'])
    z=h@net['v']+net['c']
    v=z[:,3].reshape(-1,H)
    adv=np.zeros_like(v)
    adv[:,-1]=reward[:,-1]/.02-v[:,-1]
    for j in range(H-2,-1,-1):
        adv[:,j]=reward[:,j]/.02+v[:,j+1]-v[:,j]+.93*adv[:,j+1]
    active=x[:,1]>0
    norm=(adv.ravel()-adv.ravel()[active].mean())/(adv.ravel()[active].std()+1.e-6)
    p=soft(z[:,:3])
    logp=np.log(p+1.e-14)
    entropy=-(p*logp).sum(1)
    grad=p.copy()
    grad[np.arange(len(x)),actions.ravel()]-=1.
    grad=grad*norm[:,None]+.025*p*(logp+entropy[:,None])
    grad[~active]=0.
    delta=np.column_stack([grad,-.10*adv.ravel()])/len(x)
    dh=(delta@net['v'].T)*(1-h*h)
    g=dict(w=x.T@dh,b=dh.sum(0),v=h.T@delta,c=delta.sum(0))
    opt.step(net,g,.009*(1.-.75*k/STEPS))
    return [reward.sum(1).mean(),entropy[active].mean(),np.mean(adv**2),
            (actions<2).sum(1).mean(),active.mean()]

def train(p,valid,seed):
    rng=np.random.default_rng([seed,380])
    net=init(rng)
    opt=Adam()
    curve,models,values=[],[],[]
    for k in range(STEPS):
        reward=train_reward(p,rng,BATCH)
        action,state,received=play(net,reward,rng)
        curve.append(step(net,opt,action,state,received,k))
        if k+1 in POINTS:
            models.append({key:v.copy() for key,v in net.items()})
            values.append(play(net,valid)[2].sum(1).mean())
    weights={k:np.stack([m[k] for m in models]) for k in net}
    return models[np.argmax(values)],dict(**weights,curve=np.array(curve),selection=np.array(values))

def fixed(reward,threshold,rest):
    # Consecutive failures trigger a pause. On a failed check the pause repeats.
    n=len(reward)
    actions=np.full((n,H),2,'int8')
    failures=np.zeros(n,int)
    used=np.zeros(n,int)
    next_time=np.zeros(n,int)
    for j in range(H):
        ids=np.flatnonzero((used<BUDGET)&(j>=next_time))
        src=used[ids]%2
        actions[ids,j]=src
        used[ids]+=1
        failures[ids]=np.where(reward[ids,j,src]>0,0,failures[ids]+1)
        next_time[ids]=j+1+rest*(failures[ids]>=threshold)
    return actions

def total(arr,acts):
    return np.where(acts==2,0.,np.take_along_axis(arr,(acts%2)[:,:,None],axis=-1)[:,:,0]).sum(1)

GRID=[(k,d) for k in range(1,5) for d in [*range(11),H]]
def tune(valid):
    scores=np.array([total(valid,fixed(valid,k,d)).mean() for k,d in GRID])
    return GRID[scores.argmax()],scores
