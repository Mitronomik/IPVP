"""Synchronous actor-critic. Decisions receive observations, never task labels or probabilities."""
import numpy as np
from market import H,train_tape
from neural import Adam

STEPS=320
B=128
D=15
WIDTH=24
def init(rng):
    return dict(w=rng.normal(0,.27,(D,WIDTH)),b=np.zeros(WIDTH),
                v=rng.normal(0,.07,(WIDTH,4)),c=np.zeros(4))

def forward(net,x):
    h=np.tanh(x@net['w']+net['b'])
    return h@net['v']+net['c']

def soft(z):
    exp=np.exp(z-z.max(axis=-1,keepdims=True))
    return exp/exp.sum(axis=-1,keepdims=True)

def rollout(p,t,policy,net=None,rng=None,schedule=None):
    n=len(t['life'])
    train=policy=='train'
    row=np.arange(n)
    life=t['life']
    remain=np.zeros(n,int)
    src=np.zeros(n,int)
    item=np.zeros(n,int)
    rating=np.zeros(n)
    count=np.zeros((n,2))
    accept=np.zeros((n,2))
    payoff=np.zeros((n,2))
    used=np.zeros((n,2))
    last=np.zeros((n,2))
    current=np.full(n,int(policy=='R_only'),int)
    act=np.zeros((n,H),'int8')
    actual=np.zeros((n,H))
    expected=np.zeros_like(actual)
    stock=np.zeros_like(act)
    acquired=np.zeros_like(act)
    origin=np.full((n,H),-1,'int16')
    obs=np.empty((n,H,D))
    for j in range(H):
        have=remain>0
        stock[:,j]=remain
        if net is not None:
            x=obs[:,j]
            x[:,0]=(H-j)/H
            x[:,1]=life-3
            x[:,2]=remain/4
            x[:,3]=(1-2*src)*have
            x[:,4]=rating*have
            x[:,5:7]=count/8
            x[:,7:9]=accept
            x[:,9:11]=payoff
            x[:,11:13]=used/8
            x[:,13:15]=last
            if policy=='blind':
                x[:,5:]=0.
            z=forward(net,x)[:,:3]
            if train:
                action=(rng.random((n,1))>np.cumsum(soft(z),axis=1)[:,:2]).sum(1)
            else:
                if policy in ('no_N','no_R','no_A'):
                    z[:,['no_N','no_R','no_A'].index(policy)]=-np.inf
                action=z.argmax(1)
        elif schedule is not None:
            action=schedule[:,j]
        else:
            action=np.where(have,2,current)
        act[:,j]=action
        get=action!=2
        serve=(~get)&have
        # Apply the model which was active at the start of this step.
        rows=row[serve]
        s=src[rows]
        ids=item[rows]
        q=p['prob'][s,ids]
        if train:
            wins=rng.binomial(2048,q)
        else:
            wins=t['tape'][t['pair'][rows],j,t['key'][s,ids]]
        reward=wins/2048.-.52
        actual[rows,j]=reward
        expected[rows,j]=q-.52
        origin[rows,j]=s*p['choice'].shape[1]+ids
        remain[rows]-=1
        used[rows,s]+=1
        payoff[rows,s]=.55*payoff[rows,s]+.45*np.clip(reward/.025,-2,2)
        # Reveal one chosen offer only. A refusal leaves existing knowledge in place.
        rows=row[get]
        s=action[rows].astype(int)
        ids=t['jobs'][rows,j,s]
        ok=p['choice'][s,ids]!=0
        origin[rows,j]=s*p['choice'].shape[1]+ids
        acquired[rows,j]=ok
        count[rows,s]+=1
        accept[rows,s]=.5*accept[rows,s]+.5*(2.*ok-1.)
        last[rows]=0.
        last[rows,s]=1.
        if policy=='alternate':
            current[rows]=1-s
        if policy=='stay':
            current[rows]=np.where(ok,s,1-s)
        dest=rows[ok]
        remain[dest]=life[dest]
        src[dest]=s[ok]
        item[dest]=ids[ok]
        rating[dest]=np.clip((p['cue'][s[ok],ids[ok]]/2048.-.5)/.05,-2.,2.)
    if train:
        return obs,act,actual
    return dict(act=act,actual=actual,expected=expected,stock=stock,acquired=acquired,origin=origin)

def update(net,opt,obs,act,actual,step):
    x=obs.reshape(-1,D)
    h=np.tanh(x@net['w']+net['b'])
    out=h@net['v']+net['c']
    v=out[:,3].reshape(-1,H)
    adv=np.zeros_like(v)
    # Undiscounted finite horizon with generalised advantage estimation.
    adv[:,-1]=actual[:,-1]/.025-v[:,-1]
    for j in range(H-2,-1,-1):
        adv[:,j]=actual[:,j]/.025+v[:,j+1]-v[:,j]+.93*adv[:,j+1]
    a=(adv.ravel()-adv.mean())/(adv.std()+1.e-6)
    probs=soft(out[:,:3])
    logp=np.log(probs+1.e-14)
    entropy=-(probs*logp).sum(1)
    grad=probs.copy()
    grad[np.arange(len(x)),act.ravel()]-=1.
    grad=grad*a[:,None]+.025*probs*(logp+entropy[:,None])
    delta=np.column_stack([grad,-.12*adv.ravel()])/len(x)
    dh=(delta@net['v'].T)*(1.-h*h)
    g=dict(w=x.T@dh,b=dh.sum(0),v=h.T@delta,c=delta.sum(0))
    opt.step(net,g,.011*(1.-.75*step/STEPS))
    return [actual.mean(),entropy.mean(),np.mean(adv**2),*(np.bincount(act.ravel(),minlength=3)/act.size)]

def train_net(p,seed):
    rng=np.random.default_rng([seed,370])
    net=init(rng)
    opt=Adam()
    curve=[]
    for step in range(STEPS):
        runs=rollout(p,train_tape(p,rng,B),'train',net,rng)
        curve.append(update(net,opt,*runs,step))
    return net,np.array(curve)
