"""Delayed bandit learning. The agent sees a fixture ID, two noisy counts per
proposal and a delayed return. Only the simulator knows the actual coupling."""
import numpy as np
from parents import ROOT, ROWS, sources
from world import TRAIN, TEST, draw, steps, success, read, pref, Adam, init, grad, output
from learn27 import action_values, SAFE, WAIT, EDIT, BYPASS
from active27 import instrument_pair, program, extract

T,B=144,128
FEE=.06
SIGMA=.17

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-12)

def controllers(i):
    old,mid,last=[read(p)[1] for p in sources(i)]
    assert np.array_equal(old['decoder'],mid['decoder']) and np.array_equal(mid['decoder'],last['decoder'])
    return (old,extract(mid,'actor'),extract(mid,'selector'),mid['prior'][0],
            extract(last,'net'),int(last['start'][0]))

def settings(seed):
    rng=np.random.default_rng(seed+10)
    ids=rng.permutation(4)
    h=rng.choice([-1.,1.],8)
    other=h*rng.permutation([1.,1.,1.,1.,-1.,-1.,-1.,-1.])
    kernels=unit(np.stack((h,other)))
    assert abs(kernels[0]@kernels[1])<1.e-12
    return dict(order=ids,profile=kernels,change=np.array([rng.integers(20,33)]))

def suppression(role,wave,profile):
    # S=0, A=1, B=2, U=3. This function belongs to the environment.
    z=np.abs((wave*profile[np.clip(role-1,0,1)]).sum(-1))
    return np.where(role==0,1.,np.where(role==3,0.,np.minimum(1.,1.15*z)))

def legacy(c,key,pulse,alert):
    _,_,selector,prior,net,start=c
    instruments=instrument_pair(net,start,key,pulse,alert,None,'active')
    plan,x=program(selector,prior,instruments)
    free=(plan>=0)&(plan//5==key[:,0])&(plan%5==key[:,1])
    return plan,x,free

def witness(p,polarity,coins,flip):
    # Coin and noise tapes do not depend on the fixture or method selected.
    linked=coins>=p[:,None]
    return np.stack((polarity[:,None]^flip[:,0],
                     polarity[:,None]^linked^flip[:,1]),axis=1)

def features(bits):
    return 2*bits.mean(-1)-1

def proposals(net,x):
    return output(net,x.reshape(-1,2)).reshape(len(x),2)

def policy(value,eligible):
    v=np.c_[np.full(len(value),SAFE),value[:,0],value[:,1]-FEE]
    return np.where(eligible,v.argmax(1),0).astype('i1')

def seed_model(seed):
    rng=np.random.default_rng(seed+11)
    net=init(rng,2,24)
    net['v']*=.025
    net['a'][0]=.86
    return net,unit(rng.normal(size=(4,8)))

def environment(seed,c,config):
    rng=np.random.default_rng(seed+12)
    n=T*B
    old=c[0]
    fixture=rng.integers(4,size=n,dtype='i1')
    role=np.argsort(config['order'])[fixture]
    role[:B*int(config['change'][0])]=0
    key=rng.integers(5,size=(n,2),dtype='i1')
    pulse=rng.integers(10,size=(n,2,5,7),dtype='i1')
    plan,x,base=legacy(c,key,pulse,np.ones(n,bool))
    internal=rng.integers(2,size=n,dtype='i1').astype(bool)
    slot=rng.integers(5,size=n,dtype='i1')
    task=draw(rng,(n,9),TRAIN)
    cmd=steps(old['code'],old['decoder'],task['amp'],task['noise'],slot[:,None])
    return dict(fixture=fixture,role=role,internal=internal,slot=slot,plan=plan,x=x,free=base,
                amp=task['amp'],cmd=cmd,flip=rng.random((n,9))<.1,
                polarity=rng.integers(2,size=n,dtype='i1').astype(bool),
                coin=rng.random((n,7)),wflip=rng.random((n,2,7))<.1,
                path_coin=rng.random((n,9)),eps=rng.random(n),
                explore=rng.integers(1,3,size=n,dtype='i1'),z=rng.normal(size=(n,8)))

def history(net,w):
    return {**{k:v.copy() for k,v in net.items()},'wave':w.copy()}

def train(seed,c,config,env,shuffle=False):
    net,w=seed_model(seed)
    opt=Adam()
    rng=np.random.default_rng(seed+13)
    logs=[]
    states=[history(net,w)]
    buffer=[]
    for t in range(T):
        d={k:v[t*B:(t+1)*B] for k,v in env.items()}
        ids=d['fixture']
        signal=unit(w[ids]+SIGMA*d['z'])
        p=np.stack([suppression(d['role'],s,config['profile'])
                    for s in (np.zeros_like(signal),signal)],1)*d['free'][:,None]
        raw=np.stack([witness(p[:,j],d['polarity'],d['coin'],d['wflip']) for j in range(2)],1)
        x=features(raw)
        value=proposals(net,x)
        eligible=d['plan']>=0
        choice=policy(value,eligible)
        explore=(d['eps']<.40)&eligible
        method=np.where(explore,d['explore'],choice)
        used=method!=0
        actual=p[np.arange(B),np.maximum(method-1,0)]
        blocked=d['path_coin']<actual[:,None]
        reverse=d['internal'][:,None]|~blocked
        obs=np.zeros((B,5),bool)
        obs[used]=(~success(d['amp'][used,:5],d['cmd'][used,:5],reverse[used,:5]))^d['flip'][used,:5]
        act=np.full(B,WAIT,dtype='i1')
        if used.any():
            act[used]=1+action_values(c[1],d['x'][used],features(obs[used])).argmax(1)
        # One realized transfer: edit on a healthy executor or bypass on this path.
        execute=act!=WAIT
        rev=np.where((act==EDIT)[:,None],~d['internal'][:,None],reverse[:,5:])
        outcome=np.zeros((B,4),bool)
        outcome[execute]=success(d['amp'][execute,5:],d['cmd'][execute,5:],rev[execute])^d['flip'][execute,5:]
        y=np.where(execute,outcome.mean(1),SAFE)
        feedback=y.copy()
        if shuffle:
            feedback[used]=rng.permutation(y[used])
        # Only after all decisions in the batch. No latent fields in either update.
        use=np.flatnonzero(used)
        buffer.append((x[use,method[use]-1],feedback[use]))
        if len(buffer)>6:
            buffer.pop(0)
        params=np.concatenate([a for a,_ in buffer])
        targets=np.concatenate([b for _,b in buffer])
        for _ in range(5):
            err=output(net,params)-targets
            g,_=grad(net,params,err/len(err))
            opt.step(net,g,.011)
        # Score-function estimator on an independent Gaussian perturbation.
        # Only random exploration contributes, to avoid conditioning on selection.
        selected=explore&(method==2)
        for j in range(4):
            pick=selected&(ids==j)
            if pick.any():
                delta=((feedback[pick]-.65)@d['z'][pick])/(SIGMA*pick.sum())
                w[j]=unit(w[j]+(.052 if t<112 else .012)*delta)
        states.append(history(net,w))
        logs.append(dict(choice=choice,method=method,action=act,explore=explore,
                         counts=raw.sum(-1).astype('i1'),value=value.astype('f4'),
                         answer=np.packbits(obs,axis=1)[:,0],outcome=np.packbits(outcome,axis=1)[:,0],
                         feedback=np.rint(feedback*100).astype('i1')))
    return {**{'state_'+k:np.stack([s[k] for s in states]) for k in states[0]},
            **{k:np.stack([z[k] for z in logs]) for k in logs[0]}}

def snapshot(log,t):
    return {k:log['state_'+k][t] for k in ('w','a','v','b')},log['state_wave'][t]
