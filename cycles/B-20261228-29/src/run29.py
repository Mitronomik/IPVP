"""One-bit intervention stream. No paired observations in training."""
import sys
import copy
import numpy as np
from registry import ROWS, source, digest, path
from apparatus import read, save, same
from neural import Adam

B, SWITCH, END, N = 128, 96, 416, 256
SCALES = ('linear','tanh','cubic')
KEYS = ('W','b','V','c','U','e')


def draw(rng,n):
    u = rng.uniform(.50,.90,(n,1))
    moving = u*[-1,1]+rng.uniform(-.04,.04,(n,2))
    still = u*rng.choice([-1,1],(n,1))+rng.uniform(-.04,.04,(n,2))
    ref = rng.uniform(.50,.90,(n,1))*[-1,1]+rng.uniform(-.04,.04,(n,2))
    return (np.stack([-moving,still,moving],axis=1),ref,rng.choice([-1,1],(n,1)),
            rng.uniform(.75,1.25,(n,1)),rng.uniform(-.25,.25,(n,1)))


def scale(y,i):
    if i==0: return y
    if i==1: return np.tanh(1.7*y)
    if i==2: return .35*y+.80*y*y*y
    raise ValueError(i)


def view(scene,idx,polarity,arm,key,i=0):
    levels,ref,order,gain,shift=scene
    obj=levels[np.arange(len(idx)),idx]
    direction=np.where(arm[:,None]==key,1,order)
    obs=scale(shift+gain*polarity[:,None]*obj,i)
    aux=scale(shift+gain*polarity[:,None]*ref*direction,i)
    return np.column_stack((obs,aux*(arm[:,None]!=0),arm==1,arm==2))


def panel(rng,key):
    s=draw(rng,N)
    inputs=np.empty((3,3,N,3,2,6))
    for arm,scale_id,d,p in np.ndindex(3,3,3,2):
        inputs[arm,scale_id,:,d,p]=view(s,np.full(N,d),np.full(N,1-2*p),np.full(N,arm),key,scale_id)
    assert np.array_equal(inputs[:,:,:,0,:,:2],inputs[:,:,:,2,::-1,:2])
    return dict(test=inputs,levels=s[0],reference=s[1],order=s[2],gain=s[3],shift=s[4])


def initialize(rng,parent):
    return dict(W=np.vstack([parent['live_state_w'][-1],rng.normal(0,.40,(4,24))]),
                b=parent['live_state_b'][-1].copy(),V=rng.normal(0,.23,(24,4)),
                c=np.zeros(4),U=rng.normal(0,.20,(4,3)),e=np.full(3,.4))


def forward(m,x):
    h=np.tanh(x@m['W']+m['b'])
    z=np.tanh(h@m['V']+m['c'])
    return h,z,z@m['U']+m['e']


def learn(m,opt,x,a,y,head=False):
    for _ in range(4):
        h,z,q=forward(m,x)
        dq=np.zeros_like(q)
        ix=(np.arange(len(x)),a)
        dq[ix]=(q[ix]-y)/len(x)
        grad=dict(U=z.T@dq,e=dq.sum(0))
        if not head:
            dz=(dq@m['U'].T)*(1-z*z)
            dh=(dz@m['V'].T)*(1-h*h)
            grad.update(V=h.T@dz,c=dz.sum(0),W=x.T@dh,b=dh.sum(0))
        opt.step(m,grad,.006)


def explore(rng,score,rate):
    return np.where(rng.random(B)<rate,rng.integers(3,size=B),score.argmax(axis=-1))


def fit(row):
    parent=source(row)
    _,old=read(parent)
    setup,world,agent,noise,control,test=[np.random.default_rng(s) for s in
                                          np.random.SeedSequence(row['seed']).spawn(6)]
    key=int(setup.integers(1,3))
    model=initialize(setup,old)
    assert model['W'].shape==(6,24)
    opt=Adam()
    values=np.zeros(3)
    log={k:[] for k in ('arm','action','bit','state','polarity','flip','shuffled')}
    weights={k:[] for k in KEYS}
    gates=[values.copy()]
    steps=[]
    for t in range(END):
        if t%8==0:
            steps.append(t)
            for k in KEYS: weights[k].append(model[k].copy())
        if t==SWITCH:
            head,shuffle=copy.deepcopy(model),copy.deepcopy(model)
            head_opt,shuffle_opt=copy.deepcopy(opt),copy.deepcopy(opt)
        arm=explore(agent,values,.45)
        scene=draw(world,B)
        idx=world.integers(3,size=B)
        sign=np.ones(B,dtype=int) if t<SWITCH else world.choice([-1,1],B)
        x=view(scene,idx,sign,arm,key)
        a=explore(agent,forward(model,x)[2],.35)
        flip=noise.random(B)<.10
        bit=((idx+a==2)^flip).astype(float)
        for k in range(3):
            used=arm==k
            if used.any():
                values[k]=.9*values[k]+.1*(bit[used].mean()-.07*(k!=0))
        gates.append(values.copy())
        learn(model,opt,x,a,bit)
        if t>=SWITCH:
            perm=control.permutation(bit)
            log['shuffled'].append(perm)
            learn(head,head_opt,x,a,bit,True)
            learn(shuffle,shuffle_opt,x,a,perm)
        for k,v in zip(('arm','action','bit','state','polarity','flip'),(arm,a,bit,idx,sign,flip)):
            log[k].append(v)
    data={k:np.asarray(v,dtype=np.int8) for k,v in log.items()}
    for k in KEYS:
        data['trace_'+k]=np.stack(weights[k]+[model[k]])
        data['head_'+k]=head[k]
        data['shuffle_'+k]=shuffle[k]
    data.update(gate=np.stack(gates),steps=np.array(steps+[END]),**panel(test,key))
    for label,m in [('warm',{k:data['trace_'+k][SWITCH//8] for k in KEYS}),('final',model)]:
        _,z,q=forward(m,data['test'][key])
        data[label+'_z']=z
        data[label+'_action']=q.argmax(-1).astype(np.int8)
    return dict(**row,key=key,parent_sha256=digest(parent),switch=SWITCH,end=END,
                scales=list(SCALES),arms=['none','1','2'],states=[-1,0,1],actions=[-1,0,1],
                polarities=[1,-1]),data


if __name__=='__main__':
    mode,index=sys.argv[1:]
    row=ROWS[int(index)]
    target=path(row)
    if mode=='fit': assert not target.exists()
    meta,d=fit(row)
    if mode=='fit': save(target,meta,d)
    else: assert mode=='verify'
    saved,arrays=read(target)
    assert saved==meta
    same(d,arrays)
    print(index,row['seed'],digest(target),'OK')
