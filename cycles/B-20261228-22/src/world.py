"""Four devices. The experimenter alone sees the types and potential outcomes."""
import numpy as np
N=1024
TRAIN=16384
def histories(rng,c):
    shape=c.shape+(32,)
    truth=rng.random(shape+(1,))<.5
    fault=rng.random(shape+(3,))<.5
    return truth^np.where(c[...,None,None],fault[...,:1],fault)^(rng.random(fault.shape)<.2)

def training(seed):
    rng=np.random.default_rng(seed+11)
    key=rng.random()<.5
    c=rng.random(TRAIN)<.5
    data=histories(rng,c)
    action=rng.random(TRAIN)<.5
    noise=rng.random(TRAIN)<.06
    return dict(train=data,action=action,y=action^c^key^noise,train_c=c,train_noise=noise,key=np.array(key))

def wiring(order):
    src,mid,target,dummy=order.T
    a=np.zeros_like(order)
    r=np.arange(len(src))
    a[r,mid]=src+1
    a[r,target]=mid+1
    b=a.copy()
    b[r,mid]=dummy+1
    return a,b

def panel(seed,key):
    rng=np.random.default_rng(seed+51)
    order=rng.random((N,4)).argsort(1).astype('i1')
    c=rng.random((N,4))<.5
    obs=histories(rng,c)
    flip=c^key
    graph,twin=wiring(order)
    drive=rng.random((N,32,5))<.5
    common=np.repeat(drive[:,:,:1],5,axis=-1)
    err=rng.random((N,32,4))<.06
    def meter(x,g):
        return np.take_along_axis(x,g[:,None,:],axis=2)^err
    assert np.array_equal(meter(common,graph),meter(common,twin))
    return dict(order=order,c=c,history=obs,flip=flip,graph=graph,twin=twin,drive=drive,
                common=common,err=err,meter=meter(drive,graph),twin_meter=meter(drive,twin),
                passive_meter=meter(common,graph),noise=rng.random((N,3,4))<.06)

def outcomes(d,case):
    src,mid,target,dummy=d['order'].T
    r=np.arange(len(src))
    g=d['twin'] if case=='twin' else d['graph']
    f=d['flip'].copy()
    if case=='reverse':
        f[r,src]^=True
    v=np.zeros((len(src),5,2),bool)
    v[:,0,1]=True
    for noise in d['noise'].transpose(1,0,2):
        v[:,1:]=v[r[:,None],g]^f[...,None]^noise[...,None]
        if case=='short':
            v[r,src+1]=[False,True]
    extra=f[r,dummy if case=='twin' else src] if case!='short' else False
    parity=f[r,target]^f[r,mid]^extra
    p0=.5+(parity*1.-.5)*.88**(2 if case=='short' else 3)
    return np.stack([p0,1.-p0],-1),v[r,target+1]
