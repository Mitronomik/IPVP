"""Simulated bench. Only public observations cross the training boundary."""
import numpy as np

N=256
TRAIN=32768
K=5
S=6
LENGTH=6
PANELS=['common','separate','two','four']
GROUP=[3,1,2,4]


def wiring(rng,n,g):
    # Randomly permute the six instruments and the five lines, including empty lines.
    ports=rng.random((n,K)).argsort(1)
    sensors=rng.random((n,S)).argsort(1)
    owner=np.array([0]*g+list(range(1,6-g))+[-1])
    ordered=owner[sensors]
    return np.where(ordered<0,-1,ports[np.arange(n)[:,None],ordered]).astype('i1')


def pairs(rng,connected,decoy,rounds):
    # Same pre-pulse display for all real gauges, using a different specimen each round.
    # After the pulse it is the toggled line state plus an independent transition error.
    shape=connected.shape+(rounds,)
    base=rng.random(shape[:-2]+(1,rounds))<.5
    noise=decoy[...,None]
    before=np.where(noise,rng.random(shape)<.5,base)
    after=np.where(noise,rng.random(shape)<.5,base^connected[...,None]^(rng.random(shape)<.05))
    return np.stack([before,after],-1)


def training(seed,step):
    """Unlabelled stream from one uniformly random port. Never return truth or wiring."""
    rng=np.random.default_rng(seed+step)
    line=wiring(rng,TRAIN,3)
    port=rng.integers(K,size=(TRAIN,1))
    connected=(line==port)
    record=pairs(rng,connected,line<0,LENGTH+int(step==1))
    if step==1:
        return {'pairs':record}
    # Independent random drift per line before bypass. On the bypassed line drift is zero.
    truth=rng.random((TRAIN,1))<.5
    drift=rng.random((TRAIN,K))<.5
    offset=np.take_along_axis(drift,line,axis=1)&~connected
    obs=truth^offset^(rng.random(line.shape)<.20)
    obs=np.where(line<0,rng.random(line.shape)<.5,obs)
    # A fresh reading after restarting: a new fault, fresh read noise, anonymous channel.
    witness=rng.integers(S,size=(TRAIN,1))
    broken=np.take_along_axis(line,witness,axis=1)<0
    later=np.where(broken,rng.random(truth.shape)<.5,
                   truth^(rng.random(truth.shape)<.10)^(rng.random(truth.shape)<.12))
    return {'pairs':record,'reading':obs,'later':later[:,0]}


def panel(seed,g):
    # Identical generator draw shapes across layouts. Same initial record even for independent lines.
    rng=np.random.default_rng(seed+11)
    line=wiring(rng,N,g)
    connected=line[:,None,:]==np.arange(K)[None,:,None]
    loss=line<0
    tape=pairs(rng,connected,np.broadcast_to(loss[:,None,:],connected.shape),LENGTH+1)
    display=rng.random((N,1))<.5
    truth=np.column_stack([display,~display])
    passive=np.where(loss,rng.random((N,S))<.5,display)
    # Counterfactual potential outcomes. All relevant lines match the display before repair.
    # Each twin uses the same exogenous noise for every choice, including the sham.
    read_noise=rng.random((N,1,1,S))<.20
    mask=np.concatenate([connected,np.zeros((N,1,S),bool)],1)
    raw=np.where(mask[:,:,None,:],truth[:,None,:,None],display[:,None,None,:])
    reading=np.where(loss[:,None,None,:],rng.random((N,1,1,S))<.5,raw^read_noise)
    assert np.array_equal(reading[:,:,0]^reading[:,:,1],mask)
    return dict(line=line,tape=tape,passive=passive,truth=truth,reading=reading,
                lottery=rng.random((N,K)),coin=rng.random(N)<.5,
                sensor_lottery=rng.random((N,S)),order=rng.random((N,K)).argsort(1).astype('i1'))


def extra_pairs(seed,lines,rounds,stream):
    rng=np.random.default_rng(seed+stream)
    connected=lines[:,None,:]==np.arange(K)[None,:,None]
    return pairs(rng,connected,np.broadcast_to(lines[:,None,:]<0,connected.shape),rounds)
