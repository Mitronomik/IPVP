"""Independently recover every intervention outcome. No Life imports or training."""
from pathlib import Path
import sys
import numpy as np


def unpack(start,n):
    assert start.ndim==1 and n in (3,6)
    k = n*(n+7)+2
    assert start.size>=k and np.all(start[k:]==0)
    a,rec,c,b,bias = np.split(start[:k],(4*n,4*n+n*n,6*n+n*n,7*n+n*n))
    assert np.isfinite(rec).all()
    return a.reshape(n,4),c.reshape(2,n),b,bias


def case(start,width,initial,check,drift,attenuation,node):
    # For single commands, h0=0 so there is no term involving the recurrent matrix.
    A,C,b,c = unpack(start,width)
    assert 0<=node<width and 0<=attenuation<=1.
    inputs = np.vstack((initial,check))
    position,velocity,command = np.split(inputs,3,axis=-1)
    np.testing.assert_allclose(np.linalg.norm(command[0]),1.,atol=2.e-13,rtol=0.)
    h = np.tanh(np.column_stack((position,command)) @ A.T+b)
    clean = h @ C.T+c
    damaged = h.copy()
    damaged[:,node] *= 1.-attenuation
    altered = damaged @ C.T+c
    z = (.55*position+.71*.58*velocity)+.71*.55*command
    base = np.tanh(z)
    motor = np.tanh(z+np.outer(command @ command[0],drift))
    world = np.tanh(z+drift)
    no_change = base-clean
    signals = np.stack((base-altered,motor-clean,world-clean))[:,0]-no_change[0]
    alarm = signals[0]
    np.testing.assert_allclose(signals,np.broadcast_to(alarm,signals.shape),atol=2.e-13,rtol=0.)
    table = np.empty((3,9))
    for cause,reality in enumerate((base,motor,world)):
        for action in range(9):
            prediction = altered if cause==0 and action!=node+1 else clean
            if action==8:
                prediction = prediction+alarm
            truth = base if action==7 and cause==1 else reality
            error = (truth-prediction)[1:]
            table[cause,action] = np.mean(error*error)
    return signals,table


def verify(root,name):
    with np.load(root/(name+'.npz'),allow_pickle=False) as d, np.load(
            root/(name+'-raw.npz'),allow_pickle=False) as r:
        width,target,cause,alarm,stored = [d[k] for k in ('width','target','cause','alarm','loss')]
        start,gain,check,initial,drift = [r[k] for k in ('start','loss_gain','check','initial','drift')]
    assert start.shape==(128,230) and gain.shape==target.shape==(128,4)
    assert check.shape==(128,4,32,6) and initial.shape==(128,4,6)
    assert alarm.shape==drift.shape==(128,4,2) and stored.shape==(128,3,4,9)
    predicted = np.empty_like(stored,float)
    discrepancies = []
    for i,t in np.ndindex(128,4):
        signals,table = case(start[i],int(width[i]),initial[i,t],check[i,t],drift[i,t],
                             float(gain[i,t]),int(target[i,t]))
        discrepancies.append(np.max(np.abs(signals-alarm[i,t])))
        predicted[i,:,t] = table[cause[i,:,t].astype(int)]
    np.testing.assert_allclose(predicted,stored,atol=2.e-13,rtol=0.)
    assert max(discrepancies)<=2.e-13
    print(name,'512 alarm triplets, 13824 MSE values for 9 action codes each on 32 held-out moves')
    print('Maximum discrepancies: alarm',float(max(discrepancies)),'MSE',float(np.max(np.abs(predicted-stored))))


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B replay20.py LIFE_RESULTS')
    for split in ('test','confirm'):
        verify(Path(sys.argv[1]),split)
