"""Counterfactual simulators. Only snapshots, distractors, calibration summaries and paid bits reach the learner."""
import numpy as np
from model import BITS, encode, snapshots

N = 96

def scene(rng,n,d):
    a = rng.integers(2,size=(n,4),dtype='i1')
    order = rng.random((n,4)).argsort(1).argsort(1)
    b = a ^ (order<np.broadcast_to(d,(n,))[:,None])
    mode = np.where(np.arange(72)[None,:,None]<48,a[:,None,:],b[:,None,:])
    tape = (rng.random((n,72,4))<(.12+.76*mode))
    return a,b,tape


def calibration(rng,n):
    # Historical outcomes on unrelated properties. Exactly half the screens were corrupt.
    y = rng.integers(2,size=(n,12),dtype='i1')
    shown = y ^ (rng.random((n,12)).argsort(axis=1)<6)
    role = rng.random((n,4)).argsort(axis=1).astype('i1')
    byrole = np.stack([y^(rng.random((n,12))<.04),shown,
                       shown^(rng.random((n,12))<.10),rng.integers(2,size=(n,12))],1)
    replies = byrole[np.arange(n)[:,None],role].astype('i1')
    return y,shown,role,replies


def summary(y,shown,replies):
    return np.stack([2*(replies==x[:,None,:]).mean(-1)-1 for x in (y,shown)],-1)


def answers(rng,truth,b,role):
    # truth shape (scene, twin, property). Non-independent answers use common random numbers.
    n = len(b)
    public = np.broadcast_to(b[:,None],truth.shape)
    raw = np.stack([truth^(rng.random((n,1,4))<.04),public,
                    public^(rng.random((n,1,4))<.10),
                    np.broadcast_to(rng.integers(2,size=(n,1,4)),truth.shape)],-1)
    return np.take_along_axis(raw,role[:,None,None,:],axis=-1).astype('i1')


def bank(seed,parent):
    rng = np.random.default_rng(seed+1)
    n = 8192
    distance = rng.choice([0,1,2,4],n,p=[.25,.20,.35,.20])
    a,b,tape = scene(rng,n,distance)
    truth = np.where(rng.random((n,1))<.5,a,b)
    return dict(train_tape=tape, train_a=a, train_b=b, train_y=encode(truth).astype('i1'),
                train_snap=snapshots(parent,tape))


def panel(seed,parent,tag):
    rng = np.random.default_rng(seed)
    a,b,tape = scene(rng,N,{'main':2,'stable':0,'transfer':3}[tag])
    # Partner flips one disputed property of BOTH A and B. True marginal probabilities are unchanged.
    pivot = np.where(a!=b,rng.random(a.shape),-1).argmax(1)
    mask = np.arange(4)[None,:]==pivot[:,None]
    a = np.vstack([a,a^mask])
    b = np.vstack([b,b^mask])
    tape = np.vstack([tape,tape^mask[:,None,:]])
    snap = snapshots(parent,tape)
    dist = rng.integers(2,size=(N,16,4),dtype='i1')
    dist = np.vstack([dist,dist])
    n = len(a)
    y,shown,role,replies = calibration(rng,n)
    truth = np.stack([a,b],1)
    response = answers(rng,truth,b,role)
    hint_obj = np.where(a!=b,rng.random(a.shape),-1).argmax(1)
    hint = (truth[np.arange(n),:,hint_obj]^(rng.random((n,1))<.04)).astype('i1')
    random = rng.integers(16,size=n,dtype='i1')
    return dict(a=a,b=b,tape=tape,snap=snap,distract=dist,cal_y=y,cal_screen=shown,
                cal_role=role,cal_reply=replies,responses=response,hint_obj=hint_obj.astype('i1'),
                hint=hint,random=random)
