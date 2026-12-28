"""Payoff learning from the realized branch only. No causal labels in the fit."""
import numpy as np
from cohort27 import HERE
from world import init, grad, output, Adam, TRAIN, draw, steps, success, pref

NONE, WAIT, EDIT, BYPASS = range(4)
SAFE, PRICE = .62, .05
M = 65536

def counts(bits):
    return bits.mean(-1)*2.-1.

def action_values(net,x,obs):
    k = len(obs)
    base = np.column_stack((x,obs))
    return np.column_stack((np.full(k,SAFE),
        output(net,np.column_stack((base,-np.ones(k)))),
        output(net,np.column_stack((base,np.ones(k))))))

def fit(seed,x,y):
    # Aggregate identical observations without changing the full-batch gradient.
    cells,j,c = np.unique(x,axis=0,return_inverse=True,return_counts=True)
    total = np.bincount(j.ravel(),weights=y)
    squares = y@y
    net = init(np.random.default_rng(seed),x.shape[1],24)
    opt = Adam()
    losses = []
    for t in range(2500):
        pred = output(net,cells)
        losses.append((squares+pred@(pred*c-2*total))/len(y))
        g,_ = grad(net,cells,(pred*c-total)/len(y))
        opt.step(net,g,.012 if t<2100 else .002)
    return net, np.array(losses)

def experience(seed,a,b,actor=None):
    rng = np.random.default_rng(seed)
    i = np.arange(M)
    internal = rng.integers(2,size=M,dtype='i1').astype(bool)
    slot = rng.integers(5,size=M,dtype='i1')
    key = rng.integers(3,size=(M,2),dtype='i1')
    missing = rng.integers(4,size=M,dtype='i1')
    no = missing<2
    key[i[no],missing[no]] = -1
    pair = rng.integers(3,size=(M,2),dtype='i1')
    linked = key!=pair
    trace = linked[:,:,None] ^ (rng.integers(10,size=(M,2,7),dtype='i1')==0)
    # No reward for the unchosen action. Hidden variables used by the plant only.
    task = draw(rng,(M,9),TRAIN)
    step = steps(a,b,task['amp'],task['noise'],slot[:,None])
    flip = rng.integers(10,size=(M,9),dtype='i1')==0
    broken = internal | linked.any(1)
    fail = (~success(task['amp'][:,:5],step[:,:5],broken[:,None])) ^ flip[:,:5]
    if actor is None:
        act = rng.integers(EDIT,BYPASS+1,size=M,dtype='i1')
    else:
        act = 1+action_values(actor,counts(trace),counts(fail)).argmax(1).astype('i1')
    use = act!=WAIT
    reverse = np.where(act==EDIT,~internal,broken)
    outcome = np.zeros((M,4),bool)
    outcome[use] = success(task['amp'][use,5:],step[use,5:],reverse[use,None]) ^ flip[use,5:]
    # 14 calibration bits, five test failures, four future successes and padding.
    tape = np.packbits(np.column_stack((trace.reshape(M,14),fail,outcome)),axis=1)
    return dict(tape=tape,act=act,layout=np.c_[internal.astype('i1'),slot,key,pair])

def visible(tape,act,first):
    bits = np.unpackbits(tape,axis=1)
    x = counts(bits[:,:14].reshape(-1,2,7))
    y = np.where(act==WAIT,SAFE,bits[:,19:23].mean(1))
    if first:
        x = np.column_stack((x,counts(bits[:,14:19]),np.where(act==EDIT,-1.,1.)))
    return x,y

def train(seed,a,b):
    e = experience(seed+101,a,b)
    x,y = visible(e['tape'],e['act'],True)
    prior = float(y[e['act']==EDIT].mean())
    actor,le = fit(seed+102,x,y)
    q = experience(seed+103,a,b,actor)
    x,y = visible(q['tape'],q['act'],False)
    selector,lq = fit(seed+104,x,y)
    arrays = dict(**pref('e',e),**pref('q',q),**pref('actor',actor),
                  **pref('selector',selector),e_loss=le,q_loss=lq,prior=np.array([prior]))
    return actor,selector,prior,arrays
