"""Neural action values from realized payoffs. No generative model here."""
from pathlib import Path
import sys
import numpy as np

cycles = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(cycles/p/'src') for p in ('B-20261229-42','B-20261228-21')]
from agent42 import initialize, forward, step
from neural import Adam

LIMIT, BLOCK, STEPS = 6, 16, 2000
FEES = np.array([.0005, .002, .006])
PRICE = .025


def features(t):
    return np.log1p(np.arange(BLOCK*t+1))[:,None] - 1.


def values(net, t):
    return forward(net, features(t))[0]/50.


def actions(net, t):
    out = values(net,t)
    stop = np.repeat((out[:,0:1]>0).astype('int8'), len(FEES), axis=1)
    if t < LIMIT:
        stop[out[:,1:] > np.maximum(0.,out[:,:1])] = 2
    return stop


def regress(rng, t, counts, means):
    # The loss has the same parameter gradients as MSE over individual tapes.
    x = features(t)
    w = counts[:,None]/counts.sum()
    net, opt = initialize(rng,1,means.shape[1]), Adam()
    curve = []
    for i in range(STEPS):
        pred, cache = forward(net,x)
        delta = pred-50.*means
        step(net,opt,cache,w*delta,.006*(1-.98*i/STEPS))
        if i%10 == 0:
            curve.append((w*delta**2).sum(0))
    return net, np.array(curve,dtype='float32')


def train(rng, blocks, extra, final):
    # All probes and final outcomes are observed on the training tapes only.
    net = [None]*(LIMIT+1)
    record = {}
    buy = (extra>=18)*(final/64.-.75) - PRICE
    cumulative = blocks.sum(axis=1,dtype='int16')
    for t in range(LIMIT,-1,-1):
        n = BLOCK*t+1
        counts = np.bincount(cumulative,minlength=n)
        totals = [np.bincount(cumulative,weights=buy,minlength=n)]
        if t < LIMIT:
            for j,fee in enumerate(FEES):
                totals.append(np.bincount(cumulative,weights=returns[j],minlength=n)-counts*fee)
        means = np.column_stack(totals)/np.maximum(1,counts[:,None])
        net[t], curve = regress(rng,t,counts,means)
        act = actions(net[t],t)
        if t == LIMIT:
            returns = [None]*len(FEES)
        for j,fee in enumerate(FEES):
            choice = act[cumulative,j]
            future = 0. if t == LIMIT else returns[j]-fee
            returns[j] = np.where(choice==2,future,np.where(choice==1,buy,0.))
        if t:
            cumulative -= blocks[:,t-1]
        tag = f't{t}_'
        record.update({tag+k:v for k,v in net[t].items()})
        record.update({tag+'counts':counts, tag+'pay':means, tag+'loss':curve,
                       tag+'act':act, tag+'q':values(net[t],t)})
    return net,record


def decide(nets, n, fee_index, request, fixed=None):
    """Only request() can reveal the next block. Inactive rows stay masked."""
    active = np.ones(n,bool)
    h = np.zeros(n,'int16')
    trace = np.full((n,LIMIT+1),-1,'int8')
    for t in range(LIMIT+1):
        ix = np.flatnonzero(active)
        if not len(ix):
            break
        if fixed is None:
            move = actions(nets[t],t)[h[ix],fee_index]
        elif t < fixed:
            move = np.full(len(ix),2,'int8')
        else:
            move = (values(nets[t],t)[h[ix],0] > 0).astype('int8')
        trace[ix,t] = move
        active[ix] = move==2
        if active.any():
            assert t<LIMIT
            paid = np.flatnonzero(active)
            h[paid] += request(paid,t)
    return trace
