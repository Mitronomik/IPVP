"""Public agent. Only the selected receipt and later outcomes enter memory."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/p/'src') for p in ('B-20261229-42','B-20261228-21')]
from agent42 import initialize, forward, step
from neural import Adam

WINDOW, PAIRS = 256, 3056
PRICE = .025
COST = np.array([0., .0001, .0005, .0005])


def regress(rng,x,y,w,steps,scale):
    w = w[:,None]/w.sum()
    net,opt = initialize(rng,x.shape[1],1),Adam()
    curve = []
    for i in range(steps):
        pred, cache = forward(net,x)
        delta = pred-scale*y[:,None]
        step(net,opt,cache,w*delta,.006*(1-.98*i/steps))
        if i%10==0:
            curve.append(float((w*delta**2).sum()))
    return net,np.asarray(curve)


def design(kind,signal):
    if kind=='pair':
        return ((signal-400.)/60.)[:,None]
    return np.eye(192)[signal]


def fit_packet(rng,kind,signal,pay):
    n = np.bincount(signal)
    s = np.bincount(signal,weights=pay)
    present = np.flatnonzero(n)
    return regress(rng,design(kind,present),s[present]/n[present],n[present],1200,60.)


def lookup(nets):
    table = np.zeros((4,PAIRS+1),bool)
    table[0] = nets['prior']>0
    for i,name in enumerate(('pair','anchor'),1):
        a = np.arange(PAIRS+1 if i==1 else 192)
        table[i,a] = forward(nets[name],design(name,a))[0][:,0]>0
    table[3] = table[2]
    return table


def feedback(buy,final):
    # Signed association of own decision with later squared forecast error.
    return (2.*buy-1)*((final/64.-.75)**2-.0125)


def features(n,total):
    return np.column_stack((np.log1p(n)/5.,total/(.02*np.sqrt(n+16.))))


def fit_selector(rng,n,total,pay):
    x = features(n,total)
    net,opt = initialize(rng,2,1),Adam()
    curve = []
    for i in range(2000):
        ix = rng.integers(len(x),size=256)
        pred,cache = forward(net,x[ix])
        delta = pred-200.*pay[ix,None]
        step(net,opt,cache,delta/len(ix),.004*(1-.98*i/2000))
        if i%10==0:
            curve.append(float((delta**2).mean()))
    return net,np.asarray(curve)


def play(nets,streams,steps,inspect,settle):
    """0 skip, 1 fresh random pairs, 2/3 anchored channels. No forced actions."""
    rows = np.arange(streams)
    table = lookup(nets)
    memory = np.zeros((streams,4,WINDOW))
    count = np.zeros((streams,4),int)
    total = np.zeros((streams,4))
    trace = np.empty((streams,steps),dtype='uint8')
    for t in range(steps):
        n = np.minimum(count,WINDOW)
        values = np.full((streams,4),max(0.,float(nets['prior'])))
        values[:,1] = forward(nets['old'],features(n[:,1],total[:,1]))[0][:,0]/200
        args = features(n[:,2:].ravel(),total[:,2:].ravel())
        values[:,2:] = forward(nets['new'],args)[0].reshape(streams,2)/200
        method = (values-COST).argmax(1)
        ix = rows[method>0]
        arm = method[ix]
        receipt = np.zeros(streams,int)
        if ix.size:
            receipt[ix] = inspect(t,ix,arm)
        buy = table[method,receipt]
        trace[:,t] = method+4*buy
        final = settle(t,method.copy(),buy.copy())
        value = feedback(buy[ix],final[ix])
        k = count[ix,arm]%WINDOW
        total[ix,arm] += value-memory[ix,arm,k]
        memory[ix,arm,k] = value
        count[ix,arm] += 1
    return trace
