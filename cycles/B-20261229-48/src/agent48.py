"""Neural policy improvement using historical receipts and realized payoffs."""
import sys
from pathlib import Path
import numpy as np
cycles = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(cycles/p/'src') for p in ('B-20261229-42','B-20261228-21')]
from agent42 import initialize, forward, step
from neural import Adam

H, ROUNDS, UPDATES = 64, 8, 900
SCALE = 180.


def features(h,s,d,r0,r1):
    a = np.broadcast_arrays(np.log(h)/2-1, 2.*s-1, np.log(d)/2-1, 2.*r0-1, 2.*r1-1)
    return np.stack(a,axis=-1).reshape(-1,5)


def decide(net,h,s,d,r0,r1):
    return forward(net,features(h,s,d,r0,r1))[0][:,0]>0.


def grid(rates):
    # All reachable states, with horizon as the first axis.
    h,c,s,d = np.indices((H,len(rates),2,H))
    ix = np.where(h+d<H)
    i,j,k,l = ix
    return ix,features(i+1,k,l+1,rates[j,0],rates[j,1])


def evaluate_policy(policy,observed_gain,recovery,rates):
    """Estimate a one-step departure followed by the frozen incumbent.

    The empirical return of a check is relative to skipping. Actual receipts
    determine what will be known before the next decision. Never maximize
    over target actions here: future actions come from the incumbent net.
    """
    now = (1-recovery)*observed_gain[0] + recovery*observed_gain[1]
    diff = np.zeros_like(policy,dtype=float)
    value = np.zeros_like(policy[0],dtype=float)
    for i in range(H):
        n = H-i
        p = recovery[None,:,:n]
        with_receipt = (1-p)*value[:,0,0,None,None]+p*value[:,1,0,None,None]
        stale = np.zeros_like(with_receipt)
        if i:
            stale[:] = value[:,:,1:n+1]
        update = with_receipt-stale
        skip = stale+rates[:,0,None,None]*update
        take = stale+rates[:,1,None,None]*update+now[None,:,:n]
        diff[i,:,:,:n] = take-skip
        value[:,:,:n] = np.where(policy[i,:,:,:n],take,skip)
    return diff


def train(rng,observed_gain,recovery,rates):
    net = initialize(rng,5,1)
    opt = Adam()
    ix,x = grid(rates)
    small = np.flatnonzero((ix[3]<16)|(ix[0]<8))
    policy = np.zeros((H,len(rates),2,H),bool)
    history,losses = [],[]
    for turn in range(ROUNDS):
        # Start from always bypassing the instrument. The first targets
        # therefore capture only the immediate value of each action.
        diff = evaluate_policy(policy,observed_gain,recovery,rates)
        y = SCALE*diff[ix][:,None]
        for j in range(UPDATES):
            sel = np.r_[rng.integers(len(x),size=160),rng.choice(small,96)]
            z,cache = forward(net,x[sel])
            delta = z-y[sel]
            lr = .004*(1-.96*j/UPDATES)
            step(net,opt,cache,delta/len(sel),lr)
            if j%10==0:
                losses.append(np.mean(delta**2))
        pred = forward(net,x)[0][:,0]
        policy[ix] = pred>0
        history.append(np.packbits(policy[ix]))
    return net,dict(loss=np.array(losses),policies=np.stack(history),
                    **{'net_'+k:v for k,v in net.items()})


def play(net,nb,rates,request,freeze_age=False):
    """Only request() sees the unobserved trajectory. -1 is no receipt."""
    s = np.zeros(nb,int)
    d = np.ones(nb,int)
    trace = np.zeros((nb,H),'uint8')
    for t in range(H):
        act = decide(net,H-t,s,d,*rates)
        reply = request(t,act.copy())
        trace[:,t] = act+2*(reply+1)
        s = np.where(reply>=0,reply,s)
        d = np.where((reply>=0)|freeze_age,1,d+1)
    return trace
