"""Independent exact analysis. This module is never imported during fitting."""
import numpy as np
from scipy.stats import binom,betabinom
from run46 import M, agent, uneven, chance

T, B = agent.LIMIT, agent.BLOCK
Q = (192/M-1)/191
SKEW_Q = np.array([chance(uneven(int(m))) for m in M])
x = np.arange(19,25)[:,None]
# Net value of the independent packet for each m, excluding inspection fees.
G = ((x-18)*betabinom.pmf(x,24,3+.75*M,1+.25*M)).sum(0)/(M+28)-agent.PRICE


def kernel(q):
    return binom.pmf(np.arange(B+1)[None,:],B,q[:,None])


def solve(fee,q=Q):
    # For each m keep the future value conditional on that m and current count.
    # The choice may only use the mixture posterior over m given (t,h).
    trans = kernel(q)
    fixed = np.empty(T+1)
    policy = [None]*(T+1)
    for t in range(T,-1,-1):
        mass = binom.pmf(np.arange(t*B+1)[None,:],t*B,q[:,None])/len(q)
        buy = G @ mass
        fixed[t] = np.maximum(0,buy).sum()-fee*t
        act = (buy>0).astype('int8')
        stop = np.where(act[None,:]==1,G[:,None],0)
        if t==T:
            v = stop
        else:
            more = np.stack([np.correlate(row,p,'valid') for row,p in zip(v,trans)])-fee
            go = (more*mass).sum(0)>np.maximum(buy,0)
            act[go] = 2
            v = np.where(go,more,stop)
        policy[t] = act
    return policy, v.mean(), fixed


def evaluate(policy,fee,q=Q):
    # Forward propagation includes only paths still active under this policy.
    trans = kernel(q)
    live = np.ones((len(q),1))
    depth = np.zeros((len(q),T+1))
    buy = np.zeros(len(q))
    reached = []
    for t,a in enumerate(policy):
        reached.append(live.mean(0))
        depth[:,t] = live[:,a!=2].sum(1)
        buy += live[:,a==1].sum(1)
        active = live*(a==2)
        if t<T:
            live = np.stack([np.convolve(row,p) for row,p in zip(active,trans)])
        else:
            assert not active.any()
    np.testing.assert_allclose(depth.sum(1),1.,atol=1e-12,rtol=0)
    blocks = depth @ np.arange(T+1)
    net = buy*G-fee*blocks
    return depth,buy,blocks,net,reached


def get_policy(d,j):
    return [d[f't{t}_act'][:,j] for t in range(T+1)]
