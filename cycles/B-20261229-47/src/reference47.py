"""Integration over a fresh task, conditional on the selected method."""
import numpy as np
from scipy.stats import binom,betabinom
from run47 import ag, Q, STAR

M = np.array([8,32])
X = np.arange(19,25)[:,None]
G = ((X-18)*betabinom.pmf(X,24,3+.75*M,1+.25*M)).sum(0)/(M+28)-ag.PRICE
PAIR = binom.pmf(np.arange(ag.PAIRS+1),ag.PAIRS,Q[:,None])
assert np.allclose(PAIR.sum(1),1)


def expected(table,stable):
    # Rows are m=8 and 32. In stable conditions z=m (encoded).
    pair = PAIR @ table[1].astype(float)
    star = table[2,STAR].mean(2)
    if stable:
        anchor = np.diag(star)
    else:
        pair = np.repeat(pair.mean(),2)
        anchor = star.mean(1)
    # Actions in canonical order skip, old, working anchor, donor.
    prob = np.column_stack((np.repeat(float(table[0,0]),2),pair,anchor,
                            np.repeat(anchor.mean(),2)))
    return (G @ prob)/2 - ag.COST,prob


def stats(d,mode,table):
    stable = mode=='stable'
    idx = int(not stable)
    trace = d['trace'][['stable','change','restored','absent'].index(mode)]
    method = trace%4
    buy = trace//4
    post = (np.arange(method.shape[1])>=d['cut'][:,None]) & (not stable)
    live = (method==d['live'][:,None]) & (method>=2)
    if mode=='absent':
        live &= ~post
    action = np.where(method<2,method,np.where(live,2,3))
    v0,_ = expected(table,True)
    v1,_ = expected(table,False)
    value = np.where(post,v1[action],v0[action])
    replacement = np.where(post,v1[np.where(live,3,action)],v0[np.where(live,3,action)])
    costs = ag.COST[method]+ag.PRICE*buy
    use = (d[f'k{idx}']>=18)*buy
    return dict(skip=action==0,old=action==1,working=action==2,donor=action==3,
                bought=buy,value=value,replaced=replacement,
                realized=(d[f'p{idx}'].astype(float)-.75)*use-costs,
                observed=(d[f'y{idx}']/64.-.75)*use-costs)
