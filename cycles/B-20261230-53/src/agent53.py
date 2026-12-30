"""Role network and the empirical objective. No analytic world model is used."""
from functools import lru_cache
from math import comb
import numpy as np
from agent51 import rollback
from agent52 import H

PREFIX = (16,24)
GENERATIONS,POP = 24,64


def masks(weights,m):
    x = (np.arange(m)+.5)/m
    hidden = np.tanh(x[:,None]*weights[:8]+weights[8:16])
    return (hidden @ weights[16:32].reshape(8,2)+weights[32:]>0).T


def counts(pair):
    a,b = pair
    return int(a.sum()),int(b.sum()),int((a&b).sum())


@lru_cache(None)
def kernel(m,d):
    # Distribution over permutations of the actual m bits conditional on total j.
    return np.array([[comb(j,s)*comb(m-j,d-s)/comb(m,d)
                      for s in range(d+1)] for j in range(m+1)])


class Tasks:
    def __init__(self,states,rate,g):
        self.n,self.k,self.old,self.new = states.T
        self.rate,self.g = rate,g
        self.cache = {}
        self.start = self.action(self.k,self.n)

    def action(self,k,n):
        return np.where(rollback(self.rate,self.g,self.old,self.new,k,n),self.old,self.new)

    def change(self,d):
        if d not in self.cache:
            old,new = self.old[:,None],self.new[:,None]
            hits = self.k[:,None]+np.arange(d+1)
            back = rollback(self.rate,self.g,old,new,hits,np.broadcast_to(self.n[:,None]+d,hits.shape))
            self.cache[d] = np.where(back,old,new)-self.start[:,None]
        return self.cache[d]

    def value(self,m,d,v,r):
        assert 1<=d<=m and 1<=v<=m and max(0,d+v-m)<=r<=min(d,v)
        j,s = np.arange(m+1)[:,None],np.arange(d+1)
        # Expected success share of the scoring subset conditional on s decision hits.
        share = (r*s/d+(v-r)*(j-s)/max(1,m-d))/v
        cash = H*(self.g[0]+share*(self.g[1]-self.g[0]))
        return self.change(d) @ (kernel(m,d)*cash).T


def prepare(tasks,idx,hits):
    size = len(tasks.k)
    num = np.bincount(idx,minlength=size)
    groups = []
    for pos,m in enumerate(PREFIX):
        first = hits[:,pos]
        later = (hits[:,2]-first)/(32-m)
        count = np.bincount(idx*(m+1)+first,minlength=size*(m+1)).reshape(size,m+1)
        future = H*(tasks.g[0]+later*(tasks.g[1]-tasks.g[0]))
        actual = tasks.change(m)[idx,first]*future
        target = np.bincount(idx,weights=actual,minlength=size)/num
        groups.append((m,count/num[:,None],num/num.sum(),target))
    return groups


def objective(tasks,groups,blind=False):
    tabs = {}
    for m,freq,w,target in groups:
        if blind:
            target = (freq*tasks.value(m,m,m,m)).sum(1)
        tabs[m] = freq,w,target

    @lru_cache(None)
    def loss(m,d,v,r):
        if min(d,v)==0:
            return 1e4
        freq,w,target = tabs[m]
        diff = (freq*tasks.value(m,d,v,r)).sum(1)-target
        return float(w.dot(diff**2))

    def error(theta):
        return sum(loss(m,*counts(masks(theta,m))) for m in PREFIX)/len(PREFIX)
    return error


def search(seed,error):
    rng = np.random.default_rng([seed,532])
    init = np.r_[rng.normal(0,2,8),rng.normal(size=8),np.zeros(16),.15,.15]
    parents = init[None,:]
    traces,bests = [],[]
    for _ in range(GENERATIONS):
        # Elitism, common random numbers for the two feedback regimes.
        keys = rng.integers(len(parents),size=POP)
        step = 10**rng.uniform(-2.2,.25,(POP,1))
        kids = parents[keys]+step*rng.normal(size=(POP,34))
        kids[:len(parents)] = parents
        scores = np.array([error(k) for k in kids])
        keep = np.argsort(scores,kind='stable')[:8]
        parents = kids[keep]
        traces.append(scores)
        bests.append(parents[0].copy())
    return init,parents[0],np.array(traces),np.array(bests)


def signal(tasks,idx,hits,ep,size,fixed):
    m = 24
    j = hits[:,1]
    change = 1-tasks.start[idx] if fixed else tasks.change(m)[idx,j]
    optimism = change*H*(tasks.g[1]-tasks.g[0])*(j/m-(hits[:,2]-j)/(32-m))
    avg = np.bincount(ep,weights=optimism,minlength=size)
    mean,se = avg.mean(),avg.std(ddof=1)/np.sqrt(size)
    return np.array([mean,se,float(mean>3*se)])
