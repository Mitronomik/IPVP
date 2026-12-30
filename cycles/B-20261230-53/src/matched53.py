"""B53A. Use the delayed outcome of each candidate's own decision."""
from functools import lru_cache
import numpy as np
from agent53 import PREFIX,H,kernel,masks,counts,prepare


def match(tasks,idx,hits):
    num = np.bincount(idx)
    tables = []
    for pos,(m,freq,w,original) in enumerate(prepare(tasks,idx,hits)):
        j = hits[:,pos]
        future = H*(tasks.g[0]+(tasks.g[1]-tasks.g[0])*(hits[:,2]-j)/(32-m))
        factor = np.bincount(idx*(m+1)+j,weights=future,
                             minlength=len(num)*(m+1)).reshape(len(num),m+1)
        factor /= num[:,None]
        check = (factor*tasks.change(m)).sum(1)
        np.testing.assert_allclose(check,original,atol=1e-12,rtol=0)
        tables.append((m,freq,w,factor))
    return tables


def objective(tasks,groups,blind=False,joint=False):
    tabs = {m:(freq,w,factor) for m,freq,w,factor in groups}

    @lru_cache(None)
    def target(m,d):
        freq,w,factor = tabs[m]
        if blind:
            return (freq*tasks.value(m,d,d,d)).sum(1)
        change = tasks.change(d) @ kernel(m,d).T
        return (factor*change).sum(1)

    @lru_cache(None)
    def loss(m,d,v,r):
        if min(d,v)==0:
            return 1e4
        freq,w,_ = tabs[m]
        diff = (freq*tasks.value(m,d,v,r)).sum(1)-target(m,d)
        mismatch = target(m,d)-target(m,m)
        return float(w.dot(diff**2+mismatch**2 if joint else diff**2))

    def error(theta):
        return sum(loss(m,*counts(masks(theta,m))) for m in PREFIX)/len(PREFIX)
    return error
