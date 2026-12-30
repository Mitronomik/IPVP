"""One three-way decision before synchronization and another after it."""
import numpy as np
from run59 import D,policy,agent as nn

ARMS = ('revise','keep','blind','counter','always','greedy','current','shuffled')
HISTORIES = ('stable','change','partial')


def regions(old,radius,seen):
    reachable = np.min(abs(D[:,None]-old),axis=1)<=radius
    assert (reachable[seen]).all()
    return np.stack((~reachable,reachable&~seen,seen))


def forecasts(signal,h):
    return np.stack([policy.predict(signal,h),policy.predict(signal,h,linear=True)])


def propose(mask,tables):
    # All arms use the same execution rule inside a region.
    risk = tables[:,:,1]
    valid = mask.any(1)
    filtered = np.where(mask[:,None,:],risk[None,:,:],-np.inf)
    best = filtered.argmax(2)
    a,b = best.T
    chosen = np.column_stack((D[b],tables[1,b,0])).astype(np.int16)
    chosen[~valid] = -1
    local = np.stack((risk[0,a],risk[1,b],risk[0,b],risk[1,a]),axis=1)
    gap = local[:,:2]-risk.max(1)
    diff = abs(tables[0,b,0]-tables[1,b,0])
    x = np.column_stack((np.tanh(80*local),np.tanh(12*local),local>0,
                         np.tanh(80*gap),np.tanh(12*gap),a==b,diff==0,
                         np.tanh(diff),D[b]/64,mask.mean(1)))
    x[~valid] = 0
    return chosen,x,np.where(valid,risk[1,b],-np.inf)


def select(values,valid):
    assert valid.any(1).all()
    return np.where(valid,values,-np.inf).argmax(1).astype('i1')


def continuation(before,after,prob,intent):
    # History includes the actual intention. No outcome flags or change flags.
    return np.concatenate((after,before,after-before,prob[:,:,None],
                            np.eye(3)[intent,:,None]),axis=2)


def learn(x0,x1,valid,action,outcome):
    selected = np.arange(len(action)),action
    initial = nn.fit(x0[selected],outcome,False,604)
    p0 = nn.predict(x0,initial)
    chosen = select(p0,valid)
    x = continuation(x0,x1,p0,chosen)
    return dict(initial=initial,revise=nn.fit(x[selected],outcome,False,605),
                shuffled=nn.fit(x[selected],outcome,True,605),
                current=nn.fit(x1[selected],outcome,False,606))


def choose(before,after,substitute,prob,intent,valid,risk,nets):
    def score(data):
        return continuation(before,data,prob,intent)
    p = nn.predict(score(after),nets['revise'])
    alt = valid&~np.eye(3,dtype=bool)[intent]
    force = select(p,np.where(alt.any(1)[:,None],alt,valid))
    return dict(p=p,revise=select(p,valid),keep=intent,always=force,
        blind=select(nn.predict(score(before),nets['revise']),valid),
        counter=select(nn.predict(score(substitute),nets['revise']),valid),
        greedy=select(risk,valid),current=select(nn.predict(after,nets['current']),valid),
        shuffled=select(nn.predict(score(after),nets['shuffled']),valid))
