"""The planner sees forecasts, availability and a budget. No outcome oracle."""
import numpy as np
from scipy.special import expit
from run58 import D

NAMES = ('R','S','M','MR','RM','MS','SM','stop')
PRICE = np.array([.2]*3+[.3]*4+[0.])
REV = np.array([0,1,2,4,3,6,5,7])
FIRST = np.array([0,1,2,3,3,5,5,7])
LAST = np.array([0,1,2,4,4,6,6,7])
# R and S lock the length. Before a lock M switches both choices,
# after a lock it switches only the pulse. Last three are audit runners-up.
AREA = np.array([0,1,2,0,0,1,1,0,1,2])
LENGTH_MODEL = np.array([0,0,1,1,0,1,0,0,0,1])
PULSE_MODEL = np.array([0,0,1,1,1,1,1,0,0,1])


def plans(old,radius,seen,n,l):
    reach = np.min(abs(D[:,None]-old),axis=1)<=radius
    assert np.all(reach[seen])
    regions = np.stack((~reach,reach&~seen,seen))
    tables = np.stack((n,l))
    risk = tables[:,:,1]
    masked = np.where(regions[:,None,:],risk[None,:,:],-np.inf)
    ranked = np.argsort(-masked,axis=2,kind='stable')
    rank = np.r_[np.zeros(7,int),np.ones(3,int)]
    idx = ranked[AREA,LENGTH_MODEL,rank]
    valid = regions[AREA,idx]
    request = np.column_stack((D[idx],tables[PULSE_MODEL,idx,0])).astype(np.int16)
    request[~valid] = -1
    idx = idx[:7]
    top = risk[:,idx]
    local = masked.max(2)[AREA[:7]].T
    global_max = risk.max(1)[:,None]
    local = np.where(np.isfinite(local),local,top)
    pos = tables[:,idx,0]
    scores = top[PULSE_MODEL[:7],np.arange(7)]
    # Identical interventions in an area have the same features and value.
    features = np.vstack((np.tanh(80*top),top>0,np.tanh(12*top),
                          np.tanh(80*(top-local)),np.tanh(80*(top-global_max)),
                          np.broadcast_to(np.tanh(80*global_max),top.shape),
                          pos==request[:7,1],(pos[0]==pos[1]),np.tanh(abs(pos[0]-pos[1])),
                          D[idx]/64)).T.copy()
    features[~valid[:7]] = 0
    return request,features,np.where(valid[:7],scores,-np.inf)


def fit(x,y,shuffled,seed=593):
    rng = np.random.default_rng(seed)
    if shuffled:
        y = np.random.default_rng([seed,1]).permutation(y)
    net = [rng.normal(size=(x.shape[1],32))*.18,np.zeros(32),
           rng.normal(size=32)*.16,np.zeros(1)]
    m,v = [[np.zeros_like(w) for w in net] for _ in range(2)]
    t,loss = 0,[]
    for _ in range(60):
        order = rng.permutation(len(y))
        total = 0.
        for start in range(0,len(order),128):
            i = order[start:start+128]
            a,b,c,d = net
            h = np.tanh(x[i]@a+b)
            z = h@c+d
            total += (np.logaddexp(0,z)-y[i]*z).sum()
            dz = (expit(z)-y[i])/len(i)
            dh = dz[:,None]*c*(1-h*h)
            t += 1
            for j,grad in enumerate([x[i].T@dh,dh.sum(0),h.T@dz,dz.sum(keepdims=True)]):
                m[j] = .9*m[j]+.1*grad
                v[j] = .999*v[j]+.001*grad**2
                net[j] -= .003*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
        loss.append(total/len(x))
    return dict(zip(('w','b','u','c','loss'),net+[np.array(loss)]))


def predict(x,net):
    return expit(np.tanh(x@net['w']+net['b'])@net['u']+net['c'])


def pick(values,allowed):
    score = np.where(allowed,values,-np.inf)
    return np.where(score.max(1)>0,score.argmax(1),7).astype(np.int8)


def choose(x,req,risk,nets,rng):
    valid = req[:,:7,0]>=0
    cols = np.arange(7)
    out = {}
    for key,net in nets.items():
        p = predict(x,net)
        value = p-PRICE[:7]
        out[key+'_prob'] = p
        out[key] = pick(value,valid)
        if key=='learned':
            out['single'] = pick(value,valid&(cols<3))
            out['only_first'] = pick(value,valid&np.isin(cols,[0,1,2,3,5]))
            out['only_last'] = pick(value,valid&np.isin(cols,[0,1,2,4,6]))
    out['greedy'] = pick(risk,valid)
    out['random'] = pick(rng.random(valid.shape),valid)
    for tag,mapping in [('reverse',REV),('force_first',FIRST),('force_last',LAST)]:
        out[tag] = mapping[out['learned']].astype(np.int8)
    out['stop'] = np.full(len(x),7,np.int8)
    return out
