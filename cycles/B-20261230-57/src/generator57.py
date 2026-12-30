"""Model-directed changes to a persistent generator. No access to real test results."""
import numpy as np
import agent56 as ag

DOMAIN = np.array([m for m in range(8,65) if m not in ag.OLD])
ARMS = ('learned','fixed','random','shift','linear','wide')
DIM,POP,GEN,KEEP = 25,96,16,8
LIMIT = 4


def predict(profile,hidden,linear):
    beta,scale = ag.student(profile,hidden)
    table = np.zeros((65,3))
    for m in DOMAIN:
        x = ag.grid(m)
        y = ag.interpolate(profile,x) if linear else ag.basis(x,hidden) @ beta
        weak = y.max(0).argmin()
        miss = -y[:,weak].max()
        common = y.min(1)
        if miss>=common.max():
            table[m] = (y[:,weak].argmax(),1,miss)
        else:
            table[m] = (common.argmax(),2,common.max())
    return table,beta,scale


def generate(z,old):
    # Reusable map from an old source length to the new generator's output.
    x = (old-36)/28
    h = np.tanh(x[None,:,None]*z[:,None,:8]+z[:,None,8:16])
    delta = np.rint(8*np.tanh((h*z[:,None,16:24]).sum(2)+z[:,24:25])).astype(int)
    return (old+delta).clip(8,64)


def fitness(proposals,old,risk):
    ordered = np.sort(proposals,axis=1)
    valid = (np.diff(ordered,axis=1)>0).all(1)&(~np.isin(ordered,ag.OLD)).all(1)
    alerts = np.maximum(0,risk[ordered])
    return np.column_stack((np.where(valid,(alerts>0).sum(1),-1),alerts.sum(1),
                            np.isin(ordered,old).sum(1),-np.abs(proposals-old).sum(1)))


def rank(scores):
    return np.lexsort(-scores[:,::-1].T)


def evolve(old,risk,seed,index):
    rng = np.random.default_rng([seed,571,index])
    start = np.r_[rng.normal(size=16),np.zeros(DIM-16)][None,:]
    parents = start
    path = []
    for _ in range(GEN):
        sizes = 10**rng.uniform(-1.6,.15,(POP,1))
        z = parents[rng.integers(len(parents),size=POP)]+sizes*rng.normal(size=(POP,DIM))
        z[:len(parents)] = parents
        scores = fitness(generate(z,old),old,risk)
        best = rank(scores)[:KEEP]
        parents = z[best]
        path.append(np.r_[scores[best[0]],parents[0]])
    return np.array(path)


def plan(profile,hidden,old,seed,index):
    neural,beta,scale = predict(profile,hidden,False)
    linear,_,_ = predict(profile,hidden,True)
    result = dict(old=old,profile=profile,hidden=hidden,beta=beta,scale=scale,
                  neural=neural,linear=linear)
    for arm in ARMS:
        table = linear if arm=='linear' else neural
        risk = table[:,2]
        restricted = not (risk[old]>0).any()
        lengths = old
        trace = np.zeros((GEN,4+DIM))
        if arm=='wide':
            lengths = DOMAIN
        elif restricted:
            if arm in ('learned','linear'):
                trace = evolve(old,risk,seed,index)
                lengths = generate(trace[-1:,4:],old)[0]
            elif arm=='random':
                rng = np.random.default_rng([seed,572,index])
                lengths = np.sort(rng.choice(DOMAIN,len(old),replace=False))
            elif arm=='shift':
                options = (old+np.arange(-8,9)[:,None]).clip(8,64)
                lengths = options[rank(fitness(options,old,risk))[0]]
        if arm in ('learned','linear'):
            result[arm+'_trace'] = trace
        if arm!='wide' and not (risk[lengths]>0).any():
            lengths = old
        proposed = bool(restricted and arm!='wide' and (risk[lengths]>0).any())
        requested = np.full((LIMIT,2),-1,dtype=int)
        valid = np.sort(lengths[risk[lengths]>0])
        for i,m in enumerate(valid[np.argsort(-risk[valid],kind='stable')[:LIMIT]]):
            requested[i] = m,int(table[m,0])
        result[arm+'_lengths'] = lengths
        result[arm+'_proposed'] = np.array([proposed])
        result[arm+'_requests'] = requested
    return result
