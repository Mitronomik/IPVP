"""Generate held-out histories and seal all decisions before measuring outcomes."""
from run61 import (HOLD,STORE,ROOT,bank,seal,load_models,sources,net,execute,stream,
                   np,sys,ProcessPoolExecutor,filehash)
GROUPS = ('base','flip','delay32','delay64','natural','visible')
ARMS = ('policy','force','current','swap','last3','shuffle','counts','addresses',
        'irrelevant','copy','oracle')
LENGTH = (12,12,32,64)


def matched(rng,g,actor):
    # All pre-action observations for both policies are identical in a pair.
    n,t = 256,LENGTH[g]
    q = rng.integers(3,size=n,dtype='i1')
    flips = np.full(n,g) if g<2 else rng.integers(3,size=n)
    slots = (q[:,None]+1+rng.integers(2,size=(n,t)))%3
    for i,k in enumerate(flips):
        slots[i,rng.choice(9,2+k,replace=False)] = q[i]
    slots = slots.astype('i1')
    offers = rng.integers(256,size=(n,t,3),dtype='u1')
    probs = net.probabilities(offers/255.,actor)
    # Share actor randomness on unrelated addresses. Rejection sampling
    # at the queried address keeps the first trajectory of each order.
    base = rng.random((n,t))
    commands = np.empty((n,2,t),dtype='i1')
    attempts = np.zeros(n,int)
    uniforms = np.empty((n,2,4))
    for i in range(n):
        pos = np.flatnonzero(slots[i]==q[i])
        found = set()
        while len(found)<2:
            samples = rng.random((128,len(pos)))
            draws = net.sample(probs[i,pos],samples)
            ok = (draws[:,0]+draws[:,1]==1)&(draws[:,2:]==2).all(1)
            final = 127
            for j in np.flatnonzero(ok):
                key = draws[j,0]
                if key not in found:
                    u = base[i].copy()
                    u[pos] = samples[j]
                    commands[i,len(found)] = net.sample(probs[i],u)
                    uniforms[i,len(found)] = np.pad(samples[j],(0,4-len(pos)))
                    found.add(key)
                if len(found)==2:
                    final = j
                    break
            attempts[i] += final+1
        if rng.random()<.5:
            commands[i] = commands[i,::-1].copy()
            uniforms[i] = uniforms[i,::-1].copy()
    aux = {'attempts':attempts,'query_uniforms':uniforms}
    return slots,offers,commands.reshape(2*n,t),q,aux


def inputs(seed,g,b,actor):
    rng = np.random.default_rng([seed,616,min(g,4)])
    if g<4:
        slots,offers,cmd,q,aux = matched(rng,g,actor)
        repeat = 2
    else:
        slots,offers,cmd,q = stream(rng,1024,12,actor)
        repeat,aux = 1,{}
    pairs = sources(rng,{seed:b},np.full(len(q),seed))
    slot = slots.repeat(repeat,0)
    query = q.repeat(repeat)
    active = execute(slot,cmd,query)
    obs = net.observation(query,active if g==5 else np.full(len(query),2))
    return dict(slots=slots,offers=offers,commands=cmd,query=q,pairs=pairs,obs=obs,**aux)


def decisions(seed,g,d,models):
    rng = np.random.default_rng([seed,617,min(g,4)])
    slots = d['slots'].repeat(2 if g<4 else 1,0)
    cmd = d['commands']
    obs = d['obs']
    q = obs[:,:3].argmax(1)
    n,t = slots.shape
    route_prob,read = net.route(obs,models['gate'])
    probs,choice = net.act(obs,slots,cmd,read,models)
    # All following calls are independent controls. No policy sees their outputs.
    def recall(s,c):
        return net.remember(s,c,q,models['reader']).argmax(1).astype('i1')
    other = np.arange(n)^1 if g<4 else np.roll(np.arange(n),1)
    shuffle = rng.random((n,t)).argsort(1)
    counts = (slots*3+cmd).argsort(1,kind='stable')
    def reordered(indices):
        row = np.arange(n)[:,None]
        return recall(slots[row,indices],cmd[row,indices])
    offers = d['offers']
    p = net.probabilities(offers/255.,models['actor'])
    replace = net.sample(p,rng.random(offers.shape[:-1])).repeat(2 if g<4 else 1,0)
    irrelevant = np.where(slots==q[:,None],cmd,replace)
    copy = np.zeros(n,dtype='i1')
    for s,a in zip(slots.T,cmd.T):
        take = (s==q)&(a!=2)
        copy[take] = a[take]
    return dict(read=read,route_prob=route_prob,probs=probs,policy=choice,
        force=recall(slots,cmd),current=net.value(obs,2,models['now']).argmax(1).astype('i1'),
        swap=recall(slots[other],cmd[other]),last3=recall(slots[:,-3:],cmd[:,-3:]),
        shuffle=reordered(shuffle),counts=reordered(counts),
        addresses=recall(slots,np.full_like(cmd,-1)),irrelevant=recall(slots,irrelevant),
        copy=copy,oracle=execute(slots,cmd,q))


def job(seed):
    models = load_models()
    b = bank(seed)
    arrays = {}
    for g,tag in enumerate(GROUPS):
        d = inputs(seed,g,b,models['actor'])
        d.update(decisions(seed,g,d,models))
        arrays.update({tag+'_'+key:v for key,v in d.items()})
    return dict(seed=seed,parent=b['parent'],models=filehash(STORE/'models.zip')),arrays


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    with ProcessPoolExecutor(4) as pool:
        for h,d in pool.map(job,HOLD):
            seal('decisions_'+str(h['seed']),h,d,sys.argv[1])
