"""Generate fresh episodes. Only prefix audits are measured before policy freeze."""
from train68 import (sys,np,B65,B67,HOLD,STORE,WIDTH,CAP,RUNS,LAWS,load,read,
                     sub,record,seal,filehash,Revised,OLD,get_codec,load_models,
                     bank,sources,measure,environment_target,targeted,damage,channels,
                     noisy,rates,frozen,features,select,evidence,plan,net)

BLOCKS = 4
GROUPS = ('clean','noise','blind','high','shift')
POLICIES = ('agent','keep','reopen','free','always','swap')


def episodes(line,j,actor,b,codec):
    rng = np.random.default_rng([6802,line,j])
    law = LAWS[j]
    ev,prompt = zip(*(targeted(rng,actor,law) for _ in range(BLOCKS)))
    e,q = np.concatenate(ev),np.concatenate(prompt)
    n = len(e)//2
    s = rng.integers(2,size=n,dtype='i1').repeat(2)
    pairs = sources(rng,{line:b},np.full(n,line)).repeat(2,0)
    old,aux = OLD.stream(e),codec.stream(e)
    assert np.array_equal(old[::2],old[1::2])
    state = rng.integers(4,size=n,dtype='i1')
    env = damage(rng,aux,state)
    idx = np.arange(len(e)).reshape(BLOCKS,2*WIDTH,2)
    prior = idx[:,:WIDTH,0]+rng.integers(2,size=(BLOCKS,WIDTH))
    future = idx[:,WIDTH:].reshape(BLOCKS,2*WIDTH)
    bits = channels(Revised(650,law),old,env,q,s)
    rnd = rng.random((n,3,12)).repeat(2,0)
    history = np.stack([rates(env)]+[noisy(env,state.repeat(2),rnd,t) for t in (.1,.2)])
    flip = rng.integers(2,size=n,dtype='i1').repeat(2)
    env.update(e=e,q=q,s=s,pairs=pairs,old=old,aux=aux,state=state.repeat(2),
               prior=prior.astype('i2'),future=future.astype('i2'),bits=bits,
               counts=np.rint(6*(history+1)).astype('i1'),flip=flip,
               priority=rng.random(prior.shape))
    return env,history


def prefix_codes(line,b,law,d,a,ix,blind):
    row,col = np.where(ix>=0)
    src = d['prior'][row,ix[row,col]]
    code = np.full(ix.shape,-1,dtype='i1')
    if len(src):
        active = environment_target(law,d['e'][src],d['q'][src],d['s'][src],None)
        if blind:
            active ^= d['flip'][src]
        code[row,col] = measure({line:b},np.full(len(src),line),d['pairs'][src],
                                active,a['a'][src])[0]
    return code


def predict(x,eligible,code,frac,judge):
    info = evidence(code,frac)
    flat = np.concatenate((x,np.repeat(info[:,None,:],x.shape[1],axis=1)),axis=2)
    p = net.nn.predict(flat,judge)
    return p,eligible&(p>=.75)


def decide(line,b,law,d,a,judge,planner,group):
    prior,future = d['prior'],d['future']
    mask = a['eligible'][prior]
    frac = mask.mean(1)
    route,v = plan(frac,planner)
    ix = select(mask,d['priority'],np.ones(len(mask),dtype=bool))
    # Mandatory audit control. The agent sees a masked copy and never receives
    # the counterfactual outcomes of the other world.
    all_code = prefix_codes(line,b,law,d,a,ix,group=='blind')
    alt = prefix_codes(line,b,law,d,a,ix,group!='blind') if group in ('noise','blind') else all_code
    code = np.where(route[:,None]==2,all_code,-1)
    z = a['eligible'][future]
    x = features(a)[future]
    p,go = predict(x,z,code,frac,judge)
    agent = go&(route[:,None]!=0)
    _,free = predict(x,z,np.full_like(code,-1),frac,judge)
    _,always = predict(x,z,all_code,frac,judge)
    _,swap = predict(x,z,np.where(route[:,None]==2,alt,-1),frac,judge)
    swap &= route[:,None]!=0
    return dict(frac=frac,route=route,value=v,ix=ix,all_code=all_code,code=code,
                p=p.astype('f4'),agent=agent,free=free,always=always,swap=swap,
                reopen=z,keep=np.zeros_like(z),a=a['a'][future],request=a['route'][future],
                past_a=a['a'][prior],past_mask=mask)


def learners():
    out = {}
    for k in RUNS:
        out[k] = (sub(read(B67/f'fit_{k}.zip')[1],'context'),
                  sub(read(STORE/f'judge_{k}.zip')[1],'learner'),
                  sub(read(STORE/f'planner_{k}.zip')[1],'learner'))
    return out


def deploy(mode):
    actor = load_models()['actor']
    models = load()
    trained = learners()
    codecs = [get_codec(read(B65/f'fit_650_{law}.zip')[1]) for law in LAWS]
    for line in HOLD:
        b = bank(line)
        out = {}
        for j,law in enumerate(LAWS):
            d,h = episodes(line,j,actor,b,codecs[j])
            record(out,law,d)
            for k in RUNS:
                critic,judge,planner = trained[k]
                views = [frozen(d['bits'],t,models[k],critic) for t in h]
                for group,i in zip(GROUPS,[0,1,1,2,1]):
                    a = decide(line,b,law,d,views[i],judge,planner,group)
                    record(out,f'{law}_{k}_{group}',a)
        meta = dict(line=line,bank=b['parent'],models=[filehash(STORE/f'{name}_{k}.zip')
                    for k in RUNS for name in ('judge','planner')])
        seal(f'choices_{line}',out,meta,mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    deploy(mode)
