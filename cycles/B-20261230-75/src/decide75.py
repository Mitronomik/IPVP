"""Sequential deployment. Only purchased checks can update source memory."""
from train75 import (sys,np,STORE,B70,B69,HOLD,RUNS,LAWS,T,CAP,SIZE,PRICE,REVIEW,
                     read,seal,filehash,record,sub,resources,features,profile,predict,follow,P,CHECK,B74,policy)
from decide70 import (B65,load_models,load,get_codec,Revised,OLD,bank,sources,targeted,
                      damage,channels,noisy,candidates,environment_target,probes,M)

SCENES = ('stable','drop32','drop20','drop44','restore')
POLICIES = ('agent','fixed','old','always','trust','never','period','random','even_n','rand_n','sham')
CASES = [(s,p) for s in SCENES for p in POLICIES]


def make_pool(line,j,b,actor,codec):
    rng = np.random.default_rng([7502,line,j])
    law = LAWS[j]
    ee,qq = zip(*(targeted(rng,actor,law) for _ in range(8)))
    e,q = np.concatenate(ee),np.concatenate(qq)
    n = len(e)//2
    s = rng.integers(2,size=n,dtype='i1').repeat(2)
    old,aux = OLD.stream(e),codec.stream(e)
    state = rng.integers(4,size=n,dtype='i1')
    env = damage(rng,aux,state)
    ix = 2*np.arange(n)+rng.integers(2,size=n)
    d = {k:v[ix] for k,v in env.items()}
    h = noisy(d,state,rng.random((n,3,12)),.1)
    bits = channels(Revised(650,law),old[ix],d,q[ix],s[ix])
    pairs = sources(rng,{line:b},np.full(n,line))
    d.update(e=e[ix],q=q[ix],s=s[ix],pairs=pairs,state=state,bits=bits,
             counts=np.rint((h+1)*6).astype('i1'))
    return d,h


def schedule(line,j,k,ix,res):
    rng = np.random.default_rng([7504,line,j,k])
    def sample(rows,width):
        return np.stack([rng.choice(rows,(T,width),replace=False) for _ in range(M)]).astype('u2')
    return dict(audit=sample(ix[ix<1024],1)[:,:,0],future=sample(ix[ix>=1024],SIZE),
                rate=res[3])


def sensors(line,j):
    def uniform(code):
        return np.random.default_rng([code,line,j]).random((2,M))
    world = (uniform(7506)<.5).astype('i1')
    clock = np.arange(M)
    low = np.stack([clock>=M,clock>=32,clock>=20,clock>=44,(clock>=20)&(clock<44)])
    signal = world^(uniform(7507)>=np.where(low[:,None,:],P[1],P[0]))
    return dict(world=world,signal=signal,check=world^(uniform(7508)>=CHECK),
                plan_u=uniform(7509),memory_u=uniform(7510),order_u=uniform(7511))


def draw(prob,u):
    return (u[...,None]>=prob.cumsum(-1)[...,:-1]).sum(-1)


def recurrent(base,w,env,sham=False):
    pi,trans = policy(w,base)
    s = env['signal']
    tok = np.arange(2)[None,:]
    state = np.zeros(s.shape[:2],dtype='i1')
    node,plan,paid = [np.full_like(s,-1) for _ in range(3)]
    for t in range(M):
        sig = s[:,:,t]
        node[:,:,t] = state
        a = draw(pi[tok,state,sig],env['plan_u'][:,t])
        plan[:,:,t] = a
        order = a>=2
        i,j = np.nonzero(order)
        paid[i,j,t] = env['check'][j,t]
        event = np.zeros_like(state)
        reference = s[0,j,t] if sham else sig[i,j]
        event[i,j] = 1+(paid[i,j,t]!=reference)
        state = draw(trans[state,event],env['memory_u'][:,t])
    return node,plan,paid


def legacy(base,w,env):
    s = env['signal']
    n = np.zeros(s.shape[:2],int)
    agree = np.zeros_like(n)
    plan = np.empty_like(s)
    for t in range(M):
        sig = s[:,:,t]
        f = features(np.tile(base,(len(s),1)),sig.ravel(),n.ravel(),agree.ravel())
        gain = predict(w,f).reshape(*sig.shape,3)
        a = np.concatenate((np.zeros((*sig.shape,1)),gain),axis=2).argmax(2)
        plan[:,:,t] = a
        i,j = np.nonzero(a>=2)
        n[i,j] += 1
        agree[i,j] += env['check'][j,t]==sig[i,j]
    return plan


def deploy_actions(res,w,old,d,env):
    base = profile(res,np.arange(2))
    seq = {}
    memory = {}
    for name in ('agent','fixed','sham'):
        tag = 'fixed' if name=='fixed' else 'moving'
        states,a,reply = recurrent(base,sub(w,tag),env,name=='sham')
        memory[name],seq[name] = states,a
        assert np.array_equal(reply,np.where(a>=2,env['check'],-1))
    seq['old'] = legacy(base,sub(old,'net'),env)
    s = env['signal']
    seq['always'] = np.full_like(s,2)
    seq['trust'] = s
    seq['never'] = np.zeros_like(s)
    # Quota controls use the realised test count but not its order or the replies.
    count = (seq['agent']>=2).sum(-1,keepdims=True)
    t = np.arange(M)
    rank = env['order_u'].argsort(-1).argsort(-1)
    for name,order in [('period',t%8==7),('random',env['order_u']<.125),
                       ('even_n',((t+1)*count+32)//64>(t*count+32)//64),
                       ('rand_n',rank<count)]:
        seq[name] = np.where(order,2,s)
    no_node = np.full_like(s,-1)
    node = np.stack([memory.get(p,no_node)[SCENES.index(sc)] for sc,p in CASES])
    plan = np.stack([seq[p][SCENES.index(sc)] for sc,p in CASES]).astype('i1')
    paid = np.where(plan>=2,env['check'],-1).astype('i1')
    buy = (plan==1)|((plan==2)&(paid==1))|((plan==3)&(paid==0))
    ix = d['audit']
    a = d['a'][ix]
    actual = np.where(env['state'],env['audit_active'][ix],env['coin'])
    iid = a^(env['uniform']>=d['rate'][:,None,None])
    y = np.where(env['world'][:,:,None],actual,iid)
    obs = env['audit_code'][ix,y,a]>0
    x = np.indices(plan.shape)[1].ravel()
    stream = np.broadcast_to(obs,(*plan.shape,T)).reshape(-1,T)
    seen,give,cost = follow(res,sub(old,'probe'),x,stream,(plan>=2).ravel(),buy.ravel())
    assert np.all(cost<=CAP)
    return dict(node=node,plan=plan,paid=paid,buy=buy,seen=seen.reshape(*plan.shape,T),
                give=give.reshape(*plan.shape,T))


def deploy(line,j,b,actor,codec,models,plans,mode):
    law = LAWS[j]
    d,h = make_pool(line,j,b,actor,codec)
    rng = np.random.default_rng([7503,line,j])
    flip = rng.random((2,M,T))<np.array([.01,.18])[:,None,None]
    flip[:,:,0] = rng.random((2,M))<.5
    states = np.cumsum(flip,2).astype('i1')%2
    coin = rng.integers(2,size=(M,T),dtype='i1')
    uniform = rng.random((M,T))
    c = probes(b,d['pairs'][:1024],{}).astype('i1')
    y = environment_target(law,d['e'][:1024],d['q'][:1024],d['s'][:1024],None)
    out = dict(state=states,coin=coin,uniform=uniform,audit_code=c,audit_active=y)
    out.update(sensors(line,j))
    record(out,'pool',d)
    for k in RUNS:
        res,w,old = plans[k]
        ix,a = candidates(d,h,models[k],k)
        data = schedule(line,j,k,ix,res)
        data.update(a=a,eligible=ix.astype('u2'))
        data.update(deploy_actions(res,w,old,data,out))
        record(out,str(k),data)
    seal(f'choices_{line}_{law}',out,dict(line=line,law=law,bank=b['parent'],
         cases=[list(x) for x in CASES],fits=[filehash(STORE/f'fit_{k}.zip') for k in RUNS]),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    actor = load_models()['actor']
    models = load()
    codecs = [get_codec(read(B65/f'fit_650_{law}.zip')[1]) for law in LAWS]
    plans = {k:(resources(k),read(STORE/f'fit_{k}.zip')[1],read(B74/f'fit_{k}.zip')[1]) for k in RUNS}
    for line in HOLD:
        b = bank(line)
        for j,codec in enumerate(codecs):
            deploy(line,j,b,actor,codec,models,plans,mode)
