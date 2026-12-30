"""Sequential deployment. Only purchased checks can update source memory."""
from train74 import (sys,np,STORE,B70,B69,HOLD,RUNS,LAWS,T,CAP,SIZE,PRICE,REVIEW,
                     read,seal,filehash,record,sub,resources,features,profile,predict,follow,P,CHECK)
from decide70 import (B65,load_models,load,get_codec,Revised,OLD,bank,sources,targeted,
                      damage,channels,noisy,candidates,environment_target,probes,M)

PRIMARY = ('reliable','random')
SCENES = PRIMARY+('copy','fall','rise')
POLICIES = ('agent','trust','always','direct','never','blank','rule','coin')
CASES = [(s,p) for s in SCENES for p in (POLICIES if s in PRIMARY else ('agent',))]


def make_pool(line,j,b,actor,codec):
    rng = np.random.default_rng([7402,line,j])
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
    rng = np.random.default_rng([7404,line,j,k])
    def sample(rows,width):
        return np.stack([rng.choice(rows,(T,width),replace=False) for _ in range(M)]).astype('u2')
    return dict(audit=sample(ix[ix<1024],1)[:,:,0],future=sample(ix[ix>=1024],SIZE),
                rate=res[3])


def sensors(line,j):
    def uniform(code):
        return np.random.default_rng([code,line,j]).random((2,M))
    world = (uniform(7406)<.5).astype('i1')
    error = uniform(7407)
    check = world^(uniform(7408)>=CHECK)
    coin = (uniform(7409)<.5).astype('i1')
    clock = np.arange(M)
    p = np.stack([np.full(M,P[0]),np.full(M,P[1]),np.full(M,P[1]),
                  np.where(clock<32,*P),np.where(clock<32,*P[::-1])])
    signal = world^(error>=p[:,None,:])
    return dict(world=world,signal=signal,check=check,placebo=coin)


def choose(res,net,signal,read_sensor):
    # The plan is selected BEFORE read_sensor is called. No source index enters f.
    rows,x = np.indices((len(CASES),2)).reshape(2,-1)
    pol = np.array([p for s,p in CASES])[rows]
    base = profile(res,x)
    n = np.zeros(len(rows),int)
    agree = np.zeros_like(n)
    history = np.empty((len(x),M,2),dtype='i1')
    plan = np.empty((len(x),M),dtype='i1')
    paid = np.full_like(plan,-1)
    for t in range(M):
        s = signal[rows,x,t]
        history[:,t] = np.column_stack((n,agree))
        f = features(base,s,n,agree)
        gain = predict(net,f)
        best = np.column_stack((np.zeros(len(x)),gain)).argmax(1)
        rule = np.where((n>=6)&(agree>=5),s,2)
        a = np.select([pol==p for p in ('trust','always','direct','never','rule')],
                      [s,2,1,0,rule],default=best)
        plan[:,t] = a
        order = a>=2
        balance = CAP-order.astype(int)
        assert np.all(balance[order]==CAP-1)
        paid[order,t] = read_sensor(rows[order],x[order],t)
        update = order&(pol!='blank')&(pol!='rule') | (order&(pol=='rule')&(n<6))
        n += update
        agree += update&(paid[:,t]==s)
    # coin replays the agent's orders and prefix, changing only the current reply.
    for scene in PRIMARY:
        i,j = [CASES.index((scene,p)) for p in ('agent','coin')]
        for v in (plan,paid,history):
            np.testing.assert_array_equal(v[rows==i],v[rows==j])
    return [v.reshape(len(CASES),2,M,*v.shape[2:]) for v in (history,plan,paid)]


def deploy_actions(res,w,d,env):
    sc = np.array([SCENES.index(s) for s,p in CASES])
    signal = env['signal'][sc]
    def sensor(rows,x,t):
        copy = sc[rows]==SCENES.index('copy')
        return np.where(copy,signal[rows,x,t],env['check'][x,t])
    history,plan,paid = choose(res,sub(w,'net'),signal,sensor)
    for s in PRIMARY:
        j = CASES.index((s,'coin'))
        paid[j] = np.where(plan[j]>=2,env['placebo'],-1)
    buy = (plan==1)|((plan==2)&(paid==1))|((plan==3)&(paid==0))
    ix = d['audit']
    a = d['a'][ix]
    actual = np.where(env['state'],env['audit_active'][ix],env['coin'])
    iid = a^(env['uniform']>=d['rate'][:,None,None])
    y = np.where(env['world'][:,:,None],actual,iid)
    obs = env['audit_code'][ix,y,a]>0
    x = np.indices(plan.shape)[1].ravel()
    stream = np.broadcast_to(obs,(*plan.shape,T)).reshape(-1,T)
    seen,give,cost = follow(res,sub(w,'probe'),x,stream,(plan>=2).ravel(),buy.ravel())
    assert np.all(cost<=CAP)
    return dict(history=history,plan=plan,paid=paid,buy=buy,seen=seen.reshape(*plan.shape,T),
                give=give.reshape(*plan.shape,T))


def deploy(line,j,b,actor,codec,models,plans,mode):
    law = LAWS[j]
    d,h = make_pool(line,j,b,actor,codec)
    rng = np.random.default_rng([7403,line,j])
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
        res,w = plans[k]
        ix,a = candidates(d,h,models[k],k)
        data = schedule(line,j,k,ix,res)
        data.update(a=a,eligible=ix.astype('u2'))
        data.update(deploy_actions(res,w,data,out))
        record(out,str(k),data)
    seal(f'choices_{line}_{law}',out,dict(line=line,law=law,bank=b['parent'],
         cases=[list(x) for x in CASES],fits=[filehash(STORE/f'fit_{k}.zip') for k in RUNS]),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    actor = load_models()['actor']
    models = load()
    codecs = [get_codec(read(B65/f'fit_650_{law}.zip')[1]) for law in LAWS]
    plans = {k:(resources(k),read(STORE/f'fit_{k}.zip')[1]) for k in RUNS}
    for line in HOLD:
        b = bank(line)
        for j,codec in enumerate(codecs):
            deploy(line,j,b,actor,codec,models,plans,mode)
