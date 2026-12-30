"""Fresh deployment. Only purchased observations enter the recurrent filter."""
from train73 import (sys,np,STORE,B70,B69,HOLD,RUNS,LAWS,T,CAP,SIZE,PRICE,REVIEW,
                     read,seal,filehash,record,sub,resources,summary,view,external,values,probability,B72)
from decide70 import (B65,load_models,load,get_codec,Revised,OLD,bank,sources,targeted,
                      damage,channels,noisy,candidates,environment_target,probes,M)

HORIZONS = (8,6,4)
PRIMARY = ('none','final','early','middle')
POLICIES = ('agent','old','cut','shuffle','raw','never','forced')
SCENES = {}
for h in HORIZONS:
    SCENES.update({(h,'none'):(h,h),(h,'final'):(h-1,h-1),
                   (h,'early'):(0,0),(h,'middle'):(h//2,h//2)})
SCENES.update({(8,'false'):(8,7),(8,'hidden'):(7,8)})
CASES = [(h,s,p) for h,s in SCENES for p in (POLICIES if s in PRIMARY else ('agent',))]


def make_pool(line,j,b,actor,codec):
    rng = np.random.default_rng([7302,line,j])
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
    rng = np.random.default_rng([7304,line,j,k])
    def sample(rows,width):
        return np.stack([rng.choice(rows,(T,width),replace=False) for _ in range(M)]).astype('u2')
    return dict(audit=sample(ix[ix<1024],1)[:,:,0],future=sample(ix[ix>=1024],SIZE),
                hints=summary(rng,res[2],M),rate=res[3])


def one_horizon(res,w,net,d,env,h):
    probe = sub(w,'probe')
    cases = [(s,p) for horizon,s,p in CASES if horizon==h]
    shape = (len(cases),2,M)
    case,x,i = np.indices(shape).reshape(3,-1)
    pol = np.array([p for s,p in cases])[case]
    onset,arch = np.array([SCENES[h,s] for s,p in cases])[case].T
    n = len(x)
    model = np.zeros(n,dtype='i1')
    left = np.full(n,CAP,dtype='i1')
    seen = np.full((n,T),-1,dtype='i1')
    give = np.zeros((n,T),bool)
    bought = np.full(n,-1,dtype='i1')
    prob = np.zeros((n,T),dtype='f4')
    for t in range(h):
        hint = d['hints'][i,t,(arch>t).astype(int)]
        f,_ = view(res,x,model,t,seen,hint,left)
        f[:,-1] = (h-t)/T
        now,option = values(w,T-h+t,f).T
        score = probability(sub(net,'agent'),f)
        shuffled = probability(sub(net,'shuffle'),f)
        prob[:,t] = score
        accept = (pol=='old')|((pol=='agent')&(score>net['agent__cut'][0]))
        accept |= ((pol=='shuffle')&(shuffled>net['shuffle__cut'][0]))
        accept |= ((pol=='raw')&(hint>net['raw__cut'][0]))
        buy = accept&(now>np.maximum(0,option))
        buy |= ((pol=='cut')&(now>w['cut'][0]))|((pol=='forced')&(t==h-1))
        buy &= (bought<0)&(left>=REVIEW)
        left[buy] -= REVIEW
        bought[buy] = t
        model[buy] = 1+(arch[buy]>t)
        f,q = view(res,x,model,t,seen,hint,left)
        f[:,-1] = (h-t)/T
        gain = external(probe,f,q)
        reserve = REVIEW*((pol=='forced')&(t<h-1))
        ask = (gain>0)&(left>reserve)
        left[ask] -= 1
        rows = i[ask]
        ix = d['audit'][rows,t]
        a = d['a'][ix]
        actual = np.where(env['state'][x[ask],rows,t],env['audit_active'][ix],env['coin'][rows,t])
        iid = a^(env['uniform'][rows,t]>=d['rate'][x[ask]])
        target = np.where(t>=onset[ask],actual,iid)
        seen[ask,t] = env['audit_code'][ix,target,a]>0
        give[:,t] = q[np.arange(n),np.where(ask,2-seen[:,t],0)]>=.75
    assert np.all(left>=0)
    main = [j for j,(_,p) in enumerate(cases) if p=='agent']
    return dict(when=bought.reshape(shape),seen=seen.reshape(*shape,T),
        give=give.reshape(*shape,T),prob=prob.reshape(*shape,T)[main])


def deploy_actions(res,w,net,d,env):
    parts = [one_horizon(res,w,net,d,env,h) for h in HORIZONS]
    return {name:np.concatenate([p[name] for p in parts]) for name in parts[0]}


def deploy(line,j,b,actor,codec,models,plans,mode):
    law = LAWS[j]
    d,h = make_pool(line,j,b,actor,codec)
    rng = np.random.default_rng([7303,line,j])
    flip = rng.random((2,M,T))<np.array([.01,.18])[:,None,None]
    flip[:,:,0] = rng.random((2,M))<.5
    states = np.cumsum(flip,2).astype('i1')%2
    coin = rng.integers(2,size=(M,T),dtype='i1')
    uniform = rng.random((M,T))
    c = probes(b,d['pairs'][:1024],{}).astype('i1')
    y = environment_target(law,d['e'][:1024],d['q'][:1024],d['s'][:1024],None)
    out = dict(state=states,coin=coin,uniform=uniform,audit_code=c,audit_active=y)
    record(out,'pool',d)
    for k in RUNS:
        res,w,net = plans[k]
        ix,a = candidates(d,h,models[k],k)
        data = schedule(line,j,k,ix,res)
        data.update(a=a,eligible=ix.astype('u2'))
        data.update(deploy_actions(res,w,net,data,out))
        record(out,str(k),data)
    seal(f'choices_{line}_{law}',out,dict(line=line,law=law,bank=b['parent'],
         cases=[list(x) for x in CASES],fits=[filehash(STORE/f'fit_{k}.zip') for k in RUNS]),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    actor = load_models()['actor']
    models = load()
    codecs = [get_codec(read(B65/f'fit_650_{law}.zip')[1]) for law in LAWS]
    plans = {k:(resources(k),read(B72/f'fit_{k}.zip')[1],read(STORE/f'fit_{k}.zip')[1]) for k in RUNS}
    for line in HOLD:
        b = bank(line)
        for j,codec in enumerate(codecs):
            deploy(line,j,b,actor,codec,models,plans,mode)
