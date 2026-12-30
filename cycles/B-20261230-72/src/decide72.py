"""Fresh deployment. Only purchased observations enter the recurrent filter."""
from train72 import (sys,np,STORE,B70,B69,HOLD,RUNS,LAWS,T,CAP,SIZE,PRICE,REVIEW,
                     read,seal,filehash,record,sub,resources,summary,view,external,predict,values)
from decide70 import (B65,load_models,load,get_codec,Revised,OLD,bank,sources,targeted,
                      damage,channels,noisy,candidates,environment_target,probes,M)

# First round with temporal information in the environment and in the archive.
PRIMARY = ('early','late','none')
SCENES = dict(early=(0,0),late=(4,4),none=(8,8),third=(2,2),seventh=(6,6),
              lag=(4,6),stale=(4,8),flat=(4,4),false=(8,4))
POLICIES = ('agent','mask','prior','never','first','fifth','skip','cut')
CASES = [(s,p) for s in SCENES for p in (POLICIES if s in PRIMARY else ('agent',))]


def make_pool(line,j,b,actor,codec):
    rng = np.random.default_rng([7202,line,j])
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
    rng = np.random.default_rng([7204,line,j,k])
    def sample(rows,width):
        return np.stack([rng.choice(rows,(T,width),replace=False) for _ in range(M)]).astype('u2')
    return dict(audit=sample(ix[ix<1024],1)[:,:,0],future=sample(ix[ix>=1024],SIZE),
                hints=summary(rng,res[2],M),rate=res[3])


def deploy_actions(res,w,d,env):
    probe,review = sub(w,'probe'),sub(w,'prior')
    shape = (len(CASES),2,M)
    case,x,i = np.indices(shape).reshape(3,-1)
    scene = np.array([s for s,p in CASES])[case]
    pol = np.array([p for s,p in CASES])[case]
    onset,arch = np.array([SCENES[s] for s,p in CASES])[case].T
    n = len(x)
    model = np.zeros(n,dtype='i1')
    left = np.full(n,CAP,dtype='i1')
    seen = np.full((n,T),-1,dtype='i1')
    give = np.zeros((n,T),bool)
    bought = np.full(n,-1,dtype='i1')
    trace = np.empty((n,T,3),dtype='f4')
    for t in range(T):
        hint = np.where(scene=='flat',res[2].mean(),d['hints'][i,t,(arch>t).astype(int)])
        f,_ = view(res,x,model,t,seen,hint,left)
        now,option = values(w,t,f).T
        prior = predict(review,f)[:,0]
        learned = now>np.maximum(0,option)
        buy = ((pol=='agent')&learned)|((pol=='skip')&(t>0)&learned)
        buy |= ((pol=='mask')&(now>0))|((pol=='prior')&(prior>0))|((pol=='cut')&(now>w['cut'][0]))
        buy |= ((pol=='first')&(t==0))|((pol=='fifth')&(t==4))
        buy &= (bought<0)&(left>=REVIEW)
        left[buy] -= REVIEW
        bought[buy] = t
        # The archive selects its cached operator only after the resource charge.
        model[buy] = 1+(arch[buy]>t)
        f,q = view(res,x,model,t,seen,hint,left)
        gain = external(probe,f,q)
        reserve = REVIEW*((pol=='fifth')&(t<4))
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
        trace[:,t] = np.column_stack((now,option,gain))
    assert np.all(left>=0)
    # Forecasts for the main controller only. Control arms retain complete actions.
    return dict(when=bought.reshape(shape),seen=seen.reshape(*shape,T),
        give=give.reshape(*shape,T),values=trace.reshape(*shape,T,3)[[j for j,(_,p) in enumerate(CASES) if p=='agent']])


def deploy(line,j,b,actor,codec,models,plans,mode):
    law = LAWS[j]
    d,h = make_pool(line,j,b,actor,codec)
    rng = np.random.default_rng([7203,line,j])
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
