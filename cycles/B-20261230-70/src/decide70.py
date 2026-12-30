"""Fresh paired deployment. Only the audit half is measured before freezing actions."""
from train70 import (sys,np,B69,STORE,HOLD,RUNS,LAWS,T,CAP,SIZE,FEE,
                     read,seal,filehash,record,sub,COPIES,HISTORY)
from train69 import (B65,load_models,load,get_codec,Revised,OLD,bank,sources,targeted,
                     damage,channels,noisy,candidates,environment_target,simulate)
from decide69 import Plan,run_plan,M,probes

WORLDS = ('slow','fast','iid_slow','iid_fast')
POLICIES = ('old','agent','adam','rprop','one','front','periodic','opposite')


class FirstProbe:
    """Compel just the first request. All subsequent requests follow the old plan."""
    def __init__(self,plan):
        self.base = plan
        self.init = plan.init
        self.success,self.update,self.next = plan.success,plan.update,plan.next

    def ask(self,p,t,left):
        return ((t==0)&(left==CAP))|self.base.ask(p,t,left)


def prepare(k):
    copied = {}
    chosen = {}
    for tag in HISTORY:
        _,d = read(STORE/f'fit_{k}_{tag}.zip')
        chosen[tag] = COPIES[d['choice'][0]]
        for name in COPIES:
            for tok in (0,1):
                copied[tag,name,tok] = Plan(sub(d,name),tok)
    p = np.array([d['y'][d['x']==tok].mean() for tok in (0,1)])
    assert np.all(p<.75)
    return copied,chosen,p


def policy(plans,tag,tok,pol):
    copied,chosen,_ = plans
    if pol=='opposite':
        tag = HISTORY[1-HISTORY.index(tag)]
    name = pol if pol in COPIES else chosen[tag]
    if pol=='one':
        return FirstProbe(copied[tag,'old',tok])
    return copied[tag,name,tok]


def make_pool(line,j,b,actor,codec):
    rng = np.random.default_rng([7002,line,j])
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


def schedule(line,j,k,ix):
    rng = np.random.default_rng([7004,line,j,k])
    def sample(rows,width):
        return np.stack([rng.choice(rows,(T,width),replace=False) for _ in range(M)]).astype('u2')
    return sample(ix[ix<1024],CAP),sample(ix[ix>=1024],SIZE)


def deploy(line,j,b,actor,codec,models,plans,mode):
    law = LAWS[j]
    d,h = make_pool(line,j,b,actor,codec)
    rng = np.random.default_rng([7003,line,j])
    states = np.stack([simulate(rng,np.full(M,tok)) for tok in range(2)])
    coin = rng.integers(2,size=(M,T,CAP),dtype='i1')
    uniform = rng.random((M,T,CAP))
    c = probes(b,d['pairs'][:1024],{}).astype('i1')
    y = environment_target(law,d['e'][:1024],d['q'][:1024],d['s'][:1024],None)
    out = dict(state=states,coin=coin,uniform=uniform,audit_code=c,audit_active=y)
    record(out,'pool',d)
    for k in RUNS:
        ix,a = candidates(d,h,models[k],k)
        audit,future = schedule(line,j,k,ix)
        p = plans[k][2]
        record(out,str(k),dict(a=a,eligible=ix.astype('u2'),audit=audit,future=future,p=p))
        for wi,world in enumerate(WORLDS):
            tok = wi%2
            tag = HISTORY[wi//2]
            def observe(rows,t,r):
                ids = audit[rows,t,r]
                if wi<2:
                    active = np.where(states[tok,rows,t],y[ids],coin[rows,t,r])
                else:
                    active = a[ids]^(uniform[rows,t,r]>=p[tok])
                return c[ids,active,a[ids]]>0
            for pol in POLICIES:
                plan = policy(plans[k],tag,tok,pol)
                result = run_plan(plan,pol,observe,M)
                record(out,f'{k}_{world}_{pol}',result)
    seal(f'choices_{line}_{law}',out,dict(line=line,law=law,bank=b['parent'],
         fits=[filehash(STORE/f'fit_{k}_{tag}.zip') for k in RUNS for tag in HISTORY]),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    actor = load_models()['actor']
    models = load()
    codecs = [get_codec(read(B65/f'fit_650_{law}.zip')[1]) for law in LAWS]
    plans = {k:prepare(k) for k in RUNS}
    for line in HOLD:
        b = bank(line)
        for j,codec in enumerate(codecs):
            deploy(line,j,b,actor,codec,models,plans,mode)
