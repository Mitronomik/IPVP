"""Belief-state planning and blinded sequential deployment."""
from train69 import (sys,np,STORE,B65,B67,HOLD,LAWS,RUNS,T,CAP,SIZE,FEE,read,seal,
                     load_models,load,get_codec,record,sub,filehash,Revised,OLD,
                     bank,sources,targeted,damage,channels,noisy,candidates,
                     environment_target,decode,simulate)
from score65 import probes

M = 64
GRID = np.linspace(0,1,1001)
WORLDS = ('slow','fast','good','bad','fall','rise')
POLICIES = ('agent','front','periodic','static','swap')


class Plan:
    def __init__(self,w,token,fixed=False):
        _,params,self.e = decode(w)
        self.init,self.a,self.b = params[token]
        if fixed:
            self.a,self.b = 0.,1.
        # Rows are remaining budgets. Each query keeps time fixed, spends one.
        self.delta = np.zeros((T,CAP+1,len(GRID)))
        value = np.zeros((CAP+1,len(GRID)))
        chance = self.success(GRID)
        yes,no = self.update(GRID,True),self.update(GRID,False)
        reward = SIZE*np.maximum(4*chance-3,0)
        for t in reversed(range(T)):
            stop = np.array([reward+np.interp(self.next(GRID),GRID,row) for row in value])
            value = stop.copy()
            for left in range(1,CAP+1):
                prev = value[left-1]
                ask = chance*np.interp(yes,GRID,prev)+(1-chance)*np.interp(no,GRID,prev)-FEE
                self.delta[t,left] = ask-stop[left]
                value[left] = np.maximum(ask,stop[left])

    def success(self,p):
        return self.e[0]*(1-p)+self.e[1]*p

    def update(self,p,hit):
        q = self.success(p)
        return np.where(hit,p*self.e[1]/q,p*(1-self.e[1])/(1-q))

    def next(self,p):
        return (1-p)*self.a+p*self.b

    def ask(self,p,t,left):
        z = np.clip(p,0,1)*(len(GRID)-1)
        i = np.minimum(z.astype(int),len(GRID)-2)
        d = self.delta[t]
        return (left>0)&((1-(z-i))*d[left,i]+(z-i)*d[left,i+1]>0)


def run_plan(planner,policy,observe,n):
    p = np.full(n,planner.init)
    left = np.full(n,CAP)
    used = np.zeros((n,T),dtype='i1')
    chance = np.empty((n,T))
    for t in range(T):
        active = np.ones(n,dtype=bool)
        for j in range(CAP):
            if policy=='front':
                active &= (t==0)
            elif policy=='periodic':
                active &= (t%2==0 and j==0)
            else:
                active &= planner.ask(p,t,left)
            if not active.any():
                break
            ix = np.flatnonzero(active)
            p[ix] = planner.update(p[ix],observe(ix,t,j))
            left[ix] -= 1
            used[ix,t] += 1
        chance[:,t] = planner.success(p)
        p = planner.next(p)
    assert (left>=0).all()
    return dict(used=used,prob=chance.astype('f4'),give=chance>=.75)


def make_pool(line,j,b,actor,codec):
    rng = np.random.default_rng([6902,line,j])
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


def scenarios(line,j):
    rng = np.random.default_rng([6903,line,j])
    slow,fast = [simulate(rng,np.full(M,token)) for token in range(2)]
    switch = rng.integers(4,10,size=M,dtype='i1')
    fall = (np.arange(T)<switch[:,None]).astype('i1')
    good = np.ones_like(fall)
    return dict(state=np.stack((slow,fast,good,1-good,fall,1-fall)),switch=switch,
                coin=rng.integers(2,size=(M,T,CAP),dtype='i1'))


def schedule(line,j,k,ix):
    rng = np.random.default_rng([6904,line,j,k])
    def sample(rows,width):
        return np.stack([rng.choice(rows,(T,width),replace=False) for _ in range(M)]).astype('u2')
    return sample(ix[ix<1024],CAP),sample(ix[ix>=1024],SIZE)


def policies(w):
    return {(i,static):Plan(w,i,static) for i in range(2) for static in (True,False)}


def deploy(line,j,b,actor,codec,models,plans,mode):
    law = LAWS[j]
    d,h = make_pool(line,j,b,actor,codec)
    out = scenarios(line,j)
    record(out,'pool',d)
    # No scoring of the second, held-out half until after the action commit.
    codes = probes(b,d['pairs'][:1024],{}).astype('i1')
    y = environment_target(law,d['e'][:1024],d['q'][:1024],d['s'][:1024],None)
    out.update(audit_code=codes,audit_active=y)
    for k in RUNS:
        ix,a = candidates(d,h,models[k],k)
        audit,future = schedule(line,j,k,ix)
        record(out,str(k),dict(a=a,eligible=ix.astype('u2'),audit=audit,future=future))
        for wi,world in enumerate(WORLDS):
            token = int(wi!=0)
            def observe(rows,t,r):
                ids = audit[rows,t,r]
                active = np.where(out['state'][wi,rows,t],y[ids],out['coin'][rows,t,r])
                return codes[ids,active,a[ids]]>0
            for policy in POLICIES:
                plan = plans[k][token^(policy=='swap'),policy=='static']
                result = run_plan(plan,policy,observe,M)
                record(out,f'{k}_{world}_{policy}',result)
    seal(f'choices_{line}_{law}',out,dict(line=line,law=law,bank=b['parent'],
         fits=[filehash(STORE/f'fit_{k}.zip') for k in RUNS]),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    actor = load_models()['actor']
    models = load()
    codecs = [get_codec(read(B65/f'fit_650_{law}.zip')[1]) for law in LAWS]
    plans = {k:policies(sub(read(STORE/f'fit_{k}.zip')[1],'net')) for k in RUNS}
    for line in HOLD:
        b = bank(line)
        for j,codec in enumerate(codecs):
            deploy(line,j,b,actor,codec,models,plans,mode)
