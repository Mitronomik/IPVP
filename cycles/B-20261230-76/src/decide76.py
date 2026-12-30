"""Paired trials. Current losses can influence only subsequent actions."""
from train76 import (np,sys,T,N,H,RUNS,STORE,sha,read,seal,step,rates,potential,observe)
from baseline76 import benefit,rule
SCENES = ('stable','source','price','both','matched','early','late','restore')
PRIMARY = SCENES[:4]
TAGS = ('net','freeze','sham')
FIXED = ('a0','a1','b0','b1')
NAMES = [tag+str(k) for tag in TAGS for k in RUNS]+list(FIXED)+['random','oracle','rule']
BOUND = dict(zip(SCENES,[32,32,32,32,32,20,44,20]))


def setup(name):
    t = np.arange(T)
    after = (t>=BOUND[name])&((t<44)|(name!='restore'))
    s = after & (name not in ('stable','price','matched'))
    v = after & (name not in ('stable','source'))
    scale = np.where(after&(name=='matched'),13/7,1.)
    p,c = rates(s,v,scale)
    return p[:,None,:],c[:,None,:],s,v


def run(m,env,stop):
    h = np.zeros((N,H))
    choices = []
    for t in range(T):
        a = (h @ m['y']+m['d']).argmax(1)
        choices.append(a)
        if t<stop:
            x,_,_ = observe(*(v[t] for v in env),a)
            h,_ = step(m,h,x)
    return np.array(choices)


def trials(mode):
    files = [STORE/f'fit_{k}.zip' for k in RUNS]+[STORE/'baseline.zip']
    models = [read(f)[1] for f in files[:-1]]
    best = read(files[-1])[1]['best']
    rng = np.random.default_rng(7603)
    u = rng.random((3,T,N,4))
    random = rng.integers(4,size=(T,N))
    seal('tape',dict(u=u,random=random.astype('i1')),dict(seed=7603),mode)
    for name in SCENES:
        p,c,_,_ = setup(name)
        env = potential(p,c,u)
        actions = [run(m,env,T) for m in models]
        if name=='stable':
            stable = actions.copy()
        actions.extend(run(m,env,BOUND[name]) for m in models)
        # Entire history from the stable twin. No access to its current or future outcomes.
        actions.extend(stable)
        actions.extend(np.full((T,N),k) for k in range(4))
        actions.extend([random,np.broadcast_to(benefit(p,c).argmax(2),(T,N)),rule(env,*best)])
        a = np.array(actions,dtype='i1')
        _,loss,diff = observe(*env,a)
        seal(name,dict(a=a,loss=loss.astype('i1'),diff=diff),
             dict(names=NAMES,scene=name,parents=[sha(f) for f in files+[STORE/'tape.zip']]),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    trials(mode)
