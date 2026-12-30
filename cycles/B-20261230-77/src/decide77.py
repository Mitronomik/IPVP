"""One real paid observation per step. Counterfactual traces are audit controls."""
from train77 import (np,sys,T,H,L,N,I,RUNS,STORE,B76,sha,read,seal,step,rates,
                     potential,observe,benefit,rule)
SCENES = ('return','brief','short','long','early','late','never','stable','novel')
PAIR = SCENES[:2]
TWIN = np.arange(N)^1
INITIAL = np.arange(N)%2
FORK = 42
TURN = 36
TAGS = ('net','old','freeze','swap','sham')


def phases(name,middle):
    t = np.arange(T)[:,None]
    turn = dict(early=30,late=44,never=T).get(name,TURN)
    fall = dict(brief=42,short=38,long=48).get(name,T)
    impaired = (t>=16)&((t<turn)|(t>=fall))&(name!='stable')
    initial = INITIAL^((name=='novel')&(t>=turn))
    price = np.where(impaired,middle,initial)
    p,c = rates(np.broadcast_to(impaired,price.shape),price)
    return p,c


def run(m,env):
    h = np.zeros((N,H))
    choices = []
    for t in range(T):
        a = (h @ m['y']+m['d']).argmax(1)
        choices.append(a)
        x,_,_ = observe(*(v[t] for v in env),a)
        h,_ = step(m,h,x)
    return np.array(choices,dtype='i1')


def transplant(m,env,actual):
    # Same middle experience, including feedback about the original actions.
    h = np.zeros((N,H))
    out = actual.copy()
    for t in range(T):
        if t==16:
            h = h[TWIN]
        if t>=TURN:
            out[t] = (h @ m['y']+m['d']).argmax(1)
        x,_,_ = observe(*(v[t] for v in env),out[t])
        h,_ = step(m,h,x)
    return out


def trials(mode):
    paths = [folder/f'fit_{k}.zip' for folder in (STORE,B76/'artifacts') for k in RUNS]
    models = [read(f)[1] for f in paths]
    paths.extend([STORE/'baseline.zip',B76/'artifacts/baseline.zip'])
    controls = [read(f)[1]['best'] for f in paths[-2:]]
    rng = np.random.default_rng(7703)
    u = rng.random((3,T,L,4))
    middle = rng.integers(2,size=L,dtype='i1')
    rand = rng.integers(4,size=(T,L),dtype='i1')
    seal('tape',dict(u=u,middle=middle,rand=rand),dict(seed=7703),mode)
    paths.append(STORE/'tape.zip')
    parents = [sha(f) for f in paths]
    scenarios = {}
    for name in SCENES:
        p,c = phases(name,middle.repeat(2))
        env = potential(p,c,u.repeat(2,axis=2))
        a = np.array([run(m,env) for m in models])
        scenarios[name] = (env,a,benefit(p,c).argmax(-1))
    for name,(env,a,oracle) in scenarios.items():
        group = {'net':a[:8],'old':a[8:]}
        frozen = a[:8].copy()
        frozen[:,FORK:] = a[:8,FORK:FORK+1]
        group['freeze'] = frozen
        if name in PAIR or name=='novel':
            group['swap'] = np.array([transplant(models[k],env,a[k]) for k in RUNS])
        if name in PAIR:
            group['sham'] = scenarios[PAIR[1-PAIR.index(name)]][1][:8]
        strategies = {tag+str(i):action for tag,group_a in group.items()
                      for i,action in enumerate(group_a)}
        strategies.update(random=rand.repeat(2,axis=1),oracle=oracle,
                          rule=rule(env,*controls[0]),rule76=rule(env,*controls[1]))
        act = np.array(list(strategies.values()),dtype='i1')
        _,loss,diff = observe(*env,act)
        seal(name,dict(a=act,loss=loss.astype('i1'),diff=diff),
             dict(names=list(strategies),scene=name,parents=parents),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    trials(mode)
