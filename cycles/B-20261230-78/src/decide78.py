"""Linked trajectories and donor interventions. No regime code enters a network."""
from train78 import (sys,np,STORE,B76,B77,T,H,L,N,PANELS,RUNS,read,sha,seal,
                     rates,potential,observe,step,benefit,rule)
SCENES = ('full','source','price','none')
TAGS = ('net','old77','old76','swap_s','swap_p','reset','freeze')
NAMES = [f'{tag}_{k}' for tag in TAGS for k in RUNS]+['rule','random','oracle']
EARLY = np.arange(N)%4


def world(scene,u):
    t = np.arange(T)[:,None]
    final = EARLY^SCENES.index(scene)
    regime = np.where(t<16,EARLY,np.where(t<36,EARLY^3,final))
    p,c = rates(regime<2,regime%2)
    return potential(p,c,u),benefit(p,c).argmax(-1)


def run(m,env,replay=None,flip=None):
    state = np.zeros((N,H))
    choices = np.empty((T,N),dtype='i1')
    for t in range(T):
        if replay is not None and t==16:
            if flip==0:
                state.fill(0.)
            else:
                state = state[np.arange(N)^flip]
        if replay is not None and t<36:
            a = replay[t]
        else:
            a = (state @ m['y']+m['d']).argmax(1)
        choices[t] = a
        x,_,_ = observe(*(v[t] for v in env),a)
        state,_ = step(m,state,x)
    return choices


def deploy(mode):
    paths = [folder/f'fit_{k}.zip' for folder in (STORE,B77/'artifacts',B76/'artifacts') for k in RUNS]
    models = [read(f)[1] for f in paths]
    paths.append(STORE/'baseline.zip')
    params = read(paths[-1])[1]['best']
    for j,panel in enumerate(PANELS):
        rng = np.random.default_rng([7803,j])
        u = rng.random((3,T,L,4))
        rand = rng.integers(4,size=(T,L),dtype='i1')
        seal(panel+'_tape',dict(u=u,rand=rand),dict(seed=[7803,j]),mode)
        parents = [sha(f) for f in paths+[STORE/(panel+'_tape.zip')]]
        for scene in SCENES:
            env,oracle = world(scene,u.repeat(4,axis=2))
            base = [run(m,env) for m in models]
            choices = list(base)
            for flip in (2,1,0):
                choices.extend(run(models[k],env,base[k],flip) for k in RUNS)
            for k in RUNS:
                frozen = base[k].copy()
                frozen[36:] = base[k][36]
                choices.append(frozen)
            choices.extend([rule(env,*params),rand.repeat(4,axis=1),oracle])
            a = np.array(choices,dtype='i1')
            _,loss,diff = observe(*env,a)
            seal(panel+'_'+scene,dict(a=a,loss=loss.astype('i1'),diff=diff),
                 dict(panel=panel,scene=scene,names=NAMES,parents=parents),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    deploy(mode)
