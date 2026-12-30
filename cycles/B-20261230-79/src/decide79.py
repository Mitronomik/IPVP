"""One query per step. Store gate traces separately from the closed-loop controls."""
from train79 import (sys,np,STORE,B76,B78,T,L,N,PANELS,RUNS,read,sha,seal,step,
                     rates,potential,observe,benefit,rule,evidence,windows,gate)
SCENES = ('full','source','price','none')
CF = ('swap','mean','drop_s','drop_p')
TAGS = ('net','common','old78',*CF)
SINGLE = ('zero','archive','constant','rule','random','oracle')
NAMES = [f'{tag}_{k}' for tag in TAGS for k in RUNS]+list(SINGLE)
EARLY = np.arange(N)%4


def world(scene,u):
    t = np.arange(T)[:,None]
    final = EARLY^SCENES.index(scene)
    regime = np.where(t<16,EARLY,np.where(t<36,EARLY^3,final))
    p,c = rates(regime<2,regime%2)
    return potential(p,c,u),benefit(p,c).argmax(-1)


def model(d,tag):
    return {key:d[tag+'_'+key] for key in ('w','b','y','d')}


def old(m,env):
    h = np.zeros((N,16))
    out = np.empty((T,N),dtype='i1')
    for t in range(T):
        out[t] = (h @ m['y']+m['d']).argmax(1)
        x,_,_ = observe(*(v[t] for v in env),out[t])
        h,_ = step(m,h,x)
    return out


def choose(g,a,r):
    z = r+g*(a-r)
    return 2*(z[:,0]>0)+(z[:,1]>0)


def modify(g,tag):
    if tag=='swap':
        return g[:,::-1]
    if tag=='mean':
        return g.mean(1,keepdims=True)
    if tag=='drop_s':
        return g*[0,1]
    if tag=='drop_p':
        return g*[1,0]
    return g


def simulate(m,env,tag):
    prefix = np.zeros((T+1,N,4))
    out = np.empty((T,N),dtype='i1')
    logged = {}
    if tag=='net':
        logged = dict(g=np.empty((T,N,2),dtype='u2'),cf=np.empty((len(CF),T-36,N),dtype='i1'))
    for t in range(T):
        x,a,r = windows(prefix,t)
        g = gate(m,x) if isinstance(m,dict) else m
        if tag=='net':
            logged['g'][t] = np.rint(65535*g)
            if t>=36:
                for j,cf in enumerate(CF):
                    logged['cf'][j,t-36] = choose(modify(g,cf),a,r)
        if t>=36:
            g = modify(g,tag)
        out[t] = choose(g,a,r)
        _,loss,diff = observe(*(v[t] for v in env),out[t])
        prefix[t+1] = prefix[t]+evidence(out[t],loss,diff)
    return out,logged


def deploy(mode):
    paths = [folder/f'fit_{k}.zip' for folder in (STORE,B78/'artifacts') for k in RUNS]
    nets = [read(f)[1] for f in paths]
    paths.extend([STORE/'constant.zip',B78/'artifacts/baseline.zip'])
    const = float(read(paths[-2])[1]['best'][0])
    params = read(paths[-1])[1]['best']
    for j,panel in enumerate(PANELS):
        rng = np.random.default_rng([7903,j])
        u = rng.random((3,T,L,4))
        rand = rng.integers(4,size=(T,L),dtype='i1')
        seal(panel+'_tape',dict(u=u,rand=rand),dict(seed=[7903,j]),mode)
        parents = [sha(f) for f in paths+[STORE/(panel+'_tape.zip')]]
        for scene in SCENES:
            env,oracle = world(scene,u.repeat(4,axis=2))
            choices,logs = [],[]
            for tag in TAGS:
                for k in RUNS:
                    if tag=='old78':
                        choices.append(old(nets[k+8],env))
                    else:
                        m = model(nets[k],'one' if tag=='common' else 'two')
                        a,log = simulate(m,env,tag)
                        choices.append(a)
                        if log:
                            logs.append(log)
            choices.extend(simulate(v,env,'static')[0] for v in (0.,1.,const))
            choices.extend([rule(env,*params),rand.repeat(4,axis=1),oracle])
            a = np.array(choices,dtype='i1')
            _,loss,diff = observe(*env,a)
            name = panel+'_'+scene
            seal(name,dict(a=a,loss=loss.astype('i1'),diff=diff),
                 dict(panel=panel,scene=scene,names=NAMES,parents=parents),mode)
            seal(name+'_weights',{key:np.stack([z[key] for z in logs]) for key in ('g','cf')},
                 dict(order=list(CF),scale=65535,parent=sha(STORE/(name+'.zip'))),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    deploy(mode)
