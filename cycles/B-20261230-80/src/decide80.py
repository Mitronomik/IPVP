"""Paired continuations. No schedule or oracle enters the learned controller."""
from train80 import (sys,np,sha,read,seal,STORE,B79,prev,observe,evidence,potential,
                     rates,windows,T,N,L,PANELS,RUNS,EPS,access)
from baseline76 import benefit
SCENES = {'none':(36,3)}
for start in (36,44):
    for j,key in enumerate(('full','source','price')):
        SCENES[f'{key}{start+1}'] = (start,j)
TAGS = ('net','lock','old79','cut_s','cut_p')
SINGLE = ('recent','always','random','oracle')
NAMES = [f'{tag}_{k}' for tag in TAGS for k in RUNS]+list(SINGLE)


def world(u,start,mask):
    t = np.arange(T)[:,None]
    original = np.arange(N)%4
    mode = np.where(t<16,original,np.where(t<start,original^3,original^mask))
    p,c = rates(mode<2,mode%2)
    return potential(p,c,u.repeat(4,axis=2)),benefit(p,c).argmax(-1)


def action(x):
    return 2*(x[:,0]>EPS)+(x[:,1]>EPS)


def run(env,tag,m=None,cut=None):
    prefix = np.zeros((T+1,N,4))
    a = np.empty((T,N),dtype='i1')
    on = np.zeros((T,N,2),dtype=bool)
    locked = np.zeros((N,2),dtype=bool)
    recent = np.empty_like(a)
    for t in range(T):
        x,early,r = windows(prefix,t)
        if t==12:
            record = x[:,:4].copy()
        if t>=12:
            assert np.array_equal(record,x[:,:4])
        if tag=='old79':
            g = prev.gate(m,x)
        elif tag in SINGLE:
            g = .6 if tag=='always' else 0.
        else:
            on[t] = access(m,x)
            if tag=='lock':
                if t>=15:
                    locked |= on[t-3:t+1].sum(0)<=1
                on[t] &= ~locked
            if cut is not None and t>=cut:
                on[t,:,int(tag=='cut_p')] = False
            g = .6*on[t]
        a[t] = action(r+g*(early-r))
        recent[t] = action(r)
        _,loss,diff = observe(*(v[t] for v in env),a[t])
        prefix[t+1] = prefix[t]+evidence(a[t],loss,diff)
    return a,dict(on=on,record=record,recent=recent)


def deploy(mode):
    paths = [folder/f'fit_{k}.zip' for folder in (STORE,B79/'artifacts') for k in RUNS]
    models = [read(f)[1] for f in paths]
    for j,panel in enumerate(PANELS):
        rng = np.random.default_rng([8002,j])
        u = rng.random((3,T,L,4))
        rand = rng.integers(4,size=(T,L),dtype='i1')
        seal(panel+'_tape',dict(u=u,rand=rand),dict(seed=[8002,j]),mode)
        parents = [sha(f) for f in paths+[STORE/(panel+'_tape.zip')]]
        for scene,(start,mask) in SCENES.items():
            env,oracle = world(u,start,mask)
            choices,log = [],[]
            for tag in TAGS:
                for k in RUNS:
                    m = models[k]
                    if tag=='old79':
                        m = {key:models[8+k]['two_'+key] for key in ('w','b','y','d')}
                    cut = start if tag.startswith('cut') else None
                    a,extras = run(env,tag,m,cut)
                    choices.append(a)
                    if tag=='net':
                        log.append(extras)
            choices.extend([run(env,tag)[0] for tag in SINGLE[:2]])
            a = np.array(choices+[rand.repeat(4,axis=1),oracle],dtype='i1')
            _,loss,diff = observe(*env,a)
            data = dict(a=a,loss=loss.astype('i1'),diff=diff,
                        **{key:np.stack([z[key] for z in log]) for key in log[0]})
            seal(panel+'_'+scene,data,dict(panel=panel,scene=scene,start=start+1,
                 mask=mask,names=NAMES,parents=parents),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    deploy(mode)
