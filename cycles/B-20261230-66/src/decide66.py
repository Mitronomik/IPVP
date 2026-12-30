"""Freeze actions without access to target events or current physical outcomes."""
from train66 import (sys,np,B65,STORE,RUNS,HOLD,read,sub,record,filehash,Revised,seal,
                     damage,decode,channels,rates,before,plan,choose)

LAWS = ('first','last')
ARMS = ('agent','noquery','forced','swap','short','copy1','silent','abstain')


def trials(line,j,archive):
    law = LAWS[j]
    rng = np.random.default_rng([669,line,j])
    m = Revised(650,law)
    old = archive[law+'_pre__byte']
    aux = archive[f'{law}_{law}_650_pre__aux']
    q,s = archive[law+'__q'],archive[law+'__s']
    state = np.arange(4,dtype='i1').repeat(len(q)//2)
    d = damage(rng,np.tile(aux,(4,1)),state)
    bits = channels(m,np.tile(old,(4,1)),d,np.tile(q,4),np.tile(s,4))
    d.update(original=decode(m,old,aux,q,s),state=state.repeat(2),bits=bits)
    return d


def act(d,arm,models):
    planner,terminal = models
    history = rates(d,4 if arm=='short' else 12)
    if arm=='swap':
        history = history[:,[0,2,1]]
    if arm=='silent':
        history[d['state']==3] = history[d['state']==0]
    x = before(d['bits'][:,0],history)
    route,v = plan(x,planner)
    if arm in ('noquery','abstain','copy1'):
        route.fill(int(arm=='copy1'))
    reply = d['bits'][np.arange(len(route)),route]
    a,p = choose(x,route,reply,terminal,forced=arm=='forced')
    if arm=='abstain':
        a.fill(2)
    out = dict(route=route,a=a,reply=reply)
    if arm=='agent':
        out.update(v=v.astype('f4'),p=p.astype('f4'))
    return out


def deploy(line,models,mode):
    path = B65/f'choices_{line}.zip'
    _,archive = read(path)
    out = {}
    for j,law in enumerate(LAWS):
        d = trials(line,j,archive)
        record(out,law,d)
        for k in RUNS:
            for arm in ARMS:
                record(out,f'{law}_{k}_{arm}',act(d,arm,models[k]))
    seal(f'choices_{line}',out,dict(line=line,parent=filehash(path),
         fits=[filehash(STORE/f'fit_{k}.zip') for k in RUNS]),mode)


def load():
    models = {}
    for k in RUNS:
        _,a = read(STORE/f'fit_{k}.zip')
        models[k] = sub(a,'planner'),sub(a,'terminal')
    return models


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    models = load()
    for line in HOLD:
        deploy(line,models,mode)
